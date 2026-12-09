"""Section V-E & VI-A: Two-Phase Trainer for Dual-Stream Swin-T + YOLOv10 Hybrid.

Supports:
  - Auto-detected device & precision (CUDA + FP16 AMP on T4; MPS + FP32; CPU fallback).
  - Dual-stream dataset from outputs/phase1/folds_5cv.json + data_processed/stream_{a,b}/
    with aspect-preserving 640x640 letterboxing and training-only synchronized augmentations
    (Mosaic, horizontal flip, brightness, scale, translation, small-angle rotation).
  - Phase 1 (default 15 epochs): Frozen Swin-T encoder(s); AdamW lr=1e-4, wd=5e-2, cosine LR.
  - Phase 2 (default 35 epochs): Unfreeze last 4 Swin blocks at 10x lower LR (1e-5),
    validation mAP@50 checkpointing, and early stopping.
  - --dry-run verification across all ablation modes without needing the real dataset.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import Any

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn as nn
from thop import profile as thop_profile
from torch.utils.data import DataLoader, Dataset
from ultralytics.utils.metrics import ap_per_class, box_iou

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.swin_yolov10_hybrid import DEFAULT_SWIN_MODEL, SwinYOLOv10Hybrid  # noqa: E402
from scripts.preprocess_dataset import load_grayscale_image, preprocess_radiograph  # noqa: E402


LOGGER = logging.getLogger(__name__)
DEFAULT_FOLDS_JSON = PROJECT_ROOT / "outputs" / "phase1" / "folds_5cv.json"
DEFAULT_STREAM_A_DIR = PROJECT_ROOT / "data_processed" / "stream_a"
DEFAULT_STREAM_B_DIR = PROJECT_ROOT / "data_processed" / "stream_b"
DEFAULT_LABEL_DIR = PROJECT_ROOT / "Classwise_Weld_Dataset"
DEFAULT_RAW_DATA_DIR = PROJECT_ROOT / "Classwise_Weld_Dataset"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "hybrid_train"
CLASS_NAMES = {
    0: "Burn_Through",
    1: "Excess_Penetration",
    2: "Gas_Hole",
    3: "Lack_of_Fusion",
    4: "Metal_Projection",
}


def configure_logging() -> None:
    """Configure console logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def resolve_project_path(path_value: Path) -> Path:
    """Resolve path relative to repository root when needed."""
    return path_value if path_value.is_absolute() else PROJECT_ROOT / path_value


def select_device_and_amp(requested: str = "auto") -> tuple[torch.device, bool]:
    """Auto-detect runtime device and AMP setting (CUDA+FP16 AMP, MPS+FP32, CPU+FP32)."""
    req = requested.strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda"), True
        if torch.backends.mps.is_available():
            return torch.device("mps"), False
        return torch.device("cpu"), False

    if req.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device(req), True
    if req == "mps":
        if not torch.backends.mps.is_available():
            LOGGER.warning("MPS unavailable; falling back to CPU.")
            return torch.device("cpu"), False
        return torch.device("mps"), False
    return torch.device("cpu"), False


def seed_everything(seed: int) -> None:
    """Set deterministic RNG seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def letterbox_pair(
    img_a: np.ndarray,
    img_b: np.ndarray,
    boxes_yolo: np.ndarray,
    target_size: int = 640,
    pad_value: int = 114,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aspect-preserving letterbox resize for dual-stream RGB images and YOLO [xc, yc, w, h] boxes."""
    orig_h, orig_w = img_a.shape[:2]
    scale = min(target_size / orig_h, target_size / orig_w)
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))

    if (new_w, new_h) != (orig_w, orig_h):
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized_a = cv2.resize(img_a, (new_w, new_h), interpolation=interp)
        resized_b = cv2.resize(img_b, (new_w, new_h), interpolation=interp)
    else:
        resized_a, resized_b = img_a, img_b

    pad_w = target_size - new_w
    pad_h = target_size - new_h
    left = pad_w // 2
    right = pad_w - left
    top = pad_h // 2
    bottom = pad_h - top

    out_a = cv2.copyMakeBorder(resized_a, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(pad_value,) * 3)
    out_b = cv2.copyMakeBorder(resized_b, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(pad_value,) * 3)

    if len(boxes_yolo) == 0:
        return out_a, out_b, boxes_yolo

    updated = boxes_yolo.copy()
    # Transform normalized coordinates from original image frame to padded target_size frame
    updated[:, 0] = (boxes_yolo[:, 0] * new_w + left) / target_size
    updated[:, 1] = (boxes_yolo[:, 1] * new_h + top) / target_size
    updated[:, 2] = (boxes_yolo[:, 2] * new_w) / target_size
    updated[:, 3] = (boxes_yolo[:, 3] * new_h) / target_size
    updated = np.clip(updated, 0.0, 1.0)
    return out_a, out_b, updated


def read_yolo_labels(label_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load class IDs (N,) and normalized YOLO boxes (N, 4)."""
    if not label_path.is_file():
        return np.zeros((0,), dtype=np.int64), np.zeros((0, 4), dtype=np.float32)
    cls_list: list[int] = []
    box_list: list[list[float]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_list.append(int(parts[0]))
        box_list.append([float(v) for v in parts[1:]])
    if not cls_list:
        return np.zeros((0,), dtype=np.int64), np.zeros((0, 4), dtype=np.float32)
    return np.array(cls_list, dtype=np.int64), np.array(box_list, dtype=np.float32)


class DualStreamWeldDataset(Dataset):
    """Dual-stream (Stream A + Stream B) YOLO detection dataset with synced augmentations."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        stream_a_dir: Path,
        stream_b_dir: Path,
        label_dir: Path,
        raw_data_dir: Path | None = None,
        max_stage: int = 5,
        img_size: int = 640,
        augment: bool = False,
        mosaic_prob: float = 0.5,
        cache_ram: bool = True,
    ) -> None:
        if not 0 <= max_stage <= 5:
            raise ValueError(f"max_stage must be in [0, 5], got {max_stage}")
        self.records = records
        self.stream_a_dir = stream_a_dir
        self.stream_b_dir = stream_b_dir
        self.label_dir = label_dir
        self.raw_data_dir = raw_data_dir or label_dir
        self.max_stage = max_stage
        self.img_size = img_size
        self.augment = augment
        self.mosaic_prob = mosaic_prob if augment else 0.0
        self.cache_ram = bool(cache_ram and len(records) <= 1500)
        self._ram_cache: list[tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]] | None = None

        self.spatial_aug = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.Affine(
                    scale=(0.85, 1.15),
                    translate_percent=(-0.08, 0.08),
                    rotate=(-10, 10),
                    border_mode=cv2.BORDER_CONSTANT,
                    fill=114,
                    p=0.5,
                ),
                A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.4),
            ],
            bbox_params=A.BboxParams(
                format="yolo",
                label_fields=["class_labels"],
                min_visibility=0.2,
                clip=True,
            ),
            additional_targets={"image_b": "image"},
        )

        if self.cache_ram and self.records:
            self._build_ram_cache()

    def _build_ram_cache(self) -> None:
        """Preload and pre-letterbox all samples into RAM once to eliminate per-epoch disk/resize overhead."""
        cached: list[tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]] = []
        for idx in range(len(self.records)):
            raw_a, raw_b, cls_ids, boxes = self._load_sample_from_disk(idx)
            lb_a, lb_b, lb_boxes = letterbox_pair(raw_a, raw_b, boxes, target_size=self.img_size)
            # Store single buffer when max_stage < 5 (Stream B duplicates Stream A) to halve RAM usage
            cached.append((lb_a, lb_b if self.max_stage == 5 else None, cls_ids, lb_boxes))
        self._ram_cache = cached

    def __len__(self) -> int:
        return len(self.records)

    def _load_sample_from_disk(self, idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rec = self.records[idx]
        if "stream_a_path" in rec and "label_path" in rec:
            path_a = Path(rec["stream_a_path"])
            path_b = Path(rec.get("stream_b_path", rec["stream_a_path"]))
            lbl_path = Path(rec["label_path"])
            bgr_a = cv2.imread(str(path_a), cv2.IMREAD_COLOR)
            bgr_b = cv2.imread(str(path_b), cv2.IMREAD_COLOR) if self.max_stage == 5 else bgr_a
            if bgr_a is None or bgr_b is None:
                raise FileNotFoundError(f"Unable to read offline-aug PNG(s): {path_a}, {path_b}")
            img_a = cv2.cvtColor(bgr_a, cv2.COLOR_BGR2RGB)
            img_b = cv2.cvtColor(bgr_b, cv2.COLOR_BGR2RGB) if self.max_stage == 5 else img_a.copy()
            cls_ids, boxes = read_yolo_labels(lbl_path)
            return img_a, img_b, cls_ids, boxes

        png_rel = Path(rec["image"]).with_suffix(".png")
        path_a = self.stream_a_dir / png_rel
        path_b = self.stream_b_dir / png_rel
        lbl_path = self.label_dir / rec["label"]

        if self.max_stage == 5 and path_a.is_file() and path_b.is_file():
            bgr_a = cv2.imread(str(path_a), cv2.IMREAD_COLOR)
            bgr_b = cv2.imread(str(path_b), cv2.IMREAD_COLOR)
            if bgr_a is None or bgr_b is None:
                raise FileNotFoundError(f"Unable to read preprocessed PNG(s): {path_a}, {path_b}")
            img_a = cv2.cvtColor(bgr_a, cv2.COLOR_BGR2RGB)
            img_b = cv2.cvtColor(bgr_b, cv2.COLOR_BGR2RGB)
        elif self.max_stage == 4 and path_a.is_file():
            bgr_a = cv2.imread(str(path_a), cv2.IMREAD_COLOR)
            if bgr_a is None:
                raise FileNotFoundError(f"Unable to read preprocessed PNG: {path_a}")
            img_a = cv2.cvtColor(bgr_a, cv2.COLOR_BGR2RGB)
            img_b = img_a.copy()
        else:
            raw_path = self.raw_data_dir / rec["image"]
            if not raw_path.is_file():
                raise FileNotFoundError(
                    f"Raw radiograph missing for max_stage={self.max_stage}: {raw_path}"
                )
            gray, _ = load_grayscale_image(raw_path)
            res = preprocess_radiograph(gray, max_stage=self.max_stage)
            if self.max_stage == 5:
                assert res["stream_a"] is not None and res["stream_b"] is not None
                img_a = cv2.cvtColor(res["stream_a"], cv2.COLOR_GRAY2RGB)
                img_b = cv2.cvtColor(res["stream_b"], cv2.COLOR_GRAY2RGB)
            else:
                assert res["output"] is not None
                stage_rgb = cv2.cvtColor(res["output"], cv2.COLOR_GRAY2RGB)
                img_a = stage_rgb
                img_b = stage_rgb.copy()

        cls_ids, boxes = read_yolo_labels(lbl_path)
        return img_a, img_b, cls_ids, boxes

    def _get_letterboxed(self, idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return pre-letterboxed (640x640) dual-stream arrays and normalized YOLO boxes."""
        if self._ram_cache is not None:
            lb_a, lb_b_opt, cls_ids, lb_boxes = self._ram_cache[idx]
            lb_b = lb_a.copy() if lb_b_opt is None else lb_b_opt.copy()
            return lb_a.copy(), lb_b, cls_ids.copy(), lb_boxes.copy()
        raw_a, raw_b, cls_ids, boxes = self._load_sample_from_disk(idx)
        lb_a, lb_b, lb_boxes = letterbox_pair(raw_a, raw_b, boxes, target_size=self.img_size)
        return lb_a, lb_b, cls_ids, lb_boxes

    def _load_mosaic4(self, idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """4-image synchronized mosaic over Stream A and Stream B."""
        s = self.img_size
        yc = int(random.uniform(s * 0.35, s * 0.65))
        xc = int(random.uniform(s * 0.35, s * 0.65))
        mosaic_a = np.full((s, s, 3), 114, dtype=np.uint8)
        mosaic_b = np.full((s, s, 3), 114, dtype=np.uint8)
        indices = [idx] + [random.randrange(len(self.records)) for _ in range(3)]

        all_cls: list[np.ndarray] = []
        all_boxes: list[np.ndarray] = []

        placements = [
            (0, 0, xc, yc),
            (xc, 0, s, yc),
            (0, yc, xc, s),
            (xc, yc, s, s),
        ]
        for tile_idx, (x1, y1, x2, y2) in zip(indices, placements):
            lb_a, lb_b, cls_ids, lb_boxes = self._get_letterboxed(tile_idx)
            tw, th = x2 - x1, y2 - y1
            crop_a = cv2.resize(lb_a, (tw, th), interpolation=cv2.INTER_LINEAR)
            crop_b = cv2.resize(lb_b, (tw, th), interpolation=cv2.INTER_LINEAR)
            mosaic_a[y1:y2, x1:x2] = crop_a
            mosaic_b[y1:y2, x1:x2] = crop_b

            if len(lb_boxes) > 0:
                mapped = lb_boxes.copy()
                mapped[:, 0] = (lb_boxes[:, 0] * tw + x1) / s
                mapped[:, 1] = (lb_boxes[:, 1] * th + y1) / s
                mapped[:, 2] = (lb_boxes[:, 2] * tw) / s
                mapped[:, 3] = (lb_boxes[:, 3] * th) / s
                valid = (mapped[:, 2] > 1e-3) & (mapped[:, 3] > 1e-3)
                if np.any(valid):
                    all_cls.append(cls_ids[valid])
                    all_boxes.append(np.clip(mapped[valid], 0.0, 1.0))

        if not all_cls:
            return mosaic_a, mosaic_b, np.zeros((0,), dtype=np.int64), np.zeros((0, 4), dtype=np.float32)
        return mosaic_a, mosaic_b, np.concatenate(all_cls), np.vstack(all_boxes)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.augment and random.random() < self.mosaic_prob and len(self.records) >= 4:
            img_a, img_b, cls_ids, boxes = self._load_mosaic4(idx)
        else:
            img_a, img_b, cls_ids, boxes = self._get_letterboxed(idx)

        if self.augment and len(boxes) > 0:
            transformed = self.spatial_aug(
                image=img_a,
                image_b=img_b,
                bboxes=boxes.tolist(),
                class_labels=cls_ids.tolist(),
            )
            img_a = transformed["image"]
            img_b = transformed["image_b"]
            if transformed["bboxes"]:
                boxes = np.array(transformed["bboxes"], dtype=np.float32)
                cls_ids = np.array(transformed["class_labels"], dtype=np.int64)
            else:
                boxes = np.zeros((0, 4), dtype=np.float32)
                cls_ids = np.zeros((0,), dtype=np.int64)

        t_a = torch.from_numpy(np.ascontiguousarray(img_a)).permute(2, 0, 1).float().div_(255.0)
        t_b = torch.from_numpy(np.ascontiguousarray(img_b)).permute(2, 0, 1).float().div_(255.0)
        t_cls = torch.from_numpy(cls_ids).long()
        t_boxes = torch.from_numpy(boxes).float()
        return t_a, t_b, t_cls, t_boxes


def dual_stream_collate_fn(
    batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Collate dual-stream images and Ultralytics E2EDetectLoss target dictionary."""
    imgs_a, imgs_b, cls_list, box_list = zip(*batch)
    batch_idx_list: list[torch.Tensor] = []
    valid_cls: list[torch.Tensor] = []
    valid_boxes: list[torch.Tensor] = []

    for i, (c, b) in enumerate(zip(cls_list, box_list)):
        if len(c) == 0:
            continue
        batch_idx_list.append(torch.full((len(c),), i, dtype=torch.long))
        valid_cls.append(c.unsqueeze(1))
        valid_boxes.append(b)

    if batch_idx_list:
        targets = {
            "batch_idx": torch.cat(batch_idx_list, dim=0),
            "cls": torch.cat(valid_cls, dim=0),
            "bboxes": torch.cat(valid_boxes, dim=0),
        }
    else:
        targets = {
            "batch_idx": torch.zeros((0,), dtype=torch.long),
            "cls": torch.zeros((0, 1), dtype=torch.long),
            "bboxes": torch.zeros((0, 4), dtype=torch.float32),
        }

    return torch.stack(imgs_a, dim=0), torch.stack(imgs_b, dim=0), targets


def yolo_to_xyxy(boxes: torch.Tensor, img_size: int) -> torch.Tensor:
    """Convert normalized [xc, yc, w, h] boxes to pixel [x1, y1, x2, y2]."""
    xyxy = boxes.clone()
    xyxy[:, 0] = (boxes[:, 0] - boxes[:, 2] / 2.0) * img_size
    xyxy[:, 1] = (boxes[:, 1] - boxes[:, 3] / 2.0) * img_size
    xyxy[:, 2] = (boxes[:, 0] + boxes[:, 2] / 2.0) * img_size
    xyxy[:, 3] = (boxes[:, 1] + boxes[:, 3] / 2.0) * img_size
    return xyxy


def decode_yolov10_predictions(
    preds: Any,
    nc: int = 5,
    max_det: int = 300,
    conf_thresh: float = 0.001,
) -> list[torch.Tensor]:
    """Decode YOLOv10 eval outputs into per-image ``(K, 6)`` ``[x1, y1, x2, y2, conf, cls]`` tensors.

    Supports both end-to-end ``(B, M, 6)`` outputs and raw ``(B, 4 + nc, N)``
    (e.g. ``(B, 9, 8400)``) anchor predictions.
    """
    det = preds[0] if isinstance(preds, (tuple, list)) else preds
    if not torch.is_tensor(det) or det.ndim != 3:
        raise TypeError(f"Expected 3D detection tensor from model eval(), got {type(det)} with shape {getattr(det, 'shape', None)}.")

    det = det.float()
    if det.shape[-1] == 6:
        return [det[b][det[b, :, 4] >= conf_thresh] for b in range(det.shape[0])]

    if det.shape[1] != 4 + nc:
        raise ValueError(f"Expected (B, {4 + nc}, N) or (B, M, 6) predictions, got shape {tuple(det.shape)}.")

    det = det.transpose(1, 2)  # (B, N, 4 + nc)
    xc, yc, w, h = det[..., 0], det[..., 1], det[..., 2], det[..., 3]
    half_w, half_h = w * 0.5, h * 0.5
    boxes_xyxy = torch.stack((xc - half_w, yc - half_h, xc + half_w, yc + half_h), dim=-1)

    scores = det[..., 4 : 4 + nc]
    if scores.numel() > 0 and (scores.max() > 1.0 or scores.min() < 0.0):
        scores = scores.sigmoid()

    decoded: list[torch.Tensor] = []
    for b in range(det.shape[0]):
        flat_scores = scores[b].reshape(-1)
        k = min(max_det, flat_scores.numel())
        if k == 0:
            decoded.append(torch.zeros((0, 6), device=det.device, dtype=det.dtype))
            continue
        top_scores, top_idx = torch.topk(flat_scores, k=k)
        keep = top_scores >= conf_thresh
        top_scores = top_scores[keep]
        top_idx = top_idx[keep]
        box_idx = torch.div(top_idx, nc, rounding_mode="floor")
        cls_idx = top_idx % nc
        selected_boxes = boxes_xyxy[b, box_idx]
        decoded.append(
            torch.cat(
                (selected_boxes, top_scores.unsqueeze(-1), cls_idx.to(det.dtype).unsqueeze(-1)),
                dim=-1,
            )
        )
    return decoded


@torch.no_grad()
def evaluate_detection_metrics(
    model: SwinYOLOv10Hybrid,
    loader: DataLoader,
    device: torch.device,
    img_size: int,
    conf_thresh: float = 0.001,
    collect_preds: bool = False,
) -> dict[str, Any]:
    """Evaluate overall & per-class P, R, mAP@50, mAP@50-95 and optionally per-image preds."""
    model.eval()
    iouv = torch.linspace(0.5, 0.95, 10, device=device)
    stats: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    image_predictions: list[dict[str, Any]] = []
    dataset_records = getattr(loader.dataset, "records", None)
    sample_cursor = 0

    for img_a, img_b, targets in loader:
        img_a = img_a.to(device, non_blocking=True)
        img_b = img_b.to(device, non_blocking=True)
        preds = model(img_a, img_b)
        detections = decode_yolov10_predictions(preds, nc=len(CLASS_NAMES), conf_thresh=conf_thresh)

        batch_idx = targets["batch_idx"].to(device)
        gt_cls_all = targets["cls"].squeeze(-1).to(device)
        gt_boxes_all = yolo_to_xyxy(targets["bboxes"].to(device), img_size)

        for b in range(img_a.shape[0]):
            mask_gt = batch_idx == b
            tcls = gt_cls_all[mask_gt]
            tbox = gt_boxes_all[mask_gt]

            pred = detections[b]

            if collect_preds:
                rec_meta = dataset_records[sample_cursor] if dataset_records and sample_cursor < len(dataset_records) else {}
                image_predictions.append(
                    {
                        "image": rec_meta.get("image", f"sample_{sample_cursor}"),
                        "md5": rec_meta.get("md5", ""),
                        "gt_boxes": [
                            {
                                "class_id": int(tcls[g_i].item()),
                                "bbox_xyxy_640": [round(float(v), 2) for v in tbox[g_i].cpu().tolist()],
                            }
                            for g_i in range(tcls.shape[0])
                        ],
                        "pred_boxes": [
                            {
                                "class_id": int(pred[p_i, 5].item()),
                                "conf": round(float(pred[p_i, 4].item()), 5),
                                "bbox_xyxy_640": [round(float(v), 2) for v in pred[p_i, :4].cpu().tolist()],
                            }
                            for p_i in range(pred.shape[0])
                        ],
                    }
                )
            sample_cursor += 1

            if pred.shape[0] == 0:
                if tcls.shape[0] > 0:
                    stats.append((
                        np.zeros((0, len(iouv)), dtype=bool),
                        np.zeros((0,), dtype=np.float32),
                        np.zeros((0,), dtype=np.float32),
                        tcls.cpu().numpy(),
                    ))
                continue

            if tcls.shape[0] == 0:
                stats.append((
                    np.zeros((pred.shape[0], len(iouv)), dtype=bool),
                    pred[:, 4].cpu().numpy(),
                    pred[:, 5].cpu().numpy(),
                    np.zeros((0,), dtype=np.int64),
                ))
                continue

            iou = box_iou(tbox, pred[:, :4])
            correct = np.zeros((pred.shape[0], len(iouv)), dtype=bool)
            correct_cls = tcls[:, None] == pred[:, 5]
            for iou_idx, thresh in enumerate(iouv):
                matches = torch.where((iou >= thresh) & correct_cls)
                if matches[0].shape[0] > 0:
                    m = torch.cat((torch.stack(matches, 1), iou[matches[0], matches[1]][:, None]), 1).cpu().numpy()
                    if m.shape[0] > 1:
                        m = m[m[:, 2].argsort()[::-1]]
                        m = m[np.unique(m[:, 1], return_index=True)[1]]
                        m = m[np.unique(m[:, 0], return_index=True)[1]]
                    correct[m[:, 1].astype(int), iou_idx] = True

            stats.append((
                correct,
                pred[:, 4].cpu().numpy(),
                pred[:, 5].cpu().numpy(),
                tcls.cpu().numpy(),
            ))

    per_class = {
        cname: {"class_id": cid, "precision": 0.0, "recall": 0.0, "mAP50": 0.0, "mAP50_95": 0.0}
        for cid, cname in CLASS_NAMES.items()
    }
    overall = {"precision": 0.0, "recall": 0.0, "mAP50": 0.0, "mAP50_95": 0.0, "per_class": per_class}

    if stats:
        tp, conf, pred_cls, target_cls = [np.concatenate(x, 0) for x in zip(*stats)]
        if tp.shape[0] > 0 and target_cls.shape[0] > 0:
            _, _, p, r, _, ap, unique_classes, _, _, _, _, _ = ap_per_class(
                tp, conf, pred_cls, target_cls, plot=False
            )
            if ap.size:
                overall["precision"] = float(p.mean())
                overall["recall"] = float(r.mean())
                overall["mAP50"] = float(ap[:, 0].mean())
                overall["mAP50_95"] = float(ap.mean())
                for pos, cid_raw in enumerate(unique_classes):
                    cid = int(cid_raw)
                    if cid in CLASS_NAMES:
                        per_class[CLASS_NAMES[cid]] = {
                            "class_id": cid,
                            "precision": float(p[pos]),
                            "recall": float(r[pos]),
                            "mAP50": float(ap[pos, 0]),
                            "mAP50_95": float(ap[pos].mean()),
                        }

    if collect_preds:
        overall["image_predictions"] = image_predictions
    return overall


def evaluate_validation_map(
    model: SwinYOLOv10Hybrid,
    loader: DataLoader,
    device: torch.device,
    img_size: int,
    conf_thresh: float = 0.001,
) -> dict[str, float]:
    """Return scalar validation mAP50 and mAP50_95."""
    res = evaluate_detection_metrics(model, loader, device, img_size, conf_thresh=conf_thresh, collect_preds=False)
    return {"mAP50": float(res["mAP50"]), "mAP50_95": float(res["mAP50_95"])}


def train_one_epoch(
    model: SwinYOLOv10Hybrid,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, dict[str, float]]:
    """Run one training epoch and return per-image mean loss and component averages."""
    model.train()
    total_loss = 0.0
    comp_sums: dict[str, float] = {"box_loss": 0.0, "cls_loss": 0.0, "dfl_loss": 0.0}
    steps = 0

    amp_ctx = (
        torch.amp.autocast(device_type="cuda", enabled=True)
        if (use_amp and device.type == "cuda")
        else contextlib.nullcontext()
    )
    for img_a, img_b, targets in loader:
        img_a = img_a.to(device, non_blocking=(device.type == "cuda"))
        img_b = img_b.to(device, non_blocking=(device.type == "cuda"))
        batch_dev = {k: v.to(device, non_blocking=(device.type == "cuda")) for k, v in targets.items()}
        bsz = max(1, int(img_a.shape[0]))

        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            preds = model(img_a, img_b)
            loss_vec, loss_items = model.compute_loss(preds, batch_dev)
            # E2EDetectLoss multiplies each head loss by batch_size; divide by bsz for
            # batch-size-invariant AdamW updates and gradient clipping.
            loss = loss_vec.sum() / bsz

        if scaler is not None and use_amp and device.type == "cuda":
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()

        total_loss += float(loss.detach().cpu())
        for key in comp_sums:
            if key in loss_items:
                comp_sums[key] += float(loss_items[key].detach().cpu())
        steps += 1

    denom = max(1, steps)
    return total_loss / denom, {k: v / denom for k, v in comp_sums.items()}


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int,
    min_lr_ratio: float = 0.01,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Create a linear-warmup + cosine-annealing scheduler to prevent Phase 2 AdamW spikes."""
    total = max(1, total_epochs)
    warmup = min(max(0, warmup_epochs), max(0, total - 1))
    min_lr = min(g["lr"] for g in optimizer.param_groups) * min_lr_ratio
    if warmup <= 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total, eta_min=min_lr)

    warmup_sched = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup
    )
    cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total - warmup), eta_min=min_lr
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup]
    )


def build_train_only_offline_aug(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
    stream_a_dir: Path,
    stream_b_dir: Path,
    label_dir: Path,
    raw_data_dir: Path,
    max_stage: int,
    out_dir: Path,
    seed: int,
    target_per_class: int = 0,
) -> list[dict[str, Any]]:
    """Create leakage-free class-balanced offline augmentations strictly from train_records."""
    val_test_ids = {r.get("md5") for r in val_records + test_records} | {
        r["image"] for r in val_records + test_records
    }
    for r in train_records:
        if r.get("md5") in val_test_ids or r["image"] in val_test_ids:
            raise AssertionError(f"Leakage detected before offline augmentation: {r['image']}")

    class_to_records: dict[int, list[dict[str, Any]]] = {cid: [] for cid in CLASS_NAMES}
    for rec in train_records:
        for cid in rec.get("classes", []):
            if cid in class_to_records:
                class_to_records[cid].append(rec)

    counts = {cid: len(recs) for cid, recs in class_to_records.items()}
    goal = target_per_class if target_per_class > 0 else max(counts.values(), default=0)
    if goal <= 0:
        return list(train_records)

    aug_root = out_dir / "offline_aug_train"
    aug_a_dir = aug_root / "stream_a"
    aug_b_dir = aug_root / "stream_b"
    aug_lbl_dir = aug_root / "labels"
    aug_a_dir.mkdir(parents=True, exist_ok=True)
    aug_b_dir.mkdir(parents=True, exist_ok=True)
    aug_lbl_dir.mkdir(parents=True, exist_ok=True)

    aug_pipe = A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.Affine(
                scale=(0.88, 1.12),
                translate_percent=(-0.06, 0.06),
                rotate=(-12, 12),
                border_mode=cv2.BORDER_CONSTANT,
                fill=114,
                p=0.85,
            ),
            A.RandomBrightnessContrast(brightness_limit=0.12, contrast_limit=0.12, p=0.5),
        ],
        bbox_params=A.BboxParams(
            format="yolo",
            label_fields=["class_labels"],
            min_visibility=0.3,
            clip=True,
        ),
        additional_targets={"image_b": "image"},
        seed=seed,
    )

    rng = random.Random(seed)
    augmented_records = list(train_records)
    added_per_class: dict[int, int] = {cid: 0 for cid in CLASS_NAMES}

    def _load_base(rec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        png_rel = Path(rec["image"]).with_suffix(".png")
        pa, pb = stream_a_dir / png_rel, stream_b_dir / png_rel
        if max_stage == 5 and pa.is_file() and pb.is_file():
            img_a = cv2.cvtColor(cv2.imread(str(pa), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            img_b = cv2.cvtColor(cv2.imread(str(pb), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        elif max_stage == 4 and pa.is_file():
            img_a = cv2.cvtColor(cv2.imread(str(pa), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            img_b = img_a.copy()
        else:
            gray, _ = load_grayscale_image(raw_data_dir / rec["image"])
            res = preprocess_radiograph(gray, max_stage=max_stage)
            if max_stage == 5:
                assert res["stream_a"] is not None and res["stream_b"] is not None
                img_a = cv2.cvtColor(res["stream_a"], cv2.COLOR_GRAY2RGB)
                img_b = cv2.cvtColor(res["stream_b"], cv2.COLOR_GRAY2RGB)
            else:
                assert res["output"] is not None
                img_a = cv2.cvtColor(res["output"], cv2.COLOR_GRAY2RGB)
                img_b = img_a.copy()
        cids, boxes = read_yolo_labels(label_dir / rec["label"])
        return img_a, img_b, cids, boxes

    aug_idx = 0
    for cid in sorted(CLASS_NAMES):
        pool = class_to_records[cid]
        needed = max(0, goal - len(pool))
        if not pool or needed == 0:
            continue
        for copy_i in range(needed):
            src_rec = pool[copy_i % len(pool)]
            img_a, img_b, cids, boxes = _load_base(src_rec)
            if len(boxes) == 0:
                continue
            transformed = aug_pipe(
                image=img_a,
                image_b=img_b,
                bboxes=boxes.tolist(),
                class_labels=cids.tolist(),
            )
            if not transformed["bboxes"]:
                continue
            aug_idx += 1
            stem = f"aug_c{cid}_{aug_idx:04d}_{Path(src_rec['image']).stem}"
            out_a = aug_a_dir / f"{stem}.png"
            out_b = aug_b_dir / f"{stem}.png"
            out_lbl = aug_lbl_dir / f"{stem}.txt"
            cv2.imwrite(str(out_a), cv2.cvtColor(transformed["image"], cv2.COLOR_RGB2BGR))
            if max_stage == 5:
                cv2.imwrite(str(out_b), cv2.cvtColor(transformed["image_b"], cv2.COLOR_RGB2BGR))
            lbl_lines = [
                f"{int(c)} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}"
                for c, b in zip(transformed["class_labels"], transformed["bboxes"])
            ]
            out_lbl.write_text("\n".join(lbl_lines) + "\n", encoding="utf-8")
            augmented_records.append(
                {
                    "image": f"offline_aug/{stem}.png",
                    "label": f"offline_aug/{stem}.txt",
                    "md5": f"offline_aug_{aug_idx}",
                    "classes": sorted({int(c) for c in transformed["class_labels"]}),
                    "num_boxes": len(lbl_lines),
                    "stream_a_path": str(out_a),
                    "stream_b_path": str(out_b if max_stage == 5 else out_a),
                    "label_path": str(out_lbl),
                }
            )
            added_per_class[cid] += 1
            rng.random()

    LOGGER.info(
        "Train-only offline aug complete (target/class=%d): orig_counts=%s | added=%s | total_train=%d (0 val/test leakage)",
        goal, counts, added_per_class, len(augmented_records),
    )
    return augmented_records


def count_params_m(module: nn.Module, trainable_only: bool = False) -> float:
    """Count parameters in millions."""
    params = (p for p in module.parameters() if (p.requires_grad or not trainable_only))
    return round(sum(p.numel() for p in params) / 1e6, 3)


def measure_gflops(model: SwinYOLOv10Hybrid, img_size: int) -> float:
    """Measure GFLOPs via thop on an isolated eval copy so original buffers stay untouched."""
    model_copy = copy.deepcopy(model).cpu().eval()
    dummy_a = torch.zeros(1, 3, img_size, img_size)
    dummy_b = torch.zeros(1, 3, img_size, img_size)
    macs, _ = thop_profile(model_copy, inputs=(dummy_a, dummy_b), verbose=False)
    # 1 MAC ~= 2 FLOPs in standard detection reporting (or MACs*2 / 1e9)
    return round((2.0 * float(macs)) / 1e9, 2)


def verify_single_config_dry_run(
    stream_mode: str,
    fusion_mode: str,
    use_dpgwa: bool,
    yolo_variant: str,
    img_size: int,
    device: torch.device,
) -> dict[str, Any]:
    """Verify forward shapes, loss, Phase 1/2 freezing, gradients, and GFLOPs for one config."""
    model = SwinYOLOv10Hybrid(
        num_classes=5,
        yolo_variant=yolo_variant,
        swin_model_name=DEFAULT_SWIN_MODEL,
        img_size=img_size,
        stream_mode=stream_mode,
        fusion_mode=fusion_mode,
        use_dpgwa=use_dpgwa,
        share_swin_weights=False,
        pretrained_yolo=False,
        pretrained_swin=False,
    ).to(device)

    total_params_m = count_params_m(model, trainable_only=False)
    model.freeze_swin_encoders()
    p1_trainable_m = count_params_m(model, trainable_only=True)
    unfrozen_blocks = model.unfreeze_last_swin_blocks(num_blocks=4)
    p2_trainable_m = count_params_m(model, trainable_only=True)
    gflops = measure_gflops(model, img_size=img_size)

    # Hook self.fused_p4 to verify backward gradient flow through the Grad-CAM target
    fused_p4_grads: list[torch.Tensor] = []

    def _p4_bwd_hook(_mod: nn.Module, _gin: Any, gout: tuple[torch.Tensor, ...]) -> None:
        if gout and gout[0] is not None:
            fused_p4_grads.append(gout[0].detach())

    hook_handle = model.fused_p4.register_full_backward_hook(_p4_bwd_hook)

    model.train()
    img_a = torch.rand(2, 3, img_size, img_size, device=device)
    img_b = torch.rand(2, 3, img_size, img_size, device=device)
    batch = {
        "batch_idx": torch.tensor([0, 1], dtype=torch.long, device=device),
        "cls": torch.tensor([[0], [4]], dtype=torch.long, device=device),
        "bboxes": torch.tensor([[0.5, 0.5, 0.18, 0.18], [0.3, 0.4, 0.12, 0.14]], dtype=torch.float32, device=device),
    }

    preds = model(img_a, img_b)
    shapes = model.latest_pyramid_shapes
    assert shapes["P3"][2:] == (img_size // 8, img_size // 8), f"Invalid P3 shape: {shapes['P3']}"
    assert shapes["P4"][2:] == (img_size // 16, img_size // 16), f"Invalid P4 shape: {shapes['P4']}"
    assert shapes["P5"][2:] == (img_size // 32, img_size // 32), f"Invalid P5 shape: {shapes['P5']}"

    loss_vec, _ = model.compute_loss(preds, batch)
    loss = loss_vec.sum()
    assert torch.isfinite(loss) and loss.item() > 0.0, f"Invalid scalar loss: {loss}"

    model.zero_grad(set_to_none=True)
    loss.backward()
    hook_handle.remove()

    assert fused_p4_grads and float(fused_p4_grads[0].abs().sum()) > 0.0, "Zero grad at self.fused_p4"

    # Check non-zero gradients on active components
    def has_nonzero_grad(mod: nn.Module | None) -> bool:
        if mod is None:
            return True
        return any(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in mod.parameters() if p.requires_grad)

    if stream_mode == "dual":
        assert has_nonzero_grad(model.swin_a), "Zero grad in swin_a unfrozen blocks"
        assert has_nonzero_grad(model.swin_b), "Zero grad in swin_b unfrozen blocks"
        assert has_nonzero_grad(model.fusion_p3) and has_nonzero_grad(model.fusion_p4), "Zero grad in fusion/adapters"
        if use_dpgwa:
            assert has_nonzero_grad(model.dpgwa_a_p3) and has_nonzero_grad(model.dpgwa_b_p4), "Zero grad in DPGWA"

        # Verify earlier Swin blocks stayed frozen (no grad)
        for stage_name in ("layers_0", "layers_1"):
            for p in getattr(model.swin_a, stage_name).parameters():
                assert p.grad is None, f"Frozen stage {stage_name} received gradient unexpectedly"

    # Verify eval() output shape
    model.eval()
    with torch.no_grad():
        eval_out = model(img_a[:1], img_b[:1])
    det_tensor = eval_out[0] if isinstance(eval_out, tuple) else eval_out
    assert det_tensor.shape == (1, 300, 6), f"Unexpected eval shape: {det_tensor.shape}"

    return {
        "stream_mode": stream_mode,
        "fusion_mode": fusion_mode,
        "use_dpgwa": use_dpgwa,
        "total_params_M": total_params_m,
        "phase1_trainable_M": p1_trainable_m,
        "phase2_trainable_M": p2_trainable_m,
        "gflops": gflops,
        "p3_shape": list(shapes["P3"]),
        "p4_shape": list(shapes["P4"]),
        "p5_shape": list(shapes["P5"]),
        "loss": round(float(loss.detach().cpu()), 4),
        "unfrozen_swin_blocks": unfrozen_blocks,
    }


def run_dry_run_suite(yolo_variant: str, img_size: int, device: torch.device) -> None:
    """Run dry-run verification across all Table III & Table IV ablation configurations."""
    configs = [
        ("dual", "cross_attn", True),
        ("stream_a", "cross_attn", True),
        ("stream_b", "cross_attn", True),
        ("yolo_only", "cross_attn", False),
        ("dual", "concat", True),
        ("dual", "cross_attn", False),
    ]
    print(f"=== PHASE 3 HYBRID MODEL DRY-RUN VERIFICATION (device={device}, yolo={yolo_variant}) ===")
    for stream_mode, fusion_mode, use_dpgwa in configs:
        res = verify_single_config_dry_run(
            stream_mode=stream_mode,
            fusion_mode=fusion_mode,
            use_dpgwa=use_dpgwa,
            yolo_variant=yolo_variant,
            img_size=img_size,
            device=device,
        )
        print(
            f"  mode={res['stream_mode']:9s} | fusion={res['fusion_mode']:10s} | dpgwa={str(res['use_dpgwa']):5s} | "
            f"Params={res['total_params_M']:6.3f}M (P1={res['phase1_trainable_M']:6.3f}M, P2={res['phase2_trainable_M']:6.3f}M) | "
            f"GFLOPs={res['gflops']:6.2f} | P3={res['p3_shape']} P4={res['p4_shape']} P5={res['p5_shape']} | "
            f"loss={res['loss']:.4f}"
        )
        if res["unfrozen_swin_blocks"]:
            print(f"    Phase 2 unfrozen Swin blocks ({len(res['unfrozen_swin_blocks'])}): {res['unfrozen_swin_blocks']}")
    print("  [PASS] All modes verified: shapes, E2EDetectLoss, gradient flow (Swin A/B, DPGWA, CrossAttn, adapters, fused_p4).")


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    """Run full Two-Phase training and single best-checkpoint test evaluation on one CV fold."""
    t_run_start = time.perf_counter()
    seed_everything(args.seed)
    device, use_amp = select_device_and_amp(args.device)
    folds_path = resolve_project_path(args.folds_json).resolve()
    payload = json.loads(folds_path.read_text(encoding="utf-8"))
    fold_data = payload["folds"][args.fold]

    stream_a_dir = resolve_project_path(args.stream_a_dir).resolve()
    stream_b_dir = resolve_project_path(args.stream_b_dir).resolve()
    label_dir = resolve_project_path(args.label_dir).resolve()
    raw_data_dir = resolve_project_path(args.raw_data_dir).resolve()

    run_dir = resolve_project_path(args.output_dir) / f"{args.run_name}_fold{args.fold}"
    run_dir.mkdir(parents=True, exist_ok=True)

    train_records = fold_data["train"]
    if getattr(args, "use_train_offline_aug", False):
        train_records = build_train_only_offline_aug(
            train_records=fold_data["train"],
            val_records=fold_data["val"],
            test_records=fold_data["test"],
            stream_a_dir=stream_a_dir,
            stream_b_dir=stream_b_dir,
            label_dir=label_dir,
            raw_data_dir=raw_data_dir,
            max_stage=args.max_stage,
            out_dir=run_dir,
            seed=args.seed + args.fold,
            target_per_class=int(getattr(args, "aug_target_per_class", 0)),
        )

    cache_ram = getattr(args, "cache_ram", True)
    train_ds = DualStreamWeldDataset(
        train_records, stream_a_dir, stream_b_dir, label_dir,
        raw_data_dir=raw_data_dir, max_stage=args.max_stage,
        img_size=args.imgsz, augment=True, mosaic_prob=args.mosaic, cache_ram=cache_ram,
    )
    val_ds = DualStreamWeldDataset(
        fold_data["val"], stream_a_dir, stream_b_dir, label_dir,
        raw_data_dir=raw_data_dir, max_stage=args.max_stage,
        img_size=args.imgsz, augment=False, mosaic_prob=0.0, cache_ram=cache_ram,
    )
    test_ds = DualStreamWeldDataset(
        fold_data["test"], stream_a_dir, stream_b_dir, label_dir,
        raw_data_dir=raw_data_dir, max_stage=args.max_stage,
        img_size=args.imgsz, augment=False, mosaic_prob=0.0, cache_ram=False,
    )

    num_workers = args.workers if device.type == "cuda" else 0
    LOGGER.info("Dataset ready | train=%d val=%d test=%d | cache_ram=%s | workers=%d",
                len(train_ds), len(val_ds), len(test_ds), cache_ram, num_workers)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True, num_workers=num_workers,
        pin_memory=(device.type == "cuda"), collate_fn=dual_stream_collate_fn,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch, shuffle=False, num_workers=num_workers,
        pin_memory=(device.type == "cuda"), collate_fn=dual_stream_collate_fn,
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch, shuffle=False, num_workers=num_workers,
        pin_memory=(device.type == "cuda"), collate_fn=dual_stream_collate_fn,
    )

    model = SwinYOLOv10Hybrid(
        num_classes=5,
        yolo_variant=args.yolo_variant,
        swin_model_name=args.swin_model,
        img_size=args.imgsz,
        stream_mode=args.stream_mode,
        fusion_mode=args.fusion_mode,
        use_dpgwa=args.use_dpgwa,
        share_swin_weights=args.share_swin_weights,
        pretrained_yolo=not args.no_pretrained,
        pretrained_swin=not args.no_pretrained,
    ).to(device)

    scaler = torch.amp.GradScaler("cuda") if (device.type == "cuda" and use_amp) else None

    total_params_m = count_params_m(model, trainable_only=False)
    gflops = measure_gflops(model, img_size=args.imgsz)
    best_map50 = -1.0
    best_epoch = 0
    history: list[dict[str, Any]] = []

    # --- Phase 1: Frozen Swin-T encoder(s) ---
    model.freeze_swin_encoders()
    p1_params_m = count_params_m(model, trainable_only=True)
    LOGGER.info("Phase 1 (%d epochs): Swin frozen | max_stage=%d | trainable=%.3fM | device=%s | amp=%s",
                args.epochs_p1, args.max_stage, p1_params_m, device, use_amp)

    opt_p1 = torch.optim.AdamW(model.parameter_groups(args.lr, args.lr, args.weight_decay))
    warmup_p1 = min(1 if args.epochs_p1 <= 10 else 2, max(0, args.epochs_p1 - 1))
    sched_p1 = build_warmup_cosine_scheduler(
        opt_p1, total_epochs=args.epochs_p1, warmup_epochs=warmup_p1, min_lr_ratio=0.01
    )

    for epoch in range(1, args.epochs_p1 + 1):
        t_ep = time.perf_counter()
        loss, loss_comps = train_one_epoch(model, train_loader, opt_p1, scaler, device, use_amp)
        sched_p1.step()
        metrics = evaluate_validation_map(model, val_loader, device, args.imgsz)
        ep_sec = round(time.perf_counter() - t_ep, 2)
        row = {
            "phase": 1,
            "epoch": epoch,
            "train_loss": round(loss, 4),
            "box_loss": round(loss_comps["box_loss"], 4),
            "cls_loss": round(loss_comps["cls_loss"], 4),
            "dfl_loss": round(loss_comps["dfl_loss"], 4),
            "epoch_s": ep_sec,
            **metrics,
        }
        history.append(row)
        LOGGER.info("[P1 %d/%d] %.1fs | loss=%.4f (box=%.3f cls=%.3f dfl=%.3f) | val mAP50=%.4f | mAP50-95=%.4f",
                    epoch, args.epochs_p1, ep_sec, loss,
                    loss_comps["box_loss"], loss_comps["cls_loss"], loss_comps["dfl_loss"],
                    metrics["mAP50"], metrics["mAP50_95"])
        if metrics["mAP50"] > best_map50:
            best_map50 = metrics["mAP50"]
            best_epoch = epoch
            torch.save({"model": model.state_dict(), "epoch": best_epoch, "mAP50": best_map50}, run_dir / "best.pt")

    # --- Phase 2: Unfreeze last 4 Swin blocks at 10x lower LR ---
    unfrozen_blocks = model.unfreeze_last_swin_blocks(num_blocks=4)
    p2_params_m = count_params_m(model, trainable_only=True)
    p2_groups = model.parameter_groups(args.lr, args.lr * 0.1, args.weight_decay)
    LOGGER.info(
        "Phase 2 (%d epochs): unfrozen last 4 Swin blocks=%s | trainable=%.3fM | group_lrs=%s",
        args.epochs_p2, unfrozen_blocks, p2_params_m,
        {g["name"]: g["lr"] for g in p2_groups},
    )

    config_summary = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "device_resolved": str(device),
        "amp_enabled": use_amp,
        "total_params_M": total_params_m,
        "gflops": gflops,
        "phase1_trainable_M": p1_params_m,
        "phase2_trainable_M": p2_params_m,
        "unfrozen_swin_blocks": unfrozen_blocks,
        "phase2_group_lrs": {g["name"]: g["lr"] for g in p2_groups},
    }
    (run_dir / "config.json").write_text(json.dumps(config_summary, indent=2), encoding="utf-8")

    opt_p2 = torch.optim.AdamW(p2_groups)
    warmup_p2 = min(2 if args.epochs_p2 <= 20 else 3, max(0, args.epochs_p2 - 1))
    sched_p2 = build_warmup_cosine_scheduler(
        opt_p2, total_epochs=args.epochs_p2, warmup_epochs=warmup_p2, min_lr_ratio=0.01
    )

    no_improve = 0
    for epoch in range(1, args.epochs_p2 + 1):
        t_ep = time.perf_counter()
        loss, loss_comps = train_one_epoch(model, train_loader, opt_p2, scaler, device, use_amp)
        sched_p2.step()
        metrics = evaluate_validation_map(model, val_loader, device, args.imgsz)
        ep_sec = round(time.perf_counter() - t_ep, 2)
        global_epoch = args.epochs_p1 + epoch
        row = {
            "phase": 2,
            "epoch": global_epoch,
            "train_loss": round(loss, 4),
            "box_loss": round(loss_comps["box_loss"], 4),
            "cls_loss": round(loss_comps["cls_loss"], 4),
            "dfl_loss": round(loss_comps["dfl_loss"], 4),
            "epoch_s": ep_sec,
            **metrics,
        }
        history.append(row)
        LOGGER.info("[P2 %d/%d] %.1fs | loss=%.4f (box=%.3f cls=%.3f dfl=%.3f) | val mAP50=%.4f | mAP50-95=%.4f",
                    epoch, args.epochs_p2, ep_sec, loss,
                    loss_comps["box_loss"], loss_comps["cls_loss"], loss_comps["dfl_loss"],
                    metrics["mAP50"], metrics["mAP50_95"])
        if metrics["mAP50"] > best_map50:
            best_map50 = metrics["mAP50"]
            best_epoch = global_epoch
            no_improve = 0
            torch.save({"model": model.state_dict(), "epoch": best_epoch, "mAP50": best_map50},
                       run_dir / "best.pt")
        else:
            no_improve += 1
            if no_improve >= args.patience:
                LOGGER.info("Early stopping triggered after %d epochs without mAP50 improvement.", args.patience)
                break

    torch.save({"model": model.state_dict(), "mAP50": best_map50}, run_dir / "last.pt")
    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    # --- Single held-out test evaluation using best validation checkpoint ---
    best_ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model"])
    test_eval = evaluate_detection_metrics(model, test_loader, device, args.imgsz, collect_preds=True)
    image_preds = test_eval.pop("image_predictions", [])

    wall_clock_min = round((time.perf_counter() - t_run_start) / 60.0, 3)
    fold_metrics = {
        "fold": args.fold,
        "run_name": args.run_name,
        "stream_mode": args.stream_mode,
        "fusion_mode": args.fusion_mode,
        "use_dpgwa": args.use_dpgwa,
        "max_stage": args.max_stage,
        "best_epoch": best_epoch,
        "best_val_mAP50": round(float(best_map50), 6),
        "wall_clock_min": wall_clock_min,
        "total_params_M": total_params_m,
        "gflops": gflops,
        "unfrozen_swin_blocks": unfrozen_blocks,
        "test_metrics": test_eval,
        "run_dir": str(run_dir),
    }
    (run_dir / f"fold_{args.fold}_metrics.json").write_text(json.dumps(fold_metrics, indent=2), encoding="utf-8")
    (run_dir / f"fold_{args.fold}_test_preds.json").write_text(
        json.dumps({"fold": args.fold, "run_name": args.run_name, "images": image_preds}, indent=2),
        encoding="utf-8",
    )
    return fold_metrics


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Two-phase trainer for Dual-Stream Swin-T + YOLOv10 hybrid.")
    parser.add_argument("--folds-json", type=Path, default=DEFAULT_FOLDS_JSON)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--stream-a-dir", type=Path, default=DEFAULT_STREAM_A_DIR)
    parser.add_argument("--stream-b-dir", type=Path, default=DEFAULT_STREAM_B_DIR)
    parser.add_argument("--label-dir", type=Path, default=DEFAULT_LABEL_DIR)
    parser.add_argument("--raw-data-dir", type=Path, default=DEFAULT_RAW_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--run-name", type=str, default="swin_yolov10_hybrid")
    parser.add_argument("--yolo-variant", type=str, default="yolov10s")
    parser.add_argument("--swin-model", type=str, default=DEFAULT_SWIN_MODEL)
    parser.add_argument("--stream-mode", type=str, default="dual", choices=["dual", "stream_a", "stream_b", "yolo_only"])
    parser.add_argument("--fusion-mode", type=str, default="cross_attn", choices=["cross_attn", "concat"])
    parser.add_argument(
        "--use-dpgwa",
        nargs="?",
        const=True,
        type=lambda x: x if isinstance(x, bool) else str(x).lower() not in {"false", "0", "no"},
        default=True,
    )
    parser.add_argument(
        "--share-swin-weights",
        nargs="?",
        const=True,
        type=lambda x: x if isinstance(x, bool) else str(x).lower() in {"true", "1", "yes"},
        default=False,
    )
    parser.add_argument("--max-stage", type=int, default=5, choices=range(6))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--epochs-p1", type=int, default=15)
    parser.add_argument("--epochs-p2", type=int, default=35)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--mosaic", type=float, default=0.5)
    parser.add_argument(
        "--use-train-offline-aug",
        action="store_true",
        help="Generate leakage-free class-balanced offline augmentations strictly from each fold's train split.",
    )
    parser.add_argument(
        "--aug-target-per-class",
        type=int,
        default=0,
        help="Target train images per class when --use-train-offline-aug is set (0 = match majority class).",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-ram", action="store_true", dest="cache_ram", default=True)
    parser.add_argument("--no-cache-ram", action="store_false", dest="cache_ram")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Verify shapes, loss, gradients, and GFLOPs on synthetic inputs.")
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    configure_logging()
    args = parse_args()
    if args.dry_run:
        device, _ = select_device_and_amp(args.device)
        run_dry_run_suite(yolo_variant=args.yolo_variant, img_size=args.imgsz, device=device)
        return
    run_training(args)


if __name__ == "__main__":
    main()
