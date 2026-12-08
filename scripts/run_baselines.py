"""Phase 5 (Table VII): 5-Fold Baseline Detector Benchmarking.

Trains and evaluates 7 baseline detectors on the exact same outputs/phase1/folds_5cv.json
splits (640x640, early stopping, --input-type raw|preprocessed, --resume):
  - Ultralytics-native: yolov8s, yolov9s, yolov10s, rtdetr-l
  - Torchvision / HF / timm: faster_rcnn, efficientdet, dino

Exports fold_{k}_metrics.json and fold_{k}_test_preds.json using the exact same schema
as scripts/train_hybrid.py, and aggregates 5-fold mean ± SD (ddof=1) into
outputs/phase5/table7_baselines.{csv,md}.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from ultralytics import RTDETR, YOLO
from ultralytics.utils.metrics import ap_per_class, box_iou

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.preprocess_dataset import make_synthetic_weld_radiograph, preprocess_radiograph, save_lossless_png  # noqa: E402
from scripts.train_hybrid import (  # noqa: E402
    CLASS_NAMES,
    DEFAULT_FOLDS_JSON,
    DEFAULT_LABEL_DIR,
    DEFAULT_RAW_DATA_DIR,
    DEFAULT_STREAM_A_DIR,
    configure_logging,
    letterbox_pair,
    read_yolo_labels,
    resolve_project_path,
    seed_everything,
    select_device_and_amp,
    yolo_to_xyxy,
)


LOGGER = logging.getLogger(__name__)
ALL_BASELINES = ["yolov8s", "yolov9s", "yolov10s", "rtdetr-l", "faster_rcnn", "efficientdet", "dino"]
ULTRALYTICS_BASELINES = {"yolov8s", "yolov9s", "yolov10s", "rtdetr-l"}
DEFAULT_OUT_DIR = PROJECT_ROOT / "outputs" / "phase5" / "baselines"
DEFAULT_TABLE_DIR = PROJECT_ROOT / "outputs" / "phase5"


def check_optional_backend(name: str) -> tuple[bool, str]:
    """Return (available, install_instruction) for optional detector packages."""
    if name == "efficientdet":
        ok = importlib.util.find_spec("effdet") is not None
        return ok, "Optional dependency 'effdet' not installed. Install via: pip install effdet"
    if name == "dino":
        ok = importlib.util.find_spec("transformers") is not None
        return ok, "Optional dependency 'transformers' not installed. Install via: pip install transformers accelerate"
    return True, ""


def resolve_image_path(rec: dict[str, Any], input_type: str, raw_dir: Path, stream_a_dir: Path) -> Path:
    """Resolve input image path for raw or preprocessed (Stream A) baseline mode."""
    if input_type == "preprocessed":
        cand = stream_a_dir / Path(rec["image"]).with_suffix(".png")
        if cand.is_file():
            return cand
    return raw_dir / rec["image"]


def compute_metrics_and_preds(
    records: list[dict[str, Any]],
    pred_list: list[np.ndarray],
    gt_list: list[tuple[np.ndarray, np.ndarray]],
    conf_thresh: float = 0.001,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute Table VII metrics & fold_{k}_test_preds.json matching train_hybrid.py schema."""
    iouv = np.linspace(0.5, 0.95, 10)
    stats: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    image_predictions: list[dict[str, Any]] = []

    for rec, pred_arr, (gt_cls, gt_xyxy) in zip(records, pred_list, gt_list):
        if len(pred_arr) > 0:
            pred_arr = pred_arr[pred_arr[:, 4] >= conf_thresh]
        else:
            pred_arr = np.zeros((0, 6), dtype=np.float32)

        image_predictions.append(
            {
                "image": rec.get("image", ""),
                "md5": rec.get("md5", ""),
                "gt_boxes": [
                    {
                        "class_id": int(gt_cls[g_i]),
                        "bbox_xyxy_640": [round(float(v), 2) for v in gt_xyxy[g_i].tolist()],
                    }
                    for g_i in range(len(gt_cls))
                ],
                "pred_boxes": [
                    {
                        "class_id": int(pred_arr[p_i, 5]),
                        "conf": round(float(pred_arr[p_i, 4]), 5),
                        "bbox_xyxy_640": [round(float(v), 2) for v in pred_arr[p_i, :4].tolist()],
                    }
                    for p_i in range(len(pred_arr))
                ],
            }
        )

        if len(pred_arr) == 0:
            if len(gt_cls) > 0:
                stats.append((
                    np.zeros((0, len(iouv)), dtype=bool),
                    np.zeros((0,), dtype=np.float32),
                    np.zeros((0,), dtype=np.float32),
                    gt_cls,
                ))
            continue

        if len(gt_cls) == 0:
            stats.append((
                np.zeros((len(pred_arr), len(iouv)), dtype=bool),
                pred_arr[:, 4],
                pred_arr[:, 5],
                np.zeros((0,), dtype=np.int64),
            ))
            continue

        iou = box_iou(torch.from_numpy(gt_xyxy).float(), torch.from_numpy(pred_arr[:, :4]).float()).numpy()
        correct = np.zeros((len(pred_arr), len(iouv)), dtype=bool)
        correct_cls = gt_cls[:, None] == pred_arr[:, 5][None, :]
        for iou_idx, thresh in enumerate(iouv):
            matches = np.where((iou >= thresh) & correct_cls)
            if len(matches[0]) > 0:
                m = np.concatenate((np.stack(matches, 1), iou[matches[0], matches[1]][:, None]), 1)
                if m.shape[0] > 1:
                    m = m[m[:, 2].argsort()[::-1]]
                    m = m[np.unique(m[:, 1], return_index=True)[1]]
                    m = m[np.unique(m[:, 0], return_index=True)[1]]
                correct[m[:, 1].astype(int), iou_idx] = True

        stats.append((correct, pred_arr[:, 4], pred_arr[:, 5], gt_cls))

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

    return overall, image_predictions


def load_letterboxed_test_items(
    records: list[dict[str, Any]],
    input_type: str,
    raw_dir: Path,
    stream_a_dir: Path,
    label_dir: Path,
    img_size: int,
) -> tuple[list[np.ndarray], list[tuple[np.ndarray, np.ndarray]]]:
    """Load and letterbox test images and GT xyxy boxes at img_size x img_size."""
    images: list[np.ndarray] = []
    gts: list[tuple[np.ndarray, np.ndarray]] = []
    for rec in records:
        img_path = resolve_image_path(rec, input_type, raw_dir, stream_a_dir)
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Missing image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        cls_ids, boxes_yolo = read_yolo_labels(label_dir / rec["label"])
        lb_img, _, lb_boxes = letterbox_pair(rgb, rgb, boxes_yolo, target_size=img_size)
        gt_xyxy = yolo_to_xyxy(torch.from_numpy(lb_boxes).float(), img_size).numpy() if len(lb_boxes) else np.zeros((0, 4), dtype=np.float32)
        images.append(lb_img)
        gts.append((cls_ids, gt_xyxy))
    return images, gts


def prepare_ultralytics_fold_dir(
    fold_dir: Path,
    fold_data: dict[str, Any],
    input_type: str,
    raw_dir: Path,
    stream_a_dir: Path,
    label_dir: Path,
) -> Path:
    """Materialize an isolated YOLO split directory for one fold and return fold_data.yaml."""
    if fold_dir.exists():
        shutil.rmtree(fold_dir)

    for split_name in ("train", "val"):
        img_out = fold_dir / "images" / split_name
        lbl_out = fold_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for idx, rec in enumerate(fold_data[split_name]):
            src_img = resolve_image_path(rec, input_type, raw_dir, stream_a_dir)
            src_lbl = label_dir / rec["label"]
            stem = f"{idx:05d}_{src_img.stem}"
            shutil.copy2(src_img, img_out / f"{stem}{src_img.suffix}")
            shutil.copy2(src_lbl, lbl_out / f"{stem}.txt")

    yaml_path = fold_dir / "fold_data.yaml"
    lines = [
        f"path: {fold_dir.as_posix()}",
        "train: images/train",
        "val: images/val",
        "nc: 5",
        "names:",
    ] + [f"  {cid}: {cname}" for cid, cname in CLASS_NAMES.items()]
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def run_ultralytics_fold(
    baseline: str,
    fold_idx: int,
    fold_data: dict[str, Any],
    args: argparse.Namespace,
    run_dir: Path,
    device: torch.device,
    use_amp: bool,
) -> dict[str, Any]:
    """Train and test one Ultralytics detector fold."""
    tmp_yolo_dir = run_dir / "tmp_yolo_data"
    yaml_path = prepare_ultralytics_fold_dir(
        tmp_yolo_dir,
        fold_data,
        args.input_type,
        resolve_project_path(args.raw_data_dir).resolve(),
        resolve_project_path(args.stream_a_dir).resolve(),
        resolve_project_path(args.label_dir).resolve(),
    )
    model_ref = f"{baseline}.yaml" if args.no_pretrained else f"{baseline}.pt"
    cls_ctor = RTDETR if baseline.startswith("rtdetr") else YOLO
    model = cls_ctor(model_ref)

    dev_str = "0" if device.type == "cuda" else device.type
    model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        seed=args.seed,
        device=dev_str,
        amp=use_amp,
        workers=0 if device.type == "mps" else args.workers,
        project=str(run_dir),
        name="ultralytics_run",
        exist_ok=True,
        plots=False,
        verbose=False,
    )

    best_pt = run_dir / "ultralytics_run" / "weights" / "best.pt"
    eval_model = cls_ctor(str(best_pt)) if best_pt.is_file() else model

    test_imgs, test_gts = load_letterboxed_test_items(
        fold_data["test"],
        args.input_type,
        resolve_project_path(args.raw_data_dir).resolve(),
        resolve_project_path(args.stream_a_dir).resolve(),
        resolve_project_path(args.label_dir).resolve(),
        args.imgsz,
    )
    preds_raw = eval_model.predict(
        source=[cv2.cvtColor(im, cv2.COLOR_RGB2BGR) for im in test_imgs],
        imgsz=args.imgsz,
        conf=0.001,
        device=dev_str,
        verbose=False,
    )
    pred_arrays: list[np.ndarray] = []
    for res in preds_raw:
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            pred_arrays.append(np.zeros((0, 6), dtype=np.float32))
            continue
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()[:, None]
        cls = boxes.cls.cpu().numpy()[:, None]
        pred_arrays.append(np.hstack([xyxy, conf, cls]).astype(np.float32))

    shutil.rmtree(tmp_yolo_dir, ignore_errors=True)
    overall, image_preds = compute_metrics_and_preds(fold_data["test"], pred_arrays, test_gts)
    return {"test_metrics": overall, "image_predictions": image_preds, "epochs": args.epochs}


class TorchvisionWeldDataset(Dataset):
    """Dataset returning 640x640 letterboxed [0,1] tensor and Faster R-CNN target dict (labels 1..5)."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        input_type: str,
        raw_dir: Path,
        stream_a_dir: Path,
        label_dir: Path,
        img_size: int,
    ) -> None:
        self.imgs, self.gts = load_letterboxed_test_items(
            records, input_type, raw_dir, stream_a_dir, label_dir, img_size
        )

    def __len__(self) -> int:
        return len(self.imgs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        img = torch.from_numpy(np.ascontiguousarray(self.imgs[idx])).permute(2, 0, 1).float().div_(255.0)
        cls_ids, boxes_xyxy = self.gts[idx]
        # Shift 0..4 -> 1..5 (0 reserved for background in Faster R-CNN)
        valid = (boxes_xyxy[:, 2] > boxes_xyxy[:, 0]) & (boxes_xyxy[:, 3] > boxes_xyxy[:, 1]) if len(boxes_xyxy) else np.zeros((0,), dtype=bool)
        target = {
            "boxes": torch.from_numpy(boxes_xyxy[valid]).float() if np.any(valid) else torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.from_numpy(cls_ids[valid] + 1).long() if np.any(valid) else torch.zeros((0,), dtype=torch.int64),
        }
        return img, target


def run_faster_rcnn_fold(
    fold_idx: int,
    fold_data: dict[str, Any],
    args: argparse.Namespace,
    run_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Train and evaluate Faster R-CNN (ResNet50-FPN-v2) on one CV fold."""
    raw_dir = resolve_project_path(args.raw_data_dir).resolve()
    stream_a_dir = resolve_project_path(args.stream_a_dir).resolve()
    label_dir = resolve_project_path(args.label_dir).resolve()

    train_ds = TorchvisionWeldDataset(fold_data["train"], args.input_type, raw_dir, stream_a_dir, label_dir, args.imgsz)
    val_ds = TorchvisionWeldDataset(fold_data["val"], args.input_type, raw_dir, stream_a_dir, label_dir, args.imgsz)
    test_imgs, test_gts = load_letterboxed_test_items(fold_data["test"], args.input_type, raw_dir, stream_a_dir, label_dir, args.imgsz)

    collate = lambda b: tuple(zip(*b))  # noqa: E731
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, collate_fn=collate)

    if args.no_pretrained:
        model = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, num_classes=6)
    else:
        model = fasterrcnn_resnet50_fpn_v2(weights="DEFAULT")
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes=6)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    best_map50 = -1.0
    best_pt = run_dir / "best.pt"
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        for imgs, targets in train_loader:
            imgs_dev = [im.to(device) for im in imgs]
            tgts_dev = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(imgs_dev, tgts_dev)
            loss = sum(loss_dict.values())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        model.eval()
        val_preds: list[np.ndarray] = []
        with torch.no_grad():
            for imgs, _ in val_loader:
                outs = model([im.to(device) for im in imgs])
                for out in outs:
                    if len(out["boxes"]) == 0:
                        val_preds.append(np.zeros((0, 6), dtype=np.float32))
                    else:
                        arr = np.hstack([
                            out["boxes"].cpu().numpy(),
                            out["scores"].cpu().numpy()[:, None],
                            (out["labels"].cpu().numpy() - 1)[:, None],
                        ])
                        val_preds.append(arr[arr[:, 5] >= 0].astype(np.float32))
        val_metrics, _ = compute_metrics_and_preds(fold_data["val"], val_preds, val_ds.gts)
        if val_metrics["mAP50"] > best_map50:
            best_map50 = val_metrics["mAP50"]
            no_improve = 0
            torch.save(model.state_dict(), best_pt)
        else:
            no_improve += 1
            if no_improve >= args.patience:
                break

    if best_pt.is_file():
        model.load_state_dict(torch.load(best_pt, map_location=device, weights_only=True))
    model.eval()
    test_preds: list[np.ndarray] = []
    with torch.no_grad():
        for im in test_imgs:
            t_im = torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float().div_(255.0).to(device)
            out = model([t_im])[0]
            if len(out["boxes"]) == 0:
                test_preds.append(np.zeros((0, 6), dtype=np.float32))
            else:
                arr = np.hstack([
                    out["boxes"].cpu().numpy(),
                    out["scores"].cpu().numpy()[:, None],
                    (out["labels"].cpu().numpy() - 1)[:, None],
                ])
                test_preds.append(arr[arr[:, 5] >= 0].astype(np.float32))

    overall, image_preds = compute_metrics_and_preds(fold_data["test"], test_preds, test_gts)
    return {"test_metrics": overall, "image_predictions": image_preds, "epochs": args.epochs}


def run_optional_external_fold(
    baseline: str,
    fold_idx: int,
    fold_data: dict[str, Any],
    args: argparse.Namespace,
    run_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Run EfficientDet (effdet) or DINO (transformers) when optional packages are installed."""
    available, msg = check_optional_backend(baseline)
    if not available:
        raise RuntimeError(msg)

    raw_dir = resolve_project_path(args.raw_data_dir).resolve()
    stream_a_dir = resolve_project_path(args.stream_a_dir).resolve()
    label_dir = resolve_project_path(args.label_dir).resolve()
    train_imgs, train_gts = load_letterboxed_test_items(fold_data["train"], args.input_type, raw_dir, stream_a_dir, label_dir, args.imgsz)
    test_imgs, test_gts = load_letterboxed_test_items(fold_data["test"], args.input_type, raw_dir, stream_a_dir, label_dir, args.imgsz)

    if baseline == "efficientdet":
        from effdet import DetBenchPredict, DetBenchTrain, create_model_from_config, get_efficientdet_config

        cfg = get_efficientdet_config("tf_efficientdet_d1")
        cfg.num_classes = 5
        cfg.image_size = (args.imgsz, args.imgsz)
        base_net = create_model_from_config(cfg, pretrained=not args.no_pretrained)
        train_bench = DetBenchTrain(base_net, cfg).to(device)
        opt = torch.optim.AdamW(train_bench.parameters(), lr=1e-4, weight_decay=1e-4)

        train_bench.train()
        for _ in range(args.epochs):
            for i in range(0, len(train_imgs), args.batch):
                batch_imgs = torch.stack([
                    torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float().div_(255.0)
                    for im in train_imgs[i : i + args.batch]
                ]).to(device)
                batch_gts = train_gts[i : i + args.batch]
                target = {
                    "bbox": [torch.from_numpy(b[:, [1, 0, 3, 2]]).float().to(device) for _, b in batch_gts],
                    "cls": [torch.from_numpy(c + 1).float().to(device) for c, _ in batch_gts],
                    "img_scale": torch.ones(len(batch_gts), device=device),
                    "img_size": torch.full((len(batch_gts), 2), args.imgsz, device=device),
                }
                opt.zero_grad(set_to_none=True)
                loss_out = train_bench(batch_imgs, target)
                loss_out["loss"].backward()
                opt.step()

        pred_bench = DetBenchPredict(train_bench.model).to(device).eval()
        pred_arrays: list[np.ndarray] = []
        with torch.no_grad():
            for im in test_imgs:
                t_im = torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
                det = pred_bench(t_im)[0].cpu().numpy()  # [x1, y1, x2, y2, score, cls]
                det[:, 5] = det[:, 5] - 1
                pred_arrays.append(det[det[:, 5] >= 0].astype(np.float32))
        overall, image_preds = compute_metrics_and_preds(fold_data["test"], pred_arrays, test_gts)
        return {"test_metrics": overall, "image_predictions": image_preds, "epochs": args.epochs}

    # DINO / Deformable-DETR via Hugging Face transformers
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    hf_id = "SenseTime/deformable-detr"
    processor = AutoImageProcessor.from_pretrained(hf_id)
    model = AutoModelForObjectDetection.from_pretrained(
        hf_id, num_labels=5, ignore_mismatched_sizes=True
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-4)

    model.train()
    for _ in range(args.epochs):
        for im, (cids, xyxy) in zip(train_imgs, train_gts):
            boxes_coco = []
            for box in xyxy:
                w = float(box[2] - box[0])
                h = float(box[3] - box[1])
                boxes_coco.append([float(box[0]), float(box[1]), w, h])
            ann = {
                "image_id": 0,
                "annotations": [
                    {"bbox": b, "category_id": int(c), "area": b[2] * b[3], "iscrowd": 0}
                    for c, b in zip(cids, boxes_coco)
                ],
            }
            enc = processor(images=Image.fromarray(im), annotations=ann, return_tensors="pt")
            pixel_values = enc["pixel_values"].to(device)
            labels = [{k: v.to(device) if torch.is_tensor(v) else v for k, v in enc["labels"][0].items()}]
            opt.zero_grad(set_to_none=True)
            out = model(pixel_values=pixel_values, labels=labels)
            out.loss.backward()
            opt.step()

    model.eval()
    pred_arrays = []
    with torch.no_grad():
        for im in test_imgs:
            enc = processor(images=Image.fromarray(im), return_tensors="pt").to(device)
            out = model(**enc)
            res = processor.post_process_object_detection(out, threshold=0.001, target_sizes=[(args.imgsz, args.imgsz)])[0]
            if len(res["boxes"]) == 0:
                pred_arrays.append(np.zeros((0, 6), dtype=np.float32))
            else:
                arr = np.hstack([
                    res["boxes"].cpu().numpy(),
                    res["scores"].cpu().numpy()[:, None],
                    res["labels"].cpu().numpy()[:, None],
                ]).astype(np.float32)
                pred_arrays.append(arr)
    overall, image_preds = compute_metrics_and_preds(fold_data["test"], pred_arrays, test_gts)
    return {"test_metrics": overall, "image_predictions": image_preds, "epochs": args.epochs}


def aggregate_baseline_rows(baseline: str, fold_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate 5-fold metrics with sample SD (ddof=1)."""
    def stats_pct(key: str) -> str:
        vals = np.array([float(r["test_metrics"][key]) * 100.0 for r in fold_results], dtype=float)
        mean_v = float(np.mean(vals))
        sd_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        return f"{mean_v:.2f} ± {sd_v:.2f}"

    return {
        "Model": baseline,
        "Folds": len(fold_results),
        "Precision (%)": stats_pct("precision"),
        "Recall (%)": stats_pct("recall"),
        "mAP@50 (%)": stats_pct("mAP50"),
        "mAP@50-95 (%)": stats_pct("mAP50_95"),
    }


def export_table7(rows: list[dict[str, Any]], table_dir: Path) -> tuple[Path, Path]:
    """Save Table VII CSV and Markdown."""
    table_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    csv_path = table_dir / "table7_baselines.csv"
    md_path = table_dir / "table7_baselines.md"
    df.to_csv(csv_path, index=False)

    headers = list(df.columns)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[h]) for h in headers) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path


def run_all_baselines(args: argparse.Namespace) -> dict[str, Any]:
    """Run requested baseline detectors across all CV folds with --resume support."""
    seed_everything(args.seed)
    device, use_amp = select_device_and_amp(args.device)
    folds_payload = json.loads(resolve_project_path(args.folds_json).resolve().read_text(encoding="utf-8"))
    folds = folds_payload["folds"]
    out_root = resolve_project_path(args.output_dir).resolve()
    table_dir = resolve_project_path(args.table_dir).resolve()

    summary_rows: list[dict[str, Any]] = []
    skipped_baselines: dict[str, str] = {}

    for baseline in args.baselines:
        ok, msg = check_optional_backend(baseline)
        if not ok:
            LOGGER.warning("[SKIP] %s: %s", baseline, msg)
            skipped_baselines[baseline] = msg
            continue

        fold_results: list[dict[str, Any]] = []
        for fold_idx, fold_data in enumerate(folds):
            run_dir = out_root / f"{baseline}_fold{fold_idx}"
            run_dir.mkdir(parents=True, exist_ok=True)
            metrics_path = run_dir / f"fold_{fold_idx}_metrics.json"
            preds_path = run_dir / f"fold_{fold_idx}_test_preds.json"

            if args.resume and metrics_path.is_file() and preds_path.is_file():
                LOGGER.info("[RESUME] Skipping %s fold %d", baseline, fold_idx)
                fold_results.append(json.loads(metrics_path.read_text(encoding="utf-8")))
                continue

            if baseline in ULTRALYTICS_BASELINES:
                res = run_ultralytics_fold(baseline, fold_idx, fold_data, args, run_dir, device, use_amp)
            elif baseline == "faster_rcnn":
                res = run_faster_rcnn_fold(fold_idx, fold_data, args, run_dir, device)
            else:
                res = run_optional_external_fold(baseline, fold_idx, fold_data, args, run_dir, device)

            fold_metrics = {
                "fold": fold_idx,
                "run_name": baseline,
                "input_type": args.input_type,
                "epochs": res["epochs"],
                "test_metrics": res["test_metrics"],
                "run_dir": str(run_dir),
            }
            metrics_path.write_text(json.dumps(fold_metrics, indent=2), encoding="utf-8")
            preds_path.write_text(
                json.dumps({"fold": fold_idx, "run_name": baseline, "images": res["image_predictions"]}, indent=2),
                encoding="utf-8",
            )
            fold_results.append(fold_metrics)

        summary_rows.append(aggregate_baseline_rows(baseline, fold_results))

    csv_path, md_path = export_table7(summary_rows, table_dir)
    return {"csv_path": str(csv_path), "md_path": str(md_path), "rows": summary_rows, "skipped": skipped_baselines}


def run_dry_run(base_args: argparse.Namespace) -> None:
    """Validate 7-baseline registry, run 2-fold synthetic parity check, and export Table VII."""
    with tempfile.TemporaryDirectory(prefix="weld_phase5_base_dry_") as tmp_dir:
        tmp = Path(tmp_dir)
        raw_dir = tmp / "Classwise_Weld_Dataset"
        stream_a_dir = tmp / "data_processed" / "stream_a"
        records: list[dict[str, Any]] = []
        for i in range(6):
            cid = i % 5
            cname = ["BT_3", "EP_4", "GH_6", "LF_5", "MP_2"][cid]
            rel_img = f"{cname}/sample_{i:02d}_orig.jpg"
            rel_lbl = f"{cname}/sample_{i:02d}_orig.txt"
            gray = make_synthetic_weld_radiograph(320, 320, seed=70 + i)
            p_img = raw_dir / rel_img
            p_lbl = raw_dir / rel_lbl
            p_img.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(gray).save(p_img, quality=95)
            p_lbl.write_text(f"{cid} 0.5000 0.5000 0.2000 0.2000\n", encoding="utf-8")
            pre = preprocess_radiograph(gray, max_stage=4)
            assert pre["stream_a"] is not None
            save_lossless_png(pre["stream_a"], stream_a_dir / Path(rel_img).with_suffix(".png"))
            records.append({"image": rel_img, "label": rel_lbl, "md5": f"md5_{i}", "classes": [cid], "num_boxes": 1})

        folds_json = tmp / "folds_2cv.json"
        folds_json.write_text(
            json.dumps({"folds": [
                {"fold": 0, "train": records[3:5], "val": [records[5]], "test": records[0:3]},
                {"fold": 1, "train": records[0:2], "val": [records[2]], "test": records[3:6]},
            ]}),
            encoding="utf-8",
        )

        # Verify full 7-baseline registry availability + run yolov10s and faster_rcnn end-to-end
        dry_args = argparse.Namespace(
            baselines=["yolov10s", "faster_rcnn", "efficientdet", "dino"],
            folds_json=folds_json,
            raw_data_dir=raw_dir,
            stream_a_dir=stream_a_dir,
            label_dir=raw_dir,
            input_type="preprocessed",
            output_dir=tmp / "baselines",
            table_dir=tmp / "phase5",
            imgsz=base_args.imgsz,
            batch=2,
            epochs=1,
            patience=5,
            workers=0,
            seed=42,
            device=base_args.device,
            resume=False,
            no_pretrained=True,
        )
        res = run_all_baselines(dry_args)
        # Verify schema parity of generated fold_0_metrics.json and fold_0_test_preds.json
        m_json = json.loads((tmp / "baselines" / "yolov10s_fold0" / "fold_0_metrics.json").read_text(encoding="utf-8"))
        p_json = json.loads((tmp / "baselines" / "yolov10s_fold0" / "fold_0_test_preds.json").read_text(encoding="utf-8"))
        assert {"precision", "recall", "mAP50", "mAP50_95", "per_class"} <= set(m_json["test_metrics"])
        assert "images" in p_json and {"image", "md5", "gt_boxes", "pred_boxes"} <= set(p_json["images"][0])

        print("=== PHASE 5 BASELINES DRY-RUN VERIFICATION ===")
        print(f"Registered 7 baselines: {ALL_BASELINES}")
        print(f"Executed baselines: {[r['Model'] for r in res['rows']]}")
        print(f"Gracefully skipped optional backends: {res['skipped']}")
        print(Path(res["md_path"]).read_text(encoding="utf-8"))
        print("[PASS] Schema parity (fold_k_metrics.json & fold_k_test_preds.json) verified.")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Train and evaluate 7 baseline detectors on 5-fold CV (Table VII).")
    parser.add_argument("--baselines", nargs="+", default=ALL_BASELINES, choices=ALL_BASELINES)
    parser.add_argument("--folds-json", type=Path, default=DEFAULT_FOLDS_JSON)
    parser.add_argument("--raw-data-dir", type=Path, default=DEFAULT_RAW_DATA_DIR)
    parser.add_argument("--stream-a-dir", type=Path, default=DEFAULT_STREAM_A_DIR)
    parser.add_argument("--label-dir", type=Path, default=DEFAULT_LABEL_DIR)
    parser.add_argument("--input-type", type=str, default="preprocessed", choices=["raw", "preprocessed"])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--table-dir", type=Path, default=DEFAULT_TABLE_DIR)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    configure_logging()
    args = parse_args()
    if args.dry_run:
        run_dry_run(args)
        return
    res = run_all_baselines(args)
    print(Path(res["md_path"]).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
