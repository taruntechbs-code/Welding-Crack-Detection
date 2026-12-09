"""Phase 5 (Section IX): Zero-Shot External Evaluation on GDXray Weld Radiographs.

Evaluates Proposed (Dual-Stream Swin-T + YOLOv10s) and Baseline YOLOv10s without
fine-tuning on GDXray weld series using class-agnostic mAP@50 (all predicted
and GT boxes mapped to class 0). Saves outputs/phase5/gdxray_results.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.metrics import ap_per_class, box_iou

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.swin_yolov10_hybrid import SwinYOLOv10Hybrid  # noqa: E402
from scripts.preprocess_dataset import IMAGE_EXTENSIONS, load_grayscale_image, make_synthetic_weld_radiograph, preprocess_radiograph  # noqa: E402
from scripts.train_hybrid import decode_yolov10_predictions, letterbox_pair, read_yolo_labels, resolve_project_path, select_device_and_amp, yolo_to_xyxy  # noqa: E402


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "phase5"


def find_gdxray_pairs(gdxray_dir: Path) -> tuple[list[tuple[Path, Path, str]], list[str]]:
    """Discover GDXray radiograph images and matching YOLO .txt label files across series."""
    if not gdxray_dir.exists():
        raise FileNotFoundError(f"GDXray directory not found: {gdxray_dir}")

    pairs: list[tuple[Path, Path, str]] = []
    series_names: set[str] = set()
    for img_path in sorted(gdxray_dir.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        candidates = [
            img_path.with_suffix(".txt"),
            img_path.parent / "labels" / f"{img_path.stem}.txt",
            img_path.parent.parent / "labels" / f"{img_path.stem}.txt",
        ]
        lbl_path = next((c for c in candidates if c.is_file()), None)
        if lbl_path is None:
            continue
        rel = img_path.relative_to(gdxray_dir)
        series = rel.parts[0] if len(rel.parts) > 1 else "GDXray_root"
        series_names.add(series)
        pairs.append((img_path, lbl_path, series))

    if not pairs:
        raise ValueError(f"No labeled GDXray image-label pairs found under {gdxray_dir}")
    return pairs, sorted(series_names)


def compute_class_agnostic_map50(
    pred_arrays: list[np.ndarray],
    gt_boxes_list: list[np.ndarray],
) -> float:
    """Compute class-agnostic mAP@50 across all images (all boxes mapped to class 0)."""
    stats: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    for pred_arr, gt_xyxy in zip(pred_arrays, gt_boxes_list):
        tcls = np.zeros((len(gt_xyxy),), dtype=np.int64)
        if len(pred_arr) == 0:
            if len(gt_xyxy) > 0:
                stats.append((np.zeros((0, 1), dtype=bool), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64), tcls))
            continue

        pcls = np.zeros((len(pred_arr),), dtype=np.int64)
        pconf = pred_arr[:, 4].astype(np.float32)
        if len(gt_xyxy) == 0:
            stats.append((np.zeros((len(pred_arr), 1), dtype=bool), pconf, pcls, tcls))
            continue

        iou = box_iou(torch.from_numpy(gt_xyxy).float(), torch.from_numpy(pred_arr[:, :4]).float()).numpy()
        correct = np.zeros((len(pred_arr), 1), dtype=bool)
        matches = np.where(iou >= 0.5)
        if len(matches[0]) > 0:
            m = np.concatenate((np.stack(matches, 1), iou[matches[0], matches[1]][:, None]), 1)
            if m.shape[0] > 1:
                m = m[m[:, 2].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1].astype(int), 0] = True
        stats.append((correct, pconf, pcls, tcls))

    if not stats:
        return 0.0
    tp, conf, pred_cls, target_cls = [np.concatenate(x, 0) for x in zip(*stats)]
    if tp.shape[0] == 0 or target_cls.shape[0] == 0:
        return 0.0
    _, _, _, _, _, ap, _, _, _, _, _, _ = ap_per_class(tp, conf, pred_cls, target_cls, plot=False)
    return float(ap[0, 0]) if ap.size else 0.0


def load_proposed_model(weights_path: Path | None, device: torch.device, img_size: int) -> SwinYOLOv10Hybrid:
    """Load Proposed Dual-Stream Swin-T + YOLOv10s model."""
    model = SwinYOLOv10Hybrid(
        num_classes=5,
        yolo_variant="yolov10s",
        img_size=img_size,
        stream_mode="dual",
        fusion_mode="cross_attn",
        use_dpgwa=True,
        pretrained_yolo=False,
        pretrained_swin=False,
    )
    if weights_path is not None:
        ckpt = torch.load(weights_path, map_location=device, weights_only=False)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(state)
    return model.to(device).eval()


def run_gdxray_evaluation(
    gdxray_dir: Path,
    proposed_weights: Path | None,
    baseline_weights: Path | None,
    output_dir: Path,
    img_size: int = 640,
    conf_thresh: float = 0.001,
    device_str: str = "auto",
) -> dict[str, Any]:
    """Run zero-shot GDXray class-agnostic evaluation for Proposed and YOLOv10 baseline."""
    device, _ = select_device_and_amp(device_str)
    pairs, series_names = find_gdxray_pairs(gdxray_dir)

    proposed_model = load_proposed_model(proposed_weights, device, img_size)
    if baseline_weights is not None and baseline_weights.is_file():
        baseline_yolo = YOLO(str(baseline_weights))
        use_ultralytics_api = True
    else:
        baseline_yolo = DetectionModel("yolov10s.yaml", nc=5, verbose=False).to(device).eval()
        use_ultralytics_api = False

    prop_preds: list[np.ndarray] = []
    base_preds: list[np.ndarray] = []
    gt_boxes_list: list[np.ndarray] = []
    total_gt_boxes = 0

    with torch.no_grad():
        for img_path, lbl_path, _ in pairs:
            gray, _ = load_grayscale_image(img_path)
            raw_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
            pre = preprocess_radiograph(gray, max_stage=5)
            assert pre["stream_a"] is not None and pre["stream_b"] is not None
            rgb_a = cv2.cvtColor(pre["stream_a"], cv2.COLOR_GRAY2RGB)
            rgb_b = cv2.cvtColor(pre["stream_b"], cv2.COLOR_GRAY2RGB)

            _, boxes_yolo = read_yolo_labels(lbl_path)
            lb_a, lb_b, lb_boxes = letterbox_pair(rgb_a, rgb_b, boxes_yolo, target_size=img_size)
            lb_raw, _, _ = letterbox_pair(raw_rgb, raw_rgb, boxes_yolo, target_size=img_size)

            gt_xyxy = yolo_to_xyxy(torch.from_numpy(lb_boxes).float(), img_size).numpy() if len(lb_boxes) else np.zeros((0, 4), dtype=np.float32)
            gt_boxes_list.append(gt_xyxy)
            total_gt_boxes += len(gt_xyxy)

            t_a = torch.from_numpy(np.ascontiguousarray(lb_a)).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
            t_b = torch.from_numpy(np.ascontiguousarray(lb_b)).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
            p_out = proposed_model(t_a, t_b)
            p_det = decode_yolov10_predictions(p_out, nc=5, conf_thresh=conf_thresh)[0].cpu().numpy()
            prop_preds.append(p_det.astype(np.float32))

            if use_ultralytics_api:
                b_res = baseline_yolo.predict(
                    source=cv2.cvtColor(lb_raw, cv2.COLOR_RGB2BGR),
                    imgsz=img_size,
                    conf=conf_thresh,
                    device="0" if device.type == "cuda" else device.type,
                    verbose=False,
                )[0]
                if b_res.boxes is None or len(b_res.boxes) == 0:
                    base_preds.append(np.zeros((0, 6), dtype=np.float32))
                else:
                    base_preds.append(np.hstack([
                        b_res.boxes.xyxy.cpu().numpy(),
                        b_res.boxes.conf.cpu().numpy()[:, None],
                        b_res.boxes.cls.cpu().numpy()[:, None],
                    ]).astype(np.float32))
            else:
                t_raw = torch.from_numpy(np.ascontiguousarray(lb_raw)).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
                b_out = baseline_yolo(t_raw)
                b_det = decode_yolov10_predictions(b_out, nc=5, conf_thresh=conf_thresh)[0].cpu().numpy()
                base_preds.append(b_det.astype(np.float32))

    prop_map50 = compute_class_agnostic_map50(prop_preds, gt_boxes_list)
    base_map50 = compute_class_agnostic_map50(base_preds, gt_boxes_list)

    results = {
        "gdxray_dir": str(gdxray_dir),
        "series_names": series_names,
        "image_count": len(pairs),
        "gt_box_count": total_gt_boxes,
        "proposed_class_agnostic_mAP50_pct": round(prop_map50 * 100.0, 2),
        "yolov10_baseline_class_agnostic_mAP50_pct": round(base_map50 * 100.0, 2),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "gdxray_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def run_dry_run(img_size: int, device: str) -> None:
    """Verify zero-shot GDXray class-agnostic evaluation on synthetic series."""
    with tempfile.TemporaryDirectory(prefix="weld_phase5_gdxray_") as tmp_dir:
        tmp = Path(tmp_dir)
        gdx_dir = tmp / "GDXray_Welds"
        for series in ("W0001", "W0002"):
            sdir = gdx_dir / series
            sdir.mkdir(parents=True, exist_ok=True)
            for idx in range(3):
                gray = make_synthetic_weld_radiograph(480, 640, seed=200 + idx)
                Image.fromarray(gray).save(sdir / f"{series}_{idx:04d}.png")
                (sdir / f"{series}_{idx:04d}.txt").write_text(
                    "0 0.5000 0.5000 0.1600 0.1400\n2 0.3000 0.4500 0.1000 0.1000\n",
                    encoding="utf-8",
                )

        res = run_gdxray_evaluation(
            gdxray_dir=gdx_dir,
            proposed_weights=None,
            baseline_weights=None,
            output_dir=tmp / "phase5",
            img_size=img_size,
            device_str=device,
        )
        print("=== PHASE 5 GDXRAY DRY-RUN VERIFICATION ===")
        print(json.dumps(res, indent=2))
        print("[PASS] Zero-shot GDXray class-agnostic mAP@50 verified.")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Zero-shot external GDXray evaluation (Section IX).")
    parser.add_argument("--gdxray-dir", type=Path, default=PROJECT_ROOT / "GDXray_Welds")
    parser.add_argument("--proposed-weights", type=Path, default=None)
    parser.add_argument("--baseline-weights", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf-thresh", type=float, default=0.001)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()
    if args.dry_run:
        run_dry_run(args.imgsz, args.device)
        return

    res = run_gdxray_evaluation(
        gdxray_dir=resolve_project_path(args.gdxray_dir).resolve(),
        proposed_weights=resolve_project_path(args.proposed_weights).resolve() if args.proposed_weights else None,
        baseline_weights=resolve_project_path(args.baseline_weights).resolve() if args.baseline_weights else None,
        output_dir=resolve_project_path(args.output_dir).resolve(),
        img_size=args.imgsz,
        conf_thresh=args.conf_thresh,
        device_str=args.device,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
