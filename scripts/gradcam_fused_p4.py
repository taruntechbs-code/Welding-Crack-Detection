"""Phase 5 (Section VII-E & Figs. 13-14): Fused-P4 Grad-CAM & Pointing-Game Audit.

Hooks model.fused_p4 on SwinYOLOv10Hybrid so gradients flow through both Swin-T
encoders, DPGWA, and Cross-Attention. Applies aspect-preserving letterbox inverse
mapping from 40x40 fused P4 -> 640x640 -> native radiograph coordinates, computes
Pointing-Game accuracy per class and overall, and renders 300 DPI overlays.

Outputs:
  - outputs/phase5/pointing_game.json
  - outputs/phase5/fig13_gradcam.png
  - outputs/phase5/fig14_gradcam.png
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import torch
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patches as patches  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.swin_yolov10_hybrid import SwinYOLOv10Hybrid  # noqa: E402
from scripts.preprocess_dataset import make_synthetic_weld_radiograph, preprocess_radiograph, save_lossless_png  # noqa: E402
from scripts.train_hybrid import (  # noqa: E402
    DEFAULT_FOLDS_JSON,
    DEFAULT_LABEL_DIR,
    DEFAULT_RAW_DATA_DIR,
    DEFAULT_STREAM_A_DIR,
    DEFAULT_STREAM_B_DIR,
    decode_yolov10_predictions,
    letterbox_pair,
    read_yolo_labels,
    resolve_project_path,
    select_device_and_amp,
)


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "phase5"
CLASS_CODES = {
    0: ("BT_3", "Burn_Through"),
    1: ("EP_4", "Excess_Penetration"),
    2: ("GH_6", "Gas_Hole"),
    3: ("LF_5", "Lack_of_Fusion"),
    4: ("MP_2", "Metal_Projection"),
}


def compute_letterbox_params(orig_h: int, orig_w: int, target_size: int = 640) -> tuple[float, int, int, int, int]:
    """Return (scale, new_w, new_h, pad_left, pad_top)."""
    scale = min(target_size / orig_h, target_size / orig_w)
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))
    left = (target_size - new_w) // 2
    top = (target_size - new_h) // 2
    return scale, new_w, new_h, left, top


def inverse_letterbox_heatmap(
    cam_small: np.ndarray,
    orig_h: int,
    orig_w: int,
    target_size: int = 640,
) -> np.ndarray:
    """Invert 640x640 letterbox padding to map a 40x40 fused-P4 Grad-CAM map to native (orig_h, orig_w)."""
    _, new_w, new_h, left, top = compute_letterbox_params(orig_h, orig_w, target_size)
    cam_640 = cv2.resize(cam_small, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    cam_cropped = cam_640[top : top + new_h, left : left + new_w]
    cam_native = cv2.resize(cam_cropped, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    c_min, c_max = float(cam_native.min()), float(cam_native.max())
    if c_max > c_min:
        cam_native = (cam_native - c_min) / (c_max - c_min)
    else:
        cam_native = np.zeros((orig_h, orig_w), dtype=np.float32)
    return cam_native.astype(np.float32)


def inverse_letterbox_boxes(
    boxes_xyxy_640: np.ndarray,
    orig_h: int,
    orig_w: int,
    target_size: int = 640,
) -> np.ndarray:
    """Map [x1, y1, x2, y2] boxes from 640x640 letterbox coordinates back to native (orig_w, orig_h)."""
    if len(boxes_xyxy_640) == 0:
        return boxes_xyxy_640
    scale, _, _, left, top = compute_letterbox_params(orig_h, orig_w, target_size)
    out = boxes_xyxy_640.copy()
    out[:, [0, 2]] = np.clip((boxes_xyxy_640[:, [0, 2]] - left) / scale, 0.0, float(orig_w))
    out[:, [1, 3]] = np.clip((boxes_xyxy_640[:, [1, 3]] - top) / scale, 0.0, float(orig_h))
    return out


def compute_fused_p4_gradcam(
    model: SwinYOLOv10Hybrid,
    t_a: torch.Tensor,
    t_b: torch.Tensor,
    target_class: int,
    orig_h: int,
    orig_w: int,
    img_size: int = 640,
    verify_swin_grads: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run forward/backward hooking model.fused_p4 via v10Detect one2many class logits."""
    acts: list[torch.Tensor] = []
    grads: list[torch.Tensor] = []

    def _fwd_hook(_mod: torch.nn.Module, _gin: Any, output: torch.Tensor) -> None:
        acts.append(output)

    def _bwd_hook(_mod: torch.nn.Module, _gin: Any, grad_out: tuple[torch.Tensor, ...]) -> None:
        if grad_out and grad_out[0] is not None:
            grads.append(grad_out[0])

    fh = model.fused_p4.register_forward_hook(_fwd_hook)
    bh = model.fused_p4.register_full_backward_hook(_bwd_hook)
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        out = model(t_a, t_b)
        valid_preds = decode_yolov10_predictions(out, nc=5, conf_thresh=0.25)[0].detach().cpu().numpy().copy()
        o2m = out[1]["one2many"]  # non-detached branch (dict in >=8.4 or list [P3,P4,P5] in 8.2)

        # Backprop from peak one2many logit for target_class (keeps graph intact to Swin A/B)
        if isinstance(o2m, dict) and "scores" in o2m:
            score = o2m["scores"][0, target_class].max()
        else:
            score = torch.stack([feat[0, 64 + target_class].max() for feat in o2m]).max()
        score.backward()

        if not acts or not grads:
            raise RuntimeError("No activations or gradients captured at model.fused_p4.")

        act = acts[-1].detach()[0]    # (256, 40, 40)
        grad = grads[-1].detach()[0]  # (256, 40, 40)
        grad_abs_sum = float(grad.abs().sum().item())
        if grad_abs_sum <= 0.0:
            raise RuntimeError("Zero gradient captured at model.fused_p4.")

        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam_40 = torch.relu((weights * act).sum(dim=0)).cpu().numpy()
        c_max = float(cam_40.max())
        if c_max > 0:
            cam_40 = cam_40 / c_max

        swin_info: dict[str, Any] = {"fused_p4_grad_sum": grad_abs_sum, "cam_40_shape": list(cam_40.shape)}
        if verify_swin_grads:
            swin_info["swin_a_nonzero_grad"] = bool(
                model.swin_a is not None and any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in model.swin_a.parameters())
            )
            swin_info["swin_b_nonzero_grad"] = bool(
                model.swin_b is not None and any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in model.swin_b.parameters())
            )
    finally:
        fh.remove()
        bh.remove()

    cam_native = inverse_letterbox_heatmap(cam_40, orig_h, orig_w, target_size=img_size)
    # Map predicted boxes above 0.25 back to native coordinates
    if len(valid_preds) > 0:
        valid_preds[:, :4] = inverse_letterbox_boxes(valid_preds[:, :4], orig_h, orig_w, target_size=img_size)
    return cam_native, valid_preds, swin_info


def yolo_norm_to_native_xyxy(boxes_yolo: np.ndarray, orig_h: int, orig_w: int) -> np.ndarray:
    """Convert native normalized [xc, yc, w, h] to native pixel [x1, y1, x2, y2]."""
    if len(boxes_yolo) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    xyxy = np.zeros_like(boxes_yolo, dtype=np.float32)
    xyxy[:, 0] = (boxes_yolo[:, 0] - boxes_yolo[:, 2] / 2.0) * orig_w
    xyxy[:, 1] = (boxes_yolo[:, 1] - boxes_yolo[:, 3] / 2.0) * orig_h
    xyxy[:, 2] = (boxes_yolo[:, 0] + boxes_yolo[:, 2] / 2.0) * orig_w
    xyxy[:, 3] = (boxes_yolo[:, 1] + boxes_yolo[:, 3] / 2.0) * orig_h
    return xyxy


def render_gradcam_figure(
    panels: list[dict[str, Any]],
    title: str,
    output_path: Path,
) -> None:
    """Render 300 DPI multi-panel Grad-CAM figure with GT box, predicted box, and peak marker."""
    n = max(1, len(panels))
    fig, axes = plt.subplots(1, n, figsize=(4.0 * n, 4.4), constrained_layout=True)
    if n == 1:
        axes = [axes]

    for ax, item in zip(axes, panels):
        raw_rgb = item["raw_rgb"]
        cam = item["cam"]
        heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heat_rgb = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(raw_rgb, 0.58, heat_rgb, 0.42, 0)
        ax.imshow(overlay)

        for gx1, gy1, gx2, gy2 in item["gt_boxes_native"]:
            rect = patches.Rectangle((gx1, gy1), gx2 - gx1, gy2 - gy1, linewidth=2.0, edgecolor="#00FF66", facecolor="none")
            ax.add_patch(rect)
        for px1, py1, px2, py2, conf, pcls in item["pred_boxes_native"][:3]:
            rect = patches.Rectangle((px1, py1), px2 - px1, py2 - py1, linewidth=1.6, linestyle="--", edgecolor="#00E5FF", facecolor="none")
            ax.add_patch(rect)

        py, px = np.unravel_index(int(np.argmax(cam)), cam.shape)
        ax.scatter([px], [py], c="yellow", marker="+", s=90, linewidths=2.0)
        ax.set_title(item["subtitle"], fontsize=9.5, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(title, fontsize=12, fontweight="bold")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_gradcam_audit(
    model: SwinYOLOv10Hybrid,
    records: list[dict[str, Any]],
    raw_dir: Path,
    stream_a_dir: Path,
    stream_b_dir: Path,
    label_dir: Path,
    output_dir: Path,
    device: torch.device,
    img_size: int = 640,
    source_tag: str = "real_dataset",
) -> dict[str, Any]:
    """Run Pointing-Game accuracy evaluation and render Figure 13 & Figure 14."""
    hits = {cid: 0 for cid in CLASS_CODES}
    totals = {cid: 0 for cid in CLASS_CODES}
    class_panels: dict[int, dict[str, Any]] = {}
    multi_or_hard_panels: list[dict[str, Any]] = []
    grad_diag: dict[str, Any] = {}

    for rec_idx, rec in enumerate(records):
        raw_path = raw_dir / rec["image"]
        png_rel = Path(rec["image"]).with_suffix(".png")
        path_a = stream_a_dir / png_rel
        path_b = stream_b_dir / png_rel

        bgr_raw = cv2.imread(str(raw_path), cv2.IMREAD_COLOR)
        if bgr_raw is None:
            raise FileNotFoundError(f"Missing raw image: {raw_path}")
        raw_rgb = cv2.cvtColor(bgr_raw, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = raw_rgb.shape[:2]

        if path_a.is_file() and path_b.is_file():
            rgb_a = cv2.cvtColor(cv2.imread(str(path_a), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            rgb_b = cv2.cvtColor(cv2.imread(str(path_b), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        else:
            pre = preprocess_radiograph(cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2GRAY), max_stage=5)
            rgb_a = cv2.cvtColor(pre["stream_a"], cv2.COLOR_GRAY2RGB)
            rgb_b = cv2.cvtColor(pre["stream_b"], cv2.COLOR_GRAY2RGB)

        cls_ids, boxes_yolo = read_yolo_labels(label_dir / rec["label"])
        gt_native = yolo_norm_to_native_xyxy(boxes_yolo, orig_h, orig_w)
        lb_a, lb_b, _ = letterbox_pair(rgb_a, rgb_b, boxes_yolo, target_size=img_size)
        t_a = torch.from_numpy(np.ascontiguousarray(lb_a)).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
        t_b = torch.from_numpy(np.ascontiguousarray(lb_b)).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)

        unique_cids = sorted({int(c) for c in cls_ids})
        for cid in unique_cids:
            cam_nat, pred_nat, diag = compute_fused_p4_gradcam(
                model, t_a, t_b, target_class=cid, orig_h=orig_h, orig_w=orig_w,
                img_size=img_size, verify_swin_grads=(rec_idx == 0),
            )
            if not grad_diag and "swin_a_nonzero_grad" in diag:
                grad_diag = diag

            py, px = np.unravel_index(int(np.argmax(cam_nat)), cam_nat.shape)
            cid_gt_boxes = [gt_native[i] for i, c in enumerate(cls_ids) if int(c) == cid]
            hit_this_cid = False
            for gx1, gy1, gx2, gy2 in cid_gt_boxes:
                totals[cid] += 1
                if gx1 <= px <= gx2 and gy1 <= py <= gy2:
                    hits[cid] += 1
                    hit_this_cid = True

            code, cname = CLASS_CODES[cid]
            panel = {
                "raw_rgb": raw_rgb,
                "cam": cam_nat,
                "gt_boxes_native": cid_gt_boxes,
                "pred_boxes_native": pred_nat,
                "subtitle": f"{code} ({cname.replace('_', ' ')})\nHit={hit_this_cid}",
            }
            if cid not in class_panels:
                class_panels[cid] = panel
            if (len(cls_ids) > 1 or not hit_this_cid) and len(multi_or_hard_panels) < 5:
                multi_or_hard_panels.append(panel)

    fig13_panels = [class_panels[cid] for cid in sorted(class_panels)]
    fig14_panels = multi_or_hard_panels if multi_or_hard_panels else fig13_panels[:3]

    output_dir.mkdir(parents=True, exist_ok=True)
    render_gradcam_figure(fig13_panels, "Figure 13: Fused-P4 Grad-CAM Overlays by Defect Class", output_dir / "fig13_gradcam.png")
    render_gradcam_figure(fig14_panels, "Figure 14: Fused-P4 Grad-CAM on Multi-Defect / Challenging Cases", output_dir / "fig14_gradcam.png")

    total_boxes = sum(totals.values())
    total_hits = sum(hits.values())
    per_class_pg = {
        f"{CLASS_CODES[cid][0]}_{CLASS_CODES[cid][1]}": {
            "hits": hits[cid],
            "total_boxes": totals[cid],
            "pointing_game_acc": round(hits[cid] / totals[cid], 4) if totals[cid] > 0 else 0.0,
        }
        for cid in CLASS_CODES
    }
    pg_summary = {
        "source": source_tag,
        "hook_target": "model.fused_p4",
        "grad_verification": grad_diag,
        "overall_hits": total_hits,
        "overall_total_boxes": total_boxes,
        "overall_pointing_game_acc": round(total_hits / total_boxes, 4) if total_boxes > 0 else 0.0,
        "per_class": per_class_pg,
    }
    (output_dir / "pointing_game.json").write_text(json.dumps(pg_summary, indent=2), encoding="utf-8")
    return pg_summary


def run_dry_run(output_dir: Path, img_size: int, device_str: str) -> None:
    """Verify fused_p4 Grad-CAM gradients, letterbox inversion, pointing_game.json, and Figs 13-14."""
    device, _ = select_device_and_amp(device_str)
    model = SwinYOLOv10Hybrid(
        num_classes=5, yolo_variant="yolov10s", stream_mode="dual",
        fusion_mode="cross_attn", use_dpgwa=True,
        pretrained_yolo=False, pretrained_swin=False,
    ).to(device)

    with tempfile.TemporaryDirectory(prefix="weld_phase5_gradcam_") as tmp_dir:
        tmp = Path(tmp_dir)
        raw_dir = tmp / "Classwise_Weld_Dataset"
        stream_a_dir = tmp / "stream_a"
        stream_b_dir = tmp / "stream_b"
        records: list[dict[str, Any]] = []

        # Non-square (480x640) synthetic radiographs to exercise letterbox inverse mapping
        for cid, (code, _) in CLASS_CODES.items():
            rel_img = f"{code}/{code}_sample_orig.png"
            rel_lbl = f"{code}/{code}_sample_orig.txt"
            gray = make_synthetic_weld_radiograph(480, 640, seed=300 + cid)
            p_raw = raw_dir / rel_img
            p_lbl = raw_dir / rel_lbl
            p_raw.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(gray).save(p_raw)
            lines = [f"{cid} 0.5000 0.5000 0.2200 0.2200"]
            if cid % 2 == 0:
                lines.append(f"{(cid + 1) % 5} 0.2800 0.4200 0.1400 0.1400")
            p_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")

            pre = preprocess_radiograph(gray, max_stage=5)
            assert pre["stream_a"] is not None and pre["stream_b"] is not None
            save_lossless_png(pre["stream_a"], stream_a_dir / rel_img)
            save_lossless_png(pre["stream_b"], stream_b_dir / rel_img)
            records.append({"image": rel_img, "label": rel_lbl})

        pg_summary = run_gradcam_audit(
            model=model,
            records=records,
            raw_dir=raw_dir,
            stream_a_dir=stream_a_dir,
            stream_b_dir=stream_b_dir,
            label_dir=raw_dir,
            output_dir=output_dir,
            device=device,
            img_size=img_size,
            source_tag="synthetic_dry_run",
        )
        print("=== PHASE 5 GRAD-CAM (model.fused_p4) DRY-RUN VERIFICATION ===")
        print(json.dumps(pg_summary, indent=2))
        assert pg_summary["grad_verification"]["swin_a_nonzero_grad"], "No gradient reached swin_a"
        assert pg_summary["grad_verification"]["swin_b_nonzero_grad"], "No gradient reached swin_b"
        assert (output_dir / "fig13_gradcam.png").is_file()
        assert (output_dir / "fig14_gradcam.png").is_file()
        print(f"[PASS] Non-zero fused_p4 + Swin A/B gradients, pointing_game.json, fig13_gradcam.png, fig14_gradcam.png verified.")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Fused-P4 Grad-CAM & Pointing-Game evaluator (Figs. 13-14).")
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--folds-json", type=Path, default=DEFAULT_FOLDS_JSON)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--raw-data-dir", type=Path, default=DEFAULT_RAW_DATA_DIR)
    parser.add_argument("--stream-a-dir", type=Path, default=DEFAULT_STREAM_A_DIR)
    parser.add_argument("--stream-b-dir", type=Path, default=DEFAULT_STREAM_B_DIR)
    parser.add_argument("--label-dir", type=Path, default=DEFAULT_LABEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()
    out_dir = resolve_project_path(args.output_dir).resolve()
    if args.dry_run:
        run_dry_run(out_dir, args.imgsz, args.device)
        return

    if args.weights is None:
        raise ValueError("Provide --weights pointing to trained SwinYOLOv10Hybrid best.pt (or use --dry-run).")
    device, _ = select_device_and_amp(args.device)
    model = SwinYOLOv10Hybrid(
        num_classes=5, yolo_variant="yolov10s", stream_mode="dual",
        fusion_mode="cross_attn", use_dpgwa=True,
        pretrained_yolo=False, pretrained_swin=False,
    )
    ckpt = torch.load(resolve_project_path(args.weights).resolve(), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt)
    model = model.to(device).eval()

    folds_payload = json.loads(resolve_project_path(args.folds_json).resolve().read_text(encoding="utf-8"))
    test_records = folds_payload["folds"][args.fold]["test"]
    pg = run_gradcam_audit(
        model=model,
        records=test_records,
        raw_dir=resolve_project_path(args.raw_data_dir).resolve(),
        stream_a_dir=resolve_project_path(args.stream_a_dir).resolve(),
        stream_b_dir=resolve_project_path(args.stream_b_dir).resolve(),
        label_dir=resolve_project_path(args.label_dir).resolve(),
        output_dir=out_dir,
        device=device,
        img_size=args.imgsz,
        source_tag="real_dataset",
    )
    print(json.dumps(pg, indent=2))


if __name__ == "__main__":
    main()
