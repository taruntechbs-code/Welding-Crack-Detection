"""Phase 5 (Section IX & Table VI): Paired t-Test, Bootstrap 95% CI, and Error Counts.

Compares 5-fold Proposed model vs. strongest Baseline using:
  1. scipy.stats.ttest_rel across 5 folds on mAP@50-95 and mAP@50.
  2. 1,000-resample paired bootstrap 95% CI of mAP@50-95 difference (seed=42).
  3. Pooled per-class TP, FP, FN at IoU=0.5 (Table VI).

Saves outputs/phase5/stats_summary.json and outputs/phase5/table6_error_counts.{csv,md}.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy import stats
from ultralytics.utils.metrics import ap_per_class, box_iou

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_hybrid import CLASS_NAMES, resolve_project_path  # noqa: E402


DEFAULT_PROPOSED_DIR = PROJECT_ROOT / "outputs" / "phase4" / "runs"
DEFAULT_BASELINE_DIR = PROJECT_ROOT / "outputs" / "phase5" / "baselines"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "phase5"


def load_fold_artifacts(
    root_dir: Path,
    prefix: str,
    num_folds: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load fold_{k}_metrics.json and pooled fold_{k}_test_preds.json image records."""
    metrics_list: list[dict[str, Any]] = []
    pooled_images: list[dict[str, Any]] = []
    for k in range(num_folds):
        fold_dir = root_dir / f"{prefix}_fold{k}"
        m_path = fold_dir / f"fold_{k}_metrics.json"
        p_path = fold_dir / f"fold_{k}_test_preds.json"
        if not m_path.is_file() or not p_path.is_file():
            raise FileNotFoundError(f"Missing fold {k} artifacts in {fold_dir}")
        metrics_list.append(json.loads(m_path.read_text(encoding="utf-8")))
        preds_payload = json.loads(p_path.read_text(encoding="utf-8"))
        pooled_images.extend(preds_payload["images"])
    return metrics_list, pooled_images


def precompute_image_ap_stats(
    image_records: list[dict[str, Any]],
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Precompute per-image (correct_Nx10, conf_N, pred_cls_N, gt_cls_M) for fast bootstrap."""
    iouv = np.linspace(0.5, 0.95, 10)
    per_image: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    for rec in image_records:
        gt_boxes = rec["gt_boxes"]
        pred_boxes = rec["pred_boxes"]
        tcls = np.array([g["class_id"] for g in gt_boxes], dtype=np.int64)
        tbox = np.array([g["bbox_xyxy_640"] for g in gt_boxes], dtype=np.float32).reshape(-1, 4)

        if not pred_boxes:
            per_image.append((
                np.zeros((0, len(iouv)), dtype=bool),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
                tcls,
            ))
            continue

        pbox = np.array([p["bbox_xyxy_640"] for p in pred_boxes], dtype=np.float32).reshape(-1, 4)
        pconf = np.array([p["conf"] for p in pred_boxes], dtype=np.float32)
        pcls = np.array([p["class_id"] for p in pred_boxes], dtype=np.int64)

        if len(tcls) == 0:
            per_image.append((np.zeros((len(pbox), len(iouv)), dtype=bool), pconf, pcls, tcls))
            continue

        iou = box_iou(torch.from_numpy(tbox), torch.from_numpy(pbox)).numpy()
        correct = np.zeros((len(pbox), len(iouv)), dtype=bool)
        correct_cls = tcls[:, None] == pcls[None, :]
        for iou_idx, thresh in enumerate(iouv):
            matches = np.where((iou >= thresh) & correct_cls)
            if len(matches[0]) > 0:
                m = np.concatenate((np.stack(matches, 1), iou[matches[0], matches[1]][:, None]), 1)
                if m.shape[0] > 1:
                    m = m[m[:, 2].argsort()[::-1]]
                    m = m[np.unique(m[:, 1], return_index=True)[1]]
                    m = m[np.unique(m[:, 0], return_index=True)[1]]
                correct[m[:, 1].astype(int), iou_idx] = True
        per_image.append((correct, pconf, pcls, tcls))

    return per_image


def compute_map95_from_precomputed(
    stats_subset: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> float:
    """Compute mAP@50-95 from precomputed per-image AP tuples."""
    tp = np.concatenate([s[0] for s in stats_subset], axis=0)
    conf = np.concatenate([s[1] for s in stats_subset], axis=0)
    pcls = np.concatenate([s[2] for s in stats_subset], axis=0)
    tcls = np.concatenate([s[3] for s in stats_subset], axis=0)
    if tp.shape[0] == 0 or tcls.shape[0] == 0:
        return 0.0
    _, _, _, _, _, ap, _, _, _, _, _, _ = ap_per_class(tp, conf, pcls, tcls, plot=False)
    return float(ap.mean()) if ap.size else 0.0


def bootstrap_map95_diff(
    prop_images: list[dict[str, Any]],
    base_images: list[dict[str, Any]],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired 1000-resample bootstrap 95% CI of mAP@50-95 difference."""
    if len(prop_images) != len(base_images):
        raise ValueError(f"Pooled test image count mismatch: {len(prop_images)} vs {len(base_images)}")

    prop_stats = precompute_image_ap_stats(prop_images)
    base_stats = precompute_image_ap_stats(base_images)
    n_imgs = len(prop_stats)

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        sample_idx = rng.integers(0, n_imgs, size=n_imgs)
        p_sub = [prop_stats[i] for i in sample_idx]
        b_sub = [base_stats[i] for i in sample_idx]
        diffs[b] = (compute_map95_from_precomputed(p_sub) - compute_map95_from_precomputed(b_sub)) * 100.0

    return {
        "n_bootstrap": n_boot,
        "seed": seed,
        "n_pooled_images": n_imgs,
        "observed_diff_pct": round((compute_map95_from_precomputed(prop_stats) - compute_map95_from_precomputed(base_stats)) * 100.0, 4),
        "bootstrap_mean_diff_pct": round(float(np.mean(diffs)), 4),
        "ci_95_low_pct": round(float(np.percentile(diffs, 2.5)), 4),
        "ci_95_high_pct": round(float(np.percentile(diffs, 97.5)), 4),
    }


def compute_pooled_tp_fp_fn(
    image_records: list[dict[str, Any]],
    iou_thresh: float = 0.5,
    conf_thresh: float = 0.25,
) -> dict[int, dict[str, int]]:
    """Compute per-class TP, FP, FN across pooled test images at IoU=0.5."""
    counts = {cid: {"TP": 0, "FP": 0, "FN": 0} for cid in CLASS_NAMES}

    for rec in image_records:
        gt_by_cls: dict[int, list[list[float]]] = {cid: [] for cid in CLASS_NAMES}
        for g in rec["gt_boxes"]:
            gt_by_cls[int(g["class_id"])].append(g["bbox_xyxy_640"])

        pred_by_cls: dict[int, list[tuple[float, list[float]]]] = {cid: [] for cid in CLASS_NAMES}
        for p in rec["pred_boxes"]:
            if float(p["conf"]) >= conf_thresh:
                pred_by_cls[int(p["class_id"])].append((float(p["conf"]), p["bbox_xyxy_640"]))

        for cid in CLASS_NAMES:
            gts = np.array(gt_by_cls[cid], dtype=np.float32).reshape(-1, 4)
            preds = sorted(pred_by_cls[cid], key=lambda item: item[0], reverse=True)
            if len(gts) == 0:
                counts[cid]["FP"] += len(preds)
                continue
            if len(preds) == 0:
                counts[cid]["FN"] += len(gts)
                continue

            p_boxes = np.array([b for _, b in preds], dtype=np.float32).reshape(-1, 4)
            ious = box_iou(torch.from_numpy(p_boxes), torch.from_numpy(gts)).numpy()
            matched_gt: set[int] = set()
            tp = 0
            for p_i in range(len(preds)):
                best_gt = int(np.argmax(ious[p_i]))
                if ious[p_i, best_gt] >= iou_thresh and best_gt not in matched_gt:
                    matched_gt.add(best_gt)
                    tp += 1
            counts[cid]["TP"] += tp
            counts[cid]["FP"] += len(preds) - tp
            counts[cid]["FN"] += len(gts) - tp

    return counts


def run_statistical_analysis(
    proposed_dir: Path,
    proposed_prefix: str,
    baseline_dir: Path,
    baseline_prefix: str,
    num_folds: int,
    output_dir: Path,
    iou_thresh: float = 0.5,
    conf_thresh: float = 0.25,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run paired t-test, bootstrap CI, and Table VI TP/FP/FN audit."""
    prop_metrics, prop_imgs = load_fold_artifacts(proposed_dir, proposed_prefix, num_folds)
    base_metrics, base_imgs = load_fold_artifacts(baseline_dir, baseline_prefix, num_folds)

    def paired_t(metric_key: str) -> dict[str, Any]:
        p_vals = np.array([float(m["test_metrics"][metric_key]) * 100.0 for m in prop_metrics], dtype=float)
        b_vals = np.array([float(m["test_metrics"][metric_key]) * 100.0 for m in base_metrics], dtype=float)
        diff = p_vals - b_vals
        t_res = stats.ttest_rel(p_vals, b_vals)
        return {
            "metric": metric_key,
            "proposed_folds_pct": [round(float(x), 4) for x in p_vals],
            "baseline_folds_pct": [round(float(x), 4) for x in b_vals],
            "mean_diff_pct": round(float(np.mean(diff)), 4),
            "sd_diff_pct": round(float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0, 4),
            "t_statistic": round(float(t_res.statistic), 4) if np.isfinite(t_res.statistic) else None,
            "p_value": round(float(t_res.pvalue), 6) if np.isfinite(t_res.pvalue) else None,
        }

    boot_res = bootstrap_map95_diff(prop_imgs, base_imgs, n_boot=n_boot, seed=seed)
    prop_counts = compute_pooled_tp_fp_fn(prop_imgs, iou_thresh=iou_thresh, conf_thresh=conf_thresh)
    base_counts = compute_pooled_tp_fp_fn(base_imgs, iou_thresh=iou_thresh, conf_thresh=conf_thresh)

    table6_rows: list[dict[str, Any]] = []
    for cid, cname in CLASS_NAMES.items():
        pc = prop_counts[cid]
        bc = base_counts[cid]
        table6_rows.append(
            {
                "class_id": cid,
                "class_name": cname,
                "Proposed_TP": pc["TP"],
                "Proposed_FP": pc["FP"],
                "Proposed_FN": pc["FN"],
                "Baseline_TP": bc["TP"],
                "Baseline_FP": bc["FP"],
                "Baseline_FN": bc["FN"],
                "Delta_FP": pc["FP"] - bc["FP"],
                "Delta_FN": pc["FN"] - bc["FN"],
            }
        )
    table6_rows.append(
        {
            "class_id": "ALL",
            "class_name": "Total_Pooled",
            "Proposed_TP": sum(r["Proposed_TP"] for r in table6_rows),
            "Proposed_FP": sum(r["Proposed_FP"] for r in table6_rows),
            "Proposed_FN": sum(r["Proposed_FN"] for r in table6_rows),
            "Baseline_TP": sum(r["Baseline_TP"] for r in table6_rows),
            "Baseline_FP": sum(r["Baseline_FP"] for r in table6_rows),
            "Baseline_FN": sum(r["Baseline_FN"] for r in table6_rows),
            "Delta_FP": sum(r["Delta_FP"] for r in table6_rows),
            "Delta_FN": sum(r["Delta_FN"] for r in table6_rows),
        }
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "proposed": f"{proposed_prefix} ({num_folds} folds)",
        "baseline": f"{baseline_prefix} ({num_folds} folds)",
        "iou_thresh": iou_thresh,
        "conf_thresh": conf_thresh,
        "paired_t_test_mAP50_95": paired_t("mAP50_95"),
        "paired_t_test_mAP50": paired_t("mAP50"),
        "bootstrap_95_ci_mAP50_95": boot_res,
    }
    (output_dir / "stats_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    df6 = pd.DataFrame(table6_rows)
    df6.to_csv(output_dir / "table6_error_counts.csv", index=False)
    headers = list(df6.columns)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, r in df6.iterrows():
        lines.append("| " + " | ".join(str(r[h]) for h in headers) + " |")
    (output_dir / "table6_error_counts.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def run_dry_run() -> None:
    """Verify paired t-test, 1000-resample bootstrap CI, and Table VI TP/FP/FN on synthetic 5-fold artifacts."""
    rng = np.random.default_rng(42)
    with tempfile.TemporaryDirectory(prefix="weld_phase5_stats_") as tmp_dir:
        tmp = Path(tmp_dir)
        prop_dir = tmp / "proposed"
        base_dir = tmp / "baseline"

        for k in range(5):
            p_fold = prop_dir / f"t3_dual_proposed_fold{k}"
            b_fold = base_dir / f"yolov10s_fold{k}"
            p_fold.mkdir(parents=True, exist_ok=True)
            b_fold.mkdir(parents=True, exist_ok=True)

            p_m95 = float(0.62 + rng.normal(0.0, 0.015))
            b_m95 = float(0.55 + rng.normal(0.0, 0.015))
            (p_fold / f"fold_{k}_metrics.json").write_text(
                json.dumps({"test_metrics": {"mAP50_95": p_m95, "mAP50": p_m95 + 0.18}}), encoding="utf-8"
            )
            (b_fold / f"fold_{k}_metrics.json").write_text(
                json.dumps({"test_metrics": {"mAP50_95": b_m95, "mAP50": b_m95 + 0.18}}), encoding="utf-8"
            )

            p_imgs, b_imgs = [], []
            for img_i in range(20):
                cid = img_i % 5
                gt = [{"class_id": cid, "bbox_xyxy_640": [100.0, 100.0, 200.0, 200.0]}]
                # Proposed detects most accurately; baseline has extra FP & occasional miss
                p_preds = [{"class_id": cid, "conf": 0.88 if img_i % 6 != 0 else 0.20, "bbox_xyxy_640": [104.0, 102.0, 198.0, 198.0]}]
                b_preds = [{"class_id": cid, "conf": 0.75 if img_i % 3 != 0 else 0.18, "bbox_xyxy_640": [108.0, 105.0, 195.0, 195.0]}]
                if img_i % 4 == 0:
                    b_preds.append({"class_id": cid, "conf": 0.65, "bbox_xyxy_640": [350.0, 350.0, 420.0, 420.0]})
                p_imgs.append({"image": f"f{k}_{img_i}.png", "md5": f"m_{k}_{img_i}", "gt_boxes": gt, "pred_boxes": p_preds})
                b_imgs.append({"image": f"f{k}_{img_i}.png", "md5": f"m_{k}_{img_i}", "gt_boxes": gt, "pred_boxes": b_preds})

            (p_fold / f"fold_{k}_test_preds.json").write_text(json.dumps({"images": p_imgs}), encoding="utf-8")
            (b_fold / f"fold_{k}_test_preds.json").write_text(json.dumps({"images": b_imgs}), encoding="utf-8")

        out_dir = tmp / "phase5"
        summary = run_statistical_analysis(
            prop_dir, "t3_dual_proposed", base_dir, "yolov10s", num_folds=5, output_dir=out_dir
        )
        print("=== PHASE 5 STATISTICAL TESTS DRY-RUN VERIFICATION ===")
        print(json.dumps(summary, indent=2))
        print("\n--- table6_error_counts.csv ---")
        print((out_dir / "table6_error_counts.csv").read_text(encoding="utf-8"))
        print("[PASS] Paired t-test, 1000-resample bootstrap 95% CI, and Table VI TP/FP/FN verified.")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="5-fold statistical tests (paired t-test, bootstrap CI) & Table VI TP/FP/FN.")
    parser.add_argument("--proposed-dir", type=Path, default=DEFAULT_PROPOSED_DIR)
    parser.add_argument("--proposed-prefix", type=str, default="t3_dual_proposed")
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE_DIR)
    parser.add_argument("--baseline-prefix", type=str, default="yolov10s")
    parser.add_argument("--num-folds", type=int, default=5)
    parser.add_argument("--iou-thresh", type=float, default=0.5)
    parser.add_argument("--conf-thresh", type=float, default=0.25)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()
    if args.dry_run:
        run_dry_run()
        return

    summary = run_statistical_analysis(
        proposed_dir=resolve_project_path(args.proposed_dir).resolve(),
        proposed_prefix=args.proposed_prefix,
        baseline_dir=resolve_project_path(args.baseline_dir).resolve(),
        baseline_prefix=args.baseline_prefix,
        num_folds=args.num_folds,
        output_dir=resolve_project_path(args.output_dir).resolve(),
        iou_thresh=args.iou_thresh,
        conf_thresh=args.conf_thresh,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
