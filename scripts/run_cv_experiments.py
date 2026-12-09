"""Phase 4: 5-Fold Gatekeeper & Ablation Runner (Tables III, IV, and V).

Orchestrates 5-fold CV experiments from outputs/phase1/folds_5cv.json with
consistent seeds, batch=16 default, 640x640 letterboxing, --resume checkpointing,
sample SD (ddof=1) aggregation, CSV/Markdown export, and automatic Gatekeeper verdict.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.preprocess_dataset import make_synthetic_weld_radiograph, preprocess_radiograph, save_lossless_png  # noqa: E402
from scripts.train_hybrid import (  # noqa: E402
    DEFAULT_FOLDS_JSON,
    DEFAULT_LABEL_DIR,
    DEFAULT_RAW_DATA_DIR,
    DEFAULT_STREAM_A_DIR,
    DEFAULT_STREAM_B_DIR,
    DualStreamWeldDataset,
    configure_logging,
    resolve_project_path,
    run_training,
)
from models.swin_yolov10_hybrid import DEFAULT_SWIN_MODEL  # noqa: E402


LOGGER = logging.getLogger(__name__)
DEFAULT_PHASE4_DIR = PROJECT_ROOT / "outputs" / "phase4"


@dataclass(frozen=True)
class ExperimentSpec:
    """Single ablation row configuration."""

    run_name: str
    label: str
    stream_mode: str
    fusion_mode: str
    use_dpgwa: bool
    max_stage: int


SUITE_SPECS: dict[str, tuple[str, list[ExperimentSpec]]] = {
    "table3": (
        "table3_streams",
        [
            ExperimentSpec(
                run_name="t3_stream_a_only",
                label="Stream A only (enhanced radiograph)",
                stream_mode="stream_a",
                fusion_mode="cross_attn",
                use_dpgwa=True,
                max_stage=4,
            ),
            ExperimentSpec(
                run_name="t3_stream_b_only",
                label="Stream B only (top-hat)",
                stream_mode="stream_b",
                fusion_mode="cross_attn",
                use_dpgwa=True,
                max_stage=5,
            ),
            ExperimentSpec(
                run_name="t3_dual_proposed",
                label="Dual-stream + cross-attention (proposed)",
                stream_mode="dual",
                fusion_mode="cross_attn",
                use_dpgwa=True,
                max_stage=5,
            ),
        ],
    ),
    "table4": (
        "table4_ablation",
        [
            ExperimentSpec("t4_1_yolo_only", "YOLOv10 only (raw radiograph)", "yolo_only", "cross_attn", False, 0),
            ExperimentSpec("t4_2_swin_raw", "+ Swin-T features at P3/P4 (raw, single stream)", "stream_a", "cross_attn", False, 0),
            ExperimentSpec("t4_3_swin_preproc", "+ Preprocessing Stages 1-4 (Stream A)", "stream_a", "cross_attn", False, 4),
            ExperimentSpec("t4_4_dual_concat", "+ Top-hat Stream B, fused by concatenation", "dual", "concat", False, 5),
            ExperimentSpec("t4_5_dual_cross_attn", "+ Cross-attention fusion (replaces concatenation)", "dual", "cross_attn", False, 5),
            ExperimentSpec("t4_6_proposed_dpgwa", "+ DPGWA gating = Proposed model", "dual", "cross_attn", True, 5),
        ],
    ),
    "table5": (
        "table5_preprocessing",
        [
            ExperimentSpec("t5_stage0_raw", "Stage 0: Raw radiograph", "dual", "cross_attn", True, 0),
            ExperimentSpec("t5_stage1_gamma", "Stage 1: + Gamma (gamma=1.2)", "dual", "cross_attn", True, 1),
            ExperimentSpec("t5_stage2_bilateral", "Stage 2: + Bilateral (5, 50, 50)", "dual", "cross_attn", True, 2),
            ExperimentSpec("t5_stage3_clahe", "Stage 3: + CLAHE (2.0, 8x8)", "dual", "cross_attn", True, 3),
            ExperimentSpec("t5_stage4_unsharp", "Stage 4: + Unsharp Mask (5x5, alpha=1.5)", "dual", "cross_attn", True, 4),
            ExperimentSpec("t5_stage5_tophat", "Stage 5: + White Top-Hat (15x15 ellipse)", "dual", "cross_attn", True, 5),
        ],
    ),
}


def make_train_args(base_args: argparse.Namespace, spec: ExperimentSpec, fold_idx: int) -> argparse.Namespace:
    """Construct train_hybrid.py Namespace for one (ExperimentSpec, fold)."""
    return argparse.Namespace(
        folds_json=base_args.folds_json,
        fold=fold_idx,
        stream_a_dir=base_args.stream_a_dir,
        stream_b_dir=base_args.stream_b_dir,
        label_dir=base_args.label_dir,
        raw_data_dir=base_args.raw_data_dir,
        output_dir=Path(base_args.output_dir) / "runs",
        run_name=spec.run_name,
        yolo_variant=base_args.yolo_variant,
        swin_model=DEFAULT_SWIN_MODEL,
        stream_mode=spec.stream_mode,
        fusion_mode=spec.fusion_mode,
        use_dpgwa=spec.use_dpgwa,
        share_swin_weights=False,
        max_stage=spec.max_stage,
        imgsz=base_args.imgsz,
        batch=base_args.batch,
        workers=base_args.workers,
        epochs_p1=base_args.epochs_p1,
        epochs_p2=base_args.epochs_p2,
        lr=base_args.lr,
        weight_decay=base_args.weight_decay,
        patience=base_args.patience,
        mosaic=base_args.mosaic,
        use_train_offline_aug=getattr(base_args, "use_train_offline_aug", False),
        aug_target_per_class=getattr(base_args, "aug_target_per_class", 0),
        cache_ram=getattr(base_args, "cache_ram", True),
        device=base_args.device,
        seed=base_args.seed,
        no_pretrained=base_args.no_pretrained,
        dry_run=False,
    )


def aggregate_experiment(spec: ExperimentSpec, fold_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute mean ± sample SD (ddof=1) across folds for one experiment row."""
    def stats_pct(key: str) -> tuple[float, float, str]:
        vals = np.array([float(r["test_metrics"][key]) * 100.0 for r in fold_results], dtype=float)
        mean_v = float(np.mean(vals))
        sd_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        return round(mean_v, 2), round(sd_v, 2), f"{mean_v:.2f} ± {sd_v:.2f}"

    p_m, p_s, p_fmt = stats_pct("precision")
    r_m, r_s, r_fmt = stats_pct("recall")
    m50_m, m50_s, m50_fmt = stats_pct("mAP50")
    m95_m, m95_s, m95_fmt = stats_pct("mAP50_95")

    return {
        "run_name": spec.run_name,
        "Configuration": spec.label,
        "stream_mode": spec.stream_mode,
        "fusion_mode": spec.fusion_mode,
        "use_dpgwa": spec.use_dpgwa,
        "max_stage": spec.max_stage,
        "folds": len(fold_results),
        "Params(M)": round(float(fold_results[0]["total_params_M"]), 3),
        "GFLOPs": round(float(fold_results[0]["gflops"]), 2),
        "Precision_mean": p_m,
        "Precision_sd": p_s,
        "Precision (%)": p_fmt,
        "Recall_mean": r_m,
        "Recall_sd": r_s,
        "Recall (%)": r_fmt,
        "mAP50_mean": m50_m,
        "mAP50_sd": m50_s,
        "mAP@50 (%)": m50_fmt,
        "mAP50_95_mean": m95_m,
        "mAP50_95_sd": m95_s,
        "mAP@50-95 (%)": m95_fmt,
    }


def export_summary_tables(rows: list[dict[str, Any]], output_dir: Path, stem: str) -> tuple[Path, Path]:
    """Save CSV and Markdown tables."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    csv_path = output_dir / f"{stem}.csv"
    md_path = output_dir / f"{stem}.md"
    df.to_csv(csv_path, index=False)

    display_cols = [
        "Configuration", "Params(M)", "GFLOPs",
        "Precision (%)", "Recall (%)", "mAP@50 (%)", "mAP@50-95 (%)",
    ]
    md_df = df[display_cols]
    headers = list(md_df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in md_df.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in headers) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path


def evaluate_gatekeeper(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Check whether Dual-Stream beats max(Stream A, Stream B) by > 1 fold SD on mAP@50-95."""
    by_name = {r["run_name"]: r for r in rows}
    dual = by_name["t3_dual_proposed"]
    single_a = by_name["t3_stream_a_only"]
    single_b = by_name["t3_stream_b_only"]

    best_single = single_a if single_a["mAP50_95_mean"] >= single_b["mAP50_95_mean"] else single_b
    delta = round(dual["mAP50_95_mean"] - best_single["mAP50_95_mean"], 4)
    passed = delta > dual["mAP50_95_sd"]
    return {
        "dual_mAP50_95_mean": dual["mAP50_95_mean"],
        "dual_mAP50_95_sd": dual["mAP50_95_sd"],
        "best_single_name": best_single["Configuration"],
        "best_single_mAP50_95_mean": best_single["mAP50_95_mean"],
        "best_single_mAP50_95_sd": best_single["mAP50_95_sd"],
        "delta_pct": delta,
        "gatekeeper_passed": passed,
    }


def run_suite(args: argparse.Namespace) -> dict[str, Any]:
    """Execute a CV suite (table3, table4, or table5) with --resume support."""
    stem, specs = SUITE_SPECS[args.suite]
    folds_path = resolve_project_path(args.folds_json).resolve()
    folds_payload = json.loads(folds_path.read_text(encoding="utf-8"))
    num_folds = len(folds_payload["folds"])
    out_dir = resolve_project_path(args.output_dir).resolve()

    summary_rows: list[dict[str, Any]] = []
    runs_executed = 0
    skipped_by_resume = 0

    for spec in specs:
        fold_results: list[dict[str, Any]] = []
        for fold_idx in range(num_folds):
            run_candidates = [
                out_dir / "runs" / f"{spec.run_name}_fold{fold_idx}",
                out_dir / f"{spec.run_name}_fold{fold_idx}",
            ]
            existing_pair = next(
                (
                    (cand / f"fold_{fold_idx}_metrics.json", cand / f"fold_{fold_idx}_test_preds.json")
                    for cand in run_candidates
                    if (cand / f"fold_{fold_idx}_metrics.json").is_file()
                    and (cand / f"fold_{fold_idx}_test_preds.json").is_file()
                ),
                None,
            )

            if args.resume and existing_pair is not None:
                metrics_file, _ = existing_pair
                LOGGER.info("[RESUME] Skipping completed %s fold %d (%s)", spec.run_name, fold_idx, metrics_file)
                fold_results.append(json.loads(metrics_file.read_text(encoding="utf-8")))
                skipped_by_resume += 1
                continue

            LOGGER.info("[RUN] %s | fold %d/%d | stream=%s fusion=%s dpgwa=%s max_stage=%d",
                        spec.run_name, fold_idx + 1, num_folds,
                        spec.stream_mode, spec.fusion_mode, spec.use_dpgwa, spec.max_stage)
            train_args = make_train_args(args, spec, fold_idx)
            fold_metrics = run_training(train_args)
            fold_results.append(fold_metrics)
            runs_executed += 1

        summary_rows.append(aggregate_experiment(spec, fold_results))

    csv_path, md_path = export_summary_tables(summary_rows, out_dir, stem)
    result: dict[str, Any] = {
        "suite": args.suite,
        "csv_path": str(csv_path),
        "md_path": str(md_path),
        "runs_executed": runs_executed,
        "skipped_by_resume": skipped_by_resume,
        "rows": summary_rows,
    }
    if args.suite == "table3":
        verdict = evaluate_gatekeeper(summary_rows)
        result["gatekeeper_verdict"] = verdict
        (out_dir / "gatekeeper_verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    return result


def build_synthetic_2fold_workspace(root: Path) -> dict[str, Path]:
    """Create a synthetic 2-fold dataset (8 unique originals) with raw + Stream A/B PNGs."""
    raw_dir = root / "Classwise_Weld_Dataset"
    stream_a_dir = root / "data_processed" / "stream_a"
    stream_b_dir = root / "data_processed" / "stream_b"
    records: list[dict[str, Any]] = []

    for i in range(8):
        cid = i % 5
        cname = ["BT_3", "EP_4", "GH_6", "LF_5", "MP_2"][cid]
        rel_img = f"{cname}/sample_{i:02d}_orig.jpg"
        rel_lbl = f"{cname}/sample_{i:02d}_orig.txt"

        gray = make_synthetic_weld_radiograph(320, 320, seed=50 + i)
        raw_img_path = raw_dir / rel_img
        raw_lbl_path = raw_dir / rel_lbl
        raw_img_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(gray).save(raw_img_path, quality=95)
        raw_lbl_path.write_text(f"{cid} 0.5000 0.5000 0.2000 0.2000\n", encoding="utf-8")

        pre = preprocess_radiograph(gray, max_stage=5)
        assert pre["stream_a"] is not None and pre["stream_b"] is not None
        save_lossless_png(pre["stream_a"], stream_a_dir / Path(rel_img).with_suffix(".png"))
        save_lossless_png(pre["stream_b"], stream_b_dir / Path(rel_img).with_suffix(".png"))

        records.append(
            {
                "image": rel_img,
                "label": rel_lbl,
                "md5": f"synthetic_md5_{i:02d}",
                "width_px": 320,
                "height_px": 320,
                "classes": [cid],
                "num_boxes": 1,
            }
        )

    folds = [
        {"fold": 0, "train": records[4:7], "val": [records[7]], "test": records[0:4]},
        {"fold": 1, "train": records[0:3], "val": [records[3]], "test": records[4:8]},
    ]
    folds_json = root / "folds_2cv.json"
    folds_json.write_text(json.dumps({"folds": folds}, indent=2), encoding="utf-8")
    return {
        "folds_json": folds_json,
        "raw_dir": raw_dir,
        "stream_a_dir": stream_a_dir,
        "stream_b_dir": stream_b_dir,
        "out_dir": root / "outputs_phase4",
    }


def run_dry_run(base_args: argparse.Namespace) -> None:
    """Verify Table 3 2-fold execution, --resume, and Table 4/5 max_stage routing."""
    with tempfile.TemporaryDirectory(prefix="weld_phase4_dryrun_") as tmp_dir:
        paths = build_synthetic_2fold_workspace(Path(tmp_dir))

        dry_args = argparse.Namespace(
            suite="table3",
            folds_json=paths["folds_json"],
            stream_a_dir=paths["stream_a_dir"],
            stream_b_dir=paths["stream_b_dir"],
            label_dir=paths["raw_dir"],
            raw_data_dir=paths["raw_dir"],
            output_dir=paths["out_dir"],
            yolo_variant=base_args.yolo_variant,
            batch=2,
            imgsz=base_args.imgsz,
            epochs_p1=1,
            epochs_p2=1,
            lr=1e-4,
            weight_decay=5e-2,
            patience=5,
            mosaic=0.0,
            workers=0,
            seed=42,
            device=base_args.device,
            resume=False,
            no_pretrained=True,
        )

        # 1. Run Table 3 (2 folds x 3 modes = 6 runs)
        res1 = run_suite(dry_args)
        assert res1["runs_executed"] == 6 and res1["skipped_by_resume"] == 0

        # 2. Verify --resume skips all 6 completed runs
        dry_args.resume = True
        res2 = run_suite(dry_args)
        assert res2["runs_executed"] == 0 and res2["skipped_by_resume"] == 6, (
            f"--resume failed: {res2['runs_executed']} ran, {res2['skipped_by_resume']} skipped"
        )

        # 3. Verify Table 4 and Table 5 config matrices + DualStreamWeldDataset max_stage routing
        folds_data = json.loads(paths["folds_json"].read_text(encoding="utf-8"))["folds"][0]["train"]
        for stage in range(6):
            ds = DualStreamWeldDataset(
                records=folds_data,
                stream_a_dir=paths["stream_a_dir"],
                stream_b_dir=paths["stream_b_dir"],
                label_dir=paths["raw_dir"],
                raw_data_dir=paths["raw_dir"],
                max_stage=stage,
                img_size=base_args.imgsz,
                augment=False,
            )
            t_a, t_b, _, _ = ds[0]
            if stage < 5:
                assert torch.equal(t_a, t_b), f"max_stage={stage} should duplicate stage output to Stream B"
            else:
                assert not torch.equal(t_a, t_b), "max_stage=5 should provide distinct Stream A and Stream B"

        print("=== PHASE 4 DRY-RUN VERIFICATION SUMMARY ===")
        print(f"Table 3 first pass: runs_executed={res1['runs_executed']}, skipped={res1['skipped_by_resume']}")
        print(f"Table 3 --resume pass: runs_executed={res2['runs_executed']}, skipped={res2['skipped_by_resume']} [PASS]")
        print("\n--- table3_streams.csv ---")
        print(Path(res1["csv_path"]).read_text(encoding="utf-8"))
        print("--- table3_streams.md ---")
        print(Path(res1["md_path"]).read_text(encoding="utf-8"))

        verdict = res1["gatekeeper_verdict"]
        print("--- GATEKEEPER VERDICT ---")
        print(json.dumps(verdict, indent=2))
        print(
            f"VERDICT: {'PASS' if verdict['gatekeeper_passed'] else 'MARGINAL/FAIL'} | "
            f"Dual={verdict['dual_mAP50_95_mean']:.2f}±{verdict['dual_mAP50_95_sd']:.2f}% vs "
            f"Best Single ({verdict['best_single_name']})={verdict['best_single_mAP50_95_mean']:.2f}±{verdict['best_single_mAP50_95_sd']:.2f}% "
            f"(delta={verdict['delta_pct']:+.2f}%)"
        )

        print("\n--- Table 4 & Table 5 Config Matrix Check ---")
        for suite_key in ("table4", "table5"):
            _, specs = SUITE_SPECS[suite_key]
            print(f"  {suite_key}: {len(specs)} rows -> {[ (s.run_name, s.stream_mode, s.fusion_mode, s.use_dpgwa, s.max_stage) for s in specs ]}")
        print("  [PASS] max_stage 0..5 DualStreamWeldDataset routing verified.")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="5-Fold Gatekeeper and Ablation Runner (Tables III, IV, V).")
    parser.add_argument("--suite", type=str, default="table3", choices=["table3", "table4", "table5"])
    parser.add_argument("--folds-json", type=Path, default=DEFAULT_FOLDS_JSON)
    parser.add_argument("--stream-a-dir", type=Path, default=DEFAULT_STREAM_A_DIR)
    parser.add_argument("--stream-b-dir", type=Path, default=DEFAULT_STREAM_B_DIR)
    parser.add_argument("--label-dir", type=Path, default=DEFAULT_LABEL_DIR)
    parser.add_argument("--raw-data-dir", type=Path, default=DEFAULT_RAW_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_PHASE4_DIR)
    parser.add_argument("--yolo-variant", type=str, default="yolov10s")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--epochs-p1", type=int, default=15)
    parser.add_argument("--epochs-p2", type=int, default=35)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--mosaic", type=float, default=0.5)
    parser.add_argument("--use-train-offline-aug", action="store_true")
    parser.add_argument("--aug-target-per-class", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resume", action="store_true", help="Skip folds with existing fold_{k}_metrics.json.")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Verify Table 3 2-fold CV, --resume, and Table 4/5 routing.")
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    configure_logging()
    args = parse_args()
    if args.dry_run:
        import torch  # noqa: F401
        globals()["torch"] = torch
        run_dry_run(args)
        return

    res = run_suite(args)
    print(Path(res["md_path"]).read_text(encoding="utf-8"))
    if "gatekeeper_verdict" in res:
        print("GATEKEEPER VERDICT:", json.dumps(res["gatekeeper_verdict"], indent=2))


if __name__ == "__main__":
    main()
