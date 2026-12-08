"""Phase 5 (Table VIII): Model Efficiency & End-to-End Batch-1 FPS Benchmark.

Measures Params (M), GFLOPs (thop), batch-size-1 model inference FPS (10 warmup +
100 timed runs at 640x640 with CUDA/MPS synchronization), and end-to-end FPS
including 5-stage radiographic preprocessing latency.
Saves outputs/phase5/table8_efficiency.{csv,md}.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from thop import profile as thop_profile
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from ultralytics import RTDETR, YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.swin_yolov10_hybrid import SwinYOLOv10Hybrid  # noqa: E402
from scripts.preprocess_dataset import make_synthetic_weld_radiograph, preprocess_radiograph  # noqa: E402
from scripts.train_hybrid import select_device_and_amp  # noqa: E402


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "phase5"


def sync_device(device: torch.device) -> None:
    """Synchronize accelerator before reading wall-clock timer."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def measure_preprocess_ms(img_size: int, max_stage: int, warmup: int, iterations: int) -> float:
    """Measure mean preprocessing latency (ms) for 1 image."""
    gray = make_synthetic_weld_radiograph(img_size, img_size, seed=11)
    for _ in range(warmup):
        preprocess_radiograph(gray, max_stage=max_stage)
    t0 = time.perf_counter()
    for _ in range(iterations):
        preprocess_radiograph(gray, max_stage=max_stage)
    return ((time.perf_counter() - t0) / iterations) * 1000.0


def benchmark_torch_module(
    name: str,
    model: nn.Module,
    inputs: tuple[torch.Tensor, ...],
    device: torch.device,
    preproc_ms: float,
    epochs: int | str,
    warmup: int,
    iterations: int,
) -> dict[str, Any]:
    """Profile Params, GFLOPs, model-only FPS, and end-to-end FPS (with preprocessing)."""
    eval_copy = copy.deepcopy(model).cpu().eval()
    cpu_inputs = tuple(t.cpu() for t in inputs)
    params_m = round(sum(p.numel() for p in eval_copy.parameters()) / 1e6, 3)
    try:
        macs, _ = thop_profile(eval_copy, inputs=cpu_inputs, verbose=False)
        gflops = round((2.0 * float(macs)) / 1e9, 2)
    except Exception:
        gflops = -1.0

    model = model.to(device).eval()
    dev_inputs = tuple(t.to(device) for t in inputs)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(*dev_inputs)
            sync_device(device)

        t0 = time.perf_counter()
        for _ in range(iterations):
            _ = model(*dev_inputs)
            sync_device(device)
        model_ms = ((time.perf_counter() - t0) / iterations) * 1000.0

    model_fps = 1000.0 / model_ms if model_ms > 0 else 0.0
    e2e_ms = model_ms + preproc_ms
    e2e_fps = 1000.0 / e2e_ms if e2e_ms > 0 else 0.0

    return {
        "Model": name,
        "Epochs": epochs,
        "Params (M)": params_m,
        "GFLOPs": gflops,
        "Model Latency (ms)": round(model_ms, 2),
        "Preproc Latency (ms)": round(preproc_ms, 2),
        "Model FPS (b=1)": round(model_fps, 2),
        "End-to-End FPS (b=1)": round(e2e_fps, 2),
    }


def read_epochs_from_config(config_dir: Path | None, default_epochs: int) -> int:
    """Read total epochs from Phase 4/5 run config.json when available."""
    if config_dir is None:
        return default_epochs
    cfg_path = config_dir / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if "epochs_p1" in cfg and "epochs_p2" in cfg:
            return int(cfg["epochs_p1"]) + int(cfg["epochs_p2"])
        if "epochs" in cfg:
            return int(cfg["epochs"])
    return default_epochs


def run_benchmarks(args: argparse.Namespace) -> tuple[Path, Path, pd.DataFrame]:
    """Benchmark Proposed model and baseline detectors at batch size 1."""
    device, _ = select_device_and_amp(args.device)
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    preproc_s5_ms = measure_preprocess_ms(args.imgsz, max_stage=5, warmup=args.warmup, iterations=args.iterations)
    preproc_s4_ms = measure_preprocess_ms(args.imgsz, max_stage=4, warmup=args.warmup, iterations=args.iterations)

    x_a = torch.rand(1, 3, args.imgsz, args.imgsz)
    x_b = torch.rand(1, 3, args.imgsz, args.imgsz)
    rows: list[dict[str, Any]] = []

    # 1. Proposed Dual-Stream Swin-T + YOLOv10s Hybrid
    proposed = SwinYOLOv10Hybrid(
        num_classes=5, yolo_variant="yolov10s", stream_mode="dual",
        fusion_mode="cross_attn", use_dpgwa=True,
        pretrained_yolo=False, pretrained_swin=False,
    )
    prop_epochs = read_epochs_from_config(args.proposed_run_dir, 50)
    rows.append(benchmark_torch_module(
        "Proposed (Dual Swin-T + YOLOv10s)", proposed, (x_a, x_b),
        device, preproc_s5_ms, prop_epochs, args.warmup, args.iterations,
    ))

    # 2. Stream A single-stream ablation
    stream_a_mod = SwinYOLOv10Hybrid(
        num_classes=5, yolo_variant="yolov10s", stream_mode="stream_a",
        use_dpgwa=True, pretrained_yolo=False, pretrained_swin=False,
    )
    rows.append(benchmark_torch_module(
        "Stream A only (Swin-T + YOLOv10s)", stream_a_mod, (x_a,),
        device, preproc_s4_ms, prop_epochs, args.warmup, args.iterations,
    ))

    # 3. Ultralytics baselines (raw input -> preproc_ms = 0.0)
    for variant in args.ultralytics_models:
        ctor = RTDETR if variant.startswith("rtdetr") else YOLO
        u_mod = ctor(f"{variant}.yaml").model
        rows.append(benchmark_torch_module(
            variant, u_mod, (x_a,), device, 0.0, 50, args.warmup, args.iterations,
        ))

    # 4. Faster R-CNN (Torchvision)
    if args.include_faster_rcnn:
        frcnn = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, num_classes=6)

        class _FrcnnWrap(nn.Module):
            def __init__(self, inner: nn.Module) -> None:
                super().__init__()
                self.inner = inner

            def forward(self, img_tensor: torch.Tensor) -> Any:
                return self.inner([img_tensor[0]])

        rows.append(benchmark_torch_module(
            "faster_rcnn_r50_fpn_v2", _FrcnnWrap(frcnn), (x_a,),
            device, 0.0, 50, args.warmup, args.iterations,
        ))

    df = pd.DataFrame(rows)
    csv_path = out_dir / "table8_efficiency.csv"
    md_path = out_dir / "table8_efficiency.md"
    df.to_csv(csv_path, index=False)

    headers = list(df.columns)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[h]) for h in headers) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path, df


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Benchmark efficiency: Params, GFLOPs, batch-1 FPS (Table VIII).")
    parser.add_argument("--ultralytics-models", nargs="+", default=["yolov8s", "yolov9s", "yolov10s", "rtdetr-l"])
    parser.add_argument("--include-faster-rcnn", action="store_true", default=True)
    parser.add_argument("--proposed-run-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dry-run", action="store_true", help="Fast verification using 2 warmup + 5 timed iterations.")
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()
    if args.dry_run:
        args.warmup = 2
        args.iterations = 5
        args.ultralytics_models = ["yolov8s", "yolov10s"]
        args.include_faster_rcnn = False
        with __import__("tempfile").TemporaryDirectory(prefix="weld_phase5_eff_") as tmp_dir:
            args.output_dir = Path(tmp_dir)
            csv_path, md_path, df = run_benchmarks(args)
            print("=== PHASE 5 EFFICIENCY DRY-RUN VERIFICATION ===")
            print(df.to_string(index=False))
            print(f"[PASS] Generated {csv_path.name} and {md_path.name}")
        return

    csv_path, md_path, df = run_benchmarks(args)
    print(Path(md_path).read_text(encoding="utf-8"))
    print(f"Saved: {csv_path}, {md_path}")


if __name__ == "__main__":
    main()
