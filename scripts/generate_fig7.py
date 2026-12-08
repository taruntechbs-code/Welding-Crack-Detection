"""Generate Figure 7 (5-stage preprocessing visual grid) and latency benchmarks.

Produces:
  - outputs/phase2/fig7_preprocessing.png (300 DPI, 5 rows x 3 columns)
  - outputs/phase2/preprocess_timing.json (10 warmup + 100 timed iterations)
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from preprocess_dataset import (  # noqa: E402
    AUG_SUFFIX_RE,
    DEFAULT_CONFIG,
    DEFAULT_STAGE_PARAMS,
    IMAGE_EXTENSIONS,
    load_config,
    load_grayscale_image,
    preprocess_radiograph,
    resolve_project_path,
)


DEFAULT_DATA_DIR = PROJECT_ROOT / "Classwise_Weld_Dataset"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "phase2"

CLASS_SPECS = [
    (0, "BT_3", "Burn_Through"),
    (1, "EP_4", "Excess_Penetration"),
    (2, "GH_6", "Gas_Hole"),
    (3, "LF_5", "Lack_of_Fusion"),
    (4, "MP_2", "Metal_Projection"),
]


def make_class_synthetic_radiograph(class_code: str, height: int = 640, width: int = 640, seed: int = 42) -> np.ndarray:
    """Create a synthetic weld radiograph with class-specific radiographic defect features."""
    rng = np.random.default_rng(seed)
    y_grid = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    x_grid = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]

    # Radiographic base plate + weld bead band
    img = 82.0 + 18.0 * x_grid + 85.0 * np.exp(-((y_grid / 0.16) ** 2))
    yy, xx = np.ogrid[:height, :width]

    if class_code == "BT_3":
        # Burn-through: bright irregular cavity inside weld seam
        mask = ((yy - height * 0.5) / 22.0) ** 2 + ((xx - width * 0.48) / 28.0) ** 2 <= 1.0
        img[mask] += 75.0
    elif class_code == "EP_4":
        # Excess penetration: elongated bright root bead droplets
        for offset in (-60, 0, 65):
            mask = ((yy - height * 0.52) / 14.0) ** 2 + ((xx - (width * 0.5 + offset)) / 24.0) ** 2 <= 1.0
            img[mask] += 55.0
    elif class_code == "GH_6":
        # Gas holes: cluster of small circular bright pores
        for dy, dx, r in [(-18, -45, 7), (12, -10, 6), (-8, 30, 8), (15, 55, 5), (0, 5, 6)]:
            mask = (yy - (height * 0.5 + dy)) ** 2 + (xx - (width * 0.5 + dx)) ** 2 <= r**2
            img[mask] += 70.0
    elif class_code == "LF_5":
        # Lack of fusion: thin linear bright discontinuity along weld toe
        mask = (np.abs(yy - (height * 0.43)) <= 3) & (np.abs(xx - width * 0.5) <= 120)
        img[mask] += 65.0
    elif class_code == "MP_2":
        # Metal projection: scattered small high-intensity spatter outside bead center
        for dy, dx, r in [(-95, -80, 5), (105, -40, 4), (-110, 75, 5), (90, 95, 6), (-70, 20, 4)]:
            mask = (yy - (height * 0.5 + dy)) ** 2 + (xx - (width * 0.5 + dx)) ** 2 <= r**2
            img[mask] += 80.0

    noise = rng.normal(0.0, 5.5, size=(height, width)).astype(np.float32)
    return np.clip(np.round(img + noise), 0, 255).astype(np.uint8)


def find_sample_per_class(data_dir: Path) -> list[tuple[str, str, np.ndarray]]:
    """Select one original radiograph per defect class from data_dir."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    all_originals = sorted(
        p
        for p in data_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and not AUG_SUFFIX_RE.search(p.stem)
    )
    samples: list[tuple[str, str, np.ndarray]] = []
    for cid, code, name in CLASS_SPECS:
        prefix = code.split("_")[0] + "_"
        match = next(
            (
                p
                for p in all_originals
                if code in p.parts or name in p.parts or p.name.startswith(prefix)
            ),
            None,
        )
        if match is None:
            raise FileNotFoundError(f"Could not find an original image for class {cid} ({code}/{name}) in {data_dir}")
        gray, _ = load_grayscale_image(match)
        samples.append((code, name, gray))
    return samples


def render_fig7(
    samples: list[tuple[str, str, np.ndarray]],
    params: dict[str, Any],
    output_path: Path,
) -> None:
    """Render 5x3 Figure 7 comparison grid at 300 DPI."""
    fig, axes = plt.subplots(nrows=5, ncols=3, figsize=(12.0, 16.0), constrained_layout=True)
    col_titles = [
        "Raw Radiograph",
        "5-Stage Output (Stream B)",
        "Absolute Difference Map",
    ]

    for row_idx, (code, name, raw_img) in enumerate(samples):
        res = preprocess_radiograph(raw_img, max_stage=5, params=params)
        stream_b = res["stream_b"]
        assert stream_b is not None
        diff_map = cv2.absdiff(raw_img, stream_b)

        panels = [
            (raw_img, "gray"),
            (stream_b, "gray"),
            (diff_map, "inferno"),
        ]
        for col_idx, (img_arr, cmap) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            ax.imshow(img_arr, cmap=cmap, vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=12, fontweight="bold", pad=8)
            if col_idx == 0:
                ax.set_ylabel(f"{code}\n({name.replace('_', ' ')})", fontsize=10, fontweight="bold", labelpad=8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def benchmark_latency(
    sample_img: np.ndarray,
    params: dict[str, Any],
    warmup: int = 10,
    iterations: int = 100,
) -> dict[str, Any]:
    """Benchmark mean preprocessing latency per image (ms) for Stream A and Stream A+B."""
    def measure(max_stage: int) -> dict[str, float]:
        for _ in range(warmup):
            preprocess_radiograph(sample_img, max_stage=max_stage, params=params)
        times_ms: list[float] = []
        for _ in range(iterations):
            t0 = time.perf_counter()
            preprocess_radiograph(sample_img, max_stage=max_stage, params=params)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        mean_ms = statistics.mean(times_ms)
        sorted_t = sorted(times_ms)
        p95_idx = min(len(sorted_t) - 1, int(0.95 * len(sorted_t)))
        return {
            "mean_ms": round(mean_ms, 3),
            "std_ms": round(statistics.stdev(times_ms), 3),
            "median_ms": round(statistics.median(times_ms), 3),
            "p95_ms": round(sorted_t[p95_idx], 3),
            "min_ms": round(min(times_ms), 3),
            "max_ms": round(max(times_ms), 3),
            "fps_equivalent": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
        }

    return {
        "image_shape": list(sample_img.shape),
        "warmup_iterations": warmup,
        "timed_iterations": iterations,
        "stream_a_stages_1_to_4": measure(max_stage=4),
        "stream_a_plus_b_stages_1_to_5": measure(max_stage=5),
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Generate Figure 7 and preprocessing latency benchmark.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true", help="Use synthetic grayscale weld radiographs.")
    return parser.parse_args()


def main() -> None:
    """Generate Figure 7 and save preprocess_timing.json."""
    args = parse_args()
    config = load_config(resolve_project_path(args.config).resolve())
    params = {key: config.get(key, val) for key, val in DEFAULT_STAGE_PARAMS.items()}
    output_dir = resolve_project_path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        samples = [
            (code, name, make_class_synthetic_radiograph(code, height=640, width=640, seed=100 + cid))
            for cid, code, name in CLASS_SPECS
        ]
        source_mode = "synthetic_dry_run"
    else:
        samples = find_sample_per_class(resolve_project_path(args.data_dir).resolve())
        source_mode = "real_dataset"

    fig_path = output_dir / "fig7_preprocessing.png"
    render_fig7(samples, params=params, output_path=fig_path)

    timing = benchmark_latency(
        samples[0][2],
        params=params,
        warmup=args.warmup,
        iterations=args.iterations,
    )
    timing["source"] = source_mode
    timing_path = output_dir / "preprocess_timing.json"
    timing_path.write_text(json.dumps(timing, indent=2), encoding="utf-8")

    print(f"Figure 7 saved to: {fig_path}")
    print(f"Timing JSON saved to: {timing_path}")
    print(json.dumps(timing, indent=2))


if __name__ == "__main__":
    main()
