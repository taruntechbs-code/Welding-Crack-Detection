"""Run prediction with trained YOLO weights on an image or folder."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_CONFIG = PROJECT_ROOT / "configs" / "train.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "predictions"


def default_weights() -> Path:
    """Return best.pt of the run configured in configs/train.yaml."""
    with DEFAULT_TRAIN_CONFIG.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    project = Path(config.get("project", "outputs/train"))
    project = project if project.is_absolute() else PROJECT_ROOT / project
    return project / str(config.get("name", "weld_detector_m5")) / "weights" / "best.pt"


def select_device(requested_device: str) -> str:
    """Return a usable device string for local prediction."""
    if requested_device == "mps" and not torch.backends.mps.is_available():
        return "cpu"
    return requested_device


def predict(weights: Path, source: Path, output_dir: Path, conf: float, device: str) -> None:
    """Run YOLO prediction and save annotated outputs."""
    if not weights.exists():
        raise FileNotFoundError(f"Trained weights not found: {weights}")
    if not source.exists():
        raise FileNotFoundError(f"Prediction source not found: {source}")

    model = YOLO(str(weights))
    results = model.predict(
        source=str(source),
        conf=conf,
        device=select_device(device),
        project=str(output_dir),
        name="weld_predictions",
        save=True,
        exist_ok=True,
    )
    save_dir = Path(results[0].save_dir) if results else output_dir / "weld_predictions"
    print(f"Predictions saved to: {save_dir}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Run YOLO prediction on an image or folder.")
    parser.add_argument("--source", type=Path, required=True, help="Input image or folder.")
    parser.add_argument("--weights", type=Path, default=None, help="Default: best.pt of the run in train.yaml.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", type=str, default="mps")
    return parser.parse_args()


def main() -> None:
    """Run prediction from the command line."""
    args = parse_args()
    predict(
        weights=(args.weights or default_weights()).resolve(),
        source=args.source.resolve(),
        output_dir=args.output_dir.resolve(),
        conf=args.conf,
        device=args.device,
    )


if __name__ == "__main__":
    main()
