"""Evaluate a trained YOLO detection model and save validation summaries."""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path
from typing import Any

import yaml
import torch
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_CONFIG = PROJECT_ROOT / "configs" / "train.yaml"
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "outputs" / "train_metrics.csv"
# Inference-only: no gradients, so a larger batch than training is fine on MPS.
EVAL_BATCH = 16


def configure_logging() -> None:
    """Configure console logging for evaluation."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def resolve_project_path(path_value: str | Path) -> Path:
    """Resolve a path relative to project root."""
    path = Path(path_value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def default_weights(train_config_path: Path = DEFAULT_TRAIN_CONFIG) -> Path:
    """Return best.pt of the run configured in train.yaml (project/name)."""
    config = load_yaml(train_config_path)
    project = resolve_project_path(config.get("project", "outputs/train"))
    return project / str(config.get("name", "weld_detector_m5")) / "weights" / "best.pt"


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file as a dictionary."""
    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid YAML config: {path}")
    return config


def class_names_from_data_config(data_config_path: Path) -> dict[int, str]:
    """Load class names from configs/data.yaml."""
    data_config = load_yaml(data_config_path)
    names = data_config["names"]
    return {int(index): name for index, name in names.items()}


def select_device(requested_device: str) -> str:
    """Return a usable device string for local evaluation."""
    if requested_device == "mps" and not torch.backends.mps.is_available():
        logging.warning("MPS is not available. Falling back to CPU.")
        return "cpu"
    return requested_device


def values_as_list(value: object) -> list[object]:
    """Convert arrays, tensors, or lists to a plain Python list."""
    if value is None:
        return []
    if hasattr(value, "tolist"):
        converted = value.tolist()
        return converted if isinstance(converted, list) else [converted]
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def extract_scalar_metrics(metrics: Any) -> dict[str, float | str]:
    """Extract scalar metric values from an Ultralytics metrics object."""
    results_dict = getattr(metrics, "results_dict", {}) or {}
    output: dict[str, float | str] = {}
    for key, value in results_dict.items():
        try:
            output[key] = float(value)
        except (TypeError, ValueError):
            output[key] = str(value)
    return output


def write_metrics_csv(metrics: Any, class_names: dict[int, str], output_csv: Path) -> None:
    """Write overall and per-class validation metrics to CSV."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    box = getattr(metrics, "box", None)
    rows: list[dict[str, object]] = []

    overall = {"scope": "overall", "class_id": "", "class_name": "all"}
    overall.update(extract_scalar_metrics(metrics))
    rows.append(overall)

    ap_class_index = values_as_list(getattr(box, "ap_class_index", None)) if box is not None else []
    p_values = values_as_list(getattr(box, "p", None)) if box is not None else []
    r_values = values_as_list(getattr(box, "r", None)) if box is not None else []
    map50_values = values_as_list(getattr(box, "ap50", None)) if box is not None else []
    map_values = values_as_list(getattr(box, "ap", None)) if box is not None else []

    for position, class_id_raw in enumerate(ap_class_index):
        class_id = int(class_id_raw)
        rows.append(
            {
                "scope": "class",
                "class_id": class_id,
                "class_name": class_names.get(class_id, str(class_id)),
                "precision": float(p_values[position]) if position < len(p_values) else "",
                "recall": float(r_values[position]) if position < len(r_values) else "",
                "mAP50": float(map50_values[position]) if position < len(map50_values) else "",
                "mAP50-95": float(map_values[position]) if position < len(map_values) else "",
            }
        )

    fieldnames = sorted({key for row in rows for key in row})
    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(weights: Path, train_config_path: Path, output_csv: Path) -> None:
    """Run Ultralytics validation and save metrics, plots, and CSV summary."""
    train_config = load_yaml(train_config_path)
    data_config_path = resolve_project_path(train_config["data"]).resolve()
    class_names = class_names_from_data_config(data_config_path)
    device = select_device(str(train_config.get("device", "mps")))
    if not weights.exists():
        raise FileNotFoundError(f"Trained weights not found: {weights}")

    model = YOLO(str(weights))
    metrics = model.val(
        task="detect",
        data=str(data_config_path),
        imgsz=int(train_config.get("imgsz", 640)),
        batch=EVAL_BATCH,
        device=device,
        project=str(PROJECT_ROOT / "outputs" / "eval"),
        name=weights.parents[1].name if weights.parent.name == "weights" else weights.stem,
        exist_ok=True,
        plots=True,
        save_json=True,
    )
    write_metrics_csv(metrics, class_names, output_csv)
    print(f"Evaluation run directory: {getattr(metrics, 'save_dir', PROJECT_ROOT / 'outputs' / 'eval')}")
    print(f"Metrics CSV: {output_csv}")
    print("Ultralytics saves plots such as confusion_matrix.png in the evaluation run directory.")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate trained YOLO detection weights.")
    parser.add_argument("--weights", type=Path, default=None, help="Default: best.pt of the run in train.yaml.")
    parser.add_argument("--config", type=Path, default=DEFAULT_TRAIN_CONFIG)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    return parser.parse_args()


def main() -> None:
    """Run evaluation from the command line."""
    configure_logging()
    args = parse_args()
    weights = args.weights or default_weights(args.config.resolve())
    evaluate(weights.resolve(), args.config.resolve(), args.output_csv.resolve())


if __name__ == "__main__":
    main()
