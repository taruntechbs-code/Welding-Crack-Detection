"""Train an Ultralytics YOLO detection model on Apple silicon."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from pprint import pformat
from typing import Any

import torch
import yaml
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_CONFIG = PROJECT_ROOT / "configs" / "train.yaml"
REQUIRED_TRAIN_KEYS = {"model", "task", "epochs", "imgsz", "batch", "device", "project", "name", "data"}
REQUIRED_DATA_KEYS = {"path", "train", "val", "nc", "names"}


def configure_logging() -> None:
    """Configure console logging for training."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def resolve_project_path(path_value: str | Path) -> Path:
    """Resolve a path relative to the project root."""
    path = Path(path_value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file as a dictionary."""
    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid YAML config: {path}")
    return config


def select_device(requested_device: str) -> str:
    """Return a usable device string for local training."""
    if requested_device == "mps" and not torch.backends.mps.is_available():
        logging.warning("MPS is not available. Falling back to CPU.")
        return "cpu"
    return requested_device


def validate_data_config(data_config_path: Path) -> dict[str, Any]:
    """Validate the Ultralytics data config and dataset folders."""
    data_config = load_yaml(data_config_path)
    missing = REQUIRED_DATA_KEYS - set(data_config)
    if missing:
        raise ValueError(f"Missing required keys in {data_config_path}: {sorted(missing)}")
    if int(data_config["nc"]) != 5:
        raise ValueError("configs/data.yaml must keep nc: 5 for this project.")
    names = {int(index): name for index, name in data_config["names"].items()}
    expected_names = {
        0: "Burn_Through",
        1: "Excess_Penetration",
        2: "Gas_Hole",
        3: "Lack_of_Fusion",
        4: "Metal_Projection",
    }
    if names != expected_names:
        raise ValueError(f"Class mapping mismatch. Expected {expected_names}, got {names}")
    data_config["names"] = names

    dataset_root = resolve_project_path(data_config["path"])
    train_images = dataset_root / data_config["train"]
    val_images = dataset_root / data_config["val"]
    train_labels = dataset_root / "labels" / "train"
    val_labels = dataset_root / "labels" / "val"
    for path in (train_images, val_images, train_labels, val_labels):
        if not path.exists():
            raise FileNotFoundError(f"Required YOLO dataset path does not exist: {path}")
    return data_config


def validate_train_config(train_config: dict[str, Any]) -> dict[str, Any]:
    """Validate and resolve training configuration before training starts."""
    missing = REQUIRED_TRAIN_KEYS - set(train_config)
    if missing:
        raise ValueError(f"Missing required keys in training config: {sorted(missing)}")
    if str(train_config["task"]) != "detect":
        raise ValueError("This project must train in YOLO detection mode: task must be 'detect'.")

    data_config_path = resolve_project_path(train_config["data"]).resolve()
    data_config = validate_data_config(data_config_path)
    device = select_device(str(train_config["device"]))
    project = resolve_project_path(train_config["project"]).resolve()

    resolved = {
        **train_config,
        "data": str(data_config_path),
        "data_config": data_config,
        "device": device,
        "project": str(project),
        "exist_ok": bool(train_config.get("exist_ok", False)),
        "seed": int(train_config.get("seed", 42)),
        "deterministic": bool(train_config.get("deterministic", True)),
    }
    return resolved


def train(config: dict[str, Any]) -> Path:
    """Run YOLO detection training and report output weights."""
    resolved = validate_train_config(config)
    logging.info("Resolved training config:\n%s", pformat(resolved))
    print("Resolved training config:")
    print(pformat(resolved))

    model = YOLO(str(resolved["model"]))
    results = model.train(
        task="detect",
        data=resolved["data"],
        epochs=int(resolved["epochs"]),
        imgsz=int(resolved["imgsz"]),
        batch=int(resolved["batch"]),
        device=resolved["device"],
        project=resolved["project"],
        name=str(resolved["name"]),
        exist_ok=resolved["exist_ok"],
        seed=resolved["seed"],
        deterministic=resolved["deterministic"],
    )

    save_dir = Path(getattr(results, "save_dir", Path(resolved["project"]) / str(resolved["name"])))
    best_pt = save_dir / "weights" / "best.pt"
    last_pt = save_dir / "weights" / "last.pt"
    print(f"Training output directory: {save_dir}")
    print(f"best.pt: {best_pt if best_pt.exists() else 'not found'}")
    print(f"last.pt: {last_pt if last_pt.exists() else 'not found'}")
    return save_dir


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Train YOLO detection for weld defects.")
    parser.add_argument("--config", type=Path, default=DEFAULT_TRAIN_CONFIG)
    return parser.parse_args()


def main() -> None:
    """Run training only when this script is executed directly."""
    configure_logging()
    args = parse_args()
    config = load_yaml(args.config.resolve())
    train(config)


if __name__ == "__main__":
    main()
