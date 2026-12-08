"""Train an Ultralytics YOLO detection model for weld defect detection.

The defaults in this entrypoint are tuned for Apple Silicon/MPS while keeping
the configuration file as the source of truth for the training workflow.
"""

from __future__ import annotations

import argparse
import logging
import os
import platform
from collections.abc import Mapping, Sequence
from pathlib import Path
from pprint import pformat
from typing import Any

import torch
import yaml
from ultralytics import YOLO

try:
    import ultralytics
except ImportError:  # pragma: no cover - YOLO import above normally guarantees this.
    ultralytics = None  # type: ignore[assignment]


LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_CONFIG = PROJECT_ROOT / "configs" / "train.yaml"
DEFAULT_EPOCHS = 50
# Benchmarked on Apple M5 / 24 GB: batch 8 FP32 is the MPS throughput peak (25 img/s).
DEFAULT_BATCH = 8
# Optional Ultralytics keys forwarded verbatim when present in train.yaml.
PASSTHROUGH_KEYS = (
    "optimizer", "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs",
    "mosaic", "mixup", "fliplr", "flipud", "degrees", "scale", "translate",
    "hsv_h", "hsv_s", "hsv_v", "rect", "fraction", "freeze", "dropout",
)

REQUIRED_TRAIN_KEYS = {"model", "task", "imgsz", "device", "project", "name", "data"}
REQUIRED_DATA_KEYS = {"path", "train", "val", "nc", "names"}
EXPECTED_CLASS_NAMES = {
    0: "Burn_Through",
    1: "Excess_Penetration",
    2: "Gas_Hole",
    3: "Lack_of_Fusion",
    4: "Metal_Projection",
}
SUPPORTED_TASKS = {"detect"}
SUPPORTED_DEVICES = {"auto", "mps", "cpu", "cuda", "cuda:0", "0"}
IMAGE_EXTENSIONS = {".bmp", ".dng", ".jpeg", ".jpg", ".mpo", ".png", ".tif", ".tiff", ".webp"}


def configure_logging(verbose: bool = False) -> None:
    """Configure clean console logging for pre-training validation and setup."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )


def configure_runtime() -> None:
    """Set runtime knobs that keep Apple Silicon input pipelines responsive.

    MPS fallback keeps training alive if a single unsupported Metal op appears.
    Thread pools are bounded, not minimized, so CPU augmentation and MPS command
    submission can stay fed without oversubscribing efficiency cores.
    """
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    cpu_count = os.cpu_count() or 1
    thread_count = max(1, min(8, cpu_count))
    os.environ.setdefault("OMP_NUM_THREADS", str(thread_count))
    os.environ.setdefault("MKL_NUM_THREADS", str(thread_count))
    torch.set_num_threads(thread_count)
    if hasattr(torch, "set_num_interop_threads"):
        torch.set_num_interop_threads(max(1, min(4, cpu_count // 2 or 1)))


def resolve_project_path(path_value: str | Path) -> Path:
    """Resolve a path relative to the repository root."""
    path = Path(path_value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML mapping with actionable errors for missing or malformed files."""
    if not path.exists():
        raise FileNotFoundError(f"YAML config not found: {path}")
    if not path.is_file():
        raise ValueError(f"Expected a YAML file, got a directory: {path}")

    try:
        with path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)
    except yaml.YAMLError as exc:
        raise ValueError(f"Malformed YAML in {path}: {exc}") from exc

    if not isinstance(config, dict):
        raise ValueError(f"YAML config must be a mapping of keys to values: {path}")
    return config


def as_positive_int(value: Any, field_name: str) -> int:
    """Return a positive integer or raise a clear validation error."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a positive integer, got boolean {value!r}.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a positive integer, got {value!r}.") from exc
    if parsed <= 0:
        raise ValueError(f"{field_name} must be greater than 0, got {parsed}.")
    return parsed


def as_non_negative_int(value: Any, field_name: str) -> int:
    """Return a non-negative integer or raise a clear validation error."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a non-negative integer, got boolean {value!r}.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a non-negative integer, got {value!r}.") from exc
    if parsed < 0:
        raise ValueError(f"{field_name} must be 0 or greater, got {parsed}.")
    return parsed


def as_bool(value: Any, field_name: str) -> bool:
    """Return a boolean from common YAML/CLI-style values."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "y", "on"}:
            return True
        if normalized in {"0", "false", "no", "n", "off"}:
            return False
    raise ValueError(f"{field_name} must be a boolean, got {value!r}.")


def normalize_names(raw_names: Any) -> dict[int, str]:
    """Normalize Ultralytics class names from dict or list YAML forms."""
    if isinstance(raw_names, Mapping):
        normalized: dict[int, str] = {}
        for raw_index, raw_name in raw_names.items():
            try:
                index = int(raw_index)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Class index must be an integer, got {raw_index!r}.") from exc
            if not isinstance(raw_name, str) or not raw_name.strip():
                raise ValueError(f"Class name for index {index} must be a non-empty string.")
            normalized[index] = raw_name.strip()
        return normalized

    if isinstance(raw_names, Sequence) and not isinstance(raw_names, (str, bytes)):
        names = {}
        for index, raw_name in enumerate(raw_names):
            if not isinstance(raw_name, str) or not raw_name.strip():
                raise ValueError(f"Class name for index {index} must be a non-empty string.")
            names[index] = raw_name.strip()
        return names

    raise ValueError("data.yaml names must be a mapping or a list of class names.")


def validate_image_directory(path: Path, field_name: str) -> None:
    """Validate that an image split directory exists and contains images."""
    if not path.exists():
        raise FileNotFoundError(f"{field_name} directory does not exist: {path}")
    if not path.is_dir():
        raise ValueError(f"{field_name} must be a directory: {path}")
    if not any(item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS for item in path.iterdir()):
        raise ValueError(f"{field_name} directory contains no supported image files: {path}")


def validate_label_directory(path: Path, field_name: str) -> None:
    """Validate that a YOLO label split directory exists and contains labels."""
    if not path.exists():
        raise FileNotFoundError(f"{field_name} directory does not exist: {path}")
    if not path.is_dir():
        raise ValueError(f"{field_name} must be a directory: {path}")
    if not any(item.is_file() and item.suffix.lower() == ".txt" for item in path.iterdir()):
        raise ValueError(f"{field_name} directory contains no YOLO .txt labels: {path}")


def validate_data_config(data_config_path: Path) -> dict[str, Any]:
    """Validate the Ultralytics data config and required dataset directories."""
    data_config = load_yaml(data_config_path)
    missing = REQUIRED_DATA_KEYS - set(data_config)
    if missing:
        raise ValueError(f"Missing required keys in {data_config_path}: {sorted(missing)}")

    dataset_root = resolve_project_path(data_config["path"]).resolve()
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}")
    if not dataset_root.is_dir():
        raise ValueError(f"Dataset root must be a directory: {dataset_root}")

    nc = as_positive_int(data_config["nc"], "data.nc")
    names = normalize_names(data_config["names"])
    if nc != len(names):
        raise ValueError(f"data.nc is {nc}, but data.names defines {len(names)} classes.")
    if names != EXPECTED_CLASS_NAMES:
        raise ValueError(f"Class mapping mismatch. Expected {EXPECTED_CLASS_NAMES}, got {names}.")

    train_images = dataset_root / str(data_config["train"])
    val_images = dataset_root / str(data_config["val"])
    train_labels = dataset_root / "labels" / "train"
    val_labels = dataset_root / "labels" / "val"

    validate_image_directory(train_images, "Training image")
    validate_image_directory(val_images, "Validation image")
    validate_label_directory(train_labels, "Training label")
    validate_label_directory(val_labels, "Validation label")

    return {
        **data_config,
        "path": str(dataset_root),
        "names": names,
        "nc": nc,
        "resolved_train_images": str(train_images.resolve()),
        "resolved_val_images": str(val_images.resolve()),
        "resolved_train_labels": str(train_labels.resolve()),
        "resolved_val_labels": str(val_labels.resolve()),
    }


def is_ultralytics_model_alias(model_value: str) -> bool:
    """Return True for model names Ultralytics can resolve/download itself."""
    model_name = Path(model_value).name.lower()
    return model_name.startswith(("yolo", "rtdetr")) and model_name.endswith((".pt", ".yaml", ".yml"))


def resolve_model_reference(model_value: Any) -> str:
    """Validate model input while preserving Ultralytics model-name aliases."""
    if not isinstance(model_value, (str, Path)) or not str(model_value).strip():
        raise ValueError("model must be a non-empty path or Ultralytics model name.")

    raw_model = str(model_value).strip()
    model_path = Path(raw_model).expanduser()
    path_like = model_path.is_absolute() or len(model_path.parts) > 1

    if path_like:
        resolved = resolve_project_path(model_path).resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Model file does not exist: {resolved}")
        if not resolved.is_file():
            raise ValueError(f"Model path must point to a file: {resolved}")
        return str(resolved)

    local_candidate = resolve_project_path(model_path).resolve()
    if local_candidate.exists():
        if not local_candidate.is_file():
            raise ValueError(f"Model path must point to a file: {local_candidate}")
        return str(local_candidate)

    if is_ultralytics_model_alias(raw_model):
        return raw_model

    raise FileNotFoundError(
        f"Model file not found: {local_candidate}. Use an existing local file or a valid Ultralytics model alias."
    )


def select_device(requested_device: Any) -> str:
    """Return a usable Ultralytics device string with Apple Silicon fallback."""
    requested = str(requested_device).strip().lower()
    if requested not in SUPPORTED_DEVICES:
        raise ValueError(f"Unsupported device {requested_device!r}. Expected one of {sorted(SUPPORTED_DEVICES)}.")

    mps_built = torch.backends.mps.is_built()
    mps_available = torch.backends.mps.is_available()

    if requested == "auto":
        if mps_built and mps_available:
            return "mps"
        if torch.cuda.is_available():
            return "0"
        LOGGER.warning("No GPU backend detected. Falling back to CPU.")
        return "cpu"

    if requested == "mps":
        if not mps_built:
            LOGGER.warning("This PyTorch build does not include MPS support. Falling back to CPU.")
            return "cpu"
        if not mps_available:
            LOGGER.warning("MPS is not available in this Python session. Falling back to CPU.")
            return "cpu"
        return "mps"

    if requested in {"cuda", "cuda:0", "0"}:
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device {requested!r} was requested, but CUDA is not available.")
        return "0" if requested in {"cuda", "cuda:0"} else requested

    return "cpu"


def default_workers(device: str, configured: Any | None) -> int:
    """Choose DataLoader workers optimized for Apple Silicon."""
    if configured is not None:
        return as_non_negative_int(configured, "workers")

    cpu_count = os.cpu_count() or 1

    if device == "mps":
        # Benchmarked: with cache=ram, workers=0 is fastest on macOS. Worker
        # processes are spawned (not forked) and re-pickle the RAM cache.
        return 0

    return min(8, max(1, cpu_count - 1))


def default_cache(device: str, configured: Any | None) -> str | bool:
    """Choose a cache mode that is friendly to 24 GB unified memory."""
    if configured is not None:
        if isinstance(configured, bool):
            return configured
        if isinstance(configured, str):
            normalized = configured.strip().lower()
            if normalized in {"ram", "disk"}:
                return normalized
            if normalized in {"true", "yes", "1", "on"}:
                return True
            if normalized in {"false", "no", "0", "off"}:
                return False
        raise ValueError("cache must be a boolean or one of: 'ram', 'disk'.")
    return "ram" if device == "mps" else False


def validate_train_config(train_config: dict[str, Any]) -> dict[str, Any]:
    """Validate, resolve, and enrich training configuration before model setup."""
    missing = REQUIRED_TRAIN_KEYS - set(train_config)
    if missing:
        raise ValueError(f"Missing required keys in training config: {sorted(missing)}")

    task = str(train_config["task"]).strip().lower()
    if task not in SUPPORTED_TASKS:
        raise ValueError(f"Unsupported task {train_config['task']!r}. This project supports only 'detect'.")

    epochs = as_positive_int(train_config.get("epochs", DEFAULT_EPOCHS), "epochs")
    imgsz = as_positive_int(train_config["imgsz"], "imgsz")
    batch = as_positive_int(train_config.get("batch", DEFAULT_BATCH), "batch")
    if imgsz % 32 != 0:
        raise ValueError(f"imgsz should be divisible by 32 for YOLO models, got {imgsz}.")

    data_config_path = resolve_project_path(train_config["data"]).resolve()
    data_config = validate_data_config(data_config_path)

    project = resolve_project_path(train_config["project"]).resolve()
    if project.exists() and not project.is_dir():
        raise ValueError(f"project must be a directory path, got an existing file: {project}")
    project.parent.mkdir(parents=True, exist_ok=True)

    device = select_device(train_config["device"])
    deterministic = as_bool(train_config.get("deterministic", False), "deterministic")
    workers = default_workers(device, train_config.get("workers"))
    cache = default_cache(device, train_config.get("cache"))
    amp = as_bool(train_config.get("amp", device != "mps"), "amp")
    if amp and device == "mps":
        LOGGER.warning("AMP is ~20%% slower than FP32 on MPS (benchmarked). Forcing amp=False.")
        amp = False
    if deterministic and device == "mps":
        LOGGER.warning("deterministic=True roughly halves MPS throughput (25 -> 14 img/s).")
    passthrough = {key: train_config[key] for key in PASSTHROUGH_KEYS if key in train_config}

    return {
        **train_config,
        "model": resolve_model_reference(train_config["model"]),
        "task": task,
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "data": str(data_config_path),
        "data_config": data_config,
        "device": device,
        "project": str(project),
        "name": str(train_config["name"]).strip(),
        "exist_ok": as_bool(train_config.get("exist_ok", False), "exist_ok"),
        "seed": int(train_config.get("seed", 42)),
        "deterministic": deterministic,
        "workers": workers,
        "cache": cache,
        "amp": amp,
        "save": as_bool(train_config.get("save", True), "save"),
        "save_period": int(train_config.get("save_period", -1)),
        "plots": as_bool(train_config.get("plots", True), "plots"),
        "verbose": as_bool(train_config.get("verbose", True), "verbose"),
        "val": as_bool(train_config.get("val", True), "val"),
        "patience": int(train_config.get("patience", 50)),
        "close_mosaic": int(train_config.get("close_mosaic", 10)),
        "cos_lr": as_bool(train_config.get("cos_lr", True), "cos_lr"),
        "passthrough": passthrough,
    }


def log_environment(resolved: dict[str, Any]) -> None:
    """Log runtime, device, path, and training parameters."""
    ultralytics_version = getattr(ultralytics, "__version__", "unknown") if ultralytics else "unknown"
    env_info = {
        "python": platform.python_version(),
        "macos": platform.mac_ver()[0] or "unknown",
        "platform": platform.platform(),
        "pytorch": torch.__version__,
        "ultralytics": ultralytics_version,
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
        "cuda_available": torch.cuda.is_available(),
        "selected_device": resolved["device"],
        "torch_threads": torch.get_num_threads(),
        "mps_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "unset"),
    }
    train_info = {
        "model": resolved["model"],
        "data": resolved["data"],
        "dataset_root": resolved["data_config"]["path"],
        "train_images": resolved["data_config"]["resolved_train_images"],
        "val_images": resolved["data_config"]["resolved_val_images"],
        "project": resolved["project"],
        "name": resolved["name"],
        "epochs": resolved["epochs"],
        "imgsz": resolved["imgsz"],
        "batch": resolved["batch"],
        "workers": resolved["workers"],
        "cache": resolved["cache"],
        "amp": resolved["amp"],
        "deterministic": resolved["deterministic"],
        "save": resolved["save"],
        "save_period": resolved["save_period"],
        "plots": resolved["plots"],
        "val": resolved["val"],
        "patience": resolved["patience"],
        "close_mosaic": resolved["close_mosaic"],
        "cos_lr": resolved["cos_lr"],
        **resolved["passthrough"],
    }
    LOGGER.info("Runtime environment:\n%s", pformat(env_info, sort_dicts=False))
    LOGGER.info("Resolved training configuration:\n%s", pformat(train_info, sort_dicts=False))


def build_train_args(resolved: dict[str, Any]) -> dict[str, Any]:
    """Build Ultralytics-compatible training arguments."""
    return {
        "task": "detect",
        "data": resolved["data"],
        "epochs": resolved["epochs"],
        "imgsz": resolved["imgsz"],
        "batch": resolved["batch"],
        "device": resolved["device"],
        "project": resolved["project"],
        "name": resolved["name"],
        "exist_ok": resolved["exist_ok"],
        "seed": resolved["seed"],
        "deterministic": resolved["deterministic"],
        "workers": resolved["workers"],
        "cache": resolved["cache"],
        "amp": resolved["amp"],
        "save": resolved["save"],
        "save_period": resolved["save_period"],
        "plots": resolved["plots"],
        "verbose": resolved["verbose"],
        "val": resolved["val"],
        "patience": resolved["patience"],
        "close_mosaic": resolved["close_mosaic"],
        "cos_lr": resolved["cos_lr"],
        **resolved["passthrough"],
    }


def train(config: dict[str, Any]) -> Path:
    """Create a YOLO model, start training, and report output weight paths."""
    resolved = validate_train_config(config)
    log_environment(resolved)

    model = YOLO(resolved["model"])
    train_args = build_train_args(resolved)
    LOGGER.info("Ultralytics train arguments:\n%s", pformat(train_args, sort_dicts=False))

    results = model.train(**train_args)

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
    parser.add_argument("--config", type=Path, default=DEFAULT_TRAIN_CONFIG, help="Path to training YAML config.")
    parser.add_argument("--epochs", type=int, help="Override epochs from the config.")
    parser.add_argument("--batch", type=int, help="Override batch size from the config.")
    parser.add_argument("--imgsz", type=int, help="Override image size (e.g. 512 for ~7%% faster epochs).")
    parser.add_argument("--name", type=str, help="Override the run name.")
    return parser.parse_args()


def main() -> None:
    """Run training only when this script is executed directly."""
    args = parse_args()
    configure_logging()
    configure_runtime()
    config = load_yaml(args.config.resolve())
    for key in ("epochs", "batch", "imgsz", "name"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if "verbose" in config:
        configure_logging(as_bool(config["verbose"], "verbose"))
    train(config)


if __name__ == "__main__":
    main()
