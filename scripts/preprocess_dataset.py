"""Preprocess welding images up to RGB conversion."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "preprocess.yaml"


def configure_logging() -> None:
    """Configure console logging for preprocessing runs."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def resolve_project_path(path_value: str | Path) -> Path:
    """Resolve a path relative to the project root when needed."""
    path = Path(path_value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(config_path: Path) -> dict[str, Any]:
    """Load preprocessing YAML config."""
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid config file: {config_path}")
    return config


def load_image(path: Path) -> np.ndarray:
    """Load an image with original channel information preserved."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Unable to read image: {path}")
    return image


def ensure_rgb(image: np.ndarray) -> np.ndarray:
    """Convert grayscale, BGR, BGRA, or RGBA-like arrays into RGB."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    channels = image.shape[2]
    if channels == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2RGB)
    if channels == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if channels == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)

    raise ValueError(f"Unsupported channel count: {channels}")


def to_grayscale(image_rgb: np.ndarray) -> np.ndarray:
    """Convert RGB image to grayscale for preprocessing branches."""
    return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)


def apply_denoise(gray_image: np.ndarray) -> np.ndarray:
    """Apply deterministic smoothing to reduce small image noise."""
    return cv2.GaussianBlur(gray_image, (3, 3), 0)


def apply_contrast_enhancement(gray_image: np.ndarray) -> np.ndarray:
    """Apply CLAHE contrast enhancement to grayscale imagery."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray_image)


def apply_morphology(gray_image: np.ndarray, mode: str) -> np.ndarray:
    """Apply an optional morphology operation to highlight weld structures."""
    normalized_mode = mode.lower()
    if normalized_mode == "none":
        return gray_image

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    operations = {
        "tophat": cv2.MORPH_TOPHAT,
        "opening": cv2.MORPH_OPEN,
        "closing": cv2.MORPH_CLOSE,
    }
    if normalized_mode not in operations:
        raise ValueError(
            f"Unsupported morphology mode '{mode}'. Use one of: none, tophat, opening, closing."
        )
    return cv2.morphologyEx(gray_image, operations[normalized_mode], kernel)


def resize_image(image_rgb: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    """Resize an RGB image to (width, height)."""
    width, height = image_size
    return cv2.resize(image_rgb, (width, height), interpolation=cv2.INTER_AREA)


def save_image(image_rgb: np.ndarray, output_path: Path) -> None:
    """Save an RGB image to disk using Pillow so channel order stays RGB."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image_rgb).save(output_path, quality=95)


def output_path_for(input_path: Path, input_dir: Path, output_dir: Path) -> Path:
    """Create output path preserving class folders exactly below input_dir."""
    relative_path = input_path.relative_to(input_dir)
    if len(relative_path.parts) < 2:
        raise ValueError(f"Expected image inside a class folder, got: {input_path}")
    return output_dir / relative_path.with_suffix(".jpg")


def process_one_image(
    input_path: Path,
    input_dir: Path,
    output_dir: Path,
    image_size: tuple[int, int],
    denoise: bool,
    clahe: bool,
    morphology: str,
    overwrite: bool,
) -> dict[str, object]:
    """Process one image and return a log row."""
    output_path = output_path_for(input_path, input_dir, output_dir)
    relative_path = input_path.relative_to(input_dir)
    if output_path.exists() and not overwrite:
        return {
            "original_path": str(input_path),
            "output_path": str(output_path),
            "class_folder": relative_path.parts[0],
            "status": "skipped_exists",
            "width": None,
            "height": None,
            "channels": None,
        }

    image = load_image(input_path)
    original_height, original_width = image.shape[:2]
    original_channels = 1 if image.ndim == 2 else image.shape[2]
    image_rgb = ensure_rgb(image)
    gray = to_grayscale(image_rgb)

    if denoise:
        gray = apply_denoise(gray)
    if clahe:
        gray = apply_contrast_enhancement(gray)
    gray = apply_morphology(gray, morphology)

    processed_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    processed_rgb = resize_image(processed_rgb, image_size)
    save_image(processed_rgb, output_path)

    height, width = processed_rgb.shape[:2]
    channels = processed_rgb.shape[2]
    return {
        "original_path": str(input_path),
        "output_path": str(output_path),
        "class_folder": relative_path.parts[0],
        "status": "processed",
        "original_width": original_width,
        "original_height": original_height,
        "original_channels": original_channels,
        "width": width,
        "height": height,
        "channels": channels,
    }


def find_supported_images(input_dir: Path, supported_extensions: set[str]) -> list[Path]:
    """Find supported image files under input_dir in deterministic order."""
    return sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in supported_extensions
    )


def preprocess_dataset(config: dict[str, Any]) -> pd.DataFrame:
    """Run preprocessing for all supported images."""
    input_dir = resolve_project_path(config["input_dir"]).resolve()
    output_dir = resolve_project_path(config["output_dir"]).resolve()
    output_csv = PROJECT_ROOT / "outputs" / "preprocessing_log.csv"
    supported_extensions = {extension.lower() for extension in config["supported_extensions"]}
    image_size = tuple(config["image_size"])

    if len(image_size) != 2:
        raise ValueError("image_size must contain exactly two values: [width, height].")
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    images = find_supported_images(input_dir, supported_extensions)
    if not images:
        raise ValueError(
            f"No supported images found in {input_dir}. Check input_dir and supported_extensions."
        )
    logging.info("Found %s supported images in %s", len(images), input_dir)

    rows: list[dict[str, object]] = []
    for image_path in tqdm(images, desc="Preprocessing images"):
        try:
            row = process_one_image(
                input_path=image_path,
                input_dir=input_dir,
                output_dir=output_dir,
                image_size=(int(image_size[0]), int(image_size[1])),
                denoise=bool(config.get("denoise", True)),
                clahe=bool(config.get("clahe", True)),
                morphology=str(config.get("morphology", "none")),
                overwrite=bool(config.get("overwrite", False)),
            )
        except Exception as error:  # noqa: BLE001 - keep processing remaining files.
            row = {
                "original_path": str(image_path),
                "output_path": "",
                "class_folder": "",
                "status": f"failed: {error}",
                "original_width": None,
                "original_height": None,
                "original_channels": None,
                "width": None,
                "height": None,
                "channels": None,
            }
            logging.exception("Failed to process %s", image_path)
        rows.append(row)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    dataframe = pd.DataFrame(rows)
    dataframe.to_csv(output_csv, index=False)
    status_counts = dataframe["status"].value_counts().to_dict() if not dataframe.empty else {}
    class_counts = (
        dataframe[dataframe["status"] == "processed"]["class_folder"].value_counts().to_dict()
        if not dataframe.empty
        else {}
    )
    logging.info("Preprocessing summary: %s", status_counts)
    logging.info("Processed images by class: %s", class_counts)
    logging.info("Preprocessing log saved to %s", output_csv)
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Total supported images: {len(images)}")
    print(f"Status counts: {status_counts}")
    print(f"Processed images by class: {class_counts}")
    print(f"Preprocessing log: {output_csv}")
    return dataframe


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Preprocess welding dataset images.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def main() -> None:
    """Run preprocessing from the command line."""
    configure_logging()
    args = parse_args()
    config = load_config(args.config.resolve())
    preprocess_dataset(config)


if __name__ == "__main__":
    main()
