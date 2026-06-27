"""Verify that processed welding images are readable RGB outputs."""

from __future__ import annotations

import argparse
import logging
from collections import Counter
from pathlib import Path

import cv2
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data_processed"
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "outputs" / "processed_dataset_summary.csv"
DEFAULT_EXPECTED_SIZE = (640, 640)
DEFAULT_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_EXCLUDED_DIRS = {"yolo_detection"}


def configure_logging() -> None:
    """Configure console logging for verification runs."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def class_name_for(path: Path, input_dir: Path) -> str:
    """Return the first folder below input_dir as the preserved class name."""
    relative = path.relative_to(input_dir)
    return relative.parts[0] if len(relative.parts) > 1 else "__root__"


def verify_image(path: Path, input_dir: Path, expected_size: tuple[int, int]) -> dict[str, object]:
    """Verify one processed image using OpenCV."""
    class_name = class_name_for(path, input_dir)
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        return {
            "path": str(path),
            "class_folder": class_name,
            "status": "unreadable",
            "width": None,
            "height": None,
            "channels": None,
            "expected_shape": False,
            "rgb_compatible": False,
        }

    height, width = image.shape[:2]
    channels = 1 if image.ndim == 2 else image.shape[2]
    expected_width, expected_height = expected_size
    expected_shape = width == expected_width and height == expected_height
    rgb_compatible = channels == 3

    status = "ok" if expected_shape and rgb_compatible else "invalid_shape_or_channels"
    return {
        "path": str(path),
        "class_folder": class_name,
        "status": status,
        "width": width,
        "height": height,
        "channels": channels,
        "expected_shape": expected_shape,
        "rgb_compatible": rgb_compatible,
    }


def verify_processed_dataset(
    input_dir: Path,
    output_csv: Path,
    expected_size: tuple[int, int],
    supported_extensions: set[str],
    excluded_dirs: set[str],
) -> pd.DataFrame:
    """Verify all processed dataset images and save a CSV summary."""
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    image_paths = sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in supported_extensions
        and not any(parent.name in excluded_dirs for parent in path.parents)
    )
    if not image_paths:
        raise ValueError(f"No processed images found in {input_dir}")

    rows = [verify_image(path, input_dir, expected_size) for path in image_paths]
    dataframe = pd.DataFrame(rows)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(output_csv, index=False)

    status_counts = Counter(row["status"] for row in rows)
    class_counts = (
        dataframe[dataframe["status"] == "ok"]["class_folder"].value_counts().sort_index().to_dict()
    )
    logging.info("Verified %s processed images in %s", len(rows), input_dir)
    logging.info("Status counts: %s", dict(status_counts))
    logging.info("Valid processed images by class: %s", class_counts)
    logging.info("CSV summary saved to %s", output_csv)
    print(f"Input directory: {input_dir}")
    print(f"Verified image files: {len(rows)}")
    print(f"Status counts: {dict(status_counts)}")
    print(f"Valid processed images by class: {class_counts}")
    print(f"Verification CSV: {output_csv}")
    return dataframe


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Verify processed welding images.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--width", type=int, default=DEFAULT_EXPECTED_SIZE[0])
    parser.add_argument("--height", type=int, default=DEFAULT_EXPECTED_SIZE[1])
    parser.add_argument("--extensions", nargs="+", default=sorted(DEFAULT_EXTENSIONS))
    parser.add_argument("--exclude-dirs", nargs="+", default=sorted(DEFAULT_EXCLUDED_DIRS))
    return parser.parse_args()


def main() -> None:
    """Run processed dataset verification from the command line."""
    configure_logging()
    args = parse_args()
    supported_extensions = {extension.lower() for extension in args.extensions}
    excluded_dirs = set(args.exclude_dirs)
    verify_processed_dataset(
        input_dir=args.input_dir.resolve(),
        output_csv=args.output_csv.resolve(),
        expected_size=(args.width, args.height),
        supported_extensions=supported_extensions,
        excluded_dirs=excluded_dirs,
    )


if __name__ == "__main__":
    main()
