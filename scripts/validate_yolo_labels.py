"""Validate YOLO detection labels before training."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = PROJECT_ROOT / "data_processed" / "yolo_detection"
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "outputs" / "yolo_label_validation.csv"
DEFAULT_MIN_CLASS_ID = 0
DEFAULT_MAX_CLASS_ID = 4
DEFAULT_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def configure_logging() -> None:
    """Configure console logging for label validation."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def split_for_path(path: Path, root_name: str) -> str:
    """Return the split folder name below images/ or labels/."""
    parts = path.parts
    if root_name not in parts:
        return ""
    root_index = parts.index(root_name)
    if len(parts) <= root_index + 1:
        return ""
    return parts[root_index + 1]


def relative_pair_key(path: Path, dataset_dir: Path, root_name: str) -> Path:
    """Return split-relative stem key used to match image and label files."""
    relative = path.relative_to(dataset_dir / root_name)
    return relative.with_suffix("")


def parse_label_line(
    line: str,
    line_number: int,
    min_class_id: int,
    max_class_id: int,
) -> list[str]:
    """Validate one YOLO label line and return error messages."""
    errors: list[str] = []
    values = line.strip().split()
    if len(values) != 5:
        return [f"line {line_number}: expected 5 values, found {len(values)}"]

    class_id_raw = values[0]
    try:
        class_id = int(class_id_raw)
    except ValueError:
        errors.append(f"line {line_number}: class_id is not an integer")
    else:
        if not min_class_id <= class_id <= max_class_id:
            errors.append(
                f"line {line_number}: class_id {class_id} outside [{min_class_id}, {max_class_id}]"
            )

    for index, field_name in enumerate(("x_center", "y_center", "width", "height"), start=1):
        try:
            value = float(values[index])
        except ValueError:
            errors.append(f"line {line_number}: {field_name} is not a float")
            continue
        if not 0.0 <= value <= 1.0:
            errors.append(f"line {line_number}: {field_name} {value} outside [0, 1]")

    return errors


def validate_label_file(label_path: Path, min_class_id: int, max_class_id: int) -> list[str]:
    """Validate all lines in one YOLO label file."""
    errors: list[str] = []
    try:
        lines = label_path.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError as error:
        return [f"unable to read as UTF-8: {error}"]

    if not lines:
        return ["label file is empty"]

    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            errors.append(f"line {line_number}: blank line")
            continue
        errors.extend(parse_label_line(line, line_number, min_class_id, max_class_id))
    return errors


def collect_images(dataset_dir: Path, image_extensions: set[str]) -> dict[Path, Path]:
    """Collect images under data_processed/yolo_detection/images."""
    images_dir = dataset_dir / "images"
    return {
        relative_pair_key(path, dataset_dir, "images"): path
        for path in sorted(images_dir.rglob("*"))
        if path.is_file() and path.suffix.lower() in image_extensions
    }


def collect_labels(dataset_dir: Path) -> dict[Path, Path]:
    """Collect YOLO .txt labels under data_processed/yolo_detection/labels."""
    labels_dir = dataset_dir / "labels"
    return {
        relative_pair_key(path, dataset_dir, "labels"): path
        for path in sorted(labels_dir.rglob("*.txt"))
        if path.is_file()
    }


def validate_yolo_dataset(
    dataset_dir: Path,
    output_csv: Path,
    min_class_id: int,
    max_class_id: int,
    image_extensions: set[str],
) -> pd.DataFrame:
    """Validate YOLO label files and image-label pairs."""
    if not dataset_dir.exists():
        raise FileNotFoundError(f"YOLO dataset directory does not exist: {dataset_dir}")

    images = collect_images(dataset_dir, image_extensions)
    labels = collect_labels(dataset_dir)
    if not images:
        raise ValueError(f"No YOLO images found under {dataset_dir / 'images'}")
    if not labels:
        raise ValueError(f"No YOLO label files found under {dataset_dir / 'labels'}")

    rows: list[dict[str, object]] = []

    for key, label_path in labels.items():
        errors = validate_label_file(label_path, min_class_id, max_class_id)
        matching_image = images.get(key)
        if matching_image is None:
            errors.append("missing matching image")

        rows.append(
            {
                "record_type": "label_file",
                "split": split_for_path(label_path, "labels"),
                "image_path": str(matching_image) if matching_image else "",
                "label_path": str(label_path),
                "status": "valid" if not errors else "invalid",
                "errors": "; ".join(errors),
            }
        )

    for key, image_path in images.items():
        if key in labels:
            continue
        rows.append(
            {
                "record_type": "image_file",
                "split": split_for_path(image_path, "images"),
                "image_path": str(image_path),
                "label_path": "",
                "status": "missing_label",
                "errors": "missing matching label file",
            }
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    dataframe = pd.DataFrame(rows)
    dataframe.to_csv(output_csv, index=False)

    valid_files = int((dataframe["status"] == "valid").sum()) if not dataframe.empty else 0
    invalid_files = int((dataframe["status"] == "invalid").sum()) if not dataframe.empty else 0
    missing_pairs = int(dataframe["status"].isin(["missing_label"]).sum()) if not dataframe.empty else 0
    missing_pairs += sum("missing matching image" in str(errors) for errors in dataframe.get("errors", []))

    logging.info("Images found: %s", len(images))
    logging.info("Labels found: %s", len(labels))
    logging.info("Valid label files: %s", valid_files)
    logging.info("Invalid label files: %s", invalid_files)
    logging.info("Missing image-label pairs: %s", missing_pairs)
    logging.info("CSV validation report saved to %s", output_csv)

    print(f"Images found: {len(images)}")
    print(f"Labels found: {len(labels)}")
    print(f"Valid label files: {valid_files}")
    print(f"Invalid label files: {invalid_files}")
    print(f"Missing image-label pairs: {missing_pairs}")
    print(f"Report: {output_csv}")

    return dataframe


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Validate YOLO detection labels.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--min-class-id", type=int, default=DEFAULT_MIN_CLASS_ID)
    parser.add_argument("--max-class-id", type=int, default=DEFAULT_MAX_CLASS_ID)
    parser.add_argument("--image-extensions", nargs="+", default=sorted(DEFAULT_IMAGE_EXTENSIONS))
    return parser.parse_args()


def main() -> None:
    """Run YOLO label validation from the command line."""
    configure_logging()
    args = parse_args()
    image_extensions = {extension.lower() for extension in args.image_extensions}
    validate_yolo_dataset(
        dataset_dir=args.dataset_dir.resolve(),
        output_csv=args.output_csv.resolve(),
        min_class_id=args.min_class_id,
        max_class_id=args.max_class_id,
        image_extensions=image_extensions,
    )


if __name__ == "__main__":
    main()
