"""Create a YOLO detection train/val dataset from processed images and labels."""

from __future__ import annotations

import argparse
import logging
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "detection_split.yaml"
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "outputs" / "detection_split_summary.csv"
# Augmented copies share a source stem, e.g. BT_3_BT_0001_orig / BT_3_BT_0001_aug4.
AUGMENT_SUFFIX_RE = re.compile(r"_(orig|aug\d+)$", re.IGNORECASE)
YOLO_SUBDIRS = (
    "images/train",
    "images/val",
    "labels/train",
    "labels/val",
)


def configure_logging() -> None:
    """Configure console logging for dataset preparation."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def resolve_project_path(path_value: str | Path) -> Path:
    """Resolve project-relative paths."""
    path = Path(path_value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(config_path: Path) -> dict[str, Any]:
    """Load YOLO detection split config."""
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid config file: {config_path}")
    return config


def reset_output_dir(output_dir: Path, overwrite: bool) -> None:
    """Create or clean the YOLO output directory."""
    if output_dir.exists() and overwrite:
        shutil.rmtree(output_dir)
    for subdir in YOLO_SUBDIRS:
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)


def class_name_for_image(image_path: Path, source_dir: Path) -> str:
    """Return the preserved class folder for a processed image."""
    relative = image_path.relative_to(source_dir)
    if len(relative.parts) < 2:
        raise ValueError(f"Expected image inside a class folder, got: {image_path}")
    return relative.parts[0]


def collect_processed_images(
    source_dir: Path,
    output_dir: Path,
    supported_extensions: set[str],
) -> dict[tuple[str, str], Path]:
    """Collect processed class images, ignoring the YOLO output directory."""
    output_dir = output_dir.resolve()
    images: dict[tuple[str, str], Path] = {}
    for image_path in sorted(source_dir.rglob("*")):
        if not image_path.is_file() or image_path.suffix.lower() not in supported_extensions:
            continue
        if output_dir in image_path.resolve().parents:
            continue
        class_name = class_name_for_image(image_path, source_dir)
        key = (class_name, image_path.stem)
        if key in images:
            raise ValueError(f"Duplicate processed image key found: {key}")
        images[key] = image_path
    return images


def collect_source_labels(source_labels_dir: Path) -> dict[tuple[str, str], Path]:
    """Collect source YOLO labels from class-specific label folders."""
    labels: dict[tuple[str, str], Path] = {}
    for label_path in sorted(source_labels_dir.rglob("*.txt")):
        if not label_path.is_file():
            continue
        if label_path.parent.name == "labels":
            class_name = label_path.parent.parent.name
        else:
            class_name = label_path.parent.name
        key = (class_name, label_path.stem)
        if key in labels:
            raise ValueError(f"Duplicate source label key found: {key}")
        labels[key] = label_path
    return labels


def validate_source_pairs(
    images: dict[tuple[str, str], Path],
    labels: dict[tuple[str, str], Path],
) -> tuple[list[tuple[Path, Path, str]], list[dict[str, object]]]:
    """Validate image-label pairing before creating the split."""
    rows: list[dict[str, object]] = []
    valid_pairs: list[tuple[Path, Path, str]] = []

    image_keys = set(images)
    label_keys = set(labels)
    for key in sorted(image_keys):
        class_name, _ = key
        image_path = images[key]
        label_path = labels.get(key)
        if label_path is None:
            rows.append(
                {
                    "source_image": str(image_path),
                    "source_label": "",
                    "class_folder": class_name,
                    "split": "",
                    "output_image": "",
                    "output_label": "",
                    "status": "missing_label",
                }
            )
            continue
        valid_pairs.append((image_path, label_path, class_name))

    for key in sorted(label_keys - image_keys):
        class_name, _ = key
        rows.append(
            {
                "source_image": "",
                "source_label": str(labels[key]),
                "class_folder": class_name,
                "split": "",
                "output_image": "",
                "output_label": "",
                "status": "missing_image",
            }
        )

    return valid_pairs, rows


def validate_ratios(train_ratio: float, val_ratio: float) -> None:
    """Validate split ratios."""
    if train_ratio <= 0 or val_ratio <= 0:
        raise ValueError("train_ratio and val_ratio must be positive.")
    if round(train_ratio + val_ratio, 6) != 1.0:
        raise ValueError("train_ratio + val_ratio must equal 1.0.")


def copy_or_move_file(source: Path, destination: Path, file_action: str) -> None:
    """Copy or move one file to its destination."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if file_action == "copy":
        shutil.copy2(source, destination)
    elif file_action == "move":
        shutil.move(str(source), str(destination))
    else:
        raise ValueError("file_action must be 'copy' or 'move'.")


def write_pair(
    image_path: Path,
    label_path: Path,
    split: str,
    output_dir: Path,
    file_action: str,
) -> tuple[Path, Path]:
    """Write one image-label pair into YOLO split folders with matching stems."""
    output_image = output_dir / "images" / split / image_path.name
    output_label = output_dir / "labels" / split / f"{image_path.stem}.txt"
    copy_or_move_file(image_path, output_image, file_action)
    copy_or_move_file(label_path, output_label, file_action)
    return output_image, output_label


def source_id_for_image(image_path: Path) -> str:
    """Return the original source ID shared by an image and its augmentations."""
    return AUGMENT_SUFFIX_RE.sub("", image_path.stem)


def split_pairs(
    pairs: list[tuple[Path, Path, str]],
    train_ratio: float,
    random_seed: int,
) -> tuple[list[tuple[Path, Path, str]], list[tuple[Path, Path, str]]]:
    """Create a reproducible, class-stratified, source-grouped train/val split.

    All augmentations of one source image are kept in the same split so the
    validation set never contains near-duplicates of training images.
    """
    groups: dict[str, dict[str, list[tuple[Path, Path, str]]]] = defaultdict(lambda: defaultdict(list))
    for pair in pairs:
        image_path, _, class_name = pair
        groups[class_name][source_id_for_image(image_path)].append(pair)

    rng = random.Random(random_seed)
    train_pairs: list[tuple[Path, Path, str]] = []
    val_pairs: list[tuple[Path, Path, str]] = []
    for class_name in sorted(groups):
        source_ids = sorted(groups[class_name])
        rng.shuffle(source_ids)
        class_total = sum(len(groups[class_name][sid]) for sid in source_ids)
        target_val = round(class_total * (1.0 - train_ratio))
        val_count = 0
        for sid in source_ids:
            members = groups[class_name][sid]
            # Fill validation first until the target image count is reached.
            if val_count < target_val and (
                abs(target_val - (val_count + len(members))) <= abs(target_val - val_count)
            ):
                val_pairs.extend(members)
                val_count += len(members)
            else:
                train_pairs.extend(members)
        logging.info(
            "%s: %d sources, %d images -> train=%d val=%d",
            class_name, len(source_ids), class_total, class_total - val_count, val_count,
        )
    return train_pairs, val_pairs


def print_split_summary(dataframe: pd.DataFrame, output_dir: Path, output_csv: Path) -> None:
    """Print concise counts by class and split."""
    copied = dataframe[dataframe["status"] == "copied"]
    pivot = (
        copied.pivot_table(
            index="class_folder",
            columns="split",
            values="source_image",
            aggfunc="count",
            fill_value=0,
        )
        .sort_index()
        .to_dict()
    )
    status_counts = dataframe["status"].value_counts().to_dict()
    logging.info("Split status counts: %s", status_counts)
    logging.info("Counts by class and split: %s", pivot)
    print(f"YOLO detection dataset: {output_dir}")
    print(f"Split summary CSV: {output_csv}")
    print(f"Status counts: {status_counts}")
    print("Counts by class and split:")
    for class_name in sorted(copied["class_folder"].unique()):
        class_rows = copied[copied["class_folder"] == class_name]
        counts = Counter(class_rows["split"])
        print(f"  {class_name}: train={counts.get('train', 0)}, val={counts.get('val', 0)}")


def prepare_detection_dataset(config: dict[str, Any]) -> pd.DataFrame:
    """Build YOLO images/train, images/val, labels/train, labels/val folders."""
    source_dir = resolve_project_path(config["source_dir"]).resolve()
    source_labels_dir = resolve_project_path(config["source_labels_dir"]).resolve()
    output_dir = resolve_project_path(config["output_dir"]).resolve()
    supported_extensions = {extension.lower() for extension in config["supported_extensions"]}
    train_ratio = float(config.get("train_ratio", 0.8))
    val_ratio = float(config.get("val_ratio", 0.2))
    random_seed = int(config.get("random_seed", 42))
    file_action = str(config.get("file_action", "copy")).lower()
    overwrite = bool(config.get("overwrite_existing_output", False))

    validate_ratios(train_ratio, val_ratio)
    if not source_dir.exists():
        raise FileNotFoundError(f"Processed image source directory does not exist: {source_dir}")
    if not source_labels_dir.exists():
        raise FileNotFoundError(f"Source label directory does not exist: {source_labels_dir}")
    if output_dir.exists() and any(output_dir.rglob("*")) and not overwrite:
        raise FileExistsError(
            f"{output_dir} is not empty. Set overwrite_existing_output: true to rebuild it."
        )

    images = collect_processed_images(source_dir, output_dir, supported_extensions)
    labels = collect_source_labels(source_labels_dir)
    if not images:
        raise ValueError(f"No processed images found under {source_dir}")
    if not labels:
        raise ValueError(f"No YOLO label files found under {source_labels_dir}")

    valid_pairs, rows = validate_source_pairs(images, labels)
    if rows:
        missing_counts = Counter(row["status"] for row in rows)
        raise ValueError(f"Image-label source mismatch found before split: {dict(missing_counts)}")

    reset_output_dir(output_dir, overwrite)
    train_pairs, val_pairs = split_pairs(valid_pairs, train_ratio, random_seed)
    split_items = [("train", pair) for pair in train_pairs] + [("val", pair) for pair in val_pairs]

    for split, (image_path, label_path, class_name) in tqdm(split_items, desc="Preparing YOLO data"):
        output_image, output_label = write_pair(
            image_path=image_path,
            label_path=label_path,
            split=split,
            output_dir=output_dir,
            file_action=file_action,
        )
        rows.append(
            {
                "source_image": str(image_path),
                "source_label": str(label_path),
                "class_folder": class_name,
                "split": split,
                "output_image": str(output_image),
                "output_label": str(output_label),
                "status": "copied" if file_action == "copy" else "moved",
            }
        )

    output_csv = DEFAULT_OUTPUT_CSV
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    dataframe = pd.DataFrame(rows)
    dataframe.to_csv(output_csv, index=False)
    print_split_summary(dataframe, output_dir, output_csv)
    return dataframe


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Prepare YOLO detection train/val folders.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def main() -> None:
    """Run YOLO detection dataset preparation from the command line."""
    configure_logging()
    args = parse_args()
    config = load_config(args.config.resolve())
    prepare_detection_dataset(config)


if __name__ == "__main__":
    main()
