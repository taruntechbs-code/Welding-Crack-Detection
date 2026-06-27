"""Inspect raw welding image datasets and write a CSV summary."""

from __future__ import annotations

import argparse
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import cv2
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data_raw"
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "outputs" / "dataset_summary.csv"
DEFAULT_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def configure_logging() -> None:
    """Configure console logging for local VS Code terminal usage."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def iter_files(input_dir: Path) -> Iterable[Path]:
    """Yield all files under the input directory in deterministic order."""
    yield from sorted(path for path in input_dir.rglob("*") if path.is_file())


def class_name_for(path: Path, input_dir: Path) -> str:
    """Return the first folder below input_dir as the class name."""
    relative = path.relative_to(input_dir)
    return relative.parts[0] if len(relative.parts) > 1 else "__root__"


def inspect_image(path: Path) -> tuple[str, int | None, int | None, int | None]:
    """Read an image and return status, width, height, and channel count."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        return "corrupted_or_unreadable", None, None, None

    height, width = image.shape[:2]
    channels = 1 if image.ndim == 2 else image.shape[2]
    return "ok", width, height, channels


def inspect_dataset(
    input_dir: Path,
    output_csv: Path,
    supported_extensions: set[str],
) -> pd.DataFrame:
    """Inspect image counts, extensions, unreadable files, and sizes."""
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    rows: list[dict[str, object]] = []
    class_counts: Counter[str] = Counter()
    extension_counts: Counter[str] = Counter()
    size_by_class: dict[str, list[tuple[int, int]]] = defaultdict(list)
    corrupted_files: list[Path] = []

    for path in iter_files(input_dir):
        suffix = path.suffix.lower()
        class_name = class_name_for(path, input_dir)
        extension_counts[suffix or "<none>"] += 1

        if suffix not in supported_extensions:
            rows.append(
                {
                    "path": str(path),
                    "class_name": class_name,
                    "extension": suffix,
                    "status": "unsupported_extension",
                    "width": None,
                    "height": None,
                    "channels": None,
                }
            )
            continue

        status, width, height, channels = inspect_image(path)
        if status == "ok":
            class_counts[class_name] += 1
            if width is not None and height is not None:
                size_by_class[class_name].append((width, height))
        else:
            corrupted_files.append(path)

        rows.append(
            {
                "path": str(path),
                "class_name": class_name,
                "extension": suffix,
                "status": status,
                "width": width,
                "height": height,
                "channels": channels,
            }
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    dataframe = pd.DataFrame(rows)
    dataframe.to_csv(output_csv, index=False)

    logging.info("Class folders and readable image counts:")
    for class_name, count in sorted(class_counts.items()):
        sizes = size_by_class[class_name]
        widths = [width for width, _ in sizes]
        heights = [height for _, height in sizes]
        logging.info(
            "  %s: %s images | width min/median/max=%s/%s/%s | height min/median/max=%s/%s/%s",
            class_name,
            count,
            min(widths),
            int(pd.Series(widths).median()),
            max(widths),
            min(heights),
            int(pd.Series(heights).median()),
            max(heights),
        )

    logging.info("File extensions: %s", dict(sorted(extension_counts.items())))
    logging.info("Corrupted/unreadable files: %s", len(corrupted_files))
    for path in corrupted_files:
        logging.warning("Unreadable: %s", path)
    logging.info("CSV summary saved to %s", output_csv)

    return dataframe


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Inspect raw welding image dataset.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=sorted(DEFAULT_EXTENSIONS),
        help="Supported image extensions.",
    )
    return parser.parse_args()


def main() -> None:
    """Run dataset inspection from the command line."""
    configure_logging()
    args = parse_args()
    supported_extensions = {extension.lower() for extension in args.extensions}
    inspect_dataset(args.input_dir.resolve(), args.output_csv.resolve(), supported_extensions)


if __name__ == "__main__":
    main()
