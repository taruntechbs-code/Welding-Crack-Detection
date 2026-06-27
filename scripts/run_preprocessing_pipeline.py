"""Run preprocessing and processed-dataset verification without starting training."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from preprocess_dataset import load_config, preprocess_dataset
from verify_processed_dataset import DEFAULT_EXTENSIONS, verify_processed_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREPROCESS_CONFIG = PROJECT_ROOT / "configs" / "preprocess.yaml"
PROCESSED_DIR = PROJECT_ROOT / "data_processed"
VERIFICATION_CSV = PROJECT_ROOT / "outputs" / "processed_dataset_summary.csv"
EXCLUDED_DIRS = {"yolo_detection"}


def configure_logging() -> None:
    """Configure console logging for the preprocessing pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def print_interpreter_info() -> None:
    """Print the interpreter details needed to debug VS Code terminal issues."""
    virtual_env = os.environ.get("VIRTUAL_ENV", "")
    executable_path = Path(sys.executable).resolve()
    project_venv = (PROJECT_ROOT / ".venv").resolve()
    using_project_venv = project_venv in executable_path.parents
    print(f"Python executable: {sys.executable}")
    print(f"Python version: {sys.version.split()[0]}")
    print(f"VIRTUAL_ENV: {virtual_env or '<not active>'}")
    if using_project_venv and not virtual_env:
        logging.info("Using .venv Python directly, although the shell is not activated.")
    elif not virtual_env:
        logging.warning("No active virtual environment detected.")


def count_processed_class_images(processed_dir: Path, supported_extensions: set[str]) -> int:
    """Count processed class images while ignoring downstream YOLO output folders."""
    if not processed_dir.exists():
        return 0
    return sum(
        1
        for path in processed_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in supported_extensions
        and not any(parent.name in EXCLUDED_DIRS for parent in path.parents)
    )


def main() -> None:
    """Run preprocessing and verification, then fail if no outputs exist."""
    configure_logging()
    print_interpreter_info()

    config = load_config(PREPROCESS_CONFIG)
    image_size = tuple(config["image_size"])
    if len(image_size) != 2:
        raise ValueError("configs/preprocess.yaml image_size must be [width, height].")

    preprocessing_result = preprocess_dataset(config)
    processed_count = int((preprocessing_result["status"] == "processed").sum())
    skipped_count = int((preprocessing_result["status"] == "skipped_exists").sum())
    failed_count = int(preprocessing_result["status"].astype(str).str.startswith("failed").sum())

    verify_processed_dataset(
        input_dir=PROCESSED_DIR,
        output_csv=VERIFICATION_CSV,
        expected_size=(int(image_size[0]), int(image_size[1])),
        supported_extensions=DEFAULT_EXTENSIONS,
        excluded_dirs=EXCLUDED_DIRS,
    )

    final_count = count_processed_class_images(PROCESSED_DIR, DEFAULT_EXTENSIONS)
    if final_count == 0:
        raise RuntimeError("Preprocessing finished but data_processed has no class images.")

    print("Preprocessing pipeline complete.")
    print(f"Processed this run: {processed_count}")
    print(f"Skipped existing: {skipped_count}")
    print(f"Failed: {failed_count}")
    print(f"Class images currently on disk: {final_count}")
    print("YOLO split preparation and training were not started.")


if __name__ == "__main__":
    main()
