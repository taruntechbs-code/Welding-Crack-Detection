"""Phase 1: Data Hygiene, Label Audit & Leakage-Free Stratified Splits.

Audits raw YOLO detection radiographs, strips offline augmented copies (_augN),
deduplicates exact MD5 duplicates across all class folders combined, computes
Table I / Table II statistics and bounding-box area diagnostics, and generates:
  1. Primary 5-fold multi-label stratified CV splits (80% train_val [85/15] / 20% test).
  2. Secondary fixed 70/15/15 multi-label stratified split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold, MultilabelStratifiedShuffleSplit
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "Classwise_Weld_Dataset"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "phase1"
DEFAULT_CLEAN_LABELS_DIR = PROJECT_ROOT / "data_processed" / "labels_clean"
DEFAULT_DATA_YAML = PROJECT_ROOT / "configs" / "data.yaml"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
AUG_SUFFIX_RE = re.compile(r"_aug\d+$", re.IGNORECASE)
BORDER_BOX_MIN_W = 0.95
BORDER_BOX_MIN_H = 0.95

CLASS_CODES = {
    0: "BT_3",
    1: "EP_4",
    2: "GH_6",
    3: "LF_5",
    4: "MP_2",
}

BASE_CLASS_NAMES = {
    0: "Burn_Through",
    1: "Excess_Penetration",
    2: "Gas_Hole",
    3: "Lack_of_Fusion",
}

AREA_FLAG_THRESHOLD_PCT = 40.0


@dataclass(frozen=True)
class BoundingBox:
    """Normalized YOLO bounding box."""

    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float

    @property
    def area_pct(self) -> float:
        return self.width * self.height * 100.0


@dataclass(frozen=True)
class ImageRecord:
    """Deduplicated original radiograph paired with parsed YOLO labels."""

    rel_image: str
    rel_label: str
    class_folder: str
    md5: str
    width_px: int
    height_px: int
    boxes: tuple[BoundingBox, ...]

    @property
    def class_vector(self) -> list[int]:
        present = {box.class_id for box in self.boxes}
        return [1 if cid in present else 0 for cid in range(5)]

    @property
    def unique_classes(self) -> list[int]:
        return sorted({box.class_id for box in self.boxes})


def build_class_names(mp_name: str) -> dict[int, str]:
    """Return standardized 0..4 class name mapping."""
    return {**BASE_CLASS_NAMES, 4: mp_name}


def resolve_project_path(path_value: Path) -> Path:
    """Resolve path relative to repository root if not absolute."""
    return path_value if path_value.is_absolute() else PROJECT_ROOT / path_value


def compute_md5(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute MD5 hex digest of a file."""
    digest = hashlib.md5()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def find_matching_label(image_path: Path) -> Path | None:
    """Locate the YOLO .txt label file corresponding to an image."""
    candidates = [
        image_path.with_suffix(".txt"),
        image_path.parent / "labels" / f"{image_path.stem}.txt",
        image_path.parent.parent / "labels" / f"{image_path.stem}.txt",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def parse_yolo_label_file(label_path: Path) -> tuple[BoundingBox, ...]:
    """Parse and validate all bounding boxes in a YOLO .txt label file."""
    lines = [line.strip() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    boxes: list[BoundingBox] = []
    for line_no, line in enumerate(lines, start=1):
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{label_path}:{line_no} expected 5 columns, got {len(parts)}")
        class_id = int(parts[0])
        if class_id not in CLASS_CODES:
            raise ValueError(
                f"{label_path}:{line_no} invalid class_id={class_id} (expected 0..4)"
            )
        xc, yc, w, h = (float(val) for val in parts[1:])
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            raise ValueError(f"{label_path}:{line_no} box coordinates out of valid range: {parts[1:]}")
        boxes.append(BoundingBox(class_id=class_id, x_center=xc, y_center=yc, width=w, height=h))
    return tuple(boxes)


def discover_and_deduplicate(
    data_dir: Path,
) -> tuple[list[ImageRecord], dict[str, Any]]:
    """Strip _augN files, pair labels, and deduplicate exact MD5 matches across all folders."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    all_images = sorted(
        p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not all_images:
        raise ValueError(f"No supported images found under {data_dir}")

    aug_stripped: list[str] = []
    missing_labels: list[str] = []
    empty_labels: list[str] = []
    md5_groups: dict[str, list[ImageRecord]] = defaultdict(list)

    for image_path in all_images:
        rel_img = image_path.relative_to(data_dir).as_posix()
        if AUG_SUFFIX_RE.search(image_path.stem):
            aug_stripped.append(rel_img)
            continue

        label_path = find_matching_label(image_path)
        if label_path is None:
            missing_labels.append(rel_img)
            continue

        boxes = parse_yolo_label_file(label_path)
        if not boxes:
            empty_labels.append(rel_img)
            continue

        with Image.open(image_path) as img:
            width_px, height_px = img.size

        rel_lbl = label_path.relative_to(data_dir).as_posix()
        class_folder = image_path.relative_to(data_dir).parts[0] if len(image_path.relative_to(data_dir).parts) > 1 else "__root__"
        md5 = compute_md5(image_path)
        md5_groups[md5].append(
            ImageRecord(
                rel_image=rel_img,
                rel_label=rel_lbl,
                class_folder=class_folder,
                md5=md5,
                width_px=width_px,
                height_px=height_px,
                boxes=boxes,
            )
        )

    unique_records: list[ImageRecord] = []
    duplicates_removed: list[dict[str, Any]] = []

    for md5, group in sorted(md5_groups.items(), key=lambda item: item[1][0].rel_image):
        group_sorted = sorted(group, key=lambda rec: rec.rel_image)
        kept = group_sorted[0]
        unique_records.append(kept)
        for dup in group_sorted[1:]:
            duplicates_removed.append(
                {
                    "md5": md5,
                    "kept_image": kept.rel_image,
                    "kept_label": kept.rel_label,
                    "kept_class_folder": kept.class_folder,
                    "removed_image": dup.rel_image,
                    "removed_label": dup.rel_label,
                    "removed_class_folder": dup.class_folder,
                    "cross_folder_duplicate": kept.class_folder != dup.class_folder,
                    "labels_identical": kept.boxes == dup.boxes,
                }
            )

    if not unique_records:
        raise ValueError("No labeled original images remain after stripping _augN and deduplication.")

    dedup_report = {
        "total_images_scanned": len(all_images),
        "aug_files_stripped_count": len(aug_stripped),
        "missing_label_count": len(missing_labels),
        "empty_label_count": len(empty_labels),
        "duplicate_groups_count": sum(1 for g in md5_groups.values() if len(g) > 1),
        "duplicates_removed_count": len(duplicates_removed),
        "unique_originals_retained": len(unique_records),
        "missing_labels": missing_labels,
        "empty_labels": empty_labels,
        "duplicates_removed": duplicates_removed,
    }
    return unique_records, dedup_report


def compute_table1_stats(
    records: list[ImageRecord],
    class_names: dict[int, str],
) -> pd.DataFrame:
    """Compute Table I: per-class image/instance/multi-defect counts and bbox area metrics."""
    rows: list[dict[str, Any]] = []

    def summarize_boxes(boxes: list[BoundingBox]) -> dict[str, Any]:
        widths = np.array([b.width * 100.0 for b in boxes], dtype=float)
        heights = np.array([b.height * 100.0 for b in boxes], dtype=float)
        areas = np.array([b.area_pct for b in boxes], dtype=float)
        median_area = float(np.median(areas)) if len(areas) else 0.0
        return {
            "mean_width_pct": round(float(np.mean(widths)), 2) if len(widths) else 0.0,
            "median_width_pct": round(float(np.median(widths)), 2) if len(widths) else 0.0,
            "mean_height_pct": round(float(np.mean(heights)), 2) if len(heights) else 0.0,
            "median_height_pct": round(float(np.median(heights)), 2) if len(heights) else 0.0,
            "mean_area_pct": round(float(np.mean(areas)), 2) if len(areas) else 0.0,
            "median_area_pct": round(median_area, 2),
            "max_area_pct": round(float(np.max(areas)), 2) if len(areas) else 0.0,
            "boxes_gt_40pct_area": int(np.sum(areas > AREA_FLAG_THRESHOLD_PCT)),
            "flag_median_area_gt_40pct": bool(median_area > AREA_FLAG_THRESHOLD_PCT),
        }

    for cid in range(5):
        imgs_with_class = [rec for rec in records if cid in rec.unique_classes]
        class_boxes = [box for rec in records for box in rec.boxes if box.class_id == cid]
        multi_box_imgs = sum(1 for rec in imgs_with_class if len(rec.boxes) > 1)
        multi_class_imgs = sum(1 for rec in imgs_with_class if len(rec.unique_classes) > 1)
        rows.append(
            {
                "class_id": cid,
                "raw_code": CLASS_CODES[cid],
                "class_name": class_names[cid],
                "image_count": len(imgs_with_class),
                "instance_count": len(class_boxes),
                "multi_defect_image_count": multi_box_imgs,
                "multi_class_image_count": multi_class_imgs,
                **summarize_boxes(class_boxes),
            }
        )

    all_boxes = [box for rec in records for box in rec.boxes]
    rows.append(
        {
            "class_id": "ALL",
            "raw_code": "ALL",
            "class_name": "Total_Unique_Originals",
            "image_count": len(records),
            "instance_count": len(all_boxes),
            "multi_defect_image_count": sum(1 for rec in records if len(rec.boxes) > 1),
            "multi_class_image_count": sum(1 for rec in records if len(rec.unique_classes) > 1),
            **summarize_boxes(all_boxes),
        }
    )
    return pd.DataFrame(rows)


def record_to_dict(rec: ImageRecord) -> dict[str, Any]:
    """Serialize an ImageRecord for JSON split manifests."""
    return {
        "image": rec.rel_image,
        "label": rec.rel_label,
        "md5": rec.md5,
        "width_px": rec.width_px,
        "height_px": rec.height_px,
        "classes": rec.unique_classes,
        "num_boxes": len(rec.boxes),
    }


def verify_split_hygiene(
    splits: dict[str, list[ImageRecord]],
    split_label: str,
) -> None:
    """Assert zero _aug files and zero MD5/path overlaps between train, val, and test."""
    split_names = list(splits.keys())
    for name, recs in splits.items():
        for rec in recs:
            stem = Path(rec.rel_image).stem
            if AUG_SUFFIX_RE.search(stem):
                raise AssertionError(f"[{split_label}] Augmented file found in {name}: {rec.rel_image}")

    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a_name, b_name = split_names[i], split_names[j]
            a_md5 = {r.md5 for r in splits[a_name]}
            b_md5 = {r.md5 for r in splits[b_name]}
            overlap_md5 = a_md5 & b_md5
            if overlap_md5:
                raise AssertionError(
                    f"[{split_label}] MD5 leakage between {a_name} and {b_name}: {len(overlap_md5)} hashes"
                )
            a_paths = {r.rel_image for r in splits[a_name]}
            b_paths = {r.rel_image for r in splits[b_name]}
            if a_paths & b_paths:
                raise AssertionError(f"[{split_label}] Path overlap between {a_name} and {b_name}")


def generate_5fold_cv(
    records: list[ImageRecord],
    seed: int,
) -> dict[str, Any]:
    """Generate 5-fold multi-label stratified CV splits (20% test, remaining 80% -> 85/15 train/val)."""
    n = len(records)
    indices = np.arange(n)
    y_mat = np.array([rec.class_vector for rec in records], dtype=int)

    outer_cv = MultilabelStratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    folds: list[dict[str, Any]] = []
    tested_indices: list[int] = []

    for fold_idx, (train_val_pos, test_pos) in enumerate(outer_cv.split(indices, y_mat)):
        inner_split = MultilabelStratifiedShuffleSplit(
            n_splits=1, test_size=0.15, random_state=seed + fold_idx
        )
        rel_train_pos, rel_val_pos = next(inner_split.split(train_val_pos, y_mat[train_val_pos]))
        train_idx = train_val_pos[rel_train_pos]
        val_idx = train_val_pos[rel_val_pos]

        train_recs = [records[i] for i in sorted(train_idx)]
        val_recs = [records[i] for i in sorted(val_idx)]
        test_recs = [records[i] for i in sorted(test_pos)]

        verify_split_hygiene({"train": train_recs, "val": val_recs, "test": test_recs}, f"fold_{fold_idx}")
        tested_indices.extend(test_pos.tolist())

        folds.append(
            {
                "fold": fold_idx,
                "counts": {"train": len(train_recs), "val": len(val_recs), "test": len(test_recs)},
                "train": [record_to_dict(r) for r in train_recs],
                "val": [record_to_dict(r) for r in val_recs],
                "test": [record_to_dict(r) for r in test_recs],
            }
        )

    if len(tested_indices) != n or set(tested_indices) != set(range(n)):
        raise AssertionError("5-fold CV failed test coverage check: not every original is tested once.")

    return {
        "scheme": "5-fold MultilabelStratifiedKFold (outer 80/20, inner 85/15)",
        "random_state": seed,
        "total_unique_originals": n,
        "folds": folds,
    }


def generate_fixed_70_15_15(
    records: list[ImageRecord],
    seed: int,
) -> tuple[dict[str, Any], dict[str, list[ImageRecord]]]:
    """Generate secondary multi-label stratified 70/15/15 split."""
    n = len(records)
    indices = np.arange(n)
    y_mat = np.array([rec.class_vector for rec in records], dtype=int)

    split1 = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_pos, temp_pos = next(split1.split(indices, y_mat))

    split2 = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    rel_val_pos, rel_test_pos = next(split2.split(temp_pos, y_mat[temp_pos]))
    val_pos = temp_pos[rel_val_pos]
    test_pos = temp_pos[rel_test_pos]

    splits = {
        "train": [records[i] for i in sorted(train_pos)],
        "val": [records[i] for i in sorted(val_pos)],
        "test": [records[i] for i in sorted(test_pos)],
    }
    verify_split_hygiene(splits, "split_70_15_15")

    payload = {
        "scheme": "70/15/15 MultilabelStratifiedShuffleSplit",
        "random_state": seed,
        "total_unique_originals": n,
        "counts": {k: len(v) for k, v in splits.items()},
        "train": [record_to_dict(r) for r in splits["train"]],
        "val": [record_to_dict(r) for r in splits["val"]],
        "test": [record_to_dict(r) for r in splits["test"]],
    }
    return payload, splits


def compute_table2_stats(
    splits: dict[str, list[ImageRecord]],
    class_names: dict[int, str],
) -> pd.DataFrame:
    """Compute Table II: per-class image and instance counts across train/val/test."""
    rows: list[dict[str, Any]] = []
    for cid in range(5):
        row: dict[str, Any] = {
            "class_id": cid,
            "raw_code": CLASS_CODES[cid],
            "class_name": class_names[cid],
        }
        tot_img = 0
        tot_inst = 0
        for split_name in ("train", "val", "test"):
            recs = splits[split_name]
            imgs = sum(1 for r in recs if cid in r.unique_classes)
            insts = sum(1 for r in recs for b in r.boxes if b.class_id == cid)
            row[f"{split_name}_images"] = imgs
            row[f"{split_name}_instances"] = insts
            tot_img += imgs
            tot_inst += insts
        row["total_images_with_class"] = tot_img
        row["total_instances"] = tot_inst
        rows.append(row)

    total_row: dict[str, Any] = {
        "class_id": "ALL",
        "raw_code": "ALL",
        "class_name": "Total_Unique_Images",
    }
    for split_name in ("train", "val", "test"):
        recs = splits[split_name]
        total_row[f"{split_name}_images"] = len(recs)
        total_row[f"{split_name}_instances"] = sum(len(r.boxes) for r in recs)
    total_row["total_images_with_class"] = sum(len(splits[s]) for s in ("train", "val", "test"))
    total_row["total_instances"] = sum(len(r.boxes) for s in ("train", "val", "test") for r in splits[s])
    rows.append(total_row)
    return pd.DataFrame(rows)


def update_data_yaml(data_yaml_path: Path, class_names: dict[int, str]) -> None:
    """Write standardized configs/data.yaml with class IDs 0..4 and train/val/test paths."""
    existing: dict[str, Any] = {}
    if data_yaml_path.exists():
        loaded = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            existing = loaded

    dataset_path = existing.get("path", "data_processed/yolo_detection")
    lines = [
        f"path: {dataset_path}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "nc: 5",
        "",
        "# Standardized class IDs 0..4 mapped from raw dataset codes (BT_3, EP_4, GH_6, LF_5, MP_2)",
        "names:",
    ]
    for cid in range(5):
        lines.append(f"  {cid}: {class_names[cid]}  # {CLASS_CODES[cid]}")
    data_yaml_path.parent.mkdir(parents=True, exist_ok=True)
    data_yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_synthetic_dataset(root: Path) -> None:
    """Create a synthetic dataset with _augN copies, cross-folder MD5 duplicates, and multi-defect labels."""
    rng = np.random.default_rng(42)
    class_dirs = list(CLASS_CODES.values())
    for cname in class_dirs:
        (root / cname).mkdir(parents=True, exist_ok=True)

    def write_sample(folder: str, stem: str, img_bytes: bytes, boxes: list[tuple[int, float, float, float, float]]) -> None:
        img_path = root / folder / f"{stem}.jpg"
        lbl_path = root / folder / f"{stem}.txt"
        img_path.write_bytes(img_bytes)
        lbl_lines = [f"{cid} {xc:.4f} {yc:.4f} {w:.4f} {h:.4f}" for cid, xc, yc, w, h in boxes]
        lbl_path.write_text("\n".join(lbl_lines) + "\n", encoding="utf-8")

    def make_png_bytes(seed_val: int) -> bytes:
        arr = np.full((64, 64, 3), fill_value=(seed_val * 17) % 255, dtype=np.uint8)
        arr[seed_val % 32 : (seed_val % 32) + 8, :] = (seed_val * 53) % 255
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        Image.fromarray(arr).save(tmp_path)
        data = tmp_path.read_bytes()
        tmp_path.unlink()
        return data

    img_idx = 0
    for cid, folder in enumerate(class_dirs):
        for k in range(12):
            img_idx += 1
            raw_bytes = make_png_bytes(img_idx)
            boxes = [(cid, 0.5, 0.5, float(rng.uniform(0.08, 0.25)), float(rng.uniform(0.08, 0.25)))]
            if k % 3 == 0:
                other_cid = (cid + 1) % 5
                boxes.append((other_cid, 0.25, 0.25, 0.12, 0.10))
            stem = f"{folder}_{folder[:2]}_{k:04d}_orig"
            write_sample(folder, stem, raw_bytes, boxes)
            # Offline augmented siblings that must be stripped before splitting
            write_sample(folder, f"{folder}_{folder[:2]}_{k:04d}_aug1", make_png_bytes(img_idx + 1000), boxes)
            write_sample(folder, f"{folder}_{folder[:2]}_{k:04d}_aug2", make_png_bytes(img_idx + 2000), boxes)

    # Inject 3 exact cross-folder MD5 duplicates and 2 same-folder MD5 duplicates
    first_orig = next((root / "BT_3").glob("*_orig.jpg"))
    dup_bytes = first_orig.read_bytes()
    dup_boxes = [(0, 0.5, 0.5, 0.15, 0.15)]
    write_sample("LF_5", "LF_5_DUP_CROSS_orig", dup_bytes, dup_boxes)
    write_sample("MP_2", "MP_2_DUP_CROSS_orig", dup_bytes, dup_boxes)
    write_sample("BT_3", "BT_3_DUP_SAME_orig", dup_bytes, dup_boxes)


def is_border_artifact_box(box: BoundingBox) -> bool:
    """Return True for whole-image frame boxes covering >95% width and >95% height."""
    return box.width > BORDER_BOX_MIN_W and box.height > BORDER_BOX_MIN_H


def strip_border_artifacts_and_write_clean_labels(
    records: list[ImageRecord],
    clean_labels_dir: Path,
) -> tuple[list[ImageRecord], dict[str, Any]]:
    """Strip whole-image border boxes (w>0.95 & h>0.95) and write cleaned .txt files without touching raw labels."""
    if clean_labels_dir.exists():
        # Remove stale .txt files from prior runs inside clean_labels_dir only
        for old_txt in clean_labels_dir.rglob("*.txt"):
            old_txt.unlink()

    cleaned_records: list[ImageRecord] = []
    excluded_records: list[dict[str, Any]] = []
    excluded_per_class: dict[str, int] = defaultdict(int)
    border_boxes_stripped = 0
    wide_weld_band_boxes = 0
    localized_defect_boxes = 0

    for rec in records:
        kept_boxes = tuple(b for b in rec.boxes if not is_border_artifact_box(b))
        stripped_boxes = [b for b in rec.boxes if is_border_artifact_box(b)]
        border_boxes_stripped += len(stripped_boxes)

        if not kept_boxes:
            excluded_per_class[rec.class_folder] += 1
            excluded_records.append(
                {
                    "image": rec.rel_image,
                    "label": rec.rel_label,
                    "class_folder": rec.class_folder,
                    "md5": rec.md5,
                    "stripped_boxes": [
                        {
                            "class_id": b.class_id,
                            "xc": round(b.x_center, 6),
                            "yc": round(b.y_center, 6),
                            "w": round(b.width, 6),
                            "h": round(b.height, 6),
                        }
                        for b in stripped_boxes
                    ],
                }
            )
            continue

        out_lbl = clean_labels_dir / rec.rel_label
        out_lbl.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"{b.class_id} {b.x_center:.10f} {b.y_center:.10f} {b.width:.10f} {b.height:.10f}"
            for b in kept_boxes
        ]
        out_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")

        for b in kept_boxes:
            if b.width > 0.90 and b.height <= 0.95:
                wide_weld_band_boxes += 1
            else:
                localized_defect_boxes += 1

        cleaned_records.append(
            ImageRecord(
                rel_image=rec.rel_image,
                rel_label=rec.rel_label,
                class_folder=rec.class_folder,
                md5=rec.md5,
                width_px=rec.width_px,
                height_px=rec.height_px,
                boxes=kept_boxes,
            )
        )

    report = {
        "rule": f"Strip boxes with width > {BORDER_BOX_MIN_W} and height > {BORDER_BOX_MIN_H}",
        "clean_labels_dir": str(clean_labels_dir),
        "total_originals_before_filter": len(records),
        "border_boxes_stripped_count": border_boxes_stripped,
        "excluded_border_only_count": len(excluded_records),
        "retained_clean_originals_count": len(cleaned_records),
        "remaining_total_boxes": wide_weld_band_boxes + localized_defect_boxes,
        "wide_weld_band_boxes_remaining": wide_weld_band_boxes,
        "localized_defect_boxes_remaining": localized_defect_boxes,
        "excluded_per_class_counts": dict(sorted(excluded_per_class.items())),
        "excluded_records": excluded_records,
    }
    return cleaned_records, report


def run_audit(
    data_dir: Path,
    output_dir: Path,
    data_yaml_path: Path,
    mp_name: str,
    seed: int,
    update_yaml: bool,
    clean_labels_dir: Path | None = DEFAULT_CLEAN_LABELS_DIR,
) -> None:
    """Execute full Phase 1 audit, deduplication, border-artifact cleaning, split generation, and reporting."""
    class_names = build_class_names(mp_name)
    raw_records, dedup_report = discover_and_deduplicate(data_dir)

    border_report: dict[str, Any] | None = None
    if clean_labels_dir is not None:
        records, border_report = strip_border_artifacts_and_write_clean_labels(raw_records, clean_labels_dir)
    else:
        records = raw_records

    table1_df = compute_table1_stats(records, class_names)
    folds_payload = generate_5fold_cv(records, seed=seed)
    split_payload, fixed_splits = generate_fixed_70_15_15(records, seed=seed)
    table2_df = compute_table2_stats(fixed_splits, class_names)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "duplicates_removed.json").write_text(json.dumps(dedup_report, indent=2), encoding="utf-8")
    if border_report is not None:
        (output_dir / "excluded_border_only_69.json").write_text(json.dumps(border_report, indent=2), encoding="utf-8")
    (output_dir / "folds_5cv.json").write_text(json.dumps(folds_payload, indent=2), encoding="utf-8")
    (output_dir / "split_70_15_15.json").write_text(json.dumps(split_payload, indent=2), encoding="utf-8")
    table1_df.to_csv(output_dir / "table1_raw_stats.csv", index=False)
    table2_df.to_csv(output_dir / "table2_split_stats.csv", index=False)

    if update_yaml:
        update_data_yaml(data_yaml_path, class_names)

    print("=== PHASE 1 DATA HYGIENE & DEDUPLICATION SUMMARY ===")
    print(f"Data directory: {data_dir}")
    print(f"Class 4 (MP_2) label: {mp_name}")
    print(f"Total images scanned: {dedup_report['total_images_scanned']}")
    print(f"Offline _augN files stripped: {dedup_report['aug_files_stripped_count']}")
    print(f"Missing label files skipped: {dedup_report['missing_label_count']}")
    print(f"Empty label files skipped: {dedup_report['empty_label_count']}")
    print(f"Exact MD5 duplicate groups: {dedup_report['duplicate_groups_count']}")
    print(f"Exact MD5 duplicate files removed: {dedup_report['duplicates_removed_count']}")
    print(f"Unique originals before border filter: {dedup_report['unique_originals_retained']}")
    if border_report is not None:
        print(f"Whole-image border boxes stripped (w>0.95 & h>0.95): {border_report['border_boxes_stripped_count']}")
        print(f"Border-only images excluded: {border_report['excluded_border_only_count']} -> {border_report['excluded_per_class_counts']}")
        print(f"Clean localized originals retained: {border_report['retained_clean_originals_count']}")
        print(
            f"Remaining boxes breakdown: total={border_report['remaining_total_boxes']}, "
            f"wide_weld_band(w>0.90,h<=0.95)={border_report['wide_weld_band_boxes_remaining']}, "
            f"localized_defect={border_report['localized_defect_boxes_remaining']}"
        )
        print(f"Clean labels written to: {clean_labels_dir}")

    print("\n=== TABLE I: CLEAN DATASET STATS (UNIQUE LOCALIZED ORIGINALS) ===")
    print(table1_df.to_string(index=False))

    print("\n=== BOUNDING-BOX AREA CHECK (THRESHOLD: MEDIAN > 40% IMAGE AREA) ===")
    for _, row in table1_df.iterrows():
        status = "FLAG (>40%)" if row["flag_median_area_gt_40pct"] else "OK (<=40%)"
        print(
            f"  Class {row['class_id']} ({row['class_name']}): "
            f"median_area={row['median_area_pct']:.2f}%, "
            f"mean_area={row['mean_area_pct']:.2f}%, "
            f"boxes>40%={row['boxes_gt_40pct_area']} -> {status}"
        )

    print("\n=== TABLE II: FIXED 70/15/15 STRATIFIED SPLIT STATS ===")
    print(table2_df.to_string(index=False))

    print("\n=== LEAKAGE & 5-FOLD COVERAGE VERIFICATION ===")
    for fold in folds_payload["folds"]:
        c = fold["counts"]
        print(f"  Fold {fold['fold']}: train={c['train']}, val={c['val']}, test={c['test']}")
    print("  [PASS] 0 _augN files present in train/val/test across all splits.")
    print("  [PASS] 0 MD5 hash overlaps across train/val/test in all 5 folds and 70/15/15.")
    print(
        f"  [PASS] Every unique clean original ({len(records)}) appears in test in exactly 1 of 5 folds."
    )
    print(f"Artifacts saved to: {output_dir}")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Phase 1 data hygiene, label audit, and stratified splits.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--mp-name",
        type=str,
        default="Metal_Projection",
        choices=["Metal_Projection", "Missing_Penetration"],
        help="Semantic label for class 4 (MP_2).",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--clean-labels-dir", type=Path, default=DEFAULT_CLEAN_LABELS_DIR)
    parser.add_argument("--keep-border-boxes", action="store_true", help="Do not strip w>0.95 & h>0.95 border boxes.")
    parser.add_argument("--data-yaml", type=Path, default=DEFAULT_DATA_YAML)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-update-data-yaml", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run end-to-end verification on an isolated synthetic dataset with duplicates and _augN files.",
    )
    return parser.parse_args()


def main() -> None:
    """Run Phase 1 audit and split generation."""
    args = parse_args()
    if args.dry_run:
        with tempfile.TemporaryDirectory(prefix="weld_phase1_dryrun_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            synthetic_data = tmp_path / "Classwise_Weld_Dataset"
            synthetic_out = tmp_path / "outputs_phase1"
            synthetic_clean_labels = tmp_path / "labels_clean"
            build_synthetic_dataset(synthetic_data)
            print("[DRY-RUN] Running Phase 1 audit on temporary synthetic dataset...")
            run_audit(
                data_dir=synthetic_data,
                output_dir=synthetic_out,
                data_yaml_path=resolve_project_path(args.data_yaml),
                mp_name=args.mp_name,
                seed=args.seed,
                update_yaml=False,
                clean_labels_dir=None if args.keep_border_boxes else synthetic_clean_labels,
            )
        return

    clean_dir = None if args.keep_border_boxes else resolve_project_path(args.clean_labels_dir).resolve()
    run_audit(
        data_dir=resolve_project_path(args.data_dir).resolve(),
        output_dir=resolve_project_path(args.output_dir).resolve(),
        data_yaml_path=resolve_project_path(args.data_yaml).resolve(),
        mp_name=args.mp_name,
        seed=args.seed,
        update_yaml=not args.no_update_data_yaml,
        clean_labels_dir=clean_dir,
    )


if __name__ == "__main__":
    main()
