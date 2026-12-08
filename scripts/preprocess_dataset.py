"""Section IV 5-Stage Radiographic Preprocessing & Dual-Stream Export.

Pipeline stages:
  Stage 1: Gamma correction (gamma = 1.2) on [0, 1]-normalized grayscale
  Stage 2: Bilateral filter (d = 5, sigmaColor = 50, sigmaSpace = 50)
  Stage 3: CLAHE (clipLimit = 2.0, tileGridSize = 8x8)
  Stage 4: Unsharp masking (5x5 Gaussian, alpha = 1.5) -> Stream A
  Stage 5: White top-hat (15x15 elliptical SE)        -> Stream B

Native image resolution is preserved (no warping/resizing) and outputs are saved
as lossless .png files under data_processed/stream_a/ and data_processed/stream_b/.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import tempfile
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
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
AUG_SUFFIX_RE = re.compile(r"_aug\d+$", re.IGNORECASE)

DEFAULT_STAGE_PARAMS: dict[str, Any] = {
    "gamma": 1.2,
    "bilateral_d": 5,
    "bilateral_sigma_color": 50.0,
    "bilateral_sigma_space": 50.0,
    "clahe_clip_limit": 2.0,
    "clahe_tile_grid_size": (8, 8),
    "unsharp_kernel_size": (5, 5),
    "unsharp_alpha": 1.5,
    "tophat_kernel_size": (15, 15),
}


def configure_logging() -> None:
    """Configure console logging for preprocessing runs."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def resolve_project_path(path_value: str | Path) -> Path:
    """Resolve a path relative to the repository root when needed."""
    path = Path(path_value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(config_path: Path) -> dict[str, Any]:
    """Load preprocessing YAML config."""
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid config file: {config_path}")
    return config


def load_grayscale_image(path: Path) -> tuple[np.ndarray, int]:
    """Load an image as uint8 2D grayscale and return (gray_img, original_channels)."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Unable to read image: {path}")

    original_channels = 1 if image.ndim == 2 else image.shape[2]
    gray = to_uint8_grayscale(image)
    return gray, original_channels


def to_uint8_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert 2D or multi-channel image array into 2D uint8 grayscale."""
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    if image.ndim == 2:
        return image
    channels = image.shape[2]
    if channels == 1:
        return image[:, :, 0]
    if channels == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if channels == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"Unsupported channel count: {channels}")


def apply_gamma(gray_img: np.ndarray, gamma: float = 1.2) -> np.ndarray:
    """Stage 1: Gamma correction on [0, 1]-normalized grayscale, scaled back to uint8."""
    normalized = gray_img.astype(np.float32) / 255.0
    corrected = np.power(normalized, gamma) * 255.0
    return np.clip(np.round(corrected), 0, 255).astype(np.uint8)


def apply_bilateral(
    gray_img: np.ndarray,
    d: int = 5,
    sigma_color: float = 50.0,
    sigma_space: float = 50.0,
) -> np.ndarray:
    """Stage 2: Edge-preserving bilateral filter."""
    return cv2.bilateralFilter(gray_img, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)


def apply_clahe(
    gray_img: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Stage 3: Contrast Limited Adaptive Histogram Equalization."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray_img)


def apply_unsharp_mask(
    gray_img: np.ndarray,
    kernel_size: tuple[int, int] = (5, 5),
    alpha: float = 1.5,
) -> np.ndarray:
    """Stage 4: Unsharp masking with Gaussian blur: I_s = clip(I + alpha * (I - G(I)), 0, 255)."""
    blurred = cv2.GaussianBlur(gray_img, kernel_size, 0).astype(np.float32)
    img_f = gray_img.astype(np.float32)
    sharpened = img_f + alpha * (img_f - blurred)
    return np.clip(np.round(sharpened), 0, 255).astype(np.uint8)


def apply_white_tophat(
    gray_img: np.ndarray,
    kernel_size: tuple[int, int] = (15, 15),
) -> np.ndarray:
    """Stage 5: White top-hat morphological transform with an elliptical structuring element."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
    return cv2.morphologyEx(gray_img, cv2.MORPH_TOPHAT, kernel)


def preprocess_radiograph(
    gray_img: np.ndarray,
    max_stage: int = 5,
    params: dict[str, Any] | None = None,
) -> dict[str, np.ndarray | None]:
    """Run Section IV preprocessing up to `max_stage` (0..5) deterministically.

    Returns:
        {
            "stream_a": Stage 1..4 enhanced radiograph (or current output if max_stage < 4),
            "stream_b": Stage 5 white top-hat defect image (or None if max_stage < 5),
            "output":   Image after applying stages 1..max_stage,
        }
    """
    if not 0 <= max_stage <= 5:
        raise ValueError(f"max_stage must be in [0, 5], got {max_stage}.")

    cfg = {**DEFAULT_STAGE_PARAMS, **(params or {})}
    current = to_uint8_grayscale(gray_img).copy()

    if max_stage >= 1:
        current = apply_gamma(current, gamma=float(cfg["gamma"]))
    if max_stage >= 2:
        current = apply_bilateral(
            current,
            d=int(cfg["bilateral_d"]),
            sigma_color=float(cfg["bilateral_sigma_color"]),
            sigma_space=float(cfg["bilateral_sigma_space"]),
        )
    if max_stage >= 3:
        grid = tuple(int(v) for v in cfg["clahe_tile_grid_size"])
        current = apply_clahe(current, clip_limit=float(cfg["clahe_clip_limit"]), tile_grid_size=(grid[0], grid[1]))
    if max_stage >= 4:
        ksize = tuple(int(v) for v in cfg["unsharp_kernel_size"])
        current = apply_unsharp_mask(
            current,
            kernel_size=(ksize[0], ksize[1]),
            alpha=float(cfg["unsharp_alpha"]),
        )

    stream_a = current.copy()
    stream_b: np.ndarray | None = None

    if max_stage >= 5:
        tksize = tuple(int(v) for v in cfg["tophat_kernel_size"])
        current = apply_white_tophat(current, kernel_size=(tksize[0], tksize[1]))
        stream_b = current.copy()

    return {
        "stream_a": stream_a,
        "stream_b": stream_b,
        "output": current,
    }


def save_lossless_png(gray_img: np.ndarray, output_path: Path) -> None:
    """Save a 2D uint8 grayscale image as a 3-channel lossless RGB PNG at native size."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rgb = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2RGB)
    Image.fromarray(rgb).save(output_path, format="PNG")


def collect_images_from_manifest(input_dir: Path, manifest_path: Path) -> list[Path]:
    """Collect unique original image paths listed in Phase 1 folds_5cv.json."""
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    fold0 = payload["folds"][0]
    rel_paths: list[str] = []
    for split_name in ("train", "val", "test"):
        rel_paths.extend(item["image"] for item in fold0[split_name])
    unique_rels = sorted(set(rel_paths))
    resolved: list[Path] = []
    for rel in unique_rels:
        img_path = input_dir / rel
        if not img_path.is_file():
            raise FileNotFoundError(f"Manifest image missing on disk: {img_path}")
        resolved.append(img_path)
    return resolved


def find_original_images(input_dir: Path, supported_extensions: set[str]) -> list[Path]:
    """Find supported non-_augN image files under input_dir in deterministic order."""
    return sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in supported_extensions
        and not AUG_SUFFIX_RE.search(path.stem)
    )


def process_one_image(
    input_path: Path,
    input_dir: Path,
    stream_a_dir: Path,
    stream_b_dir: Path,
    max_stage: int,
    params: dict[str, Any],
    overwrite: bool,
) -> dict[str, object]:
    """Process one radiograph into lossless native-resolution PNGs for Stream A and Stream B."""
    relative_path = input_path.relative_to(input_dir)
    png_rel = relative_path.with_suffix(".png")
    out_a = stream_a_dir / png_rel
    out_b = stream_b_dir / png_rel
    class_folder = relative_path.parts[0] if len(relative_path.parts) > 1 else "__root__"

    need_b = max_stage >= 5
    if out_a.exists() and (not need_b or out_b.exists()) and not overwrite:
        return {
            "original_path": str(input_path),
            "stream_a_path": str(out_a),
            "stream_b_path": str(out_b) if need_b else "",
            "class_folder": class_folder,
            "status": "skipped_exists",
            "width": None,
            "height": None,
        }

    gray, original_channels = load_grayscale_image(input_path)
    orig_h, orig_w = gray.shape[:2]
    result = preprocess_radiograph(gray, max_stage=max_stage, params=params)

    stream_a_img = result["stream_a"]
    assert stream_a_img is not None
    assert stream_a_img.shape[:2] == (orig_h, orig_w), "Stream A dimensions changed unexpectedly"
    save_lossless_png(stream_a_img, out_a)

    stream_b_img = result["stream_b"]
    if stream_b_img is not None:
        assert stream_b_img.shape[:2] == (orig_h, orig_w), "Stream B dimensions changed unexpectedly"
        save_lossless_png(stream_b_img, out_b)

    return {
        "original_path": str(input_path),
        "stream_a_path": str(out_a),
        "stream_b_path": str(out_b) if stream_b_img is not None else "",
        "class_folder": class_folder,
        "status": "processed",
        "original_width": orig_w,
        "original_height": orig_h,
        "original_channels": original_channels,
        "width": orig_w,
        "height": orig_h,
    }


def preprocess_dataset(config: dict[str, Any], use_manifest: bool = True) -> pd.DataFrame:
    """Run dual-stream 5-stage preprocessing for all unique original images."""
    input_dir = resolve_project_path(config["input_dir"]).resolve()
    output_dir = resolve_project_path(config["output_dir"]).resolve()
    stream_a_dir = output_dir / str(config.get("stream_a_subdir", "stream_a"))
    stream_b_dir = output_dir / str(config.get("stream_b_subdir", "stream_b"))
    max_stage = int(config.get("max_stage", 5))
    overwrite = bool(config.get("overwrite", False))
    supported_extensions = {ext.lower() for ext in config["supported_extensions"]}

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    manifest_cfg = config.get("manifest_path")
    manifest_path = resolve_project_path(manifest_cfg).resolve() if manifest_cfg else None
    if use_manifest and manifest_path is not None and manifest_path.is_file():
        images = collect_images_from_manifest(input_dir, manifest_path)
        logging.info("Loaded %s unique original images from manifest %s", len(images), manifest_path)
    else:
        images = find_original_images(input_dir, supported_extensions)
        logging.info("Discovered %s original images under %s", len(images), input_dir)

    if not images:
        raise ValueError(f"No original images found in {input_dir}")

    params = {key: config.get(key, val) for key, val in DEFAULT_STAGE_PARAMS.items()}
    rows: list[dict[str, object]] = []
    for image_path in tqdm(images, desc="Preprocessing dual-stream PNGs"):
        try:
            row = process_one_image(
                input_path=image_path,
                input_dir=input_dir,
                stream_a_dir=stream_a_dir,
                stream_b_dir=stream_b_dir,
                max_stage=max_stage,
                params=params,
                overwrite=overwrite,
            )
        except Exception as error:  # noqa: BLE001
            logging.exception("Failed to process %s", image_path)
            row = {
                "original_path": str(image_path),
                "stream_a_path": "",
                "stream_b_path": "",
                "class_folder": "",
                "status": f"failed: {error}",
                "width": None,
                "height": None,
            }
        rows.append(row)

    output_csv = PROJECT_ROOT / "outputs" / "phase2" / "preprocessing_log.csv"
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    dataframe = pd.DataFrame(rows)
    dataframe.to_csv(output_csv, index=False)
    return dataframe


def make_synthetic_weld_radiograph(height: int = 480, width: int = 720, seed: int = 0) -> np.ndarray:
    """Create a realistic synthetic grayscale weld radiograph with non-square resolution."""
    rng = np.random.default_rng(seed)
    y_grid = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    x_grid = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]

    # Background plate gradient + horizontal weld seam band
    base = 75.0 + 25.0 * x_grid + 90.0 * np.exp(-((y_grid / 0.18) ** 2))
    # Localized bright defect signatures (pores, spatter, crack-like ridges)
    for _ in range(4):
        cy = int(rng.integers(height // 3, 2 * height // 3))
        cx = int(rng.integers(width // 5, 4 * width // 5))
        rad = int(rng.integers(3, 6))
        yy, xx = np.ogrid[:height, :width]
        mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= rad**2
        base[mask] += float(rng.uniform(45.0, 80.0))

    noise = rng.normal(0.0, 6.0, size=(height, width)).astype(np.float32)
    return np.clip(np.round(base + noise), 0, 255).astype(np.uint8)


def run_dry_run(config: dict[str, Any]) -> None:
    """Verify stages 0..5, uint8 bounds, and native-resolution lossless PNG export."""
    params = {key: config.get(key, val) for key, val in DEFAULT_STAGE_PARAMS.items()}
    sample_shapes = [(480, 720), (512, 640), (600, 800)]

    print("=== PHASE 2 PREPROCESSING DRY-RUN VERIFICATION ===")
    stage_checks: list[dict[str, Any]] = []
    test_img = make_synthetic_weld_radiograph(480, 720, seed=7)
    for stage in range(6):
        res = preprocess_radiograph(test_img, max_stage=stage, params=params)
        out = res["output"]
        assert out is not None
        assert out.dtype == np.uint8, f"Stage {stage} dtype={out.dtype}, expected uint8"
        assert out.shape == test_img.shape, f"Stage {stage} shape mismatch: {out.shape} != {test_img.shape}"
        assert not np.isnan(out).any(), f"Stage {stage} produced NaNs"
        assert int(out.max()) > int(out.min()), f"Stage {stage} produced flat/all-black image"
        if stage >= 4:
            assert res["stream_a"] is not None
        if stage == 5:
            assert res["stream_b"] is not None
            assert np.array_equal(res["output"], res["stream_b"])
        stage_checks.append(
            {
                "max_stage": stage,
                "shape": list(out.shape),
                "min": int(out.min()),
                "max": int(out.max()),
                "mean": round(float(out.mean()), 2),
            }
        )

    for row in stage_checks:
        print(
            f"  max_stage={row['max_stage']}: shape={row['shape']}, "
            f"range=[{row['min']}, {row['max']}], mean={row['mean']}"
        )

    with tempfile.TemporaryDirectory(prefix="weld_phase2_dryrun_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        raw_dir = tmp_path / "raw"
        out_a_dir = tmp_path / "data_processed" / "stream_a"
        out_b_dir = tmp_path / "data_processed" / "stream_b"
        classes = ["BT_3", "EP_4", "GH_6", "LF_5", "MP_2"]
        saved_checks: list[tuple[str, tuple[int, int], tuple[int, int]]] = []

        for idx, cname in enumerate(classes):
            h, w = sample_shapes[idx % len(sample_shapes)]
            img = make_synthetic_weld_radiograph(h, w, seed=idx + 1)
            in_path = raw_dir / cname / f"{cname}_sample_{idx}.jpg"
            in_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(img).save(in_path, quality=95)

            row = process_one_image(
                input_path=in_path,
                input_dir=raw_dir,
                stream_a_dir=out_a_dir,
                stream_b_dir=out_b_dir,
                max_stage=5,
                params=params,
                overwrite=True,
            )
            assert row["status"] == "processed"
            pa = Path(str(row["stream_a_path"]))
            pb = Path(str(row["stream_b_path"]))
            assert pa.suffix == ".png" and pb.suffix == ".png"
            with Image.open(pa) as im_a, Image.open(pb) as im_b:
                assert im_a.size == (w, h), f"Stream A warped: {im_a.size} != {(w, h)}"
                assert im_b.size == (w, h), f"Stream B warped: {im_b.size} != {(w, h)}"
                assert im_a.mode == "RGB" and im_b.mode == "RGB"
                saved_checks.append((cname, (w, h), im_b.size))

        print("  Native-resolution lossless PNG checks:")
        for cname, native_wh, saved_wh in saved_checks:
            print(f"    {cname}: input={native_wh} -> saved PNG={saved_wh} (exact match)")
    print("  [PASS] Stages 0..5, uint8 bounds, and native-resolution PNG export verified.")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="5-stage dual-stream radiographic preprocessing.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=None, help="Override input_dir from config.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override output_dir from config.")
    parser.add_argument("--no-manifest", action="store_true", help="Scan --data-dir directly instead of folds_5cv.json.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing PNG outputs.")
    parser.add_argument("--dry-run", action="store_true", help="Verify stages 0..5 and PNG geometry on synthetic images.")
    return parser.parse_args()


def main() -> None:
    """Run preprocessing or dry-run verification."""
    configure_logging()
    args = parse_args()
    config = load_config(resolve_project_path(args.config).resolve())
    if args.data_dir is not None:
        config["input_dir"] = str(args.data_dir)
    if args.output_dir is not None:
        config["output_dir"] = str(args.output_dir)
    if args.overwrite:
        config["overwrite"] = True

    if args.dry_run:
        run_dry_run(config)
        return

    preprocess_dataset(config, use_manifest=not args.no_manifest)


if __name__ == "__main__":
    main()
