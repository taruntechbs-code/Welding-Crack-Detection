"""Optional Grad-CAM-style heatmaps for a trained YOLOv8 detection model."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = PROJECT_ROOT / "outputs" / "train" / "weld_detector-2" / "weights" / "best.pt"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "gradcam"

CLASS_PREFIX_MAP = {
    "BT": "Burn_Through",
    "EP": "Excess_Penetration",
    "GH": "Gas_Hole",
    "LF": "Lack_of_Fusion",
    "MP": "Metal_Projection",
}


def infer_class_name(image_path: Path) -> str:
    """Infer class name from the image file name prefix or parent directory."""
    filename = image_path.name
    # Check filename prefixes (e.g. BT_3_...)
    for prefix, class_name in CLASS_PREFIX_MAP.items():
        if filename.startswith(prefix + "_"):
            return class_name
    
    # Check if parent directory is one of the class names
    parent_name = image_path.parent.name
    for class_name in CLASS_PREFIX_MAP.values():
        if parent_name == class_name:
            return class_name
            
    return "Unknown"


def load_image_tensor(image_path: Path, image_size: int, device: str) -> tuple[np.ndarray, torch.Tensor]:
    """Load an image and create a normalized BCHW tensor."""
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise ValueError(f"Unable to read image: {image_path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(image_rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(resized).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    return resized, tensor.to(device)


def choose_score(output: object) -> torch.Tensor:
    """Choose a scalar score from a YOLO forward output for backpropagation."""
    if isinstance(output, (list, tuple)):
        output = output[0]
    if not torch.is_tensor(output):
        raise TypeError("Unexpected YOLO output type for Grad-CAM.")
    return output.max()


def make_heatmap(activations: torch.Tensor, gradients: torch.Tensor) -> np.ndarray:
    """Create a normalized CAM heatmap from activations and gradients."""
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = (weights * activations).sum(dim=1).squeeze()
    cam = torch.relu(cam)
    cam = cam.detach().cpu().numpy()
    cam = cam - cam.min()
    denominator = cam.max() + 1e-8
    return cam / denominator


def save_gradcam_image(
    model: torch.nn.Module,
    image_path: Path,
    output_dir: Path,
    layer_index: int,
    image_size: int,
    device: str,
) -> Path:
    """Save one Grad-CAM heatmap overlay for a YOLO model layer."""
    layers = getattr(model, "model", None)
    if layers is None or not 0 <= layer_index < len(layers):
        raise ValueError(f"Invalid layer index {layer_index}. Choose 0 through {len(layers) - 1}.")

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def forward_hook(_module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], output: object) -> None:
        if isinstance(output, (list, tuple)):
            output = output[0]
        if not torch.is_tensor(output):
            raise TypeError("Selected layer did not return a tensor. Try another layer index.")
        activations.append(output)

    def backward_hook(_module: torch.nn.Module, _grad_input: tuple[torch.Tensor, ...], grad_output: tuple[torch.Tensor, ...]) -> None:
        gradients.append(grad_output[0])

    forward_handle = layers[layer_index].register_forward_hook(forward_hook)
    backward_handle = layers[layer_index].register_full_backward_hook(backward_hook)
    try:
        original_rgb, tensor = load_image_tensor(image_path, image_size, device)
        tensor.requires_grad_(True)
        output = model(tensor)
        score = choose_score(output)
        model.zero_grad(set_to_none=True)
        score.backward()
        if not activations or not gradients:
            raise RuntimeError("No activations or gradients captured. Try a different layer index.")
        heatmap = make_heatmap(activations[-1], gradients[-1])
    finally:
        forward_handle.remove()
        backward_handle.remove()

    heatmap = cv2.resize(heatmap, (original_rgb.shape[1], original_rgb.shape[0]))
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    original_bgr = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(original_bgr, 0.55, heatmap_color, 0.45, 0)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    class_name = infer_class_name(image_path)
    output_path = output_dir / f"{image_path.stem}_class_{class_name}_layer{layer_index}_gradcam.jpg"
    cv2.imwrite(str(output_path), overlay)
    return output_path


def list_layers(weights: Path) -> None:
    """Print YOLO model layer indexes to help choose a Grad-CAM target."""
    if not weights.exists():
        raise FileNotFoundError(f"Trained weights not found: {weights}")
    yolo = YOLO(str(weights))
    layers = getattr(yolo.model, "model", None)
    if layers is None:
        raise ValueError("Unable to inspect YOLO model layers.")
    for index, layer in enumerate(layers):
        print(f"{index}: {layer.__class__.__name__}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Optional YOLOv8 Grad-CAM heatmap utility.")
    parser.add_argument("--image", type=Path, help="Path to a single image or directory of images.")
    parser.add_argument("--source", type=Path, help="Path to a single image or directory of images (alias for --image).")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Path to the model weights file.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory to save output heatmaps.")
    parser.add_argument("--layer-index", type=int, help="YOLO model layer index to apply Grad-CAM.")
    parser.add_argument("--list-layers", action="store_true", help="List YOLO layers and exit.")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size for inference.")
    parser.add_argument("--device", type=str, default="mps", help="Device to run inference on (e.g. mps, cpu, cuda).")
    return parser.parse_args()


def main() -> None:
    """Run optional Grad-CAM heatmap generation."""
    args = parse_args()
    if args.list_layers:
        list_layers(args.weights.resolve())
        return

    # Check for image source input
    img_path = args.source or args.image
    if img_path is None or args.layer_index is None:
        raise ValueError("Provide --source/--image and --layer-index, or use --list-layers.")

    weights_path = args.weights.resolve()
    if not weights_path.exists():
        raise FileNotFoundError(f"Trained weights not found: {weights_path}")

    # Determine device
    device = args.device
    if device == "mps" and not torch.backends.mps.is_available():
        device = "cpu"
    elif device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    # Identify image paths to process
    img_path = img_path.resolve()
    image_paths: list[Path] = []
    if img_path.is_file():
        image_paths.append(img_path)
    elif img_path.is_dir():
        valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
        image_paths = sorted([p for p in img_path.iterdir() if p.suffix.lower() in valid_extensions])
        if not image_paths:
            raise ValueError(f"No valid images found in directory: {img_path}")
    else:
        raise FileNotFoundError(f"Source path not found: {img_path}")

    # Load YOLO model once
    print(f"Loading YOLO model weights from: {weights_path}")
    yolo = YOLO(str(weights_path))
    model = yolo.model.to(device).eval()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "gradcam_summary.csv"

    # Process all image paths
    print(f"Generating Grad-CAM overlays for {len(image_paths)} image(s) using layer {args.layer_index} on {device}...")
    results: list[dict] = []
    
    for i, path in enumerate(image_paths, start=1):
        class_name = infer_class_name(path)
        timestamp = datetime.now().isoformat()
        try:
            out_path = save_gradcam_image(
                model=model,
                image_path=path,
                output_dir=output_dir,
                layer_index=args.layer_index,
                image_size=args.imgsz,
                device=device,
            )
            print(f"[{i}/{len(image_paths)}] Success: {path.name} -> {out_path.name}")
            
            try:
                rel_path = out_path.relative_to(PROJECT_ROOT)
            except ValueError:
                rel_path = out_path
                
            results.append({
                "Image_Name": path.name,
                "Class": class_name,
                "Layer_Index": args.layer_index,
                "Output_Path": str(rel_path),
                "Status": "Success",
                "Error_Message": "",
                "Timestamp": timestamp
            })
        except Exception as e:
            print(f"[{i}/{len(image_paths)}] Failed: {path.name} ({str(e)})")
            results.append({
                "Image_Name": path.name,
                "Class": class_name,
                "Layer_Index": args.layer_index,
                "Output_Path": "",
                "Status": "Failed",
                "Error_Message": str(e),
                "Timestamp": timestamp
            })

    # Write summary CSV
    print(f"Writing Grad-CAM processing summary to: {summary_path}")
    fieldnames = ["Image_Name", "Class", "Layer_Index", "Output_Path", "Status", "Error_Message", "Timestamp"]
    with open(summary_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    success_count = sum(1 for r in results if r["Status"] == "Success")
    print(f"Finished. Success: {success_count}/{len(image_paths)}")


if __name__ == "__main__":
    main()
