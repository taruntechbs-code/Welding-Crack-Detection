# Welding Defect Detection & Explainable AI (Grad-CAM)

A complete, end-to-end vision system for welding defect detection on macOS Apple Silicon. This project uses a YOLO-based object detection model to identify and locate weld defects, coupled with post-training **Explainable AI (XAI) using Grad-CAM** to visualize and interpret the model's decision-making process.

---

## 1. Project Overview
This repository provides a complete pipeline for automated welding defect detection. The core objectives are:
1. **Detection**: Train and evaluate a YOLOv8 detection model to identify, classify, and locate five critical weld defect classes from images.
2. **Explainability**: Generate Gradient-weighted Class Activation Mapping (Grad-CAM) heatmaps to interpret what regions of the image the model focuses on, ensuring transparency and validation of features.

---

## 2. Problem Statement
In manufacturing and construction, weld quality is crucial for structural integrity. Manual inspection of welds is:
- **Slow & Inefficient**: Requiring certified inspectors to examine each weld.
- **Inconsistent & Subjective**: Prone to fatigue, resulting in human error and variable quality standard enforcement.
- **Costly**: Delayed feedback can cause large batches of defective parts to be produced.

Implementing an automated, vision-based defect detection model improves inspection speed, ensures objective and repeatable quality control, and integrates directly into real-time monitoring pipelines. The inclusion of Grad-CAM explainability provides quality assurance teams with verifiable insights, proving the model detects the actual defect rather than background features.

---

## 3. Dataset and Classes
The dataset is organized for YOLO-format detection, containing images paired with bounding-box label files.

### Defect Classes
The project classifies and detects the following five weld defects:
- **0: Burn_Through** (`BT_` prefix): Excessive heat causing holes or penetration gaps.
- **1: Excess_Penetration** (`EP_` prefix): Weld metal extending excessively past the root of the joint.
- **2: Gas_Hole** (`GH_` prefix): Cavities formed by gas entrapment during solidification (porosity).
- **3: Lack_of_Fusion** (`LF_` prefix): Failure of the weld metal to fuse with the base metal or preceding weld beads.
- **4: Metal_Projection** (`MP_` prefix): Weld spatter or excess metal fragments projected on adjacent surfaces.

### Directory Structure
```text
Welding Crack Detection/
  Classwise_Weld_Dataset/    # Raw dataset organized by class folder
  data_processed/            # Preprocessed images
    yolo_detection/          # Train/val split in YOLO detection format
      images/
        train/
        val/
      labels/
        train/
        val/
  configs/                   # Preprocessing, dataset yaml, and training configs
  scripts/                   # Preprocessing, validation, and training scripts
  outputs/                   # Saved training runs, evaluations, and heatmaps
    gradcam/                 # Explainable AI output heatmaps and summary CSV
```

### Preprocessing & Splitting Workflow
Before running training or explainability, the dataset is preprocessed and split.
> [!IMPORTANT]
> The train/val split is **grouped by source image**: an original and all of its
> `_augN` variants always land in the same split. The earlier random split leaked
> 349 of 468 val images (augmented siblings were in train), so metrics from older
> runs (`weld_detector-*`, `weld_detector_mps_optimized`) are inflated and not
> comparable. Retrain after re-splitting.

The steps are:
1. **Raw Dataset Inspection**:
   ```bash
   python scripts/inspect_dataset.py --input-dir "Classwise_Weld_Dataset"
   ```
2. **Preprocess (Denoising, CLAHE enhancement, and RGB conversion)**:
   ```bash
   python scripts/preprocess_dataset.py --config configs/preprocess.yaml
   ```
3. **Split Dataset into Train/Val splits (80/20 ratio)**:
   ```bash
   python scripts/prepare_yolo_detection_dataset.py --config configs/detection_split.yaml
   ```
4. **Validate YOLO labels**:
   ```bash
   python scripts/validate_yolo_labels.py
   ```

---

## 4. Model and Training
We use the **YOLOv8** architecture optimized for real-time object detection.
- **Device**: Apple Silicon MPS (Metal Performance Shaders) or CPU.
- **Weights**: Saved under `outputs/train/<name>/weights/best.pt` (`name` from `configs/train.yaml`, default `weld_detector_m5`). Evaluate, predict and Grad-CAM use this path automatically when `--weights` is omitted.
- **Decoupled Workflow**: Training and Explainable AI (Grad-CAM) are strictly separate steps. Grad-CAM executes post-training on the frozen weights of the model without retraining or changing the network parameters.

### Apple M5 (24 GB) speed settings
`configs/train.yaml` uses the fastest settings measured on this machine
(`optimization_report/training_benchmark.json`):

| Setting | Value | Why |
|---|---|---|
| `batch` | 8 | MPS throughput peak (25 img/s vs 21 at b16) |
| `workers` | 0 | fastest with RAM cache on macOS |
| `cache` | ram | dataset fits easily in 24 GB |
| `amp` | false | AMP/half are ~20% slower on MPS (forced off by the script) |
| `deterministic` | false | `true` nearly halves speed |
| `plots` | false | skips per-epoch plot rendering |
| `patience` | 15 | early-stops once val mAP plateaus |

Train (≈75–90 s/epoch at 640 px):
```bash
source .venv/bin/activate
python scripts/train_yolo.py
```
Optional CLI overrides: `--epochs`, `--batch`, `--imgsz`, `--name`
(e.g. `--imgsz 512` is ~7% faster per epoch, with a possible accuracy cost).

Evaluate on the validation split:
```bash
python scripts/evaluate_yolo.py
```

---

## 5. Inference Usage
You can run predictions on new images using the trained YOLOv8 weights.

### Run Inference on a Single Image
```bash
python scripts/predict_yolo.py \
  --source data_processed/yolo_detection/images/val/<image>.jpg \
  --device mps
```

### Run Inference on a Folder of Images
```bash
python scripts/predict_yolo.py \
  --source data_processed/yolo_detection/images/val/ \
  --device mps
```
Prediction bounding-box images and results are saved under `outputs/predictions/`.

---

## 6. Explainable AI with Grad-CAM
Object detection models are often treated as black boxes. To build trust and verify model decisions, this repository includes **Grad-CAM (Gradient-weighted Class Activation Mapping)**.

### What is Grad-CAM?
Grad-CAM calculates the gradients of a target score (here, the highest **class-confidence** score across all anchors — box-coordinate outputs are excluded) with respect to the feature map activations of a chosen convolutional layer. These gradients are globally pooled to weight the activation maps, highlighting the specific regions the model "looked at" when predicting a defect.

### Script Capabilities (`scripts/gradcam_yolo.py`)
- **Single and Directory Batch Mode**: Process a single image file or an entire folder of images in a single call.
- **Layer Listing**: Lists all model layer indexes to let you select any target layer.
- **Model Efficiency**: Loads the YOLO weights into memory once when processing folders.
- **Predicted vs Ground-Truth Class**: The heatmap explains the model's *predicted* class; the ground-truth class is inferred from filename prefixes (e.g., `BT_` -> `Burn_Through`) or parent directory names. Both are written on the overlay and in the CSV.
- **Summary Report**: Appends to a CSV summary containing metadata, status, execution timestamps, and output paths.

---

## 7. Example Commands
Make sure your virtual environment is activated:
```bash
source .venv/bin/activate
```

### A. List Model Layers
Inspect the network structure to locate the final feature extraction layer index:
```bash
python scripts/gradcam_yolo.py --list-layers
```
*(In YOLOv8, layer `8` represents the final C2f layer in the backbone feature extractor, and layer `9` represents the Spatial Pyramid Pooling Fast (SPPF) layer.)*

### B. Run Grad-CAM on a Single Image
Generate a heatmap for a single validation image using layer index `8`:
```bash
python scripts/gradcam_yolo.py \
  --image data_processed/yolo_detection/images/val/<image>.jpg \
  --layer-index 8 \
  --output-dir outputs/gradcam
```

### C. Run Grad-CAM on a Directory of Images
Generate heatmaps for all images inside a directory:
```bash
python scripts/gradcam_yolo.py \
  --source data_processed/yolo_detection/images/val/ \
  --layer-index 8 \
  --output-dir outputs/gradcam
```

---

## 8. Output Files
All Grad-CAM outputs are saved under `outputs/gradcam/`.

### Heatmap Naming Convention
Heatmaps are saved using the format:
`{original_image_name}_pred_{predicted_class}_gt_{true_class}_layer{layer_index}_gradcam.jpg`

*Example*:
`BT_3_BT_0002_orig_pred_Burn_Through_gt_Burn_Through_layer8_gradcam.jpg`

### Summary Log
Rows are appended to:
`outputs/gradcam/gradcam_summary.csv`

The log records:
- `Image_Name`: Original file name.
- `Class`: Ground-truth defect class (from filename/folder).
- `Predicted_Class` / `Confidence`: Class and score the heatmap explains.
- `Layer_Index`: The network layer index used.
- `Output_Path`: Relative path to the generated heatmap.
- `Status`: `Success` or `Failed`.
- `Error_Message`: Traceback message if execution failed.
- `Timestamp`: Execution date and time.

---

## 9. Results and Interpretation
The generated heatmap overlays a colored grid on top of the original BGR image:
- **Red/Orange (Brighter Regions)**: Indicate regions of **strong model attention** (high activation and gradient weights). These features heavily influenced the model's prediction.
- **Blue/Green (Darker Regions)**: Indicate areas of low or no influence.

### Quality Validation
- **Ideal Interpretation**: The bright red/orange hot-spot should align directly with the bounding box of the weld defect (e.g., centering on the gas hole cavity or along the crack line).
- **Poor Interpretation**: If the hot-spot is located on background metal textures, borders, or shadows, it indicates that the model is relying on spurious correlations rather than learning the actual defect characteristics.

---

## 10. Reproducibility Notes
- **Post-Training Tool**: Grad-CAM does not modify the trained weights. It freezes the model and inspects gradients on forward passes. It is safe to run repeatedly.
- **Environment**: This codebase has been developed and tested on **macOS Apple Silicon (M-series chips)** using Metal Performance Shaders (`device: mps`).
- **Dependencies**: Ensure all required packages (including PyTorch, OpenCV, Ultralytics YOLO, and Numpy) are installed:
  ```bash
  pip install -r requirements.txt
  ```

---

## 11. Troubleshooting

### `zsh: command not found: python`
Your virtual environment is probably inactive, or this macOS shell only exposes `python3`. Run:
```bash
cd "/Users/sunil/Documents/My Projects/Welding Crack Detection"
source .venv/bin/activate
which python
python --version
```
If `python` is still not found, use `python3` instead.

### Missing Output Directories
The script will automatically create the `outputs/gradcam/` folder if it is missing. However, ensure that the trained weights file exists at `outputs/train/weld_detector_m5/weights/best.pt` (train first), or pass `--weights` explicitly.
