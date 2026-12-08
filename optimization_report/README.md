# YOLO + Apple Metal (MPS) Optimization Audit Directory

This directory contains the full audit suite, empirical benchmark results, optimized configurations, and audit reports.

## Directory Contents

| File | Description |
| :--- | :--- |
| **`OPTIMIZATION_REPORT.md`** | Comprehensive 13-phase performance & architecture audit report. |
| **`train_optimized.py`** | Production-ready Python entrypoint optimized for Apple Silicon MPS. |
| **`train_optimized.yaml`** | Optimized YAML training configuration file. |
| **`benchmark_dataloader.py`** | Reusable DataLoader benchmarking script for macOS. |
| **`benchmark_training.py`** | Reusable PyTorch MPS training and profiling benchmark script. |
| **`env_and_pytorch_audit.json`** | System environment, macOS, hardware, and PyTorch device placement audit data. |
| **`dataset_audit.json`** | Dataset statistics, image counts, label distribution, and duplicate hash analysis. |
| **`dataloader_benchmark.json`**| Raw benchmark metrics for DataLoader worker and caching settings. |
| **`training_benchmark.json`**  | Empirical benchmark metrics across batch sizes, image resolutions, AMP, and deterministic flags. |
| **`mps_verification.json`**    | PyTorch MPS device placement and silent fallback check log. |

## Quick Start: Running Optimized Training

To run YOLOv8 training with all Metal (MPS) optimizations applied:

```bash
.venv/bin/python optimization_report/train_optimized.py --config optimization_report/train_optimized.yaml
```
