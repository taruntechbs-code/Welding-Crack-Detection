"""Compatibility wrapper: train with optimization_report/train_optimized.yaml.

All training logic lives in scripts/train_yolo.py (single entrypoint). This
wrapper only swaps the default config so older commands keep working.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "optimization_report" / "train_optimized.yaml"

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
import train_yolo  # noqa: E402


if __name__ == "__main__":
    if "--config" not in sys.argv:
        sys.argv += ["--config", str(DEFAULT_CONFIG)]
    train_yolo.main()
