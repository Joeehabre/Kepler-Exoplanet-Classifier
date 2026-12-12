"""Pytest configuration ensuring safe OpenMP threading when loading PyTorch + XGBoost on macOS."""

import os
import sys

if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
