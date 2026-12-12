"""Leak-free NASA Kepler Objects of Interest (KOI) vetting pipeline."""

import os
import sys

if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")

from src.calibration import (  # noqa: E402
    OperatingPoint,
    apply_temperature,
    assign_confidence_tier,
    calibrate_precision_threshold,
    calibrate_recall_threshold,
    compute_ece,
    fit_operating_points,
    fit_temperature_scaling,
    load_operating_points,
)
from src.data import (  # noqa: E402
    DEFAULT_DATA_PATH,
    ID_METADATA_COLS,
    LEAKAGE_COLS,
    SEED,
    load_koi_dataset,
    split_by_host_star,
)
from src.features import (  # noqa: E402
    SKEW_COLS,
    PortableNeuralPreprocessor,
    engineer_features,
    select_base_features,
    select_core_physical_features,
)

__all__ = [
    "DEFAULT_DATA_PATH",
    "ID_METADATA_COLS",
    "LEAKAGE_COLS",
    "SEED",
    "SKEW_COLS",
    "OperatingPoint",
    "PortableNeuralPreprocessor",
    "apply_temperature",
    "assign_confidence_tier",
    "calibrate_precision_threshold",
    "calibrate_recall_threshold",
    "compute_ece",
    "engineer_features",
    "fit_operating_points",
    "fit_temperature_scaling",
    "load_koi_dataset",
    "load_operating_points",
    "select_base_features",
    "select_core_physical_features",
    "split_by_host_star",
]
