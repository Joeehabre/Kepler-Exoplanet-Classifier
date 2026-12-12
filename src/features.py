"""Feature auditing, domain physics feature engineering, and portable preprocessing."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import ID_METADATA_COLS, LEAKAGE_COLS, REPO_ROOT

DEFAULT_STATS_PATH = REPO_ROOT / "models" / "final_neural_preprocessor_stats.json"

# Ratio R_sun / R_earth used to compute expected transit depth (Rp / R*)^2 in ppm.
EARTH_PER_SOLAR_RADIUS = 109.076

SKEW_COLS = (
    "koi_period",
    "koi_depth",
    "koi_prad",
    "koi_insol",
    "koi_model_snr",
    "koi_duration",
)

VETTING_DIAGNOSTIC_TOKENS = (
    "dicco",
    "dikco",
    "fwm",
    "max_sngle_ev",
    "max_mult_ev",
    "num_transits",
    "tce_plnt_num",
    "count",
)


def select_base_features(df_dev: pd.DataFrame, max_missing_rate: float = 0.50) -> List[str]:
    """Select leak-free numerical base features using missingness computed strictly on df_dev."""
    excluded = set(LEAKAGE_COLS) | set(ID_METADATA_COLS) | {"target"}
    missing_rate = df_dev.isna().mean()
    numeric_cols = df_dev.select_dtypes(include=[np.number]).columns
    return [
        col
        for col in numeric_cols
        if col not in excluded and missing_rate[col] < max_missing_rate
    ]


def select_core_physical_features(base_cols: Iterable[str]) -> List[str]:
    """Remove pipeline centroid, flux-weighting, and MES transit-count vetting statistics."""
    return [
        col
        for col in base_cols
        if not any(token in col for token in VETTING_DIAGNOSTIC_TOKENS)
    ]


def engineer_features(df: pd.DataFrame, base_cols: Sequence[str]) -> pd.DataFrame:
    """Construct domain transit-physics ratios and log1p transforms for right-skewed columns."""
    base = df[list(base_cols)].copy()
    extra = {}

    if {"koi_prad", "koi_srad", "koi_depth"}.issubset(base.columns):
        radius_ratio = base["koi_prad"] / (EARTH_PER_SOLAR_RADIUS * base["koi_srad"])
        expected_depth_ppm = (radius_ratio ** 2) * 1e6
        extra["eng_depth_radius_consistency"] = base["koi_depth"] / (expected_depth_ppm + 1.0)

    if {"koi_duration", "koi_period"}.issubset(base.columns):
        extra["eng_duty_cycle"] = (base["koi_duration"] / 24.0) / (base["koi_period"] + 1e-6)

    for col in SKEW_COLS:
        if col in base.columns:
            extra[f"log_{col}"] = np.log1p(np.clip(base[col], a_min=0, a_max=None))

    if not extra:
        return base
    return pd.concat([base, pd.DataFrame(extra, index=base.index)], axis=1)


def build_sklearn_preprocessor() -> Pipeline:
    """Create the in-fold median imputer (with missingness indicators) and Z-score scaler."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
    ])


@dataclass(frozen=True)
class PortableNeuralPreprocessor:
    """Version-independent median imputer + missingness indicator + Z-score scaler."""

    feature_names: List[str]
    imputer_statistics: np.ndarray
    indicator_features: List[int]
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray

    @classmethod
    def from_json(cls, json_path: Path | str = DEFAULT_STATS_PATH) -> "PortableNeuralPreprocessor":
        with open(json_path, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
        return cls(
            feature_names=list(raw["feature_names"]),
            imputer_statistics=np.asarray(raw["imputer_statistics"], dtype=np.float64),
            indicator_features=list(raw["indicator_features"]),
            scaler_mean=np.asarray(raw["scaler_mean"], dtype=np.float64),
            scaler_scale=np.asarray(raw["scaler_scale"], dtype=np.float64),
        )

    @property
    def output_dim(self) -> int:
        return int(self.scaler_mean.shape[0])

    def transform(self, features_df: pd.DataFrame) -> np.ndarray:
        vals = features_df[self.feature_names].to_numpy(dtype=np.float64, copy=True)
        nan_mask = np.isnan(vals)
        for col_idx, median_val in enumerate(self.imputer_statistics):
            vals[nan_mask[:, col_idx], col_idx] = median_val

        indicators = nan_mask[:, self.indicator_features].astype(np.float64)
        imputed = np.hstack([vals, indicators])
        scaled = (imputed - self.scaler_mean) / self.scaler_scale
        return scaled.astype(np.float32)
