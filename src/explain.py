"""Exact TreeSHAP local and global feature attributions for KOI transit vetting."""

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
import xgboost as xgb

from src.models import LoadedEnsemble

# Human-readable astrophysical descriptions for key NASA Kepler KOI columns.
FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "koi_dikco_msky": "PRF centroid offset from KIC position (arcsec)",
    "koi_dicco_msky": "Difference-image centroid offset (arcsec)",
    "koi_fwm_stat_sig": "Flux-weighted centroid offset significance",
    "koi_prad": "Planetary radius (Earth radii)",
    "koi_prad_err1": "Planetary radius upper uncertainty",
    "koi_smet_err2": "Host-star metallicity lower uncertainty",
    "koi_smet": "Host-star metallicity [Fe/H]",
    "eng_duty_cycle": "Engineered orbital transit duty cycle",
    "eng_depth_radius_consistency": "Engineered depth-to-radius consistency ratio",
    "koi_count": "Number of candidate planets in system",
    "koi_num_transits": "Observed transit count",
    "koi_ror": "Planet-to-star radius ratio (Rp / R*)",
    "koi_dor": "Normalized orbital separation (a / R*)",
    "koi_bin_oedp_sig": "Odd-even transit depth comparison significance",
    "koi_duration_err1": "Transit duration fit uncertainty (hours)",
    "koi_duration": "Transit duration (hours)",
    "koi_depth": "Transit depth (ppm)",
    "koi_period": "Orbital period (days)",
    "koi_model_snr": "Transit signal-to-noise ratio",
    "koi_impact": "Sky-projected impact parameter b",
    "koi_srad": "Host-star radius (Solar radii)",
    "koi_slogg": "Host-star surface gravity log10(g)",
    "koi_steff": "Host-star effective temperature (K)",
    "koi_insol": "Insolation flux (Earth flux)",
    "koi_max_mult_ev": "Multiple event statistic (MES)",
    "koi_max_sngle_ev": "Maximum single event statistic (SES)",
}


@dataclass(frozen=True)
class FeatureContribution:
    """Single-feature TreeSHAP log-odds contribution for one KOI prediction."""

    feature: str
    description: str
    value: float
    shap_log_odds: float


def describe_feature(name: str) -> str:
    """Return a concise astrophysical label for an archive or engineered column."""
    if name in FEATURE_DESCRIPTIONS:
        return FEATURE_DESCRIPTIONS[name]
    if name.startswith("log_"):
        base = name.removeprefix("log_")
        return f"log(1 + x) of {FEATURE_DESCRIPTIONS.get(base, base)}"
    return name


def compute_treeshap_matrix(
    ensemble: LoadedEnsemble,
    features_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact C++ TreeSHAP feature contributions (N, F) and bias vector (N,)."""
    ordered = features_df[ensemble.preprocessor.feature_names]
    dmat = xgb.DMatrix(ordered, nthread=1)
    contribs = ensemble.xgb_booster.predict(dmat, pred_contribs=True)
    return contribs[:, :-1].astype(np.float64), contribs[:, -1].astype(np.float64)


def global_treeshap_importance(
    ensemble: LoadedEnsemble,
    features_df: pd.DataFrame,
    top_k: int = 12,
) -> pd.DataFrame:
    """Rank features by mean absolute TreeSHAP log-odds impact across a dataset."""
    shap_vals, _ = compute_treeshap_matrix(ensemble, features_df)
    mean_abs = np.abs(shap_vals).mean(axis=0)
    names = ensemble.preprocessor.feature_names
    order = np.argsort(mean_abs)[::-1][:top_k]

    rows = []
    for rank, idx in enumerate(order, start=1):
        feat = names[idx]
        rows.append({
            "Rank": rank,
            "Feature": feat,
            "Description": describe_feature(feat),
            "Mean |SHAP| (log-odds)": round(float(mean_abs[idx]), 4),
        })
    return pd.DataFrame(rows)


def explain_single_row(
    ensemble: LoadedEnsemble,
    row_features: pd.DataFrame,
    top_k: int = 8,
) -> tuple[float, List[FeatureContribution]]:
    """Return base log-odds and top-k signed TreeSHAP drivers for a single KOI row."""
    if len(row_features) != 1:
        raise ValueError("explain_single_row expects a single-row DataFrame")

    ordered = row_features[ensemble.preprocessor.feature_names]
    shap_vals, biases = compute_treeshap_matrix(ensemble, ordered)
    row_shap = shap_vals[0]
    row_vals = ordered.iloc[0].to_numpy(dtype=np.float64)

    order = np.argsort(np.abs(row_shap))[::-1][:top_k]
    drivers = [
        FeatureContribution(
            feature=ensemble.preprocessor.feature_names[idx],
            description=describe_feature(ensemble.preprocessor.feature_names[idx]),
            value=float(row_vals[idx]),
            shap_log_odds=float(row_shap[idx]),
        )
        for idx in order
    ]
    return float(biases[0]), drivers


def top_driver_labels(ensemble: LoadedEnsemble, features_df: pd.DataFrame) -> List[str]:
    """Return a compact 'feature (+/-shap)' string of the strongest driver per row."""
    shap_vals, _ = compute_treeshap_matrix(ensemble, features_df)
    names = ensemble.preprocessor.feature_names
    top_indices = np.argmax(np.abs(shap_vals), axis=1)
    labels = []
    for row_i, col_i in enumerate(top_indices):
        delta = shap_vals[row_i, col_i]
        labels.append(f"{names[col_i]} ({delta:+.2f})")
    return labels
