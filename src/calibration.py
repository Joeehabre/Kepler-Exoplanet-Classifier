"""Expected Calibration Error, Temperature Scaling, and operating-point thresholds."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import precision_recall_curve

from src.data import REPO_ROOT

DEFAULT_THRESHOLDS_PATH = REPO_ROOT / "models" / "operating_thresholds.json"


@dataclass(frozen=True)
class OperatingPoint:
    """Locked decision threshold calibrated on development out-of-fold predictions."""

    mode: str
    label: str
    threshold: float
    target_criterion: str
    dev_precision: float
    dev_recall: float


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute 10-bin Expected Calibration Error with boundary-safe binning at p = 1.0."""
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)
    if y_true_arr.shape != y_prob_arr.shape:
        raise ValueError("y_true and y_prob must have identical shapes")
    if y_true_arr.size == 0:
        raise ValueError("Cannot compute ECE on empty arrays")

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(y_prob_arr, bins, right=False) - 1, 0, n_bins - 1)

    ece = 0.0
    total = len(y_true_arr)
    for bin_idx in range(n_bins):
        mask = bin_ids == bin_idx
        if np.any(mask):
            acc = np.mean(y_true_arr[mask])
            conf = np.mean(y_prob_arr[mask])
            ece += np.abs(acc - conf) * (np.sum(mask) / total)
    return float(ece)


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Convert raw logits to calibrated probabilities using temperature T > 0."""
    if temperature <= 0:
        raise ValueError(f"Temperature must be positive, got {temperature}")
    scaled = np.clip(np.asarray(logits, dtype=np.float64) / temperature, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-scaled))


def fit_temperature_scaling(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit post-hoc scalar temperature T* minimizing binary cross-entropy on inner logits."""
    logits_arr = np.asarray(logits, dtype=np.float64)
    y_true_arr = np.asarray(y_true, dtype=np.float64)

    def nll_objective(params: np.ndarray) -> float:
        temp = float(params[0])
        probs = apply_temperature(logits_arr, temp)
        probs = np.clip(probs, 1e-7, 1.0 - 1e-7)
        bce = y_true_arr * np.log(probs) + (1.0 - y_true_arr) * np.log(1.0 - probs)
        return float(-np.mean(bce))

    result = minimize(nll_objective, x0=[1.0], bounds=[(0.05, 10.0)], method="L-BFGS-B")
    return float(result.x[0])


def calibrate_precision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_precision: float,
) -> float:
    """Select the lowest threshold (highest recall) meeting target_precision on validation data."""
    if not 0.0 < target_precision <= 1.0:
        raise ValueError("target_precision must lie in (0, 1]")
    precisions, _, thresholds = precision_recall_curve(y_true, y_prob)
    # precision_recall_curve appends precision=1.0, recall=0.0 at index -1 with no threshold entry.
    valid = np.where(precisions[:-1] >= target_precision)[0]
    if valid.size == 0:
        return float(thresholds[-1])
    return float(thresholds[valid[0]])


def calibrate_recall_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_recall: float,
) -> float:
    """Select the highest threshold (highest precision) meeting target_recall on validation data."""
    if not 0.0 < target_recall <= 1.0:
        raise ValueError("target_recall must lie in (0, 1]")
    _, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    valid = np.where(recalls[:-1] >= target_recall)[0]
    if valid.size == 0:
        return float(thresholds[0])
    return float(thresholds[valid[-1]])


def fit_operating_points(y_val: np.ndarray, probs_val: np.ndarray) -> Dict[str, OperatingPoint]:
    """Fit the four telescope vetting operating thresholds strictly on validation/OOF scores."""
    y_arr = np.asarray(y_val, dtype=int)
    p_arr = np.asarray(probs_val, dtype=np.float64)

    specs = [
        (
            "high-recall",
            "High-Recall Screening",
            calibrate_recall_threshold(y_arr, p_arr, 0.95),
            "Dev OOF Recall >= 95%",
        ),
        (
            "balanced",
            "Balanced Default",
            0.50,
            "Fixed p >= 0.50",
        ),
        (
            "high-precision",
            "High-Precision Follow-Up",
            calibrate_precision_threshold(y_arr, p_arr, 0.95),
            "Dev OOF Precision >= 95%",
        ),
        (
            "ultra-pure",
            "Ultra-Pure Spectroscopy",
            calibrate_precision_threshold(y_arr, p_arr, 0.98),
            "Dev OOF Precision >= 98%",
        ),
    ]

    points: Dict[str, OperatingPoint] = {}
    for mode, label, thresh, criterion in specs:
        preds = (p_arr >= thresh).astype(int)
        tp = int(np.sum((preds == 1) & (y_arr == 1)))
        fp = int(np.sum((preds == 1) & (y_arr == 0)))
        fn = int(np.sum((preds == 0) & (y_arr == 1)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        points[mode] = OperatingPoint(
            mode=mode,
            label=label,
            threshold=round(float(thresh), 4),
            target_criterion=criterion,
            dev_precision=round(float(prec), 4),
            dev_recall=round(float(rec), 4),
        )
    return points


def load_operating_points(
    json_path: Path | str = DEFAULT_THRESHOLDS_PATH,
) -> Dict[str, OperatingPoint]:
    """Load locked development-calibrated operating points from JSON."""
    with open(json_path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    return {
        key: OperatingPoint(
            mode=key,
            label=item["label"],
            threshold=float(item["threshold"]),
            target_criterion=item["target_criterion"],
            dev_precision=float(item["dev_precision"]),
            dev_recall=float(item["dev_recall"]),
        )
        for key, item in raw.items()
    }


def assign_confidence_tier(prob: float, points: Dict[str, OperatingPoint]) -> str:
    """Assign a tier that describes the development-calibrated threshold target."""
    if prob >= points["ultra-pure"].threshold:
        return "Ultra-Pure (98% precision target)"
    if prob >= points["high-precision"].threshold:
        return "High-Precision (95% precision target)"
    if prob >= points["balanced"].threshold:
        return "Standard Candidate (>=0.50)"
    if prob >= points["high-recall"].threshold:
        return "Low-Confidence / Ambiguous"
    return "Likely False Positive"
