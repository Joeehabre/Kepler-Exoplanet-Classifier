"""Command-line interface for evaluating, inspecting, and batch-vetting Kepler KOIs."""

import argparse
from pathlib import Path
import sys
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.calibration import (
    DEFAULT_THRESHOLDS_PATH,
    OperatingPoint,
    assign_confidence_tier,
    compute_ece,
    load_operating_points,
)
from src.data import DEFAULT_DATA_PATH, load_koi_dataset, split_by_host_star
from src.explain import (
    explain_single_row,
    global_treeshap_importance,
    top_driver_labels,
)
from src.features import engineer_features
from src.models import DEFAULT_MODELS_DIR, LoadedEnsemble

MODEL_LABELS = (
    ("xgboost", "XGBoost (Tuned, depth=6, lr=0.03)"),
    ("resnet_mlp", "ResNet-MLP (Temp. Scaled, T*=1.074)"),
    ("ft_transformer", "FT-Transformer (Temp. Scaled, T*=1.058)"),
    ("ensemble", "Calibrated Ensemble (0.8, 0.1, 0.1)"),
)


def _positive_int(value: str) -> int:
    """Parse a command-line count that must be greater than zero."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _base_columns(ensemble: LoadedEnsemble) -> list[str]:
    return [
        col
        for col in ensemble.preprocessor.feature_names
        if not col.startswith(("eng_", "log_"))
    ]


def evaluate_held_out_test(
    df_test: pd.DataFrame,
    ensemble: LoadedEnsemble,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], pd.DataFrame]:
    """Compute held-out test ranking and calibration metrics across all saved models."""
    x_test = engineer_features(df_test, _base_columns(ensemble))
    y_test = df_test["target"].to_numpy()
    preds_map = ensemble.predict_all(x_test)

    rows = []
    for key, label in MODEL_LABELS:
        probs = preds_map[key]
        hard = (probs >= 0.5).astype(int)
        rows.append({
            "Model": label,
            "ROC-AUC": f"{roc_auc_score(y_test, probs):.4f}",
            "PR-AUC": f"{average_precision_score(y_test, probs):.4f}",
            "F1": f"{f1_score(y_test, hard):.4f}",
            "Precision": f"{precision_score(y_test, hard):.4f}",
            "Recall": f"{recall_score(y_test, hard):.4f}",
            "ECE": f"{compute_ece(y_test, probs):.4f}",
            "Brier": f"{brier_score_loss(y_test, probs):.4f}",
        })
    return pd.DataFrame(rows), preds_map, x_test


def evaluate_operating_modes(
    y_test: np.ndarray,
    ens_probs: np.ndarray,
    points: dict[str, OperatingPoint],
) -> pd.DataFrame:
    """Evaluate locked development-calibrated decision thresholds on the held-out test set."""
    rows = []
    for mode in ("high-recall", "balanced", "high-precision", "ultra-pure"):
        pt = points[mode]
        preds = (ens_probs >= pt.threshold).astype(int)
        tp = int(np.sum((preds == 1) & (y_test == 1)))
        fp = int(np.sum((preds == 1) & (y_test == 0)))
        fn = int(np.sum((preds == 0) & (y_test == 1)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        rows.append({
            "Mode": pt.mode,
            "Criterion": pt.target_criterion,
            "Threshold": f"{pt.threshold:.4f}",
            "Test Precision": f"{prec:.4f}",
            "Test Recall": f"{rec:.4f}",
            "Flagged": f"{int(preds.sum())}/{len(y_test)}",
            "False Pos.": fp,
        })
    return pd.DataFrame(rows)


def evaluate_test_subgroups(
    df_test: pd.DataFrame,
    xgb_probs: np.ndarray,
    ens_probs: np.ndarray,
) -> pd.DataFrame:
    """Compute held-out test classification error across astrophysical failure regimes."""
    y_test = df_test["target"].to_numpy()
    xgb_err = ((xgb_probs >= 0.5).astype(int) != y_test)
    ens_err = ((ens_probs >= 0.5).astype(int) != y_test)

    regimes = [
        ("Overall Held-Out Test Set", np.ones(len(y_test), dtype=bool)),
        ("High SNR (koi_model_snr > 50)", (df_test["koi_model_snr"] > 50).to_numpy()),
        ("Low SNR (koi_model_snr < 12)", (df_test["koi_model_snr"] < 12).to_numpy()),
        ("Missing Stellar Radius (koi_srad NaN)", df_test["koi_srad"].isna().to_numpy()),
        ("Grazing Eclipses (koi_impact > 0.9)", (df_test["koi_impact"] > 0.9).to_numpy()),
        (
            "Evolved Giant Stars (log g < 3.8, R* > 2.5 Rsun)",
            ((df_test["koi_slogg"] < 3.8) & (df_test["koi_srad"] > 2.5)).to_numpy(),
        ),
    ]

    rows = []
    for name, mask in regimes:
        count = int(mask.sum())
        if count == 0:
            continue
        rows.append({
            "Physical Regime": name,
            "Test KOIs": count,
            "XGBoost Error": f"{xgb_err[mask].mean() * 100:.2f}%",
            "Ensemble Error": f"{ens_err[mask].mean() * 100:.2f}%",
        })
    return pd.DataFrame(rows)


def run_evaluate(args: argparse.Namespace) -> int:
    df = load_koi_dataset(args.data)
    df_dev, df_test = split_by_host_star(df)
    ensemble = LoadedEnsemble.from_directory(args.models_dir)
    thresholds_path = Path(args.models_dir) / "operating_thresholds.json"
    points = load_operating_points(
        thresholds_path if thresholds_path.exists() else DEFAULT_THRESHOLDS_PATH
    )

    print(
        f"KOI Snapshot: {len(df):,} rows | "
        f"Dev: {len(df_dev):,} ({df_dev['kepid'].nunique():,} stars) | "
        f"Test: {len(df_test):,} ({df_test['kepid'].nunique():,} stars, 0 shared)"
    )

    metrics_df, preds_map, x_test = evaluate_held_out_test(df_test, ensemble)
    print("\n1. Held-Out Test Set Benchmark (m_test = 1,902)")
    print(metrics_df.to_string(index=False))

    modes_df = evaluate_operating_modes(df_test["target"].to_numpy(), preds_map["ensemble"], points)
    print("\n2. Telescope Follow-Up Operating Modes (Thresholds Locked on Disjoint Dev Cal)")
    print(modes_df.to_string(index=False))

    shap_df = global_treeshap_importance(ensemble, x_test, top_k=args.top_features)
    print(f"\n3. Top {args.top_features} Global Features by Mean |TreeSHAP| Impact")
    print(shap_df.to_string(index=False))

    subgroups_df = evaluate_test_subgroups(df_test, preds_map["xgboost"], preds_map["ensemble"])
    print("\n4. Held-Out Test Astrophysical Subgroup Error Breakdown")
    print(subgroups_df.to_string(index=False))
    return 0


def run_inspect(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.data, comment="#")
    ensemble = LoadedEnsemble.from_directory(args.models_dir)
    thresholds_path = Path(args.models_dir) / "operating_thresholds.json"
    points = load_operating_points(
        thresholds_path if thresholds_path.exists() else DEFAULT_THRESHOLDS_PATH
    )

    query = args.koi.strip().lower()
    mask = df["kepoi_name"].astype(str).str.lower() == query
    if "kepler_name" in df.columns:
        mask = mask | (df["kepler_name"].astype(str).str.lower() == query)

    matches = df.loc[mask]
    if matches.empty:
        print(f"No KOI found matching '{args.koi}'. Try e.g. K00752.01", file=sys.stderr)
        return 1

    row_df = matches.iloc[[0]].reset_index(drop=True)
    row = row_df.iloc[0]
    x_row = engineer_features(row_df, _base_columns(ensemble))
    scores = ensemble.predict_all(x_row)
    ens_prob = float(scores["ensemble"][0])
    tier = assign_confidence_tier(ens_prob, points)

    has_kepler_id = pd.notna(row.get("kepler_name"))
    kepler_label = row["kepler_name"] if has_kepler_id else "Unconfirmed / No Kepler ID"
    has_disp = "koi_disposition" in row and pd.notna(row["koi_disposition"])
    disp = row["koi_disposition"] if has_disp else "Unlabeled"

    print(f"KOI Object      : {row['kepoi_name']} ({kepler_label})")
    print(f"Host Star (KIC) : {row.get('kepid', 'N/A')}")
    print(f"Archive Status  : {disp}")
    print(f"Confidence Tier : {tier}")
    print(
        f"Transit Profile : period={row['koi_period']:.3f} d | "
        f"Rp={row['koi_prad']:.2f} R_earth | "
        f"depth={row['koi_depth']:.1f} ppm | "
        f"SNR={row['koi_model_snr']:.1f}"
    )
    print("-" * 64)
    for key, label in MODEL_LABELS:
        prob = float(scores[key][0])
        verdict = "Potential Exoplanet" if prob >= 0.5 else "False Positive"
        print(f"{label:<41} : {prob:.4f}  ({verdict})")

    if args.explain:
        base_lo, drivers = explain_single_row(ensemble, x_row, top_k=args.top_k)
        print(f"\nTop {len(drivers)} TreeSHAP Physical Drivers (base log-odds = {base_lo:+.3f}):")
        for item in drivers:
            val_str = "NaN" if np.isnan(item.value) else f"{item.value:.4g}"
            direction = "+Planet" if item.shap_log_odds >= 0 else "-FP    "
            print(
                f"  {item.feature:<29} = {val_str:<10} | "
                f"{item.shap_log_odds:+7.3f} ({direction}) | {item.description}"
            )
    return 0


def batch_predict_dataframe(
    raw_df: pd.DataFrame,
    ensemble: LoadedEnsemble,
    points: dict[str, OperatingPoint],
    mode: str = "high-precision",
) -> pd.DataFrame:
    """Score a DataFrame of KOI candidates and attach calibrated tiers and top SHAP driver."""
    if raw_df.empty:
        raise ValueError("Input CSV has no data rows to score")
    if mode not in points:
        raise ValueError(f"Unknown operating mode '{mode}'. Valid: {list(points)}")

    base_cols = _base_columns(ensemble)
    missing = set(base_cols) - set(raw_df.columns)
    if missing:
        preview = ", ".join(sorted(missing)[:5])
        msg = f"Input CSV is missing {len(missing)} required feature columns ({preview}...)"
        raise ValueError(msg)

    x_features = engineer_features(raw_df, base_cols)
    scores = ensemble.predict_all(x_features)
    thresh = points[mode].threshold

    out_cols: dict[str, object] = {}
    for id_col in ("kepid", "kepoi_name", "kepler_name", "koi_disposition"):
        if id_col in raw_df.columns:
            out_cols[id_col] = raw_df[id_col].to_numpy()

    ens_probs = scores["ensemble"]
    out_cols["prob_xgboost"] = np.round(scores["xgboost"], 4)
    out_cols["prob_resnet_mlp"] = np.round(scores["resnet_mlp"], 4)
    out_cols["prob_ft_transformer"] = np.round(scores["ft_transformer"], 4)
    out_cols["prob_ensemble"] = np.round(ens_probs, 4)
    out_cols["decision_mode"] = mode
    out_cols["vetted_planet_candidate"] = (ens_probs >= thresh).astype(int)
    out_cols["confidence_tier"] = [assign_confidence_tier(float(p), points) for p in ens_probs]
    out_cols["top_shap_driver"] = top_driver_labels(ensemble, x_features)

    return pd.DataFrame(out_cols)


def run_predict(args: argparse.Namespace) -> int:
    if not args.input.exists():
        print(f"Input CSV not found: {args.input}", file=sys.stderr)
        return 1

    same_path = args.input.resolve() == args.output.resolve()
    same_file = args.output.exists() and args.input.samefile(args.output)
    if same_path or same_file:
        print("Input and output paths must refer to different files.", file=sys.stderr)
        return 1

    try:
        raw_df = pd.read_csv(args.input, comment="#")
    except pd.errors.EmptyDataError:
        print(f"Input CSV is empty or has no header: {args.input}", file=sys.stderr)
        return 1
    if args.limit is not None:
        raw_df = raw_df.head(args.limit).reset_index(drop=True)
    if raw_df.empty:
        print(f"Input CSV has no data rows to score: {args.input}", file=sys.stderr)
        return 1

    ensemble = LoadedEnsemble.from_directory(args.models_dir)
    thresholds_path = Path(args.models_dir) / "operating_thresholds.json"
    points = load_operating_points(
        thresholds_path if thresholds_path.exists() else DEFAULT_THRESHOLDS_PATH
    )

    try:
        scored = batch_predict_dataframe(raw_df, ensemble, points, mode=args.mode)
    except ValueError as exc:
        print(f"Could not score input CSV: {exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.output, index=False)

    pt = points[args.mode]
    n_flagged = int(scored["vetted_planet_candidate"].sum())
    print(
        f"Scored {len(scored):,} KOIs under mode '{args.mode}' "
        f"(threshold={pt.threshold:.4f}) -> {n_flagged:,} flagged for follow-up."
    )
    tier_counts = scored["confidence_tier"].value_counts()
    tier_width = max(30, *(len(str(tier_name)) for tier_name in tier_counts.index))
    for tier_name, count in tier_counts.items():
        print(f"  {tier_name:<{tier_width}} : {int(count):,}")
    print(f"Saved predictions to {args.output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python main.py",
        description="NASA Kepler Exoplanet Candidate Vetting CLI (Ensemble + TreeSHAP).",
    )
    sub = parser.add_subparsers(dest="command")

    p_eval = sub.add_parser(
        "evaluate",
        help="Reproduce the held-out test benchmark, operating thresholds, and TreeSHAP ranking.",
    )
    p_eval.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    p_eval.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    p_eval.add_argument("--top-features", type=_positive_int, default=10)

    p_insp = sub.add_parser(
        "inspect",
        help="Inspect a KOI by kepoi_name or kepler_name (with optional TreeSHAP explanation).",
    )
    p_insp.add_argument(
        "koi",
        type=str,
        help="KOI or Kepler ID (e.g. K00752.01 or 'Kepler-227 b').",
    )
    p_insp.add_argument("--explain", action="store_true", help="Show top TreeSHAP feature drivers.")
    p_insp.add_argument(
        "--top-k",
        type=_positive_int,
        default=8,
        help="Number of SHAP drivers to display.",
    )
    p_insp.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    p_insp.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)

    p_pred = sub.add_parser(
        "predict",
        help="Batch-score a KOI CSV and export calibrated confidence tiers + top SHAP drivers.",
    )
    p_pred.add_argument("--input", type=Path, required=True, help="Input KOI CSV file.")
    p_pred.add_argument("--output", type=Path, required=True, help="Destination CSV path.")
    p_pred.add_argument(
        "--mode",
        choices=("high-recall", "balanced", "high-precision", "ultra-pure"),
        default="high-precision",
        help="Operating threshold mode (default: high-precision).",
    )
    p_pred.add_argument(
        "--limit",
        type=_positive_int,
        default=None,
        help="Optional positive maximum number of rows to score.",
    )
    p_pred.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command in (None, "evaluate"):
        if args.command is None:
            args = parser.parse_args(["evaluate"])
        return run_evaluate(args)
    if args.command == "inspect":
        return run_inspect(args)
    if args.command == "predict":
        return run_predict(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
