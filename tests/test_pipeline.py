"""Unit and reproducibility tests for the Kepler Exoplanet Classifier pipeline."""

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import roc_auc_score

from src.calibration import (
    apply_temperature,
    assign_confidence_tier,
    compute_ece,
    fit_operating_points,
    fit_temperature_scaling,
    load_operating_points,
)
from src.cli import batch_predict_dataframe, build_parser, main as cli_main, run_predict
from src.data import (
    DEFAULT_DATA_PATH,
    ID_METADATA_COLS,
    LEAKAGE_COLS,
    load_koi_dataset,
    split_by_host_star,
)
from src.explain import (
    compute_treeshap_matrix,
    explain_single_row,
    global_treeshap_importance,
)
from src.features import (
    PortableNeuralPreprocessor,
    engineer_features,
    select_base_features,
    select_core_physical_features,
)
from src.models import (
    ExoplanetFTTransformer,
    ExoplanetResNetMLP,
    LoadedEnsemble,
    count_parameters,
)


@pytest.fixture(scope="module")
def koi_splits():
    df = load_koi_dataset(DEFAULT_DATA_PATH)
    df_dev, df_test = split_by_host_star(df)
    return df, df_dev, df_test


@pytest.fixture(scope="module")
def loaded_ensemble():
    return LoadedEnsemble.from_directory()


def test_dataset_counts_and_zero_host_star_overlap(koi_splits):
    df, df_dev, df_test = koi_splits
    assert len(df) == 9564
    assert int(df["target"].sum()) == 4725
    assert len(df_dev) == 7662
    assert len(df_test) == 1902
    assert df_dev["kepid"].nunique() == 6571
    assert df_test["kepid"].nunique() == 1643
    assert set(df_dev["kepid"]).isdisjoint(set(df_test["kepid"]))


@pytest.mark.parametrize(
    ("disposition", "error_detail"),
    [("UNREVIEWED", "unknown values"), (None, "missing values")],
)
def test_dataset_loader_rejects_unknown_or_missing_dispositions(
    tmp_path, disposition, error_detail
):
    path = tmp_path / "invalid_dispositions.csv"
    pd.DataFrame({"kepid": [1], "koi_disposition": [disposition]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match=error_detail):
        load_koi_dataset(path)


def test_feature_audit_excludes_leakage_and_metadata(koi_splits):
    _, df_dev, _ = koi_splits
    base_cols = select_base_features(df_dev)
    assert len(base_cols) == 103

    forbidden = set(LEAKAGE_COLS) | set(ID_METADATA_COLS) | {"target"}
    assert forbidden.isdisjoint(set(base_cols))

    x_dev = engineer_features(df_dev, base_cols)
    assert x_dev.shape == (7662, 111)

    core_base = select_core_physical_features(base_cols)
    x_core = engineer_features(df_dev, core_base)
    assert x_core.shape[1] == 81


def test_engineered_physics_features_handle_edge_values():
    sample = pd.DataFrame({
        "koi_prad": [1.09076, 10.0],
        "koi_srad": [1.0, np.nan],
        "koi_depth": [101.0, 500.0],
        "koi_duration": [24.0, 0.0],
        "koi_period": [10.0, 0.0],
        "koi_insol": [-3.0, 99.0],
        "koi_model_snr": [15.0, 0.0],
    })
    out = engineer_features(sample, list(sample.columns))
    assert np.isclose(out.loc[0, "eng_depth_radius_consistency"], 101.0 / 101.0)
    assert np.isnan(out.loc[1, "eng_depth_radius_consistency"])
    assert np.isclose(out.loc[0, "eng_duty_cycle"], 1.0 / (10.0 + 1e-6))
    assert out.loc[0, "log_koi_insol"] == 0.0


def test_ece_boundary_and_temperature_scaling():
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.0, 0.0, 1.0, 1.0])
    assert compute_ece(y_true, y_prob, n_bins=10) == pytest.approx(0.0, abs=1e-12)

    rng = np.random.default_rng(42)
    labels = (rng.random(200) > 0.35).astype(int)
    overconfident_logits = np.where(labels == 1, 5.0, -5.0)
    flip_idx = rng.choice(200, size=35, replace=False)
    noisy_labels = labels.copy()
    noisy_labels[flip_idx] = 1 - noisy_labels[flip_idx]

    temp = fit_temperature_scaling(overconfident_logits, noisy_labels)
    assert temp > 1.0
    uncal_ece = compute_ece(noisy_labels, apply_temperature(overconfident_logits, 1.0))
    cal_ece = compute_ece(noisy_labels, apply_temperature(overconfident_logits, temp))
    assert cal_ece < uncal_ece


def test_operating_point_threshold_calibration():
    rng = np.random.default_rng(7)
    y_val = np.concatenate([np.zeros(300, dtype=int), np.ones(300, dtype=int)])
    probs = np.concatenate([
        rng.beta(2.0, 4.5, size=300),
        rng.beta(4.5, 2.0, size=300),
    ])
    points = fit_operating_points(y_val, probs)
    assert points["high-recall"].threshold < points["balanced"].threshold
    assert points["balanced"].threshold < points["high-precision"].threshold
    assert points["high-precision"].threshold <= points["ultra-pure"].threshold
    assert points["high-precision"].dev_precision >= 0.95
    assert points["ultra-pure"].dev_precision >= 0.98
    assert points["high-recall"].dev_recall >= 0.95
    assert assign_confidence_tier(0.999, points) == "Ultra-Pure (98% precision target)"
    assert (
        assign_confidence_tier(points["high-precision"].threshold, points)
        == "High-Precision (95% precision target)"
    )
    assert assign_confidence_tier(0.001, points) == "Likely False Positive"


def test_neural_parameter_counts_and_forward_shapes():
    resnet = ExoplanetResNetMLP(in_features=209)
    ft = ExoplanetFTTransformer(in_features=209)
    assert count_parameters(resnet) == 68993
    assert count_parameters(ft) == 30593

    resnet.eval()
    ft.eval()
    batch = torch.zeros(4, 209, dtype=torch.float32)
    with torch.no_grad():
        assert resnet(batch).shape == (4,)
        assert ft(batch).shape == (4,)


def test_saved_artifacts_reproduce_locked_test_benchmark(koi_splits, loaded_ensemble):
    _, df_dev, df_test = koi_splits
    base_cols = select_base_features(df_dev)
    x_test = engineer_features(df_test, base_cols)
    y_test = df_test["target"].to_numpy()

    preprocessor = PortableNeuralPreprocessor.from_json()
    assert preprocessor.output_dim == 209

    preds = loaded_ensemble.predict_all(x_test)
    assert roc_auc_score(y_test, preds["xgboost"]) == pytest.approx(0.9707, abs=5e-4)
    assert roc_auc_score(y_test, preds["resnet_mlp"]) == pytest.approx(0.9627, abs=5e-4)
    assert roc_auc_score(y_test, preds["ft_transformer"]) == pytest.approx(0.9629, abs=5e-4)
    assert roc_auc_score(y_test, preds["ensemble"]) == pytest.approx(0.9710, abs=5e-4)
    assert compute_ece(y_test, preds["ensemble"]) == pytest.approx(0.0156, abs=5e-4)


def test_treeshap_additivity_and_global_ranking(koi_splits, loaded_ensemble):
    _, df_dev, df_test = koi_splits
    base_cols = select_base_features(df_dev)
    x_sample = engineer_features(df_test.head(10).reset_index(drop=True), base_cols)

    shap_vals, biases = compute_treeshap_matrix(loaded_ensemble, x_sample)
    assert shap_vals.shape == (10, 111)
    reconstructed_probs = 1.0 / (1.0 + np.exp(-(shap_vals.sum(axis=1) + biases)))
    xgb_probs = loaded_ensemble.predict_all(x_sample)["xgboost"]
    assert np.allclose(reconstructed_probs, xgb_probs, atol=1e-5)

    _, drivers = explain_single_row(loaded_ensemble, x_sample.iloc[[0]], top_k=5)
    assert len(drivers) == 5
    top_df = global_treeshap_importance(loaded_ensemble, x_sample, top_k=6)
    assert len(top_df) == 6


def test_batch_predict_handles_unlabeled_kois_and_cli(koi_splits, loaded_ensemble, tmp_path):
    _, _, df_test = koi_splits
    points = load_operating_points()

    unlabeled = df_test.head(12).drop(columns=["koi_disposition", "target"]).copy()
    scored = batch_predict_dataframe(unlabeled, loaded_ensemble, points, mode="high-precision")
    assert len(scored) == 12
    assert "koi_disposition" not in scored.columns
    expected_cols = {
        "prob_ensemble",
        "vetted_planet_candidate",
        "confidence_tier",
        "top_shap_driver",
    }
    assert expected_cols.issubset(scored.columns)

    in_csv = tmp_path / "unlabeled_kois.csv"
    out_csv = tmp_path / "vetted_output.csv"
    unlabeled.to_csv(in_csv, index=False)

    cli_args = ["predict", "--input", str(in_csv), "--output", str(out_csv), "--mode", "ultra-pure"]
    rc = cli_main(cli_args)
    assert rc == 0
    assert out_csv.exists()
    assert len(pd.read_csv(out_csv)) == 12

    assert cli_main(["inspect", "K00752.01", "--explain", "--top-k", "4"]) == 0


def test_predict_refuses_to_overwrite_its_input(tmp_path, capsys):
    input_path = tmp_path / "source.csv"
    input_path.write_text("kepoi_name\nK00752.01\n", encoding="utf-8")
    original = input_path.read_text(encoding="utf-8")
    args = build_parser().parse_args([
        "predict",
        "--input",
        str(input_path),
        "--output",
        str(input_path),
    ])

    assert run_predict(args) == 1
    assert input_path.read_text(encoding="utf-8") == original
    assert "different files" in capsys.readouterr().err


def test_predict_reports_empty_csv_without_creating_output(tmp_path, capsys):
    input_path = tmp_path / "empty.csv"
    output_path = tmp_path / "scored.csv"
    input_path.write_text("", encoding="utf-8")
    args = build_parser().parse_args([
        "predict",
        "--input",
        str(input_path),
        "--output",
        str(output_path),
    ])

    assert run_predict(args) == 1
    assert not output_path.exists()
    assert "empty or has no header" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("command", "option"),
    [
        ("predict", "--limit"),
        ("inspect", "--top-k"),
        ("evaluate", "--top-features"),
    ],
)
@pytest.mark.parametrize("value", ["0", "-2"])
def test_cli_rejects_non_positive_counts(command, option, value):
    base_args = {
        "predict": ["predict", "--input", "input.csv", "--output", "output.csv"],
        "inspect": ["inspect", "K00752.01"],
        "evaluate": ["evaluate"],
    }

    with pytest.raises(SystemExit) as exc_info:
        build_parser().parse_args([*base_args[command], option, value])
    assert exc_info.value.code == 2
