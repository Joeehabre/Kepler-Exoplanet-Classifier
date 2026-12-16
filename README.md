# Kepler Exoplanet Classifier

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.12%2B-blue?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/XGBoost-189AB4?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge"/>
</p>

![CI](https://github.com/Joeehabre/Kepler-Exoplanet-Classifier/actions/workflows/ci.yml/badge.svg)

An end-to-end machine learning pipeline and CLI tool for vetting **NASA Kepler Objects of Interest (KOIs)** across **9,564** transit observations (**8,214** host stars, **153** raw archive columns) into **Potential Exoplanets** (`CONFIRMED` + `CANDIDATE`, `49.40%`) vs. **False Positives** (`50.60%`).

Because ground-based radial-velocity spectroscopy is scarce, transit vetting models need both strong ranking precision and calibrated probabilities on unseen star systems. This project audits out post-disposition archive leakage, enforces host-star grouped splitting (`kepid`), benchmarks classical tree ensembles against deep tabular neural networks (**ResNet-MLP** and **FT-Transformer**) calibrated via disjoint inner-star **Temperature Scaling**, and ships a standalone CLI with **exact TreeSHAP explanations**, **precision-targeted follow-up modes**, and **batch CSV vetting**.

---

## Features

| Capability | Details |
|---|---|
| **Leak-free data pipeline** | Strips 7 post-vetting archive flags (`koi_score`, `koi_fpflag_*`, dispositions) and splits strictly by host star (`kepid`) with 0 shared stars |
| **Physics feature engineering** | Adds 8 transit-physics ratios and log transforms (`eng_depth_radius_consistency`, `eng_duty_cycle`, clipped `log1p`) on top of 103 base columns |
| **Calibrated tree + neural ensemble** | Combines tuned XGBoost with PyTorch ResNet-MLP and FT-Transformer models calibrated via disjoint 15% inner-star Temperature Scaling |
| **Exact TreeSHAP explanations** | Per-candidate local feature attributions (`inspect <KOI> --explain`) and global log-odds feature rankings using native C++ TreeSHAP |
| **Telescope operating modes** | Four locked dev-calibrated thresholds (`high-recall`, `balanced`, `high-precision` >=95%, `ultra-pure` >=98%) for real follow-up queues |
| **Batch CSV vetting** | `predict` command scores labeled or unlabeled KOI CSVs into confidence tiers alongside each candidate's top SHAP driver |
| **Portable artifacts & CI** | Cross-version XGBoost JSON, JSON preprocessor statistics, `weights_only=True` PyTorch checkpoints, and automated `pytest` verification |

---

## Held-Out Test Set Results

All missingness filters, hyperparameter searches, temperature parameters, ensemble weights, and decision thresholds were locked strictly on the **80% development set** (`7,662` KOIs across `6,571` host stars) before evaluating once on the **20% held-out test set** (`1,902` KOIs across `1,643` unseen host stars, `0` shared stars):

| Model | Capacity | Latency / 1k KOIs | ROC-AUC | PR-AUC | F1 | Precision | Recall | ECE (↓) | Brier (↓) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression (`C = 1.0`) | 210 weights | 9.99 ms | 0.9525 | 0.9475 | 0.8686 | 0.8480 | 0.8903 | 0.0376 | 0.0868 |
| Random Forest (`500` trees, `depth = 16`) | 360,068 nodes | 107.39 ms | 0.9665 | 0.9671 | 0.8933 | 0.9099 | 0.8773 | 0.0413 | 0.0742 |
| **XGBoost** (`500` trees, `depth = 6`, `lr = 0.03`) | 500 boosted trees | 24.91 ms | 0.9707 | 0.9699 | 0.9041 | 0.9126 | 0.8958 | 0.0189 | 0.0677 |
| ResNet-MLP (Temp. Scaled, `T* = 1.074`) | 68,993 params | **6.51 ms** | 0.9627 | 0.9629 | 0.8764 | 0.8911 | 0.8621 | 0.0258 | 0.0776 |
| FT-Transformer (Temp. Scaled, `T* = 1.058`) | 30,593 params | 48.95 ms | 0.9629 | 0.9625 | 0.8815 | 0.8868 | 0.8762 | 0.0219 | 0.0771 |
| **Calibrated Ensemble (`0.8 / 0.1 / 0.1`)** | 500 trees + 99,586 params | 80.37 ms | **0.9710** | **0.9703** | **0.9047** | **0.9127** | **0.8969** | **0.0156** | **0.0669** |

*(Latency profiled end-to-end on T4 GPU runtime, including median imputation, scaling, forward pass, and temperature scaling.)*

**ROC and Precision-Recall curves across the 1,902 held-out test KOIs:**

![Held-Out Test ROC and PR Curves](figures/fig1_roc_pr_curves.png)

**10-bin Reliability Diagram (disjoint inner-star calibration) and CV ROC-AUC vs. fit-time trade-off:**

![Reliability Diagram and Complexity Trade-Off](figures/fig2_diagnostics_calibration.png)

**Global TreeSHAP feature importance and precision-targeted operating points:**

![TreeSHAP Feature Importance and Operating Thresholds](figures/fig3_feature_importance_thresholds.png)

### Key Findings

- **Boosted trees win standalone**: Tuned XGBoost (`0.9707` test ROC-AUC) outperforms standalone ResNet-MLP (`0.9627`) and FT-Transformer (`0.9629`) on heterogeneous tabular astrophysics data.
- **Disjoint calibration improves probability reliability**: Fitting Temperature Scaling strictly on a 15% inner host-star split lowers held-out test ECE on both neural models (`0.0287 -> 0.0258` on ResNet-MLP; `0.0253 -> 0.0219` on FT-Transformer). Blending `0.8 XGBoost + 0.1 ResNet-MLP + 0.1 FT-Transformer` cuts test ECE by **17.5%** (`0.0189 -> 0.0156`), lowers Brier score (`0.0669`), and nudges ROC-AUC to `0.9710`.
- **Engineered physics ranks in the top 5 drivers**: Exact TreeSHAP attribution places astrometric centroid offsets (`koi_dikco_msky`, `koi_fwm_stat_sig`), planetary radius (`koi_prad`), and the engineered orbital duty cycle (`eng_duty_cycle`) among the strongest signals separating real planets from background eclipsing binaries.

---

## Telescope Follow-Up Operating Modes

Decision thresholds are calibrated strictly on the disjoint development calibration split (stored in [`models/operating_thresholds.json`](models/operating_thresholds.json)) and evaluated out-of-sample on the untouched test set (`1,902` KOIs):

| Mode | Calibration Target | Locked Threshold | Test Precision | Test Recall | Flagged (of 1,902) | False Positives |
|---|---|---:|---:|---:|---:|---:|
| `high-recall` | Dev Cal Recall >= 95% | `0.4295` | 88.99% | **91.31%** | 945 | 104 |
| `balanced` | Fixed `p >= 0.50` | `0.5000` | 91.27% | 89.69% | 905 | 79 |
| `high-precision` | Dev Cal Precision >= 95% | `0.7211` | **95.09%** | 81.98% | 794 | 39 |
| `ultra-pure` | Dev Cal Precision >= 98% | `0.9077` | **97.53%** | 72.75% | 687 | **17** |

Moving from the default `0.50` threshold to `ultra-pure` (`0.9077`) cuts held-out false positives by **78.5%** (`79 -> 17`) while still recovering `72.8%` of true exoplanet candidates for priority telescope scheduling.

---

## Ablations & Astrophysical Failure Regimes

### Methodological Ablations (5-Fold CV on Development Set, XGBoost)

| Experiment | Scope | ROC-AUC | PR-AUC | Delta ROC-AUC |
|---|---|---:|---:|---:|
| Host-star grouped CV (baseline) | 7,662 rows, 111 features | `0.9711 ± 0.0032` | `0.9723 ± 0.0042` | Baseline |
| Naive random 5-fold CV (star leakage) | 7,662 rows, 111 features | `0.9716 ± 0.0038` | `0.9728 ± 0.0036` | `+0.0005` |
| Verified dispositions only (`CONFIRMED` vs. `FP`) | 6,079 rows, 111 features | `0.9967 ± 0.0014` | `0.9948 ± 0.0015` | `+0.0256` |
| Core physical transit & stellar features only | 7,662 rows, 81 features | `0.9393 ± 0.0070` | `0.9418 ± 0.0081` | `-0.0318` |

Stripping the 30 pipeline centroid, flux-weighting, and MES diagnostics (`koi_dicco_*`, `koi_dikco_*`, `koi_fwm_*`, `koi_max_mult_ev`) drops ROC-AUC by **3.18 points**, matching the TreeSHAP ranking where centroid offsets lead global importance.

### Where Models Fail (Out-of-Fold Error Breakdown)

| Astrophysical Regime | Dev KOIs | XGBoost Error | Ensemble Error | Root Cause |
|---|---:|---:|---:|---|
| High SNR (`koi_model_snr > 50`) | 2,310 | 4.29% | 4.33% | Clean transit geometry and centroid measurements |
| **Overall Development Set** | **7,662** | **9.96%** | **9.75%** | Aggregate error rate across all KOIs |
| Grazing gas-giant mimics (`b > 0.9`, `Rp` in `[8, 22] R_earth`) | 231 | 12.99% | 12.99% | V-shaped grazing eclipsing binaries mimic giant planets |
| Evolved giant stars (`log g < 3.8`, `R* > 2.5 R_sun`) | 549 | 16.94% | 17.30% | Large stellar radii dilute observed transit depth |
| Weak signals (`koi_model_snr < 12`) | 1,816 | 21.15% | 20.37% | Low signal-to-noise transits (~5× high-SNR error) |
| Missing stellar radius (`koi_srad` NaN) | 288 | 28.47% | 27.78% | Radius-to-depth scaling breaks down under imputation |

---

## Quick Start

**Requirements:** Python 3.12+

```bash
git clone https://github.com/Joeehabre/Kepler-Exoplanet-Classifier.git
cd Kepler-Exoplanet-Classifier

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

For Linux CPU-only environments, use these commands instead of the `pip install -r requirements.txt` line above to avoid pulling in GPU runtime libraries (the CI workflow uses this approach):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
pip install -r requirements.txt
```

### 1. Reproduce the locked held-out test benchmark (~1 second on CPU)

```bash
python main.py evaluate
```

### 2. Inspect a single candidate with exact TreeSHAP explanations

```bash
python main.py inspect K00752.01 --explain
```

```
KOI Object      : K00752.01 (Kepler-227 b)
Host Star (KIC) : 10797460
Archive Status  : CONFIRMED
Confidence Tier : Ultra-Pure (98% precision target)
Transit Profile : period=9.488 d | Rp=2.26 R_earth | depth=615.8 ppm | SNR=35.8
----------------------------------------------------------------
XGBoost (Tuned, depth=6, lr=0.03)         : 0.9988  (Potential Exoplanet)
ResNet-MLP (Temp. Scaled, T*=1.074)       : 0.9992  (Potential Exoplanet)
FT-Transformer (Temp. Scaled, T*=1.058)   : 0.9919  (Potential Exoplanet)
Calibrated Ensemble (0.8, 0.1, 0.1)       : 0.9981  (Potential Exoplanet)

Top 6 TreeSHAP Physical Drivers (base log-odds = -0.023):
  koi_dikco_msky                = 0.32       |  +0.820 (+Planet) | PRF centroid offset from KIC position (arcsec)
  koi_smet_err2                 = -0.15      |  +0.683 (+Planet) | Host-star metallicity lower uncertainty
  koi_prad                      = 2.26       |  +0.405 (+Planet) | Planetary radius (Earth radii)
  koi_count                     = 2          |  +0.381 (+Planet) | Number of candidate planets in system
  koi_fwm_stat_sig              = 0.002      |  +0.335 (+Planet) | Flux-weighted centroid offset significance
  koi_dicco_msky                = 0.2        |  +0.253 (+Planet) | Difference-image centroid offset (arcsec)
```

### 3. Batch-vet a CSV of KOI observations (labeled or unlabeled)

```bash
python main.py predict \
  --input data/cumulative.csv \
  --output vetted_candidates.csv \
  --mode high-precision \
  --limit 100
```

Exports calibrated probabilities (`prob_xgboost`, `prob_resnet_mlp`, `prob_ft_transformer`, `prob_ensemble`), binary follow-up flag (`vetted_planet_candidate`), confidence tier, and the #1 TreeSHAP physical driver (`top_shap_driver`) for every row.

### 4. Run the test suite

```bash
pytest -v
```

Full training, hyperparameter tuning, ablation loops, and weight export live in [`notebooks/training_and_ablations.ipynb`](notebooks/training_and_ablations.ipynb).

---

## Project Structure

```
Kepler-Exoplanet-Classifier/
├── main.py              # CLI entry point: evaluate, inspect, predict
├── src/
│   ├── data.py          # Leakage audit constants, KOI loader, kepid grouped splitting
│   ├── features.py      # Dev missingness filter, 8 physics features, portable JSON preprocessor
│   ├── calibration.py   # Boundary-safe ECE, Temperature Scaling, operating-point thresholds
│   ├── models.py        # PyTorch ResNet-MLP, FT-Transformer, and portable ensemble loader
│   ├── explain.py       # Exact TreeSHAP local & global attributions + feature descriptions
│   └── cli.py           # Subcommands: evaluate, inspect (--explain), batch CSV predict
├── tests/
│   ├── conftest.py
│   └── test_pipeline.py # Pytest suite: leakage, grouping, physics math, SHAP, CLI, reload parity
├── notebooks/
│   └── training_and_ablations.ipynb  # Full training, tuning, ablations & artifact export
├── models/              # Exported XGBoost (.json/.joblib), PyTorch (.pt), preprocessor & thresholds
├── figures/             # 300-DPI ROC/PR, reliability, complexity, TreeSHAP & threshold plots
├── data/
│   └── cumulative.csv   # Committed NASA Exoplanet Archive KOI snapshot (9,564 × 153)
├── pyproject.toml
└── requirements.txt
```

---

## License

[MIT](LICENSE)

*Built by [Joe Habre](https://github.com/Joeehabre)*
