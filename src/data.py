"""Dataset loading, post-vetting leakage audit, and host-star grouped splitting."""

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

SEED = 42
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = REPO_ROOT / "data" / "cumulative.csv"

# Archive columns populated during or after dispositioning that directly encode the label.
LEAKAGE_COLS = (
    "koi_disposition",
    "koi_pdisposition",
    "koi_score",
    "koi_fpflag_nt",
    "koi_fpflag_ss",
    "koi_fpflag_co",
    "koi_fpflag_ec",
)

# Identifiers, catalog names, and text/provenance metadata excluded from numerical modeling.
ID_METADATA_COLS = (
    "rowid",
    "kepid",
    "kepoi_name",
    "kepler_name",
    "koi_tce_delivname",
    "koi_datalink_dvr",
    "koi_datalink_dvs",
    "koi_sparprov",
    "koi_vet_stat",
    "koi_vet_date",
    "koi_disp_prov",
    "koi_comment",
    "koi_fittype",
    "koi_limbdark_mod",
    "koi_parm_prov",
    "koi_trans_mod",
    "koi_quarters",
)


def load_koi_dataset(csv_path: Path | str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the NASA Exoplanet Archive KOI table and attach the binary target column.

    Positive class (1): Potential Exoplanet (CONFIRMED or CANDIDATE).
    Negative class (0): Astrophysical/instrumental FALSE POSITIVE.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"KOI dataset not found at {path}")

    df = pd.read_csv(path, comment="#")
    required = {"kepid", "koi_disposition"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required KOI columns: {sorted(missing)}")

    disposition = df["koi_disposition"].astype("string").str.strip().str.upper()
    valid_dispositions = {"FALSE POSITIVE", "CONFIRMED", "CANDIDATE"}
    unknown = sorted(set(disposition.dropna().unique()) - valid_dispositions)
    missing_count = int(disposition.isna().sum())
    if unknown or missing_count:
        details = []
        if unknown:
            details.append(f"unknown values: {unknown}")
        if missing_count:
            details.append(f"missing values: {missing_count}")
        raise ValueError(
            "Unexpected koi_disposition values (" + "; ".join(details) + "). "
            "Expected only FALSE POSITIVE, CONFIRMED, or CANDIDATE."
        )

    target = disposition.isin({"CONFIRMED", "CANDIDATE"}).astype(int).rename("target")
    return pd.concat([df, target], axis=1)


def split_by_host_star(
    df: pd.DataFrame,
    test_size: float = 0.20,
    seed: int = SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Partition KOIs into development and test sets grouped by host star (kepid)."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    targets = df["target"].to_numpy()
    groups = df["kepid"].to_numpy()
    dev_idx, test_idx = next(splitter.split(df, targets, groups=groups))

    df_dev = df.iloc[dev_idx].reset_index(drop=True)
    df_test = df.iloc[test_idx].reset_index(drop=True)

    shared_stars = set(df_dev["kepid"]).intersection(set(df_test["kepid"]))
    if shared_stars:
        raise RuntimeError(f"Host-star leakage across splits: {len(shared_stars)} shared stars")

    return df_dev, df_test
