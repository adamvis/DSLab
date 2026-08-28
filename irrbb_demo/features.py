"""Feature engineering shared by the Feast feature repo and the Dagster pipeline.

Keeping this logic in one place (rather than duplicated in notebook cells or
inline in a DAG) is the whole point of promoting it into a feature store:
the same function produces the columns used for offline training and the
values materialized into the online store for inference, so train/serve
skew isn't possible by construction.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from irrbb_demo.simulate import simulate_deposit_dataset

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
FEATURE_REPO_DATA_DIR = Path(__file__).resolve().parent.parent / "feature_repo" / "data"

RAW_PANEL_PATH = RAW_DIR / "deposit_panel.parquet"
FEATURE_VIEW_PATH = FEATURE_REPO_DATA_DIR / "market_rate_features.parquet"

FEATURE_COLUMNS = [
    "market_rate",
    "market_rate_lag_1m",
    "market_rate_ma_3m",
    "market_rate_chg_3m",
]


def build_feature_dataframe(raw: pd.DataFrame) -> pd.DataFrame:
    """Engineer point-in-time features from the raw monthly rate panel."""
    df = raw.sort_values("event_timestamp").copy()
    df["market_rate_lag_1m"] = df.groupby("segment")["market_rate"].shift(1)
    df["market_rate_ma_3m"] = (
        df.groupby("segment")["market_rate"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    )
    df["market_rate_chg_3m"] = df["market_rate"] - df.groupby("segment")["market_rate"].shift(3)

    # Backfill the short warm-up window created by lags/rolling windows so
    # the earliest rows still have usable (if slightly less informative)
    # feature values instead of NaNs.
    for col in ["market_rate_lag_1m", "market_rate_chg_3m"]:
        df[col] = df[col].fillna(df["market_rate"])

    df["created_timestamp"] = df["event_timestamp"]
    cols = ["event_timestamp", "created_timestamp", "segment", *FEATURE_COLUMNS]
    return df[cols].reset_index(drop=True)


def generate_and_write_datasets(n_months: int = 240, seed: int = 42) -> tuple[Path, Path]:
    """Simulate the raw panel and write both the raw (label) and feature parquet files."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    FEATURE_REPO_DATA_DIR.mkdir(parents=True, exist_ok=True)

    raw = simulate_deposit_dataset(n_months=n_months, seed=seed)
    raw.to_parquet(RAW_PANEL_PATH, index=False)

    features = build_feature_dataframe(raw)
    features.to_parquet(FEATURE_VIEW_PATH, index=False)

    return RAW_PANEL_PATH, FEATURE_VIEW_PATH


if __name__ == "__main__":
    raw_path, feat_path = generate_and_write_datasets()
    print(f"wrote raw panel -> {raw_path}")
    print(f"wrote feature view data -> {feat_path}")
