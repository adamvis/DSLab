"""Plain sequential run of the pipeline (simulate -> feast -> train -> infer).

Useful as a fast smoke test and as a Dagster-free fallback: the exact same
`irrbb_demo` functions that back the Dagster asset graph, just called in a
straight line from one script instead of an asset DAG.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
from feast import FeatureStore

from irrbb_demo.config import FEATURE_REPO_PATH
from irrbb_demo.feast_utils import feast_apply, feast_materialize, reassert_sqlite_converters
from irrbb_demo.features import RAW_PANEL_PATH, generate_and_write_datasets
from irrbb_demo.mlflow_utils import load_latest_model, train_and_log
from irrbb_demo.simulate import SEGMENT


def main() -> None:
    print("1/5 simulating market + deposit rate panel...")
    generate_and_write_datasets()

    print("2/5 registering Feast entities/feature views (feast apply)...")
    feast_apply()

    print("3/5 materializing features into the online store...")
    raw = pd.read_parquet(RAW_PANEL_PATH)
    start = raw["event_timestamp"].min().isoformat()
    end = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
    feast_materialize(start, end)

    print("4/5 fitting sigmoid pass-through model + logging/registering to MLflow...")
    store = FeatureStore(repo_path=FEATURE_REPO_PATH)
    entity_df = raw[["event_timestamp", "segment", "deposit_rate"]]
    train_df = store.get_historical_features(
        entity_df=entity_df,
        features=["market_rate_features:market_rate"],
    ).to_df()
    run_id = train_and_log(train_df, register=True, extra_tags={"source": "run_pipeline_cli"})
    print(f"   mlflow run id: {run_id}")

    print("5/5 scoring the latest online market rate with the registered model...")
    reassert_sqlite_converters()
    online = store.get_online_features(
        features=["market_rate_features:market_rate"],
        entity_rows=[{"segment": SEGMENT}],
    ).to_dict()
    current_rate = online["market_rate"][0]

    model = load_latest_model()
    pred = model.predict(pd.DataFrame({"market_rate": [current_rate]})).iloc[0]
    print(
        f"   current market rate: {current_rate:.2f}% -> "
        f"predicted deposit rate: {pred['predicted_deposit_rate']:.2f}%, "
        f"marginal pass-through: {pred['predicted_pass_through']:.2f}"
    )


if __name__ == "__main__":
    main()
