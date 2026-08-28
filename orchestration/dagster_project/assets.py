"""Dagster asset graph for the IRRBB sigmoid pass-through demo.

    simulated_deposit_panel ----\
                                  >--> materialized_features --> pass_through_model --> pass_through_inference
    feast_feature_registry ----/

Each asset is a thin orchestration wrapper around functions in the
`irrbb_demo` package -- Dagster's job here is scheduling/visualizing/
retrying the pipeline, not owning the business logic.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import dagster as dg
import mlflow
import pandas as pd
from feast import FeatureStore

from irrbb_demo.config import (
    FEATURE_REPO_PATH,
    MLFLOW_REGISTERED_MODEL_NAME,
    MLFLOW_TRACKING_URI,
)
from irrbb_demo.feast_utils import feast_apply, feast_materialize, reassert_sqlite_converters
from irrbb_demo.features import RAW_PANEL_PATH, generate_and_write_datasets
from irrbb_demo.mlflow_utils import load_latest_model, train_and_log
from irrbb_demo.simulate import SEGMENT


@dg.asset(group_name="ingestion", description="Simulate the monthly market-rate / deposit-rate panel.")
def simulated_deposit_panel() -> dg.MaterializeResult:
    raw_path, feature_path = generate_and_write_datasets()
    df = pd.read_parquet(raw_path)
    return dg.MaterializeResult(
        metadata={
            "rows": len(df),
            "date_min": str(df["event_timestamp"].min()),
            "date_max": str(df["event_timestamp"].max()),
            "raw_path": dg.MetadataValue.path(str(raw_path)),
            "feature_path": dg.MetadataValue.path(str(feature_path)),
            "preview": dg.MetadataValue.md(df.head(5).to_markdown(index=False)),
        }
    )


@dg.asset(group_name="feature_store", description="Register entities/feature views with Feast (`feast apply`).")
def feast_feature_registry() -> dg.MaterializeResult:
    log = feast_apply()
    return dg.MaterializeResult(metadata={"feast_apply_log": dg.MetadataValue.md(f"```\n{log}\n```")})


@dg.asset(
    group_name="feature_store",
    deps=[simulated_deposit_panel, feast_feature_registry],
    description="Materialize features into the local SQLite online store (feast materialize).",
)
def materialized_features() -> dg.MaterializeResult:
    raw = pd.read_parquet(RAW_PANEL_PATH)
    start = raw["event_timestamp"].min().isoformat()
    end = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
    log = feast_materialize(start, end)
    return dg.MaterializeResult(metadata={"feast_materialize_log": dg.MetadataValue.md(f"```\n{log}\n```")})


@dg.asset(
    group_name="modeling",
    deps=[materialized_features],
    description="Pull point-in-time features from Feast, fit the sigmoid pass-through curve, log+register with MLflow.",
)
def pass_through_model() -> dg.MaterializeResult:
    store = FeatureStore(repo_path=FEATURE_REPO_PATH)
    raw = pd.read_parquet(RAW_PANEL_PATH)
    entity_df = raw[["event_timestamp", "segment", "deposit_rate"]]

    train_df = store.get_historical_features(
        entity_df=entity_df,
        features=["market_rate_features:market_rate"],
    ).to_df()

    run_id = train_and_log(train_df, register=True, extra_tags={"source": "dagster"})

    run = mlflow.get_run(run_id)

    return dg.MaterializeResult(
        metadata={
            "mlflow_run_id": run_id,
            "mlflow_run_url": dg.MetadataValue.url(f"{MLFLOW_TRACKING_URI}/#/experiments/{run.info.experiment_id}/runs/{run_id}"),
            "registered_model": MLFLOW_REGISTERED_MODEL_NAME,
            "n_training_rows": len(train_df),
            "fitted_params": dg.MetadataValue.md(
                "\n".join(f"- **{k}**: {v}" for k, v in run.data.params.items())
            ),
            "metrics": dg.MetadataValue.md(
                "\n".join(f"- **{k}**: {v:.4f}" for k, v in run.data.metrics.items())
            ),
        }
    )


@dg.asset(
    group_name="modeling",
    deps=[pass_through_model],
    description="Score a market-rate stress grid + the latest online rate with the registered model.",
)
def pass_through_inference() -> dg.MaterializeResult:
    store = FeatureStore(repo_path=FEATURE_REPO_PATH)
    model = load_latest_model()

    reassert_sqlite_converters()
    online = store.get_online_features(
        features=["market_rate_features:market_rate"],
        entity_rows=[{"segment": SEGMENT}],
    ).to_dict()
    current_rate = online["market_rate"][0]

    scenario_rates = [-1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, current_rate]
    scenario_df = pd.DataFrame({"market_rate": sorted(set(scenario_rates))})
    predictions = model.predict(scenario_df)
    result = pd.concat([scenario_df, predictions], axis=1)

    out_path = f"{FEATURE_REPO_PATH}/../data/inference_results.parquet"
    result.to_parquet(out_path, index=False)

    current_row = result.loc[result["market_rate"] == current_rate].iloc[0]
    summary = (
        f"**Current market rate:** {current_rate:.2f}%  \n"
        f"**Predicted deposit rate:** {current_row['predicted_deposit_rate']:.2f}%  \n"
        f"**Predicted marginal pass-through:** {current_row['predicted_pass_through']:.2f}"
    )

    return dg.MaterializeResult(
        metadata={
            "summary": dg.MetadataValue.md(summary),
            "scenarios": dg.MetadataValue.md(result.round(3).to_markdown(index=False)),
            "output_path": dg.MetadataValue.path(out_path),
        }
    )
