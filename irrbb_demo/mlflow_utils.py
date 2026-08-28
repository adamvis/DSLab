"""MLflow tracking / registry helpers for the sigmoid pass-through model.

Wraps SigmoidPassThroughModel as an mlflow.pyfunc model so it can be logged,
versioned in the model registry, and reloaded later purely from its MLflow
URI for inference -- exactly the workflow used for a "real" model, just with
four parameters instead of a neural net.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.pyfunc import PythonModel

from irrbb_demo.config import (
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_REGISTERED_MODEL_NAME,
    MLFLOW_TRACKING_URI,
    apply_minio_env_for_mlflow,
)
from irrbb_demo.model import SigmoidPassThroughModel


class SigmoidPassThroughPyFunc(PythonModel):
    """mlflow.pyfunc wrapper: input a `market_rate` column, output predicted
    deposit rate and marginal pass-through for each row."""

    def __init__(self, model: SigmoidPassThroughModel):
        self._model = model

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        rate = model_input["market_rate"].to_numpy(dtype=float)
        return pd.DataFrame(
            {
                "predicted_deposit_rate": self._model.predict(rate),
                "predicted_pass_through": self._model.pass_through(rate),
            }
        )


def configure_mlflow() -> None:
    apply_minio_env_for_mlflow()
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)


def _curve_plot(train_df: pd.DataFrame, model: SigmoidPassThroughModel) -> plt.Figure:
    r_grid = np.linspace(train_df["market_rate"].min() - 0.5, train_df["market_rate"].max() + 0.5, 200)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].scatter(
        train_df["market_rate"], train_df["deposit_rate"], s=12, alpha=0.45, color="#898781", label="observed"
    )
    axes[0].plot(r_grid, model.predict(r_grid), color="#2a78d6", linewidth=2, label="fitted sigmoid")
    axes[0].set_xlabel("market rate (%)")
    axes[0].set_ylabel("deposit rate (%)")
    axes[0].set_title("Deposit rate vs. market rate")
    axes[0].legend()

    axes[1].plot(r_grid, model.pass_through(r_grid), color="#eb6834", linewidth=2)
    axes[1].set_xlabel("market rate (%)")
    axes[1].set_ylabel("d(deposit rate) / d(market rate)")
    axes[1].set_title("Implied marginal pass-through beta(r)")

    fig.tight_layout()
    return fig


def train_and_log(
    train_df: pd.DataFrame,
    register: bool = True,
    extra_tags: dict | None = None,
) -> str:
    """Fit the sigmoid pass-through model and log/register it with MLflow.

    `train_df` must have `market_rate` and `deposit_rate` columns (typically
    the result of a Feast get_historical_features() join). Returns the MLflow
    run id.
    """
    configure_mlflow()

    model = SigmoidPassThroughModel().fit(train_df["market_rate"], train_df["deposit_rate"])
    metrics = model.metrics(train_df["market_rate"], train_df["deposit_rate"])

    with mlflow.start_run(tags=extra_tags) as run:
        mlflow.log_params(model.to_dict())
        mlflow.log_metrics(metrics)
        mlflow.log_param("n_obs", len(train_df))

        fig = _curve_plot(train_df, model)
        mlflow.log_figure(fig, "pass_through_curve.png")
        plt.close(fig)

        sample_input = train_df[["market_rate"]].head(5)
        sample_output = SigmoidPassThroughPyFunc(model).predict(None, sample_input)
        signature = infer_signature(sample_input, sample_output)

        mlflow.pyfunc.log_model(
            artifact_path="model",
            python_model=SigmoidPassThroughPyFunc(model),
            signature=signature,
            input_example=sample_input,
            registered_model_name=MLFLOW_REGISTERED_MODEL_NAME if register else None,
        )

        return run.info.run_id


def load_latest_model() -> mlflow.pyfunc.PyFuncModel:
    configure_mlflow()
    client = mlflow.MlflowClient()
    versions = client.search_model_versions(f"name='{MLFLOW_REGISTERED_MODEL_NAME}'")
    if not versions:
        raise RuntimeError(f"No registered versions found for '{MLFLOW_REGISTERED_MODEL_NAME}'")
    latest = max(versions, key=lambda v: int(v.version))
    uri = f"models:/{MLFLOW_REGISTERED_MODEL_NAME}/{latest.version}"
    return mlflow.pyfunc.load_model(uri)
