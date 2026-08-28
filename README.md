# DSLab

A working demo of a **fully open-source data science stack** — built to show that the
capabilities usually bought from a consultant/vendor platform (feature store, experiment
tracking + model registry, object storage, orchestration) can be assembled from open-source
components and run on a plain laptop: **git bash + [uv](https://docs.astral.sh/uv/) + Python,
no Docker, no WSL.**

The showcase use case is an **IRRBB deposit pass-through model**: how much of a change in
market rates gets passed through to deposit rates. It's usually treated as a constant beta;
here it's modeled as a **sigmoid function of the rate level**, so pass-through is weak near
the floor (deep negative/zero rates) and the cap (high rates), and strongest around an
inflection point — which is closer to how banks actually reprice deposits.

## Stack

| Concern | Consultant/vendor equivalent | Here |
|---|---|---|
| Environment/dependency management | vendor-provided image | **uv** |
| Object storage / artifact store | vendor blob storage | **MinIO** (S3-compatible, single native binary) |
| Experiment tracking + model registry | vendor MLOps platform | **MLflow** |
| Feature store (train/serve consistency) | vendor feature platform | **Feast** (local file + SQLite; swap in Postgres/Redis/BigQuery/etc. for production) |
| Orchestration | vendor scheduler | **Dagster** (`dagster dev` — asset graph + UI) |

**Why Dagster and not Airflow:** Airflow does not run on native Windows at all — its core
modules import Unix-only `pwd`/`fcntl`, so `import airflow` crashes outside Linux/macOS/WSL2.
Since the target demo machines are git-bash-only with no WSL and no Docker, Airflow is not an
option here. Dagster is pip/uv-installable, runs natively on Windows, and gives an equivalent
(arguably more visual) asset-graph UI via `dagster dev`.

## The pipeline

```
simulated_deposit_panel ----\
                              >--> materialized_features --> pass_through_model --> pass_through_inference
feast_feature_registry ----/
```

1. **Simulate** a 20-year monthly market-rate path (sweeping low/negative and high-rate
   regimes) and a deposit rate generated from a *known* sigmoid pass-through curve + noise
   (`irrbb_demo/simulate.py`) — synthetic, so estimation results can be checked against ground
   truth.
2. **Feast**: register entities/feature views (`feast apply`) and materialize engineered
   market-rate features into a local SQLite online store (`feast_repo/`).
3. **Train**: pull point-in-time-correct features via `get_historical_features`, fit the
   4-parameter sigmoid curve (`scipy.optimize.curve_fit`), log params/metrics/plots to MLflow,
   and register the model in the MLflow Model Registry (artifacts stored in MinIO).
4. **Infer**: pull the latest feature values from Feast's *online* store, load the latest
   registered model purely from its MLflow URI, and score current/stress rate scenarios.

The same `irrbb_demo` functions back both the Dagster asset graph
(`orchestration/dagster_project/`) and the narrative notebook
(`notebooks/demo_walkthrough.ipynb`) — one implementation, two ways to demo it.

## Running the demo

Requires `uv` and Python on PATH. No Docker, no WSL.

```bash
./scripts/setup.sh        # one-time: uv sync, download MinIO, generate data, feast apply
```

Then open a separate git-bash terminal per component so all three UIs are visible during the
demo:

```bash
./scripts/start_minio.sh     # MinIO API :9000, console :9001
./scripts/start_mlflow.sh    # MLflow UI :5000
./scripts/start_dagster.sh   # Dagster UI :3000
./scripts/start_notebook.sh  # optional: opens notebooks/demo_walkthrough.ipynb
```

With MinIO and MLflow running, materialize the whole pipeline from the Dagster UI
(`http://127.0.0.1:3000` → Assets → "Materialize all"), or run it headless:

```bash
uv run dagster asset materialize -m orchestration.dagster_project.definitions --select '*'
```

Or skip Dagster entirely and run the same steps as a plain script:

```bash
./scripts/run_pipeline_cli.sh
```

Config (ports, credentials, bucket/experiment names) lives in `.env` (copied from
`.env.example` by `setup.sh`) and is shared by every script, the notebook, and the Dagster
assets.

## Repo layout

```
irrbb_demo/           core package: simulate, features, model, feast/mlflow/minio helpers
feature_repo/         Feast repo (feature_store.yaml, entity/feature-view definitions)
orchestration/        Dagster project (asset graph)
notebooks/            narrative walkthrough notebook
scripts/              setup + one-per-component start scripts (git-bash compatible)
```
