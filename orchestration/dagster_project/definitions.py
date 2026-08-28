import dagster as dg

from orchestration.dagster_project.assets import (
    feast_feature_registry,
    materialized_features,
    pass_through_inference,
    pass_through_model,
    simulated_deposit_panel,
)

irrbb_pass_through_job = dg.define_asset_job(
    name="irrbb_pass_through_job",
    selection=dg.AssetSelection.all(),
)

defs = dg.Definitions(
    assets=[
        simulated_deposit_panel,
        feast_feature_registry,
        materialized_features,
        pass_through_model,
        pass_through_inference,
    ],
    jobs=[irrbb_pass_through_job],
)
