"""Feast feature definitions for the IRRBB deposit pass-through demo.

Registered with `feast apply` and backed entirely by local files/SQLite --
no Redis, Postgres, or other server processes required, so this runs
unmodified on a git-bash-only Windows machine via `uv run feast apply`.
"""

from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float32
from feast.value_type import ValueType

segment = Entity(
    name="segment",
    join_keys=["segment"],
    value_type=ValueType.STRING,
    description="IRRBB book / portfolio segment, e.g. retail_sight_eur",
)

market_rate_source = FileSource(
    name="market_rate_source",
    path="data/market_rate_features.parquet",
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
)

market_rate_features = FeatureView(
    name="market_rate_features",
    entities=[segment],
    ttl=timedelta(days=3650),
    schema=[
        Field(name="market_rate", dtype=Float32),
        Field(name="market_rate_lag_1m", dtype=Float32),
        Field(name="market_rate_ma_3m", dtype=Float32),
        Field(name="market_rate_chg_3m", dtype=Float32),
    ],
    online=True,
    source=market_rate_source,
    tags={"team": "irrbb-alm", "model": "sigmoid-pass-through"},
)
