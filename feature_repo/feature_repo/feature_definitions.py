from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float64, Int64


iris = Entity(
    name="iris",
    join_keys=["iris_id"],
    description="Unique identifier for an iris sample",
)


iris_source = FileSource(
    name="iris_source",
    path="data/iris_features.parquet",
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
)


iris_features = FeatureView(
    name="iris_features",
    entities=[iris],
    ttl=timedelta(days=30),
    schema=[
        Field(name="sepal_length", dtype=Float64),
        Field(name="sepal_width", dtype=Float64),
        Field(name="petal_length", dtype=Float64),
        Field(name="petal_width", dtype=Float64),
    ],
    source=iris_source,
    online=True,
)