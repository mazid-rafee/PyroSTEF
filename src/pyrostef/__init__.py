"""PyroSTEF: spatiotemporal fusion for wildfire progression forecasting."""

from pyrostef.model import (
    GlobalTemporalFusion,
    PyroSTEF,
    SpatialEncoderDecoder,
    build_model,
    count_params,
)

__version__ = "1.0.0"

__all__ = [
    "PyroSTEF",
    "GlobalTemporalFusion",
    "SpatialEncoderDecoder",
    "build_model",
    "count_params",
]
