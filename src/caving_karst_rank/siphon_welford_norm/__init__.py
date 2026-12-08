"""Single-pass Welford hydrological normalization subpackage."""

from .contracts import (
    HYDRO_FEATURE_NAMES,
    HydroChannelStats,
    HydroNormError,
    HydroNormResult,
    HydroStatsSnapshot,
    HydroVector,
)
from .service import SiphonWelfordNormService, fit_and_normalize_hydro

__all__ = [
    "HYDRO_FEATURE_NAMES",
    "HydroChannelStats",
    "HydroNormError",
    "HydroNormResult",
    "HydroStatsSnapshot",
    "HydroVector",
    "SiphonWelfordNormService",
    "fit_and_normalize_hydro",
]
