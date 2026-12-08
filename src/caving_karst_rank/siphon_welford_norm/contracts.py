"""Contracts for single-pass Welford hydrological feature normalization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

HYDRO_FEATURE_NAMES: tuple[str, ...] = (
    "flow_m3_s",
    "siphon_level_cm",
    "turbidity_ntu",
    "drip_rate_l_min",
    "water_temp_c",
)


class HydroNormError(ValueError):
    """Raised when hydrological vectors contain NaN, Inf, or invalid schema."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


@dataclass(frozen=True)
class HydroVector:
    """Raw hydrological measurements for one karst passage candidate."""

    cave_id: str
    flow_m3_s: float
    siphon_level_cm: float
    turbidity_ntu: float
    drip_rate_l_min: float
    water_temp_c: float

    def as_tuple(self) -> tuple[float, ...]:
        return (
            float(self.flow_m3_s),
            float(self.siphon_level_cm),
            float(self.turbidity_ntu),
            float(self.drip_rate_l_min),
            float(self.water_temp_c),
        )

    @classmethod
    def from_dict(cls, cave_id: str, payload: dict[str, Any]) -> HydroVector:
        return cls(
            cave_id=cave_id,
            flow_m3_s=float(payload.get("flow_m3_s", 0.0)),
            siphon_level_cm=float(payload.get("siphon_level_cm", 100000.0)),
            turbidity_ntu=float(payload.get("turbidity_ntu", 0.0)),
            drip_rate_l_min=float(payload.get("drip_rate_l_min", 0.0)),
            water_temp_c=float(payload.get("water_temp_c", 14.0)),
        )


@dataclass(frozen=True)
class HydroChannelStats:
    """Locked Welford summary statistics for one hydrological channel."""

    name: str
    count: int
    mean: float
    m2: float
    variance: float
    std_eps: float
    is_constant: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "count": self.count,
            "mean": self.mean,
            "m2": self.m2,
            "variance": self.variance,
            "std_eps": self.std_eps,
            "is_constant": self.is_constant,
        }


@dataclass(frozen=True)
class HydroStatsSnapshot:
    """Immutable collection of per-channel Welford statistics."""

    eps: float
    clip_limit: float
    channels: dict[str, HydroChannelStats]
    constant_channels: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "eps": self.eps,
            "clip_limit": self.clip_limit,
            "constant_channels": list(self.constant_channels),
            "channels": {k: v.to_dict() for k, v in self.channels.items()},
        }


@dataclass(frozen=True)
class HydroNormResult:
    """Normalized hydrological feature vector for a single candidate cave."""

    cave_id: str
    z_features: dict[str, float]
    l2_norm: float
    constant_flags: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cave_id": self.cave_id,
            "z_features": {k: round(v, 8) for k, v in self.z_features.items()},
            "l2_norm": round(self.l2_norm, 8),
            "constant_flags": list(self.constant_flags),
        }
