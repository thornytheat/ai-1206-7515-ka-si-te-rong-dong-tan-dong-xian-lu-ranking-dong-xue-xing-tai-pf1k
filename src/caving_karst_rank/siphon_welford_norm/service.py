"""Single-pass Welford online mean/variance and masked inference normalization."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .contracts import (
    HYDRO_FEATURE_NAMES,
    HydroChannelStats,
    HydroNormError,
    HydroNormResult,
    HydroStatsSnapshot,
    HydroVector,
)


@dataclass
class _WelfordAccumulator:
    """Mutable Welford accumulator for one numeric stream."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, value: float) -> None:
        if not math.isfinite(value):
            raise HydroNormError("NON_FINITE_HYDRO_VALUE", f"Non-finite hydrological reading: {value}")
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2

    def merge(self, other: _WelfordAccumulator) -> _WelfordAccumulator:
        """Chan's parallel Welford merge preserving numerical stability under large offsets."""
        if other.count == 0:
            return _WelfordAccumulator(self.count, self.mean, self.m2)
        if self.count == 0:
            return _WelfordAccumulator(other.count, other.mean, other.m2)
        total = self.count + other.count
        delta = other.mean - self.mean
        merged_mean = self.mean + delta * (other.count / total)
        merged_m2 = self.m2 + other.m2 + (delta * delta) * (self.count * other.count / total)
        return _WelfordAccumulator(total, merged_mean, max(0.0, merged_m2))

    def finalize(self, name: str, eps: float) -> HydroChannelStats:
        if self.count <= 0:
            return HydroChannelStats(
                name=name,
                count=0,
                mean=0.0,
                m2=0.0,
                variance=0.0,
                std_eps=math.sqrt(eps),
                is_constant=True,
            )
        var = max(0.0, self.m2 / self.count)
        is_const = var <= 1e-15
        std_eps = math.sqrt(var + eps)
        return HydroChannelStats(
            name=name,
            count=self.count,
            mean=self.mean,
            m2=self.m2,
            variance=var,
            std_eps=std_eps,
            is_constant=is_const,
        )


class SiphonWelfordNormService:
    """Fits locked hydrological Welford statistics and transforms candidates without cross-row leakage."""

    def __init__(self, eps: float = 1e-8, clip_limit: float = 8.0) -> None:
        if eps <= 0.0 or not math.isfinite(eps):
            raise HydroNormError("INVALID_EPS", f"eps must be positive finite, got {eps}")
        if clip_limit <= 0.0 or not math.isfinite(clip_limit):
            raise HydroNormError("INVALID_CLIP", f"clip_limit must be positive finite, got {clip_limit}")
        self.eps = float(eps)
        self.clip_limit = float(clip_limit)

    def fit_snapshot(self, vectors: list[HydroVector] | tuple[HydroVector, ...]) -> HydroStatsSnapshot:
        """Compute locked Welford statistics in a single pass across reference caves."""
        if not vectors:
            raise HydroNormError("EMPTY_HYDRO_CORPUS", "Cannot fit hydrological snapshot on empty sequence")
        accumulators = {name: _WelfordAccumulator() for name in HYDRO_FEATURE_NAMES}
        for vec in vectors:
            for name, val in zip(HYDRO_FEATURE_NAMES, vec.as_tuple()):
                accumulators[name].update(val)

        channels: dict[str, HydroChannelStats] = {}
        constants: list[str] = []
        for name in HYDRO_FEATURE_NAMES:
            stats = accumulators[name].finalize(name, self.eps)
            channels[name] = stats
            if stats.is_constant:
                constants.append(name)

        return HydroStatsSnapshot(
            eps=self.eps,
            clip_limit=self.clip_limit,
            channels=channels,
            constant_channels=tuple(constants),
        )

    def merge_snapshots(self, left: HydroStatsSnapshot, right: HydroStatsSnapshot) -> HydroStatsSnapshot:
        """Merge two independent Welford snapshots without revisiting raw observations."""
        channels: dict[str, HydroChannelStats] = {}
        constants: list[str] = []
        for name in HYDRO_FEATURE_NAMES:
            c_left = left.channels[name]
            c_right = right.channels[name]
            acc_l = _WelfordAccumulator(c_left.count, c_left.mean, c_left.m2)
            acc_r = _WelfordAccumulator(c_right.count, c_right.mean, c_right.m2)
            merged = acc_l.merge(acc_r).finalize(name, self.eps)
            channels[name] = merged
            if merged.is_constant:
                constants.append(name)
        return HydroStatsSnapshot(
            eps=self.eps,
            clip_limit=self.clip_limit,
            channels=channels,
            constant_channels=tuple(constants),
        )

    def transform_single(self, vector: HydroVector, snapshot: HydroStatsSnapshot) -> HydroNormResult:
        """Normalize a single candidate cave using locked snapshot stats (inference-safe)."""
        z_map: dict[str, float] = {}
        const_flags: list[str] = []
        sq_sum = 0.0
        for name, val in zip(HYDRO_FEATURE_NAMES, vector.as_tuple()):
            if not math.isfinite(val):
                raise HydroNormError("NON_FINITE_HYDRO_VALUE", f"Non-finite value for {vector.cave_id}.{name}")
            ch = snapshot.channels[name]
            centered = val - ch.mean
            if ch.is_constant:
                const_flags.append(f"CONSTANT_HYDRO_CHANNEL:{name}")
            z_raw = centered / ch.std_eps
            z_clipped = max(-snapshot.clip_limit, min(snapshot.clip_limit, z_raw))
            z_map[name] = z_clipped
            sq_sum += z_clipped * z_clipped
        return HydroNormResult(
            cave_id=vector.cave_id,
            z_features=z_map,
            l2_norm=math.sqrt(sq_sum),
            constant_flags=tuple(const_flags),
        )

    def transform_batch_masked(
        self,
        batch_vectors: list[list[HydroVector | None]],
        valid_mask: list[list[int]],
        snapshot: HydroStatsSnapshot,
    ) -> list[list[HydroNormResult | None]]:
        """Normalize padded [B][N] batches strictly respecting valid_mask so pad slots stay isolated."""
        if len(batch_vectors) != len(valid_mask):
            raise HydroNormError("MASK_BATCH_MISMATCH", "batch_vectors and valid_mask outer length differ")
        outputs: list[list[HydroNormResult | None]] = []
        for row_vecs, row_mask in zip(batch_vectors, valid_mask):
            if len(row_vecs) != len(row_mask):
                raise HydroNormError("MASK_ROW_MISMATCH", "Inner candidate row and mask lengths differ")
            row_out: list[HydroNormResult | None] = []
            for vec, flag in zip(row_vecs, row_mask):
                if flag == 0 or vec is None:
                    row_out.append(None)
                else:
                    row_out.append(self.transform_single(vec, snapshot))
            outputs.append(row_out)
        return outputs


def fit_and_normalize_hydro(
    vectors: list[HydroVector],
    eps: float = 1e-8,
    clip_limit: float = 8.0,
) -> tuple[HydroStatsSnapshot, list[HydroNormResult]]:
    """Convenience helper to fit Welford stats and normalize all vectors in one call."""
    svc = SiphonWelfordNormService(eps=eps, clip_limit=clip_limit)
    snapshot = svc.fit_snapshot(vectors)
    results = [svc.transform_single(v, snapshot) for v in vectors]
    return snapshot, results
