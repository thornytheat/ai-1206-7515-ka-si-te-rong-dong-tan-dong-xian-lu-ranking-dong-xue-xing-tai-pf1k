"""Hamilton largest-remainder quota allocation and sliding-window morphology scattering."""

from __future__ import annotations

from decimal import Decimal
from typing import Sequence

from .contracts import (
    DEFAULT_MORPHOLOGIES,
    MorphMixError,
    MorphMixResult,
    MorphQuotaPolicy,
    RankedMorphItem,
)


def allocate_hamilton_quotas(
    total_slots: int,
    weights: dict[str, Decimal],
    bounds: dict[str, tuple[int, int]] | None = None,
) -> dict[str, int]:
    """Allocate integer morphology quotas with exact Decimal conservation sum(q) == total_slots."""
    if total_slots < 0:
        raise MorphMixError("NEGATIVE_TARGET_SLOTS", f"total_slots must be non-negative, got {total_slots}")
    keys = list(weights.keys())
    if not keys:
        raise MorphMixError("EMPTY_QUOTA_KEYS", "weights dictionary cannot be empty")
    if total_slots == 0:
        return {k: 0 for k in keys}

    dec_weights: dict[str, Decimal] = {}
    for k in keys:
        w = Decimal(str(weights[k]))
        if w < 0:
            raise MorphMixError("NEGATIVE_QUOTA_WEIGHT", f"Negative weight for {k}: {w}")
        dec_weights[k] = w

    weight_sum = sum(dec_weights.values())
    if weight_sum <= 0:
        raise MorphMixError("ZERO_WEIGHT_SUM", "Sum of morphology weights must be positive")

    eff_bounds: dict[str, tuple[int, int]] = {}
    for k in keys:
        lo, hi = (bounds or {}).get(k, (0, total_slots))
        if lo < 0 or hi < lo:
            raise MorphMixError("INVALID_QUOTA_BOUNDS", f"Invalid bounds for {k}: {(lo, hi)}")
        eff_bounds[k] = (lo, min(hi, total_slots))

    min_sum = sum(eff_bounds[k][0] for k in keys)
    max_sum = sum(eff_bounds[k][1] for k in keys)
    if total_slots < min_sum or total_slots > max_sum:
        raise MorphMixError(
            "INFEASIBLE_QUOTA_BOUNDS",
            f"total_slots={total_slots} outside feasible bound range [{min_sum}, {max_sum}]",
        )

    exact_shares = {k: (Decimal(total_slots) * dec_weights[k]) / weight_sum for k in keys}
    floors: dict[str, int] = {}
    remainders: dict[str, Decimal] = {}
    for k in keys:
        lo, hi = eff_bounds[k]
        raw_floor = int(exact_shares[k])
        clamped = max(lo, min(hi, raw_floor))
        floors[k] = clamped
        remainders[k] = exact_shares[k] - Decimal(clamped)

    allocated = dict(floors)
    current_total = sum(allocated.values())

    # If lower bounds pushed current_total above total_slots, trim from lowest excess
    while current_total > total_slots:
        reducible = [k for k in keys if allocated[k] > eff_bounds[k][0]]
        if not reducible:
            raise MorphMixError("QUOTA_TRIM_IMPOSSIBLE", "Cannot reduce allocation below lower bounds")
        reducible.sort(key=lambda k: (remainders[k], k))
        chosen = reducible[0]
        allocated[chosen] -= 1
        remainders[chosen] += Decimal("1")
        current_total -= 1

    # Distribute remaining seats via Hamilton largest-remainder method
    while current_total < total_slots:
        expandable = [k for k in keys if allocated[k] < eff_bounds[k][1]]
        if not expandable:
            raise MorphMixError("QUOTA_EXPAND_IMPOSSIBLE", "Cannot expand allocation above upper bounds")
        expandable.sort(key=lambda k: (-remainders[k], -dec_weights[k], k))
        chosen = expandable[0]
        allocated[chosen] += 1
        remainders[chosen] -= Decimal("1")
        current_total += 1

    if sum(allocated.values()) != total_slots:
        raise MorphMixError("QUOTA_CONSERVATION_FAILED", "Internal conservation check failed")
    return allocated


class MorphDivMixService:
    """Applies Hamilton morphology quotas and sliding-window diversity scattering."""

    def mix(
        self,
        candidates: Sequence[RankedMorphItem],
        policy: MorphQuotaPolicy,
    ) -> MorphMixResult:
        if policy.sliding_window_size < 1:
            raise MorphMixError("INVALID_WINDOW_SIZE", "sliding_window_size must be >= 1")
        if policy.max_same_morph_in_window < 1:
            raise MorphMixError("INVALID_WINDOW_CAP", "max_same_morph_in_window must be >= 1")

        # Keep exact requested slots capped at available candidates only if caller asks for <= len(candidates),
        # while always computing exact quota conservation for effective_slots.
        effective_slots = min(policy.target_slots, len(candidates))
        adjusted_bounds = self._relax_bounds_if_sparse(policy.bounds, effective_slots)
        allocated = allocate_hamilton_quotas(effective_slots, policy.weights, adjusted_bounds)

        by_morph: dict[str, list[RankedMorphItem]] = {m: [] for m in DEFAULT_MORPHOLOGIES}
        extra_pool: list[RankedMorphItem] = []
        ordered_candidates = sorted(
            candidates,
            key=lambda item: (0 if item.eligibility_ok else 1, -item.score, item.cave_id),
        )
        for item in ordered_candidates:
            if item.morphology in by_morph:
                by_morph[item.morphology].append(item)
            else:
                extra_pool.append(item)

        selected: list[RankedMorphItem] = []
        used_ids: set[str] = set()
        remaining_quota = dict(allocated)

        # First pull up to each morphology's quota
        quota_pool: list[RankedMorphItem] = []
        for morph, quota in remaining_quota.items():
            taken = by_morph.get(morph, [])[:quota]
            for item in taken:
                quota_pool.append(item)
                used_ids.add(item.cave_id)

        # Top up from highest-scoring remaining eligible items if one morphology had shortage
        if len(quota_pool) < effective_slots:
            for item in ordered_candidates:
                if item.cave_id not in used_ids:
                    quota_pool.append(item)
                    used_ids.add(item.cave_id)
                if len(quota_pool) == effective_slots:
                    break

        quota_pool.sort(key=lambda item: (0 if item.eligibility_ok else 1, -item.score, item.cave_id))

        # Sliding-window diversity placement
        pool = list(quota_pool)
        relaxations = 0
        win_radius = policy.sliding_window_size - 1
        while pool:
            recent_morphs = [item.morphology for item in selected[-win_radius:]] if win_radius > 0 else []
            picked_idx = None
            for idx, cand in enumerate(pool):
                count_in_win = sum(1 for m in recent_morphs if m == cand.morphology)
                if count_in_win < policy.max_same_morph_in_window:
                    picked_idx = idx
                    break
            if picked_idx is None:
                picked_idx = 0
                relaxations += 1
            selected.append(pool.pop(picked_idx))

        actual_counts: dict[str, int] = {m: 0 for m in DEFAULT_MORPHOLOGIES}
        for item in selected:
            actual_counts[item.morphology] = actual_counts.get(item.morphology, 0) + 1

        conservation_ok = sum(allocated.values()) == effective_slots
        return MorphMixResult(
            target_slots=effective_slots,
            allocated_quotas=allocated,
            actual_counts=actual_counts,
            ordered_items=tuple(selected),
            window_relaxations=relaxations,
            conservation_verified=conservation_ok,
        )

    def _relax_bounds_if_sparse(
        self,
        bounds: dict[str, tuple[int, int]],
        effective_slots: int,
    ) -> dict[str, tuple[int, int]]:
        """Ensure bounds remain feasible when fewer than target_slots candidates survive filtering."""
        if effective_slots <= 0:
            return {k: (0, 0) for k in bounds}
        min_sum = sum(lo for lo, _ in bounds.values())
        max_sum = sum(hi for _, hi in bounds.values())
        if min_sum <= effective_slots <= max_sum:
            return bounds
        return {k: (0, effective_slots) for k in bounds}


def mix_karst_morphologies(
    candidates: Sequence[RankedMorphItem],
    policy: MorphQuotaPolicy | None = None,
) -> MorphMixResult:
    """Convenience entry point for morphology quota allocation and sliding-window mixing."""
    return MorphDivMixService().mix(candidates, policy or MorphQuotaPolicy())
