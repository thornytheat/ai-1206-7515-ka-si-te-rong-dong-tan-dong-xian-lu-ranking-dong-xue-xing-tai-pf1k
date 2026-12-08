"""Batch-invariant shifted LogSumExp/Softmax scoring and Helmholtz OOD rejection."""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from typing import Sequence

from caving_karst_rank.caver_pref_prep.contracts import ExpeditionBrief
from caving_karst_rank.siphon_welford_norm.contracts import HydroStatsSnapshot
from caving_karst_rank.siphon_welford_norm.service import SiphonWelfordNormService

from .contracts import (
    BatchScoreItem,
    PassageCandidate,
    PassageScoreResult,
    RankerConfig,
    RankerInputError,
)


def shifted_logsumexp(values: Sequence[float]) -> float:
    """Compute log(sum(exp(x))) safely across extreme logits such as +/-500."""
    if not values:
        raise RankerInputError("EMPTY_LOGITS", "shifted_logsumexp requires at least one logit")
    for x in values:
        if not math.isfinite(x):
            raise RankerInputError("NON_FINITE_LOGIT", f"Logit must be finite, got {x}")
    m = max(values)
    acc = sum(math.exp(x - m) for x in values)
    return m + math.log(acc)


def shifted_softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Compute temperature-scaled Softmax via max-subtraction shift."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise RankerInputError("INVALID_TEMPERATURE", f"temperature must be positive finite, got {temperature}")
    if not logits:
        return []
    scaled = [float(x) / temperature for x in logits]
    lse = shifted_logsumexp(scaled)
    probs = [math.exp(s - lse) for s in scaled]
    total = sum(probs)
    if total <= 0.0 or not math.isfinite(total):
        raise RankerInputError("SOFTMAX_NUMERICAL_FAILURE", "Softmax sum failed to normalize")
    return [p / total for p in probs]


def compute_helmholtz_free_energy(channel_logits: Sequence[float], temperature: float = 1.0) -> float:
    """Compute Helmholtz free energy E(x) = -T * LogSumExp(logits / T)."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise RankerInputError("INVALID_TEMPERATURE", f"temperature must be positive finite, got {temperature}")
    scaled = [float(x) / temperature for x in channel_logits]
    return -temperature * shifted_logsumexp(scaled)


def decimal_logsumexp_oracle(values: Sequence[float], precision: int = 50) -> float:
    """High-precision Decimal reference oracle for verification of shifted_logsumexp."""
    with localcontext() as ctx:
        ctx.prec = precision
        dec_vals = [Decimal(str(v)) for v in values]
        m = max(dec_vals)
        exp_sum = sum((v - m).exp() for v in dec_vals)
        return float(m + exp_sum.ln())


class PassageMatchRankerService:
    """Batch-invariant ranker with config_hash-keyed cache and OOD free-energy gating."""

    def __init__(self) -> None:
        self._hydro_service = SiphonWelfordNormService()
        self._cache: dict[tuple[str, str, tuple[str, ...]], BatchScoreItem] = {}
        self._invalidation_count = 0

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    def invalidate_cache(self, new_config_hash: str = "") -> int:
        """Drop all cached scoring entries upon policy version or config_hash change."""
        cleared = len(self._cache)
        self._cache.clear()
        self._invalidation_count += 1
        return cleared

    def _score_candidate_isolated(
        self,
        brief: ExpeditionBrief,
        candidate: PassageCandidate,
        hydro_snapshot: HydroStatsSnapshot,
        config: RankerConfig,
    ) -> PassageScoreResult:
        """Score one candidate completely independent of batch neighbors or padding."""
        hydro_norm = self._hydro_service.transform_single(candidate.hydro, hydro_snapshot)
        z = hydro_norm.z_features
        hydro_penalty = (
            0.35 * max(0.0, z["flow_m3_s"])
            + 0.30 * max(0.0, z["turbidity_ntu"])
            + 0.20 * max(0.0, z["siphon_level_cm"])
            + 0.15 * max(0.0, z["drip_rate_l_min"])
        )

        reasons: list[str] = []
        srt_gap = max(0, candidate.required_srt - brief.srt_level)
        wp_gap = max(0, candidate.required_waterproof - brief.waterproof_grade)
        team_gap = max(0, brief.headcount - candidate.max_team_size)
        depth_gap = max(0.0, (candidate.vertical_depth_m - brief.max_vertical_m) / 50.0)

        if srt_gap > 0:
            reasons.append(f"SRT_INSUFFICIENT:need_L{candidate.required_srt}")
        if wp_gap > 0:
            reasons.append(f"WATERPROOF_INSUFFICIENT:need_IPX{candidate.required_waterproof}")
        if team_gap > 0:
            reasons.append(f"TEAM_OVER_CAPACITY:max_{candidate.max_team_size}")
        if depth_gap > 0.0:
            reasons.append("DEPTH_EXCEEDS_BRIEF_LIMIT")

        morph_bonus = config.morph_match_bonus if candidate.morphology in brief.preferred_morphologies else -0.45
        safety_logit = (
            candidate.base_match_logit
            - config.srt_penalty_weight * srt_gap
            - config.waterproof_penalty_weight * wp_gap
            - config.team_overflow_penalty * team_gap
            - config.depth_penalty_weight * depth_gap
        )
        morph_logit = candidate.base_match_logit * 0.65 + morph_bonus
        hydro_logit = candidate.base_match_logit * 0.50 - hydro_penalty
        channel_logits = (safety_logit, morph_logit, hydro_logit)

        raw_logit = sum(channel_logits) / 3.0
        calibrated_score = raw_logit / config.temperature
        free_energy = compute_helmholtz_free_energy(channel_logits, temperature=config.temperature)
        probs = shifted_softmax(channel_logits, temperature=config.temperature)
        match_prob = max(0.0, min(1.0, 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, calibrated_score))))))

        is_ood = False
        if hydro_norm.l2_norm > config.ood_hydro_norm_limit:
            is_ood = True
            reasons.append("OOD_HYDRO_REJECTED:HYDRO_L2_EXCEEDED")
        if free_energy > config.ood_free_energy_threshold and hydro_norm.l2_norm > 2.5:
            is_ood = True
            reasons.append("OOD_HYDRO_REJECTED:FREE_ENERGY_HIGH")
        if abs(candidate.base_match_logit) > 6.0 and hydro_norm.l2_norm > 3.0:
            is_ood = True
            reasons.append("OOD_HYDRO_REJECTED:ANOMALOUS_LOGIT_HYDRO_PAIR")

        if not math.isfinite(probs[0]):
            is_ood = True
            reasons.append("NON_FINITE_PROBABILITY")

        eligibility_ok = (srt_gap == 0 and wp_gap == 0 and team_gap == 0 and depth_gap == 0.0 and not is_ood)
        return PassageScoreResult(
            cave_id=candidate.cave_id,
            name=candidate.name,
            morphology=candidate.morphology,
            raw_logit=raw_logit,
            channel_logits=channel_logits,
            calibrated_score=calibrated_score,
            match_probability=match_prob,
            free_energy=free_energy,
            hydro_l2_norm=hydro_norm.l2_norm,
            is_ood=is_ood,
            eligibility_ok=eligibility_ok,
            rejection_reasons=tuple(reasons),
        )

    def score_single(
        self,
        brief: ExpeditionBrief,
        candidates: Sequence[PassageCandidate],
        hydro_snapshot: HydroStatsSnapshot,
        config: RankerConfig,
    ) -> BatchScoreItem:
        """Score one expedition request (batch=1) with config_hash caching."""
        cache_key = (
            config.config_hash,
            brief.brief_id,
            tuple(c.cave_id for c in candidates),
        )
        if cache_key in self._cache:
            cached = self._cache[cache_key]
            return BatchScoreItem(
                batch_index=0,
                config_hash=cached.config_hash,
                cache_hit=True,
                results=cached.results,
                rejected_ood=cached.rejected_ood,
            )

        scored: list[PassageScoreResult] = []
        ood_list: list[PassageScoreResult] = []
        for cand in candidates:
            res = self._score_candidate_isolated(brief, cand, hydro_snapshot, config)
            if res.is_ood:
                ood_list.append(res)
            else:
                scored.append(res)

        scored.sort(key=lambda item: (-item.calibrated_score, item.cave_id))
        item = BatchScoreItem(
            batch_index=0,
            config_hash=config.config_hash,
            cache_hit=False,
            results=tuple(scored),
            rejected_ood=tuple(ood_list),
        )
        self._cache[cache_key] = item
        return item

    def score_batch(
        self,
        briefs: Sequence[ExpeditionBrief],
        padded_candidates: Sequence[Sequence[PassageCandidate | None]],
        valid_mask: Sequence[Sequence[int]],
        hydro_snapshot: HydroStatsSnapshot,
        config: RankerConfig,
    ) -> list[BatchScoreItem]:
        """Batch-invariant scoring across [B][N] padded candidate arrays with valid_mask."""
        if not (len(briefs) == len(padded_candidates) == len(valid_mask)):
            raise RankerInputError(
                "BATCH_DIMENSION_MISMATCH",
                "briefs, padded_candidates, and valid_mask must share outer batch length",
            )
        batch_outputs: list[BatchScoreItem] = []
        for idx, (brief, cand_row, mask_row) in enumerate(zip(briefs, padded_candidates, valid_mask)):
            if len(cand_row) != len(mask_row):
                raise RankerInputError(
                    "ROW_MASK_MISMATCH",
                    f"Batch row {idx} candidate length {len(cand_row)} != mask length {len(mask_row)}",
                )
            active_candidates = [
                cand for cand, mask in zip(cand_row, mask_row)
                if mask != 0 and cand is not None
            ]
            scored_item = self.score_single(brief, active_candidates, hydro_snapshot, config)
            batch_outputs.append(
                BatchScoreItem(
                    batch_index=idx,
                    config_hash=scored_item.config_hash,
                    cache_hit=scored_item.cache_hit,
                    results=scored_item.results,
                    rejected_ood=scored_item.rejected_ood,
                )
            )
        return batch_outputs
