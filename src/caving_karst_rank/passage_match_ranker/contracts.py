"""Contracts for candidate passage scoring, OOD gating, and batch-invariant ranking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from caving_karst_rank.siphon_welford_norm.contracts import HydroVector


class RankerInputError(ValueError):
    """Raised on malformed ranker inputs or invalid temperature parameters."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


@dataclass(frozen=True)
class RankerConfig:
    """Ranking and calibration parameters bound to an active policy config_hash."""

    config_hash: str = "default-ranker-v1"
    temperature: float = 1.25
    ood_free_energy_threshold: float = -0.35
    ood_hydro_norm_limit: float = 7.5
    srt_penalty_weight: float = 1.6
    waterproof_penalty_weight: float = 1.2
    team_overflow_penalty: float = 0.9
    depth_penalty_weight: float = 0.75
    morph_match_bonus: float = 0.85


@dataclass(frozen=True)
class PassageCandidate:
    """Candidate karst cave route awaiting preference match scoring."""

    cave_id: str
    name: str
    morphology: str
    required_srt: int
    required_waterproof: int
    max_team_size: int
    vertical_depth_m: float
    base_match_logit: float
    hydro: HydroVector
    flood_windows: tuple[dict[str, Any], ...] = ()

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PassageCandidate:
        cave_id = str(payload.get("cave_id", "")).strip()
        if not cave_id:
            raise RankerInputError("MISSING_CAVE_ID", "Candidate cave_id cannot be empty")
        hydro_raw = payload.get("hydro") or {}
        hydro_vec = HydroVector.from_dict(cave_id, hydro_raw)
        return cls(
            cave_id=cave_id,
            name=str(payload.get("name", cave_id)),
            morphology=str(payload.get("morphology", "dry_gallery")).strip().lower(),
            required_srt=int(payload.get("required_srt", 1)),
            required_waterproof=int(payload.get("required_waterproof", 2)),
            max_team_size=int(payload.get("max_team_size", 8)),
            vertical_depth_m=float(payload.get("vertical_depth_m", 30.0)),
            base_match_logit=float(payload.get("base_match_logit", 1.0)),
            hydro=hydro_vec,
            flood_windows=tuple(payload.get("flood_windows") or ()),
        )


@dataclass(frozen=True)
class PassageScoreResult:
    """Per-candidate calibrated score, free energy, and OOD decision."""

    cave_id: str
    name: str
    morphology: str
    raw_logit: float
    channel_logits: tuple[float, ...]
    calibrated_score: float
    match_probability: float
    free_energy: float
    hydro_l2_norm: float
    is_ood: bool
    eligibility_ok: bool
    rejection_reasons: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cave_id": self.cave_id,
            "name": self.name,
            "morphology": self.morphology,
            "raw_logit": round(self.raw_logit, 8),
            "calibrated_score": round(self.calibrated_score, 8),
            "match_probability": round(self.match_probability, 8),
            "free_energy": round(self.free_energy, 8),
            "hydro_l2_norm": round(self.hydro_l2_norm, 8),
            "is_ood": self.is_ood,
            "eligibility_ok": self.eligibility_ok,
            "rejection_reasons": list(self.rejection_reasons),
        }


@dataclass(frozen=True)
class BatchScoreItem:
    """Scored row inside a batch inference output, preserving batch index and mask state."""

    batch_index: int
    config_hash: str
    cache_hit: bool
    results: tuple[PassageScoreResult, ...]
    rejected_ood: tuple[PassageScoreResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_index": self.batch_index,
            "config_hash": self.config_hash,
            "cache_hit": self.cache_hit,
            "results": [r.to_dict() for r in self.results],
            "rejected_ood": [r.to_dict() for r in self.rejected_ood],
        }
