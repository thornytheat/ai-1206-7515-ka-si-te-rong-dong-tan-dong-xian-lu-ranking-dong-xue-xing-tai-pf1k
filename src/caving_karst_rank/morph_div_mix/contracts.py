"""Contracts for karst morphology quota allocation and sliding-window scattering."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

DEFAULT_MORPHOLOGIES: tuple[str, ...] = ("shaft", "stream", "dry_gallery")


class MorphMixError(ValueError):
    """Raised when quota weights, bounds, or window settings are infeasible."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


@dataclass(frozen=True)
class RankedMorphItem:
    """Minimal morphology-tagged candidate item entering diversity mixing."""

    cave_id: str
    name: str
    morphology: str
    score: float
    eligibility_ok: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "cave_id": self.cave_id,
            "name": self.name,
            "morphology": self.morphology,
            "score": round(self.score, 8),
            "eligibility_ok": self.eligibility_ok,
        }


@dataclass(frozen=True)
class MorphQuotaPolicy:
    """Policy parameters governing Hamilton quotas and sliding-window diversity."""

    target_slots: int = 6
    sliding_window_size: int = 3
    max_same_morph_in_window: int = 1
    weights: dict[str, Decimal] = field(
        default_factory=lambda: {
            "shaft": Decimal("0.35"),
            "stream": Decimal("0.35"),
            "dry_gallery": Decimal("0.30"),
        }
    )
    bounds: dict[str, tuple[int, int]] = field(
        default_factory=lambda: {
            "shaft": (1, 4),
            "stream": (1, 4),
            "dry_gallery": (1, 4),
        }
    )

    @classmethod
    def from_policy_dict(cls, payload: dict[str, Any]) -> MorphQuotaPolicy:
        raw_weights = payload.get("morphology_weights") or {}
        weights = {
            k: Decimal(str(raw_weights.get(k, "0.3333")))
            for k in DEFAULT_MORPHOLOGIES
        }
        raw_bounds = payload.get("morphology_bounds") or {}
        bounds: dict[str, tuple[int, int]] = {}
        for k in DEFAULT_MORPHOLOGIES:
            pair = raw_bounds.get(k, [0, 10])
            bounds[k] = (int(pair[0]), int(pair[1]))
        return cls(
            target_slots=int(payload.get("target_slots", 6)),
            sliding_window_size=int(payload.get("sliding_window_size", 3)),
            max_same_morph_in_window=int(payload.get("max_same_morph_in_window", 1)),
            weights=weights,
            bounds=bounds,
        )


@dataclass(frozen=True)
class MorphMixResult:
    """Output of quota allocation and sliding-window morphology scattering."""

    target_slots: int
    allocated_quotas: dict[str, int]
    actual_counts: dict[str, int]
    ordered_items: tuple[RankedMorphItem, ...]
    window_relaxations: int
    conservation_verified: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_slots": self.target_slots,
            "allocated_quotas": dict(self.allocated_quotas),
            "actual_counts": dict(self.actual_counts),
            "ordered_items": [item.to_dict() for item in self.ordered_items],
            "window_relaxations": self.window_relaxations,
            "conservation_verified": self.conservation_verified,
        }
