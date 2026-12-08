"""Contracts for UTC half-open underground river flood-window reranking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class FloodWindowError(ValueError):
    """Raised when flood hazard window timestamps or boundaries are invalid."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


@dataclass(frozen=True)
class FloodHazardWindow:
    """UTC half-open [start, end) underground river flood hazard window."""

    window_id: str
    cave_id: str
    start_utc: str
    end_utc: str
    start_epoch: int
    end_epoch: int
    severity: str = "moderate"
    reason: str = ""

    def contains_epoch(self, target_epoch: int) -> bool:
        """Return True iff target_epoch falls inside half-open [start_epoch, end_epoch)."""
        return self.start_epoch <= target_epoch < self.end_epoch

    def overlaps(self, other: FloodHazardWindow) -> bool:
        """Return True iff two half-open intervals [s1, e1) and [s2, e2) intersect."""
        return max(self.start_epoch, other.start_epoch) < min(self.end_epoch, other.end_epoch)

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "cave_id": self.cave_id,
            "start_utc": self.start_utc,
            "end_utc": self.end_utc,
            "severity": self.severity,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class FloodRerankCandidate:
    """Route candidate entering time-sensitive flood-surge reranking."""

    cave_id: str
    name: str
    morphology: str
    base_score: float
    flood_windows: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "cave_id": self.cave_id,
            "name": self.name,
            "morphology": self.morphology,
            "base_score": round(self.base_score, 8),
        }


@dataclass(frozen=True)
class FloodOverlapConflict:
    """Diagnostic for overlapping flood windows on the same cave."""

    cave_id: str
    first_window_id: str
    second_window_id: str
    code: str = "OVERLAP_FLOOD_WINDOW"

    def to_dict(self) -> dict[str, Any]:
        return {
            "cave_id": self.cave_id,
            "first_window_id": self.first_window_id,
            "second_window_id": self.second_window_id,
            "code": self.code,
        }


@dataclass(frozen=True)
class FloodExcludedCave:
    """Cave excluded because target entry time falls within [start, end)."""

    cave_id: str
    name: str
    morphology: str
    window_id: str
    start_utc: str
    end_utc: str
    code: str = "HAZARD_WINDOW_EXCLUDED"

    def to_dict(self) -> dict[str, Any]:
        return {
            "cave_id": self.cave_id,
            "name": self.name,
            "morphology": self.morphology,
            "window_id": self.window_id,
            "start_utc": self.start_utc,
            "end_utc": self.end_utc,
            "code": self.code,
        }


@dataclass(frozen=True)
class FloodRerankedEntry:
    """Final surviving cave route after flood exclusion and pre-surge buffering."""

    cave_id: str
    name: str
    morphology: str
    base_score: float
    time_adjusted_score: float
    pre_surge_penalty: float
    minutes_to_next_surge: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "cave_id": self.cave_id,
            "name": self.name,
            "morphology": self.morphology,
            "base_score": round(self.base_score, 8),
            "time_adjusted_score": round(self.time_adjusted_score, 8),
            "pre_surge_penalty": round(self.pre_surge_penalty, 8),
            "minutes_to_next_surge": (
                round(self.minutes_to_next_surge, 2) if self.minutes_to_next_surge is not None else None
            ),
        }


@dataclass(frozen=True)
class FloodRerankResult:
    """Result of flood hazard exclusion and time-sensitive reranking."""

    config_hash: str
    target_entry_utc: str
    cache_hit: bool
    surviving: tuple[FloodRerankedEntry, ...]
    excluded: tuple[FloodExcludedCave, ...]
    overlap_conflicts: tuple[FloodOverlapConflict, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_hash": self.config_hash,
            "target_entry_utc": self.target_entry_utc,
            "cache_hit": self.cache_hit,
            "surviving": [item.to_dict() for item in self.surviving],
            "excluded": [item.to_dict() for item in self.excluded],
            "overlap_conflicts": [c.to_dict() for c in self.overlap_conflicts],
        }
