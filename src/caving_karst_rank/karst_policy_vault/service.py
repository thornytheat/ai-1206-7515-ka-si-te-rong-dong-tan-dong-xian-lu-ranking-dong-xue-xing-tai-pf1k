"""Policy version vault with SQLite WAL BEGIN IMMEDIATE locking and invalidation broadcast."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any, Protocol

from caving_karst_rank.karst_wal_db import KarstWalStore, PolicyRevisionRow

from .contracts import (
    InvalidationReport,
    PolicySnapshot,
    PolicyValidationError,
    PublishPolicyRequest,
    RollbackPolicyRequest,
)


class CacheInvalidatable(Protocol):
    """Protocol implemented by downstream services caching by config_hash."""

    def invalidate_cache(self, new_config_hash: str = "") -> int: ...


def validate_policy_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate policy schema, temperature, morphology weights/bounds, and blackout windows."""
    if not isinstance(payload, dict):
        raise PolicyValidationError("INVALID_POLICY_TYPE", "Policy payload must be a JSON object")

    temperature = float(payload.get("temperature", 1.25))
    if temperature <= 0.0:
        raise PolicyValidationError("INVALID_TEMPERATURE", "temperature must be > 0")

    target_slots = int(payload.get("target_slots", 6))
    if target_slots < 1 or target_slots > 50:
        raise PolicyValidationError("INVALID_TARGET_SLOTS", "target_slots must be in [1, 50]")

    win_size = int(payload.get("sliding_window_size", 3))
    max_same = int(payload.get("max_same_morph_in_window", 1))
    if win_size < 1 or max_same < 1:
        raise PolicyValidationError("INVALID_WINDOW_CONSTRAINTS", "sliding_window_size and max_same must be >= 1")

    weights = payload.get("morphology_weights")
    if not isinstance(weights, dict) or not weights:
        raise PolicyValidationError("MISSING_MORPHOLOGY_WEIGHTS", "morphology_weights must be a non-empty dict")
    total_w = Decimal("0")
    for k, v in weights.items():
        try:
            dw = Decimal(str(v))
        except (InvalidOperation, ValueError) as exc:
            raise PolicyValidationError("INVALID_WEIGHT_DECIMAL", f"Invalid weight for {k}: {v}") from exc
        if dw < 0:
            raise PolicyValidationError("NEGATIVE_WEIGHT", f"Weight for {k} cannot be negative")
        total_w += dw
    if total_w <= 0:
        raise PolicyValidationError("ZERO_WEIGHT_SUM", "Sum of morphology_weights must be positive")

    bounds = payload.get("morphology_bounds") or {}
    min_sum = 0
    max_sum = 0
    for k in weights:
        pair = bounds.get(k, [0, target_slots])
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise PolicyValidationError("INVALID_BOUNDS_PAIR", f"Bounds for {k} must be [min, max]")
        lo, hi = int(pair[0]), int(pair[1])
        if lo < 0 or hi < lo:
            raise PolicyValidationError("INCONSISTENT_BOUNDS", f"Bounds for {k} invalid: {[lo, hi]}")
        min_sum += lo
        max_sum += hi
    if target_slots < min_sum or target_slots > max_sum:
        raise PolicyValidationError(
            "INFEASIBLE_TARGET_SLOTS",
            f"target_slots={target_slots} outside feasible sum [{min_sum}, {max_sum}]",
        )

    return dict(payload)


class KarstPolicyVaultService:
    """Manages optimistic-lock policy revisions and invalidates ranker/flood/journal caches."""

    def __init__(
        self,
        store: KarstWalStore,
        subscribers: dict[str, CacheInvalidatable] | None = None,
    ) -> None:
        self._store = store
        self._subscribers: dict[str, CacheInvalidatable] = dict(subscribers or {})
        self._last_invalidation: InvalidationReport | None = None

    def register_subscriber(self, name: str, subscriber: CacheInvalidatable) -> None:
        """Attach a downstream cache-holding service to receive config_hash invalidations."""
        self._subscribers[name] = subscriber

    @property
    def last_invalidation(self) -> InvalidationReport | None:
        return self._last_invalidation

    def ensure_seeded(self, default_payload: dict[str, Any], note: str = "bootstrap") -> PolicySnapshot:
        validated = validate_policy_payload(default_payload)
        row = self._store.seed_policy_if_empty(validated, note=note)
        return self._to_snapshot(row)

    def get_active(self) -> PolicySnapshot:
        row = self._store.get_active_policy()
        if row is None:
            raise PolicyValidationError("NO_ACTIVE_POLICY", "Policy store has no active policy revision")
        return self._to_snapshot(row)

    def list_history(self) -> list[PolicySnapshot]:
        return [self._to_snapshot(row) for row in self._store.list_policy_revisions()]

    def publish(self, req: PublishPolicyRequest) -> tuple[PolicySnapshot, InvalidationReport]:
        validated = validate_policy_payload(req.payload)
        row = self._store.publish_policy(
            payload=validated,
            expected_version=req.expected_version,
            note=req.note,
        )
        snapshot = self._to_snapshot(row)
        report = self._broadcast_invalidation(snapshot.version, snapshot.config_hash)
        return snapshot, report

    def rollback(self, req: RollbackPolicyRequest) -> tuple[PolicySnapshot, InvalidationReport]:
        row = self._store.rollback_policy(
            target_version=req.target_version,
            expected_version=req.expected_version,
            note=req.note,
        )
        snapshot = self._to_snapshot(row)
        report = self._broadcast_invalidation(snapshot.version, snapshot.config_hash)
        return snapshot, report

    def _broadcast_invalidation(self, version: int, config_hash: str) -> InvalidationReport:
        cleared: dict[str, int] = {}
        for name, sub in self._subscribers.items():
            cleared[name] = int(sub.invalidate_cache(config_hash))
        report = InvalidationReport(
            new_version=version,
            new_config_hash=config_hash,
            cleared_counts=cleared,
        )
        self._last_invalidation = report
        return report

    def _to_snapshot(self, row: PolicyRevisionRow) -> PolicySnapshot:
        return PolicySnapshot.from_wal_row(
            row,
            wal_degraded=self._store.degraded,
            wal_degraded_reason=self._store.degraded_reason,
        )
