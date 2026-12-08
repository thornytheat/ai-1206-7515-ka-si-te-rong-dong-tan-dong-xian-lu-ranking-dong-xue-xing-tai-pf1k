"""Contracts for karst policy versioning, optimistic concurrency, and cache invalidation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


class PolicyValidationError(ValueError):
    """Raised when a policy payload violates numeric, quota, or flood-window constraints."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


@dataclass(frozen=True)
class PolicySnapshot:
    """Active or historical karst policy version stored in SQLite WAL."""

    version: int
    policy_id: str
    config_hash: str
    payload: dict[str, Any]
    is_active: bool
    note: str
    created_utc: str
    wal_degraded: bool = False
    wal_degraded_reason: str = ""

    @classmethod
    def from_wal_row(cls, row: Any, wal_degraded: bool = False, wal_degraded_reason: str = "") -> PolicySnapshot:
        return cls(
            version=row.version,
            policy_id=row.policy_id,
            config_hash=row.config_hash,
            payload=json.loads(row.payload_json),
            is_active=row.is_active,
            note=row.note,
            created_utc=row.created_utc,
            wal_degraded=wal_degraded,
            wal_degraded_reason=wal_degraded_reason,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "policy_id": self.policy_id,
            "config_hash": self.config_hash,
            "payload": self.payload,
            "is_active": self.is_active,
            "note": self.note,
            "created_utc": self.created_utc,
            "wal_degraded": self.wal_degraded,
            "wal_degraded_reason": self.wal_degraded_reason,
        }


@dataclass(frozen=True)
class PublishPolicyRequest:
    """Optimistic-lock policy publish request."""

    expected_version: int
    payload: dict[str, Any]
    note: str = "policy-update"


@dataclass(frozen=True)
class RollbackPolicyRequest:
    """Optimistic-lock policy rollback request."""

    expected_version: int
    target_version: int
    note: str = "policy-rollback"


@dataclass(frozen=True)
class InvalidationReport:
    """Summary of downstream cache entries invalidated after policy mutation."""

    new_version: int
    new_config_hash: str
    cleared_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "new_version": self.new_version,
            "new_config_hash": self.new_config_hash,
            "cleared_counts": dict(self.cleared_counts),
        }
