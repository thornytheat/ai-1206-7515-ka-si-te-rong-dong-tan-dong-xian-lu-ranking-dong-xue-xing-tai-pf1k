"""Contracts for hash-chained ranking journal records and atomic JSON exports."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


class JournalStorageError(RuntimeError):
    """Raised when journal persistence or atomic export fails."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


@dataclass(frozen=True)
class JournalEntry:
    """Immutable SHA-256 hash-chained ranking decision entry."""

    seq_id: int
    request_id: str
    config_hash: str
    prev_hash: str
    entry_hash: str
    payload: dict[str, Any]
    created_utc: str

    @classmethod
    def from_wal_row(cls, row: Any) -> JournalEntry:
        return cls(
            seq_id=row.seq_id,
            request_id=row.request_id,
            config_hash=row.config_hash,
            prev_hash=row.prev_hash,
            entry_hash=row.entry_hash,
            payload=json.loads(row.payload_json),
            created_utc=row.created_utc,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq_id": self.seq_id,
            "request_id": self.request_id,
            "config_hash": self.config_hash,
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
            "payload": self.payload,
            "created_utc": self.created_utc,
        }


@dataclass(frozen=True)
class ChainVerificationReport:
    """Result of full SHA-256 journal chain integrity verification."""

    valid: bool
    checked_count: int
    head_hash: str
    broken_seq_ids: tuple[int, ...] = field(default_factory=tuple)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "checked_count": self.checked_count,
            "head_hash": self.head_hash,
            "broken_seq_ids": list(self.broken_seq_ids),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class JournalExportResult:
    """Result metadata of an atomic temp-file + fsync + os.replace JSON export."""

    export_path: str
    entry_count: int
    head_hash: str
    config_hash: str
    bytes_written: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "export_path": self.export_path,
            "entry_count": self.entry_count,
            "head_hash": self.head_hash,
            "config_hash": self.config_hash,
            "bytes_written": self.bytes_written,
        }
