"""SHA-256 hash-chained ranking journal, config_hash cache, and atomic export."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Sequence

from caving_karst_rank.karst_wal_db import JournalRecordRow, KarstWalStore

from .contracts import (
    ChainVerificationReport,
    JournalEntry,
    JournalExportResult,
    JournalStorageError,
)


def verify_entry_chain(entries: Sequence[JournalEntry]) -> ChainVerificationReport:
    """Verify hash-chain continuity (prev_hash == prior entry_hash) and digest validity."""
    expected_prev = "0" * 64
    broken: list[int] = []
    head_hash = expected_prev

    for entry in entries:
        payload_json = json.dumps(
            entry.payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        material = f"{entry.prev_hash}|{entry.request_id}|{entry.config_hash}|{entry.created_utc}|{payload_json}"
        recomputed = hashlib.sha256(material.encode("utf-8")).hexdigest()
        if entry.prev_hash != expected_prev or entry.entry_hash != recomputed:
            broken.append(entry.seq_id)
        expected_prev = entry.entry_hash
        head_hash = entry.entry_hash

    if broken:
        return ChainVerificationReport(
            valid=False,
            checked_count=len(entries),
            head_hash=head_hash,
            broken_seq_ids=tuple(broken),
            reason=f"Hash chain mismatch at seq_ids={broken}",
        )
    return ChainVerificationReport(
        valid=True,
        checked_count=len(entries),
        head_hash=head_hash,
        broken_seq_ids=(),
        reason="OK",
    )


class CavernRankJournalService:
    """Persists ranking outcomes into a hash-chained WAL journal with atomic export."""

    def __init__(self, store: KarstWalStore) -> None:
        self._store = store
        self._snapshot_cache: dict[tuple[str, int], dict[str, Any]] = {}
        self._invalidation_count = 0

    @property
    def cache_size(self) -> int:
        return len(self._snapshot_cache)

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    def invalidate_cache(self, new_config_hash: str = "") -> int:
        cleared = len(self._snapshot_cache)
        self._snapshot_cache.clear()
        self._invalidation_count += 1
        return cleared

    def record_run(
        self,
        request_id: str,
        config_hash: str,
        payload: dict[str, Any],
    ) -> JournalEntry:
        if not request_id or not str(request_id).strip():
            raise JournalStorageError("EMPTY_REQUEST_ID", "request_id cannot be empty")
        row: JournalRecordRow = self._store.append_journal_entry(
            request_id=str(request_id).strip(),
            config_hash=config_hash,
            payload=payload,
        )
        self._snapshot_cache.clear()
        return JournalEntry.from_wal_row(row)

    def list_entries(self, limit: int = 100) -> list[JournalEntry]:
        rows = self._store.fetch_journal_entries(limit=limit)
        return [JournalEntry.from_wal_row(r) for r in rows]

    def build_digest_summary(self, config_hash: str, limit: int = 100) -> tuple[dict[str, Any], bool]:
        """Return cached summary keyed by config_hash so policy swaps invalidate stale snapshots."""
        key = (config_hash, max(1, int(limit)))
        if key in self._snapshot_cache:
            return dict(self._snapshot_cache[key]), True
        entries = self.list_entries(limit=limit)
        verification = verify_entry_chain(entries)
        summary = {
            "config_hash": config_hash,
            "entry_count": len(entries),
            "chain_valid": verification.valid,
            "head_hash": verification.head_hash,
            "entries": [e.to_dict() for e in entries],
        }
        self._snapshot_cache[key] = summary
        return dict(summary), False

    def verify_integrity(self, limit: int = 1000) -> ChainVerificationReport:
        entries = self.list_entries(limit=limit)
        return verify_entry_chain(entries)

    def atomic_export_json(
        self,
        destination: str | Path,
        config_hash: str,
        limit: int = 1000,
    ) -> JournalExportResult:
        """Write journal snapshot via temp file + flush + fsync + os.replace."""
        dest_path = Path(destination)
        try:
            if dest_path.parent.exists() and not dest_path.parent.is_dir():
                raise JournalStorageError(
                    "EXPORT_PARENT_BLOCKED",
                    f"Export parent path is not a directory: {dest_path.parent}",
                )
            dest_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise JournalStorageError("EXPORT_DIR_FAILED", str(exc)) from exc

        entries = self.list_entries(limit=limit)
        verification = verify_entry_chain(entries)
        document = {
            "service": "caving_karst_rank",
            "config_hash": config_hash,
            "chain_verification": verification.to_dict(),
            "entries": [e.to_dict() for e in entries],
        }
        encoded = (json.dumps(document, indent=2, ensure_ascii=False) + "\n").encode("utf-8")

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=f".{dest_path.name}.",
                suffix=".tmp",
                dir=str(dest_path.parent),
                delete=False,
            ) as handle:
                tmp_path = Path(handle.name)
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(str(tmp_path), str(dest_path))
        except OSError as exc:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise JournalStorageError("ATOMIC_EXPORT_FAILED", f"Failed atomic export to {dest_path}: {exc}") from exc

        return JournalExportResult(
            export_path=str(dest_path),
            entry_count=len(entries),
            head_hash=verification.head_hash,
            config_hash=config_hash,
            bytes_written=len(encoded),
        )
