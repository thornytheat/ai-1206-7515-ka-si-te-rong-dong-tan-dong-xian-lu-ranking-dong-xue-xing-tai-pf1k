"""SQLite WAL persistence layer for karst policy versions and ranking journals."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class KarstVersionConflictError(RuntimeError):
    """Raised when an optimistic version check fails inside BEGIN IMMEDIATE."""

    def __init__(self, expected_version: int, actual_version: int, message: str = "") -> None:
        self.code = "STALE_POLICY_VERSION"
        self.expected_version = expected_version
        self.actual_version = actual_version
        detail = message or (
            f"Policy version mismatch: expected {expected_version}, active is {actual_version}"
        )
        super().__init__(detail)


class KarstWalValidationError(ValueError):
    """Raised when policy or journal payloads fail persistence validation."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


@dataclass(frozen=True)
class PolicyRevisionRow:
    """Stored policy snapshot row."""

    version: int
    policy_id: str
    config_hash: str
    payload_json: str
    is_active: bool
    note: str
    created_utc: str


@dataclass(frozen=True)
class JournalRecordRow:
    """Stored hash-chained ranking journal row."""

    seq_id: int
    request_id: str
    config_hash: str
    prev_hash: str
    entry_hash: str
    payload_json: str
    created_utc: str


@dataclass(frozen=True)
class RouteSheetRow:
    """Stored idempotent route sheet row, immutable after issuance."""

    sheet_id: str
    request_id: str
    policy_version: int
    config_hash: str
    carry_scope: str
    rerun_reason: str
    schedule_json: str
    brief_json: str
    revalidation_json: str
    journal_seq_id: int
    issued_utc: str


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_canonical_hash(payload: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 hex digest over sorted canonical JSON."""
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class KarstWalStore:
    """Thread-safe SQLite WAL store with optimistic version locking and unwritable-path fallback."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._lock = threading.RLock()
        self.requested_path = str(db_path) if db_path is not None else ":memory:"
        self.degraded = False
        self.degraded_reason = ""
        self.effective_path = self.requested_path
        self._conn = self._open_with_fallback(db_path)
        self._init_schema()

    def _open_with_fallback(self, db_path: str | Path | None) -> sqlite3.Connection:
        if db_path is None or str(db_path) == ":memory:":
            self.effective_path = ":memory:"
            conn = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
            conn.row_factory = sqlite3.Row
            return conn

        target = Path(db_path)
        try:
            parent = target.parent
            if parent.exists() and not parent.is_dir():
                raise OSError(f"Parent path is not a directory: {parent}")
            parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(target), check_same_thread=False, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            self.effective_path = str(target)
            return conn
        except (OSError, sqlite3.Error) as exc:
            self.degraded = True
            self.degraded_reason = f"WAL_DEGRADED_FALLBACK:{type(exc).__name__}:{exc}"
            try:
                tmp_dir = Path(tempfile.mkdtemp(prefix="karst_wal_fallback_"))
                fallback_file = tmp_dir / "fallback.sqlite3"
                conn = sqlite3.connect(str(fallback_file), check_same_thread=False, isolation_level=None)
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA journal_mode=WAL;")
                self.effective_path = str(fallback_file)
                return conn
            except (OSError, sqlite3.Error):
                self.effective_path = ":memory:"
                conn = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
                conn.row_factory = sqlite3.Row
                return conn

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS karst_policy_versions (
                    version INTEGER PRIMARY KEY,
                    policy_id TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 0,
                    note TEXT NOT NULL DEFAULT '',
                    created_utc TEXT NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS karst_policy_state (
                    slot INTEGER PRIMARY KEY CHECK (slot = 1),
                    active_version INTEGER NOT NULL,
                    active_hash TEXT NOT NULL,
                    updated_utc TEXT NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS karst_rank_journal (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_utc TEXT NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_karst_journal_req
                ON karst_rank_journal(request_id);
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS karst_route_sheets (
                    sheet_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL UNIQUE,
                    policy_version INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    carry_scope TEXT NOT NULL,
                    rerun_reason TEXT NOT NULL DEFAULT '',
                    schedule_json TEXT NOT NULL,
                    brief_json TEXT NOT NULL,
                    revalidation_json TEXT NOT NULL,
                    journal_seq_id INTEGER NOT NULL,
                    issued_utc TEXT NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_karst_route_sheets_hash
                ON karst_route_sheets(config_hash);
                """
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def seed_policy_if_empty(self, payload: dict[str, Any], note: str = "bootstrap") -> PolicyRevisionRow:
        """Insert version 1 if no policy revision exists yet."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                cur = self._conn.execute(
                    "SELECT version, policy_id, config_hash, payload_json, is_active, note, created_utc "
                    "FROM karst_policy_versions WHERE is_active = 1 ORDER BY version DESC LIMIT 1"
                )
                row = cur.fetchone()
                if row is not None:
                    self._conn.execute("COMMIT;")
                    return self._row_to_policy(row)

                version = int(payload.get("version", 1))
                if version < 1:
                    version = 1
                clean_payload = dict(payload)
                clean_payload["version"] = version
                policy_id = str(clean_payload.get("policy_id", "karst-default"))
                config_hash = compute_canonical_hash(clean_payload)
                now = _utc_now_iso()
                payload_json = json.dumps(clean_payload, sort_keys=True, ensure_ascii=False)
                self._conn.execute(
                    "INSERT INTO karst_policy_versions(version, policy_id, config_hash, payload_json, is_active, note, created_utc) "
                    "VALUES (?, ?, ?, ?, 1, ?, ?)",
                    (version, policy_id, config_hash, payload_json, note, now),
                )
                self._conn.execute(
                    "INSERT OR REPLACE INTO karst_policy_state(slot, active_version, active_hash, updated_utc) "
                    "VALUES (1, ?, ?, ?)",
                    (version, config_hash, now),
                )
                self._conn.execute("COMMIT;")
                return PolicyRevisionRow(
                    version=version,
                    policy_id=policy_id,
                    config_hash=config_hash,
                    payload_json=payload_json,
                    is_active=True,
                    note=note,
                    created_utc=now,
                )
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def get_active_policy(self) -> PolicyRevisionRow | None:
        with self._lock:
            cur = self._conn.execute(
                "SELECT version, policy_id, config_hash, payload_json, is_active, note, created_utc "
                "FROM karst_policy_versions WHERE is_active = 1 ORDER BY version DESC LIMIT 1"
            )
            row = cur.fetchone()
            return self._row_to_policy(row) if row is not None else None

    def list_policy_revisions(self) -> list[PolicyRevisionRow]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT version, policy_id, config_hash, payload_json, is_active, note, created_utc "
                "FROM karst_policy_versions ORDER BY version ASC"
            )
            return [self._row_to_policy(r) for r in cur.fetchall()]

    def publish_policy(
        self,
        payload: dict[str, Any],
        expected_version: int,
        note: str = "publish",
    ) -> PolicyRevisionRow:
        """Atomically publish next policy version when expected_version matches active_version."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                state_row = self._conn.execute(
                    "SELECT active_version FROM karst_policy_state WHERE slot = 1"
                ).fetchone()
                if state_row is None:
                    if expected_version != 0:
                        raise KarstVersionConflictError(expected_version, 0)
                    next_version = 1
                else:
                    active_version = int(state_row["active_version"])
                    if expected_version != active_version:
                        raise KarstVersionConflictError(expected_version, active_version)
                    max_row = self._conn.execute(
                        "SELECT COALESCE(MAX(version), 0) AS mv FROM karst_policy_versions"
                    ).fetchone()
                    next_version = int(max_row["mv"]) + 1

                clean_payload = dict(payload)
                clean_payload["version"] = next_version
                policy_id = str(clean_payload.get("policy_id", "karst-default"))
                config_hash = compute_canonical_hash(clean_payload)
                payload_json = json.dumps(clean_payload, sort_keys=True, ensure_ascii=False)
                now = _utc_now_iso()

                self._conn.execute("UPDATE karst_policy_versions SET is_active = 0 WHERE is_active = 1")
                self._conn.execute(
                    "INSERT INTO karst_policy_versions(version, policy_id, config_hash, payload_json, is_active, note, created_utc) "
                    "VALUES (?, ?, ?, ?, 1, ?, ?)",
                    (next_version, policy_id, config_hash, payload_json, note, now),
                )
                self._conn.execute(
                    "INSERT OR REPLACE INTO karst_policy_state(slot, active_version, active_hash, updated_utc) "
                    "VALUES (1, ?, ?, ?)",
                    (next_version, config_hash, now),
                )
                self._conn.execute("COMMIT;")
                return PolicyRevisionRow(
                    version=next_version,
                    policy_id=policy_id,
                    config_hash=config_hash,
                    payload_json=payload_json,
                    is_active=True,
                    note=note,
                    created_utc=now,
                )
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def rollback_policy(
        self,
        target_version: int,
        expected_version: int,
        note: str = "rollback",
    ) -> PolicyRevisionRow:
        """Create a new monotonic active revision cloned from target_version using optimistic locking."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                state_row = self._conn.execute(
                    "SELECT active_version FROM karst_policy_state WHERE slot = 1"
                ).fetchone()
                active_version = int(state_row["active_version"]) if state_row else 0
                if expected_version != active_version:
                    raise KarstVersionConflictError(expected_version, active_version)

                target_row = self._conn.execute(
                    "SELECT payload_json, policy_id FROM karst_policy_versions WHERE version = ?",
                    (target_version,),
                ).fetchone()
                if target_row is None:
                    raise KarstWalValidationError(
                        "TARGET_VERSION_NOT_FOUND",
                        f"Cannot rollback to missing version {target_version}",
                    )

                max_row = self._conn.execute(
                    "SELECT COALESCE(MAX(version), 0) AS mv FROM karst_policy_versions"
                ).fetchone()
                next_version = int(max_row["mv"]) + 1
                cloned = json.loads(target_row["payload_json"])
                cloned["version"] = next_version
                cloned["rolled_back_from"] = target_version
                config_hash = compute_canonical_hash(cloned)
                payload_json = json.dumps(cloned, sort_keys=True, ensure_ascii=False)
                now = _utc_now_iso()
                policy_id = str(target_row["policy_id"])

                self._conn.execute("UPDATE karst_policy_versions SET is_active = 0 WHERE is_active = 1")
                self._conn.execute(
                    "INSERT INTO karst_policy_versions(version, policy_id, config_hash, payload_json, is_active, note, created_utc) "
                    "VALUES (?, ?, ?, ?, 1, ?, ?)",
                    (next_version, policy_id, config_hash, payload_json, note, now),
                )
                self._conn.execute(
                    "INSERT OR REPLACE INTO karst_policy_state(slot, active_version, active_hash, updated_utc) "
                    "VALUES (1, ?, ?, ?)",
                    (next_version, config_hash, now),
                )
                self._conn.execute("COMMIT;")
                return PolicyRevisionRow(
                    version=next_version,
                    policy_id=policy_id,
                    config_hash=config_hash,
                    payload_json=payload_json,
                    is_active=True,
                    note=note,
                    created_utc=now,
                )
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def append_journal_entry(
        self,
        request_id: str,
        config_hash: str,
        payload: dict[str, Any],
    ) -> JournalRecordRow:
        """Append a SHA-256 hash-chained journal record inside BEGIN IMMEDIATE."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                last_row = self._conn.execute(
                    "SELECT entry_hash FROM karst_rank_journal ORDER BY seq_id DESC LIMIT 1"
                ).fetchone()
                prev_hash = str(last_row["entry_hash"]) if last_row is not None else ("0" * 64)
                now = _utc_now_iso()
                payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                digest_material = f"{prev_hash}|{request_id}|{config_hash}|{now}|{payload_json}"
                entry_hash = hashlib.sha256(digest_material.encode("utf-8")).hexdigest()
                cur = self._conn.execute(
                    "INSERT INTO karst_rank_journal(request_id, config_hash, prev_hash, entry_hash, payload_json, created_utc) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (request_id, config_hash, prev_hash, entry_hash, payload_json, now),
                )
                seq_id = int(cur.lastrowid)
                self._conn.execute("COMMIT;")
                return JournalRecordRow(
                    seq_id=seq_id,
                    request_id=request_id,
                    config_hash=config_hash,
                    prev_hash=prev_hash,
                    entry_hash=entry_hash,
                    payload_json=payload_json,
                    created_utc=now,
                )
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def fetch_journal_entries(self, limit: int = 100) -> list[JournalRecordRow]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT seq_id, request_id, config_hash, prev_hash, entry_hash, payload_json, created_utc "
                "FROM karst_rank_journal ORDER BY seq_id ASC LIMIT ?",
                (max(1, int(limit)),),
            )
            return [
                JournalRecordRow(
                    seq_id=int(r["seq_id"]),
                    request_id=str(r["request_id"]),
                    config_hash=str(r["config_hash"]),
                    prev_hash=str(r["prev_hash"]),
                    entry_hash=str(r["entry_hash"]),
                    payload_json=str(r["payload_json"]),
                    created_utc=str(r["created_utc"]),
                )
                for r in cur.fetchall()
            ]

    def get_route_sheet_by_request(self, request_id: str) -> RouteSheetRow | None:
        with self._lock:
            cur = self._conn.execute(
                "SELECT sheet_id, request_id, policy_version, config_hash, carry_scope, rerun_reason, "
                "schedule_json, brief_json, revalidation_json, journal_seq_id, issued_utc "
                "FROM karst_route_sheets WHERE request_id = ?",
                (str(request_id),),
            )
            row = cur.fetchone()
            return self._row_to_route_sheet(row) if row is not None else None

    def get_route_sheet(self, sheet_id: str) -> RouteSheetRow | None:
        with self._lock:
            cur = self._conn.execute(
                "SELECT sheet_id, request_id, policy_version, config_hash, carry_scope, rerun_reason, "
                "schedule_json, brief_json, revalidation_json, journal_seq_id, issued_utc "
                "FROM karst_route_sheets WHERE sheet_id = ?",
                (str(sheet_id),),
            )
            row = cur.fetchone()
            return self._row_to_route_sheet(row) if row is not None else None

    def list_route_sheets(self, limit: int = 100) -> list[RouteSheetRow]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT sheet_id, request_id, policy_version, config_hash, carry_scope, rerun_reason, "
                "schedule_json, brief_json, revalidation_json, journal_seq_id, issued_utc "
                "FROM karst_route_sheets ORDER BY rowid ASC LIMIT ?",
                (max(1, int(limit)),),
            )
            return [self._row_to_route_sheet(r) for r in cur.fetchall()]

    def issue_route_sheet(
        self,
        sheet_id: str,
        request_id: str,
        schedule: list[dict[str, Any]],
        brief: dict[str, Any],
        revalidation: dict[str, Any],
        carry_scope: str,
        rerun_reason: str,
        journal_payload: dict[str, Any],
        expected_config_hash: str,
    ) -> tuple[RouteSheetRow, JournalRecordRow]:
        """Atomically capture active policy, append journal, and insert route sheet in one BEGIN IMMEDIATE txn.

        The active policy is read inside the transaction and compared against
        ``expected_config_hash`` *before any write*; a concurrent switch raises
        KarstVersionConflictError and rolls back, leaving both tables untouched so the
        caller can recompute under the new policy and retry. Idempotency is enforced by
        the UNIQUE(request_id) constraint; a duplicate request is reported via
        KarstWalValidationError DUPLICATE_ROUTE_REQUEST without writing a second sheet.
        """
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                duplicate = self._conn.execute(
                    "SELECT sheet_id FROM karst_route_sheets WHERE request_id = ?",
                    (str(request_id),),
                ).fetchone()
                if duplicate is not None:
                    raise KarstWalValidationError(
                        "DUPLICATE_ROUTE_REQUEST",
                        f"Route sheet already issued for request_id={request_id}: {duplicate['sheet_id']}",
                    )

                state_row = self._conn.execute(
                    "SELECT active_version, active_hash FROM karst_policy_state WHERE slot = 1"
                ).fetchone()
                if state_row is None:
                    raise KarstWalValidationError(
                        "NO_ACTIVE_POLICY",
                        "Cannot issue a route sheet without an active policy revision",
                    )
                policy_version = int(state_row["active_version"])
                config_hash = str(state_row["active_hash"])

                # Validate the release basis before writing anything, so a concurrent
                # policy publish/rollback never leaves a half-written sheet behind.
                if config_hash != expected_config_hash:
                    raise KarstVersionConflictError(
                        expected_version=-1,
                        actual_version=policy_version,
                        message=(
                            "Active policy changed during route-sheet issuance: expected basis "
                            f"{expected_config_hash}, transaction basis {config_hash}"
                        ),
                    )

                last_row = self._conn.execute(
                    "SELECT entry_hash FROM karst_rank_journal ORDER BY seq_id DESC LIMIT 1"
                ).fetchone()
                prev_hash = str(last_row["entry_hash"]) if last_row is not None else ("0" * 64)
                now = _utc_now_iso()
                payload_json = json.dumps(
                    journal_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
                )
                digest_material = f"{prev_hash}|{request_id}|{config_hash}|{now}|{payload_json}"
                entry_hash = hashlib.sha256(digest_material.encode("utf-8")).hexdigest()
                journal_cur = self._conn.execute(
                    "INSERT INTO karst_rank_journal(request_id, config_hash, prev_hash, entry_hash, payload_json, created_utc) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (request_id, config_hash, prev_hash, entry_hash, payload_json, now),
                )
                journal_seq_id = int(journal_cur.lastrowid)

                schedule_json = json.dumps(schedule, sort_keys=True, ensure_ascii=False)
                brief_json = json.dumps(brief, sort_keys=True, ensure_ascii=False)
                revalidation_json = json.dumps(revalidation, sort_keys=True, ensure_ascii=False)
                self._conn.execute(
                    "INSERT INTO karst_route_sheets(sheet_id, request_id, policy_version, config_hash, carry_scope, "
                    "rerun_reason, schedule_json, brief_json, revalidation_json, journal_seq_id, issued_utc) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        sheet_id,
                        request_id,
                        policy_version,
                        config_hash,
                        carry_scope,
                        rerun_reason,
                        schedule_json,
                        brief_json,
                        revalidation_json,
                        journal_seq_id,
                        now,
                    ),
                )
                self._conn.execute("COMMIT;")
                sheet_row = RouteSheetRow(
                    sheet_id=sheet_id,
                    request_id=request_id,
                    policy_version=policy_version,
                    config_hash=config_hash,
                    carry_scope=carry_scope,
                    rerun_reason=rerun_reason,
                    schedule_json=schedule_json,
                    brief_json=brief_json,
                    revalidation_json=revalidation_json,
                    journal_seq_id=journal_seq_id,
                    issued_utc=now,
                )
                journal_row = JournalRecordRow(
                    seq_id=journal_seq_id,
                    request_id=request_id,
                    config_hash=config_hash,
                    prev_hash=prev_hash,
                    entry_hash=entry_hash,
                    payload_json=payload_json,
                    created_utc=now,
                )
                return sheet_row, journal_row
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def _row_to_route_sheet(self, row: sqlite3.Row) -> RouteSheetRow:
        return RouteSheetRow(
            sheet_id=str(row["sheet_id"]),
            request_id=str(row["request_id"]),
            policy_version=int(row["policy_version"]),
            config_hash=str(row["config_hash"]),
            carry_scope=str(row["carry_scope"]),
            rerun_reason=str(row["rerun_reason"]),
            schedule_json=str(row["schedule_json"]),
            brief_json=str(row["brief_json"]),
            revalidation_json=str(row["revalidation_json"]),
            journal_seq_id=int(row["journal_seq_id"]),
            issued_utc=str(row["issued_utc"]),
        )

    def _row_to_policy(self, row: sqlite3.Row) -> PolicyRevisionRow:
        return PolicyRevisionRow(
            version=int(row["version"]),
            policy_id=str(row["policy_id"]),
            config_hash=str(row["config_hash"]),
            payload_json=str(row["payload_json"]),
            is_active=bool(row["is_active"]),
            note=str(row["note"]),
            created_utc=str(row["created_utc"]),
        )
