"""Contracts for idempotent route-sheet dispatch with policy-bound revalidation.

A route sheet (路线单) is an immutable, queryable dispatch document. Every sheet is
issued against the policy revision that is authoritative *at issuance time* inside a
single WAL transaction shared with the hash-chained journal, so the sheet and the
audit ledger always cite the same release basis (放行依据). Retrying the same
application (brief_id) never produces a second sheet.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from caving_karst_rank.karst_wal_db import RouteSheetRow

# The in-flight ranking was computed under the currently effective policy and is
# re-endorsed as-is, preserving original order and scores.
CARRY_SCOPE_FULL = "FULL_CARRY_OVER"

# At least one cave in the in-flight order is no longer releasable under the active
# policy; the in-flight result is abandoned and a full rerun is issued instead.
CARRY_SCOPE_RERUN = "FULL_RERANK_REQUIRED"

# No in-flight result was supplied, so the sheet comes from a fresh ranking run.
CARRY_SCOPE_FRESH = "FRESH_RANKING"

CARRY_SCOPES: tuple[str, ...] = (CARRY_SCOPE_FULL, CARRY_SCOPE_RERUN, CARRY_SCOPE_FRESH)


class RouteDispatchError(ValueError):
    """Raised when route-sheet dispatch inputs are invalid."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


@dataclass(frozen=True)
class RevalidatedCave:
    """Per-cave revalidation verdict of an in-flight ranking against the active policy."""

    cave_id: str
    releasable: bool
    blocking_window_id: str = ""
    reason: str = "OK"

    def to_dict(self) -> dict[str, Any]:
        return {
            "cave_id": self.cave_id,
            "releasable": self.releasable,
            "blocking_window_id": self.blocking_window_id,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class RevalidationReport:
    """System adjudication describing how far an in-flight result may carry over."""

    in_flight_policy_version: int
    active_policy_version: int
    active_config_hash: str
    carry_scope: str
    all_releasable: bool
    cave_verdicts: tuple[RevalidatedCave, ...] = field(default_factory=tuple)
    blocked_cave_ids: tuple[str, ...] = field(default_factory=tuple)
    missing_cave_ids: tuple[str, ...] = field(default_factory=tuple)
    detail: str = "OK"

    def to_dict(self) -> dict[str, Any]:
        return {
            "in_flight_policy_version": self.in_flight_policy_version,
            "active_policy_version": self.active_policy_version,
            "active_config_hash": self.active_config_hash,
            "carry_scope": self.carry_scope,
            "all_releasable": self.all_releasable,
            "blocked_cave_ids": list(self.blocked_cave_ids),
            "missing_cave_ids": list(self.missing_cave_ids),
            "cave_verdicts": [v.to_dict() for v in self.cave_verdicts],
            "detail": self.detail,
        }


@dataclass(frozen=True)
class InFlightRanking:
    """A ranking computed while a policy switch was still in progress.

    ``policy_version``/``config_hash`` identify the release basis under which the
    in-flight order and scores were produced; ``schedule`` is the ordered cave list.
    """

    policy_version: int
    config_hash: str
    schedule: tuple[dict[str, Any], ...]

    @classmethod
    def from_ranking_output(cls, ranking_output: dict[str, Any]) -> InFlightRanking:
        policy_version = int(ranking_output.get("policy_version", 0))
        config_hash = str(ranking_output.get("config_hash", ""))
        schedule = tuple(ranking_output.get("final_schedule") or ())
        if not schedule:
            raise RouteDispatchError("EMPTY_IN_FLIGHT_SCHEDULE", "In-flight ranking has an empty final_schedule")
        return cls(policy_version=policy_version, config_hash=config_hash, schedule=schedule)


@dataclass(frozen=True)
class RouteSheet:
    """Immutable route sheet persisted in the WAL and retrievable after policy rollback."""

    sheet_id: str
    request_id: str
    policy_version: int
    config_hash: str
    carry_scope: str
    rerun_reason: str
    schedule: list[dict[str, Any]]
    brief: dict[str, Any]
    revalidation: dict[str, Any]
    journal_seq_id: int
    issued_utc: str
    idempotent_replay: bool = False

    @classmethod
    def from_wal_row(
        cls,
        row: RouteSheetRow,
        idempotent_replay: bool = False,
    ) -> RouteSheet:
        return cls(
            sheet_id=row.sheet_id,
            request_id=row.request_id,
            policy_version=row.policy_version,
            config_hash=row.config_hash,
            carry_scope=row.carry_scope,
            rerun_reason=row.rerun_reason,
            schedule=json.loads(row.schedule_json),
            brief=json.loads(row.brief_json),
            revalidation=json.loads(row.revalidation_json),
            journal_seq_id=row.journal_seq_id,
            issued_utc=row.issued_utc,
            idempotent_replay=idempotent_replay,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "sheet_id": self.sheet_id,
            "request_id": self.request_id,
            "policy_version": self.policy_version,
            "config_hash": self.config_hash,
            "release_basis": {
                "policy_version": self.policy_version,
                "config_hash": self.config_hash,
            },
            "carry_scope": self.carry_scope,
            "rerun_reason": self.rerun_reason,
            "idempotent_replay": self.idempotent_replay,
            "issued_utc": self.issued_utc,
            "journal_seq_id": self.journal_seq_id,
            "brief": self.brief,
            "revalidation": self.revalidation,
            "schedule": self.schedule,
        }


@dataclass(frozen=True)
class RouteDispatchOutcome:
    """Result envelope returned by the dispatch service, mirroring the pipeline output style."""

    ok: bool
    route_sheet: RouteSheet
    revalidation: RevalidationReport | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "service": "caving_karst_rank.route_sheet_dispatch",
            "route_sheet": self.route_sheet.to_dict(),
            "revalidation": self.revalidation.to_dict() if self.revalidation is not None else None,
        }
