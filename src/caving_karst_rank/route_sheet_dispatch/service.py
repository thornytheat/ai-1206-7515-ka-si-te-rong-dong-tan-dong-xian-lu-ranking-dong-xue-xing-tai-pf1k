"""Idempotent route-sheet dispatch with policy-bound carry-over adjudication.

The service answers one question when a strategy revision is in flight: how far may a
ranking that was computed under the previous policy still be reused?

* Every cave of the in-flight order is re-checked against the *currently effective*
  policy's hard safety gates (flood hazard windows + global blackouts) and against the
  live candidate catalogue.
* If every cave remains releasable, the in-flight order carries over unchanged
  (``FULL_CARRY_OVER``): original order and scores are preserved, sparing teams whose
  original shortlist is still valid a full rerank.
* If any cave is newly banned (or has disappeared), the in-flight result cannot be
  trusted and a full rerun is mandated (``FULL_RERANK_REQUIRED``), so a leader is never
  handed a passage that the active policy forbids.

Persistence happens through a single WAL transaction that captures the active policy
inside the transaction and writes the route sheet and the hash-chained journal row
together, guaranteeing both cite the same release basis even under concurrent policy
switches. Retrying the same application short-circuits on the UNIQUE(request_id)
constraint and returns the original, immutable sheet.
"""

from __future__ import annotations

import hashlib
from typing import Any, Callable

from caving_karst_rank.flood_surge_rerank.service import build_hazard_window, parse_utc_epoch
from caving_karst_rank.karst_policy_vault.contracts import PolicySnapshot
from caving_karst_rank.karst_wal_db import (
    KarstVersionConflictError,
    KarstWalValidationError,
    KarstWalStore,
)
from caving_karst_rank.passage_match_ranker.contracts import PassageCandidate

from .contracts import (
    CARRY_SCOPE_FRESH,
    CARRY_SCOPE_FULL,
    CARRY_SCOPE_RERUN,
    CARRY_SCOPES,
    InFlightRanking,
    RevalidatedCave,
    RevalidationReport,
    RouteDispatchError,
    RouteSheet,
)

# Callback producing the final schedule under a given active policy. Returns the
# ordered schedule rows plus the config_hash the schedule was actually computed against.
ScheduleProvider = Callable[[PolicySnapshot], tuple[list[dict[str, Any]], str]]


class RouteSheetDispatchService:
    """Adjudicates in-flight rankings and issues immutable, idempotent route sheets."""

    def __init__(self, store: KarstWalStore) -> None:
        self._store = store

    def get_by_request(self, request_id: str) -> RouteSheet | None:
        row = self._store.get_route_sheet_by_request(request_id)
        return RouteSheet.from_wal_row(row, idempotent_replay=True) if row is not None else None

    def get_by_sheet_id(self, sheet_id: str) -> RouteSheet | None:
        row = self._store.get_route_sheet(sheet_id)
        return RouteSheet.from_wal_row(row) if row is not None else None

    def list_sheets(self, limit: int = 100) -> list[RouteSheet]:
        return [RouteSheet.from_wal_row(r) for r in self._store.list_route_sheets(limit=limit)]

    def revalidate_in_flight(
        self,
        in_flight: InFlightRanking,
        target_entry_utc: str,
        candidates_by_id: dict[str, PassageCandidate],
        active: PolicySnapshot,
    ) -> RevalidationReport:
        """Re-adjudicate an in-flight ranking against the active policy's hard gates."""
        policy_cfg = active.payload
        blackouts: dict[str, list[dict[str, Any]]] = {}
        for raw in policy_cfg.get("global_flood_blackouts") or ():
            cid = str(raw.get("cave_id", "")).strip()
            if cid:
                blackouts.setdefault(cid, []).append(raw)

        target_epoch = parse_utc_epoch(target_entry_utc)[1]

        verdicts: list[RevalidatedCave] = []
        blocked: list[str] = []
        missing: list[str] = []

        for item in in_flight.schedule:
            cave_id = str(item.get("cave_id", ""))
            candidate = candidates_by_id.get(cave_id)
            if candidate is None:
                missing.append(cave_id)
                verdicts.append(
                    RevalidatedCave(
                        cave_id=cave_id,
                        releasable=False,
                        reason="CAVE_NOT_IN_CATALOGUE",
                    )
                )
                continue

            raw_windows = list(candidate.flood_windows) + list(blackouts.get(cave_id, ()))
            hit_window_id = ""
            for raw_window in raw_windows:
                window = build_hazard_window(cave_id, raw_window)
                if window.contains_epoch(target_epoch):
                    hit_window_id = window.window_id
                    break

            if hit_window_id:
                blocked.append(cave_id)
                verdicts.append(
                    RevalidatedCave(
                        cave_id=cave_id,
                        releasable=False,
                        blocking_window_id=hit_window_id,
                        reason="HAZARD_WINDOW_EXCLUDED",
                    )
                )
            else:
                verdicts.append(RevalidatedCave(cave_id=cave_id, releasable=True))

        all_releasable = not blocked and not missing
        carry_scope = CARRY_SCOPE_FULL if all_releasable else CARRY_SCOPE_RERUN
        if all_releasable:
            detail = (
                "All in-flight caves remain releasable under active policy; "
                "original order and scores carry over without a full rerank."
            )
        else:
            detail = (
                "In-flight ranking contains caves no longer releasable under active policy; "
                "full rerank required before issuance."
            )
        return RevalidationReport(
            in_flight_policy_version=in_flight.policy_version,
            active_policy_version=active.version,
            active_config_hash=active.config_hash,
            carry_scope=carry_scope,
            all_releasable=all_releasable,
            cave_verdicts=tuple(verdicts),
            blocked_cave_ids=tuple(blocked),
            missing_cave_ids=tuple(missing),
            detail=detail,
        )

    def issue(
        self,
        request_id: str,
        brief: dict[str, Any],
        schedule: list[dict[str, Any]],
        revalidation: dict[str, Any],
        carry_scope: str,
        basis_config_hash: str,
        rerun_reason: str = "",
    ) -> RouteSheet:
        """Persist one route sheet + journal row atomically; idempotent on request_id.

        Raises KarstVersionConflictError when the transactionally captured active policy
        no longer matches the basis the schedule was computed against, so the caller can
        recompute under the new policy and retry rather than pinning a mismatched basis.
        """
        if carry_scope not in CARRY_SCOPES:
            raise RouteDispatchError("INVALID_CARRY_SCOPE", f"Unknown carry_scope: {carry_scope}")
        request_id = str(request_id).strip()
        if not request_id:
            raise RouteDispatchError("EMPTY_REQUEST_ID", "request_id cannot be empty")
        if not schedule:
            raise RouteDispatchError("EMPTY_SCHEDULE", "Cannot issue an empty route sheet")

        existing = self._store.get_route_sheet_by_request(request_id)
        if existing is not None:
            return RouteSheet.from_wal_row(existing, idempotent_replay=True)

        sheet_id = self._build_sheet_id(request_id, basis_config_hash, carry_scope)
        journal_payload = {
            "kind": "ROUTE_SHEET_ISSUE",
            "brief_id": request_id,
            "carry_scope": carry_scope,
            "final_cave_ids": [row.get("cave_id") for row in schedule],
            "revalidation": revalidation,
        }
        try:
            row, _journal_row = self._store.issue_route_sheet(
                sheet_id=sheet_id,
                request_id=request_id,
                schedule=schedule,
                brief=brief,
                revalidation=revalidation,
                carry_scope=carry_scope,
                rerun_reason=rerun_reason,
                journal_payload=journal_payload,
                expected_config_hash=basis_config_hash,
            )
        except KarstWalValidationError as exc:
            if exc.code == "DUPLICATE_ROUTE_REQUEST":
                existing = self._store.get_route_sheet_by_request(request_id)
                if existing is not None:
                    return RouteSheet.from_wal_row(existing, idempotent_replay=True)
            raise

        return RouteSheet.from_wal_row(row)

    def dispatch(
        self,
        brief: dict[str, Any],
        candidates_by_id: dict[str, PassageCandidate],
        fresh_schedule_provider: ScheduleProvider,
        in_flight: InFlightRanking | None = None,
        max_attempts: int = 3,
    ) -> tuple[RouteSheet, RevalidationReport | None]:
        """Issue a route sheet, reusing the in-flight order only when the policy allows it.

        ``fresh_schedule_provider(active_snapshot)`` runs the full ranking pipeline under
        the given active policy and returns the ordered schedule and its basis hash. The
        whole dispatch retries on a concurrent policy switch so the stored sheet always
        matches the policy revision that was effective inside the write transaction.
        """
        request_id = str(brief.get("brief_id", "")).strip()
        if not request_id:
            raise RouteDispatchError("EMPTY_BRIEF_ID", "brief_id is required for route-sheet dispatch")

        existing = self._store.get_route_sheet_by_request(request_id)
        if existing is not None:
            return RouteSheet.from_wal_row(existing, idempotent_replay=True), None

        last_conflict: KarstVersionConflictError | None = None
        for _ in range(max(1, int(max_attempts))):
            active = self._load_active_snapshot()
            report: RevalidationReport | None = None
            carry_scope = CARRY_SCOPE_FRESH
            rerun_reason = ""

            if in_flight is not None:
                report = self.revalidate_in_flight(
                    in_flight=in_flight,
                    target_entry_utc=str(brief["target_entry_utc"]),
                    candidates_by_id=candidates_by_id,
                    active=active,
                )
                if report.carry_scope == CARRY_SCOPE_FULL:
                    carry_scope = CARRY_SCOPE_FULL
                    schedule = [dict(item) for item in in_flight.schedule]
                    basis_hash = active.config_hash
                else:
                    carry_scope = CARRY_SCOPE_RERUN
                    rerun_reason = self._describe_rerun_reason(report)
                    schedule, basis_hash = fresh_schedule_provider(active)
            else:
                schedule, basis_hash = fresh_schedule_provider(active)

            try:
                sheet = self.issue(
                    request_id=request_id,
                    brief=brief,
                    schedule=schedule,
                    revalidation=report.to_dict() if report is not None else {"carry_scope": CARRY_SCOPE_FRESH},
                    carry_scope=carry_scope,
                    basis_config_hash=basis_hash,
                    rerun_reason=rerun_reason,
                )
                return sheet, report
            except KarstVersionConflictError as exc:
                last_conflict = exc
                continue
        raise last_conflict  # pragma: no cover - defensive, loop always assigns on conflict

    def _load_active_snapshot(self) -> PolicySnapshot:
        row = self._store.get_active_policy()
        if row is None:
            raise RouteDispatchError("NO_ACTIVE_POLICY", "Policy store has no active policy revision")
        return PolicySnapshot.from_wal_row(
            row,
            wal_degraded=self._store.degraded,
            wal_degraded_reason=self._store.degraded_reason,
        )

    @staticmethod
    def _describe_rerun_reason(report: RevalidationReport) -> str:
        parts: list[str] = []
        if report.blocked_cave_ids:
            parts.append(f"newly_banned={list(report.blocked_cave_ids)}")
        if report.missing_cave_ids:
            parts.append(f"missing={list(report.missing_cave_ids)}")
        return ";".join(parts) or "in-flight result invalid under active policy"

    @staticmethod
    def _build_sheet_id(request_id: str, config_hash: str, carry_scope: str) -> str:
        digest = hashlib.sha256(
            f"{request_id}|{config_hash}|{carry_scope}".encode("utf-8")
        ).hexdigest()
        return f"RS-{digest[:20].upper()}"
