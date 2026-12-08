"""Tests for idempotent route-sheet dispatch, in-flight carry-over, and policy-bound retrieval."""

from __future__ import annotations

import copy
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from caving_karst_rank.karst_wal_db import KarstVersionConflictError, KarstWalStore
from caving_karst_rank.pipeline import KarstRankPipeline
from caving_karst_rank.route_sheet_dispatch import (
    CARRY_SCOPE_FRESH,
    CARRY_SCOPE_FULL,
    CARRY_SCOPE_RERUN,
    InFlightRanking,
    RouteDispatchError,
    RouteSheetDispatchService,
)

BRIEF = {
    "brief_id": "BRIEF-DISPATCH-01",
    "raw_text": "L3 队员6人 IPX7 竖井 水洞 2026-06-15T10:00:00+08:00",
}


class TestRouteSheetDispatch(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "dispatch.sqlite3"
        self.pipeline = KarstRankPipeline(db_path=self.db_path)

    def tearDown(self) -> None:
        self.pipeline.close()
        self.tmpdir.cleanup()

    def _ranking(self, brief_id: str = "BRIEF-DISPATCH-01") -> dict:
        payload = dict(BRIEF)
        payload["brief_id"] = brief_id
        return self.pipeline.run_ranking(payload, record_journal=False)

    def test_fresh_issue_is_persisted_and_retrievable_by_both_ids(self) -> None:
        outcome = self.pipeline.dispatch_route_sheet(BRIEF)
        self.assertTrue(outcome["ok"])
        sheet = outcome["route_sheet"]
        self.assertEqual(sheet["carry_scope"], CARRY_SCOPE_FRESH)
        self.assertFalse(sheet["idempotent_replay"])
        self.assertGreater(len(sheet["schedule"]), 0)
        self.assertEqual(
            sheet["release_basis"],
            {"policy_version": sheet["policy_version"], "config_hash": sheet["config_hash"]},
        )

        by_request = self.pipeline.retrieve_route_sheet(request_id=BRIEF["brief_id"])
        by_sheet = self.pipeline.retrieve_route_sheet(sheet_id=sheet["sheet_id"])
        self.assertTrue(by_request["ok"])
        self.assertTrue(by_sheet["ok"])
        self.assertEqual(by_request["route_sheet"]["sheet_id"], sheet["sheet_id"])
        self.assertEqual(
            [row["cave_id"] for row in by_sheet["route_sheet"]["schedule"]],
            [row["cave_id"] for row in sheet["schedule"]],
        )

    def test_retry_same_application_does_not_reissue(self) -> None:
        first = self.pipeline.dispatch_route_sheet(BRIEF)["route_sheet"]
        second = self.pipeline.dispatch_route_sheet(BRIEF)["route_sheet"]
        self.assertEqual(first["sheet_id"], second["sheet_id"])
        self.assertTrue(second["idempotent_replay"])

        sheets = self.pipeline.dispatch_service.list_sheets()
        self.assertEqual(len(sheets), 1)
        # The retry must not have appended a second journal row for this application.
        entries = self.pipeline.journal_service.list_entries()
        self.assertEqual(len([e for e in entries if e.request_id == BRIEF["brief_id"]]), 1)

    def test_distinct_applications_get_distinct_sheets(self) -> None:
        a = self.pipeline.dispatch_route_sheet(BRIEF)["route_sheet"]
        other = dict(BRIEF, brief_id="BRIEF-DISPATCH-02")
        b = self.pipeline.dispatch_route_sheet(other)["route_sheet"]
        self.assertNotEqual(a["sheet_id"], b["sheet_id"])
        self.assertEqual(len(self.pipeline.dispatch_service.list_sheets()), 2)

    def test_in_flight_carries_over_with_original_order_and_scores_when_still_releasable(self) -> None:
        active = self.pipeline.active_policy()
        ranking = self._ranking()
        original_rows = ranking["final_schedule"]
        original_ids = [row["cave_id"] for row in original_rows]

        # A policy revision that changes scoring/buffer parameters but bans no new cave.
        new_payload = copy.deepcopy(active.payload)
        new_payload["pre_surge_buffer_minutes"] = 90
        self.pipeline.publish_policy(expected_version=active.version, payload=new_payload, note="v2")

        outcome = self.pipeline.dispatch_route_sheet(BRIEF, in_flight_ranking=ranking)
        sheet = outcome["route_sheet"]
        report = outcome["revalidation"]

        self.assertEqual(sheet["carry_scope"], CARRY_SCOPE_FULL)
        self.assertTrue(report["all_releasable"])
        self.assertEqual([row["cave_id"] for row in sheet["schedule"]], original_ids)
        # Scores are carried over verbatim, not recomputed under the new policy.
        carried_scores = [row["time_adjusted_score"] for row in sheet["schedule"]]
        self.assertEqual(carried_scores, [row["time_adjusted_score"] for row in original_rows])
        # The release basis is the policy effective at issuance time (v2), not the in-flight v1.
        self.assertEqual(sheet["policy_version"], self.pipeline.active_policy().version)
        self.assertEqual(sheet["config_hash"], self.pipeline.active_policy().config_hash)
        self.assertEqual(report["in_flight_policy_version"], 1)
        self.assertEqual(report["active_policy_version"], 2)

    def test_newly_banned_cave_forces_full_rerun_and_never_leaks_into_sheet(self) -> None:
        ranking = self._ranking()
        banned_cave = ranking["final_schedule"][0]["cave_id"]
        entry_epoch_iso = "2026-06-15T02:00:00Z"  # 10:00+08:00

        active = self.pipeline.active_policy()
        banning_payload = copy.deepcopy(active.payload)
        banning_payload.setdefault("global_flood_blackouts", []).append(
            {
                "window_id": "GW-NEW-BAN",
                "cave_id": banned_cave,
                "start_utc": "2026-06-15T01:00:00Z",
                "end_utc": "2026-06-15T03:00:00Z",
                "reason": "新近禁入",
            }
        )
        self.pipeline.publish_policy(expected_version=active.version, payload=banning_payload, note="ban")

        outcome = self.pipeline.dispatch_route_sheet(BRIEF, in_flight_ranking=ranking)
        sheet = outcome["route_sheet"]
        report = outcome["revalidation"]

        self.assertEqual(sheet["carry_scope"], CARRY_SCOPE_RERUN)
        self.assertFalse(report["all_releasable"])
        self.assertIn(banned_cave, report["blocked_cave_ids"])
        verdict = next(v for v in report["cave_verdicts"] if v["cave_id"] == banned_cave)
        self.assertFalse(verdict["releasable"])
        self.assertEqual(verdict["blocking_window_id"], "GW-NEW-BAN")
        self.assertNotIn(banned_cave, [row["cave_id"] for row in sheet["schedule"]])
        self.assertIn(banned_cave, sheet["rerun_reason"])
        self.assertEqual(sheet["config_hash"], self.pipeline.active_policy().config_hash)
        self.assertEqual(entry_epoch_iso, sheet["brief"]["target_entry_utc"])

    def test_missing_cave_in_catalogue_forces_full_rerun(self) -> None:
        ranking = self._ranking()
        # Tamper the in-flight order so one cave id no longer exists in the live catalogue.
        ranking = copy.deepcopy(ranking)
        ranking["final_schedule"][0]["cave_id"] = "CAVE-VANISHED-99"
        in_flight = InFlightRanking.from_ranking_output(ranking)

        candidates_by_id = {c.cave_id: c for c in self.pipeline.build_candidates()}
        report = self.pipeline.dispatch_service.revalidate_in_flight(
            in_flight=in_flight,
            target_entry_utc="2026-06-15T02:00:00Z",
            candidates_by_id=candidates_by_id,
            active=self.pipeline.active_policy(),
        )
        self.assertEqual(report.carry_scope, CARRY_SCOPE_RERUN)
        self.assertIn("CAVE-VANISHED-99", report.missing_cave_ids)

    def test_sheet_and_journal_share_issuance_basis_in_one_transaction(self) -> None:
        outcome = self.pipeline.dispatch_route_sheet(BRIEF)
        sheet = outcome["route_sheet"]
        entries = {e.request_id: e for e in self.pipeline.journal_service.list_entries()}
        entry = entries[BRIEF["brief_id"]]
        self.assertEqual(entry.config_hash, sheet["config_hash"])
        self.assertEqual(entry.seq_id, sheet["journal_seq_id"])
        self.assertTrue(self.pipeline.journal_service.verify_integrity().valid)
        self.assertEqual(entry.payload["kind"], "ROUTE_SHEET_ISSUE")

    def test_rollback_keeps_issued_sheet_lookup_with_original_order_scores_basis(self) -> None:
        active = self.pipeline.active_policy()
        ranking = self._ranking()
        original_ids = [row["cave_id"] for row in ranking["final_schedule"]]
        original_scores = [row["time_adjusted_score"] for row in ranking["final_schedule"]]

        v2_payload = copy.deepcopy(active.payload)
        v2_payload["temperature"] = 1.8
        self.pipeline.publish_policy(expected_version=1, payload=v2_payload, note="v2")
        issued = self.pipeline.dispatch_route_sheet(BRIEF, in_flight_ranking=ranking)["route_sheet"]
        issued_basis = (issued["policy_version"], issued["config_hash"])

        # Rollback clones v1 into a new monotonic version; the stored sheet must be untouched.
        self.pipeline.rollback_policy(expected_version=2, target_version=1, note="rollback")
        fetched = self.pipeline.retrieve_route_sheet(request_id=BRIEF["brief_id"])["route_sheet"]
        self.assertEqual((fetched["policy_version"], fetched["config_hash"]), issued_basis)
        self.assertEqual([row["cave_id"] for row in fetched["schedule"]], original_ids)
        self.assertEqual([row["time_adjusted_score"] for row in fetched["schedule"]], original_scores)

    def test_concurrent_policy_switch_retries_onto_new_basis(self) -> None:
        ranking = self._ranking()
        original_issue = self.pipeline.dispatch_service._store.issue_route_sheet
        active_snapshot = self.pipeline.active_policy()
        new_payload = copy.deepcopy(active_snapshot.payload)
        new_payload["pre_surge_buffer_minutes"] = 120
        switched: dict[str, bool] = {"done": False}

        def flaky_issue(*args, **kwargs):
            if not switched["done"]:
                switched["done"] = True
                # Another thread publishes a new revision between scheduling and commit.
                self.pipeline.publish_policy(
                    expected_version=active_snapshot.version, payload=new_payload, note="concurrent"
                )
                raise KarstVersionConflictError(
                    expected_version=-1, actual_version=active_snapshot.version + 1, message="simulated drift"
                )
            return original_issue(*args, **kwargs)

        with patch.object(
            self.pipeline.dispatch_service._store, "issue_route_sheet", side_effect=flaky_issue
        ):
            outcome = self.pipeline.dispatch_route_sheet(BRIEF, in_flight_ranking=ranking)

        sheet = outcome["route_sheet"]
        self.assertEqual(sheet["config_hash"], self.pipeline.active_policy().config_hash)
        self.assertEqual(sheet["policy_version"], self.pipeline.active_policy().version)
        self.assertEqual(len(self.pipeline.dispatch_service.list_sheets()), 1)
        # The aborted first attempt rolled back before any write: exactly one journal row.
        entries = self.pipeline.journal_service.list_entries()
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].config_hash, self.pipeline.active_policy().config_hash)
        self.assertTrue(self.pipeline.journal_service.verify_integrity().valid)

    def test_parallel_retries_of_same_application_issue_once(self) -> None:
        results: list[dict] = []
        errors: list[Exception] = []

        def worker() -> None:
            try:
                results.append(self.pipeline.dispatch_route_sheet(BRIEF))
            except Exception as exc:  # pragma: no cover - defensive
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 6)
        sheet_ids = {r["route_sheet"]["sheet_id"] for r in results}
        self.assertEqual(len(sheet_ids), 1)
        self.assertEqual(len(self.pipeline.dispatch_service.list_sheets()), 1)

    def test_empty_schedule_input_is_rejected(self) -> None:
        store = KarstWalStore(":memory:")
        try:
            service = RouteSheetDispatchService(store)
            with self.assertRaises(RouteDispatchError) as ctx:
                service.issue(
                    request_id="X",
                    brief={"brief_id": "X"},
                    schedule=[],
                    revalidation={},
                    carry_scope=CARRY_SCOPE_FRESH,
                    basis_config_hash="h",
                )
            self.assertEqual(ctx.exception.code, "EMPTY_SCHEDULE")
        finally:
            store.close()

    def test_wal_transaction_rolls_back_without_residue_on_basis_drift(self) -> None:
        store = KarstWalStore(":memory:")
        try:
            from caving_karst_rank.karst_policy_vault import KarstPolicyVaultService

            vault = KarstPolicyVaultService(store)
            seed = vault.ensure_seeded(self.pipeline.active_policy().payload)
            before_journal = len(store.fetch_journal_entries(limit=1000))

            with self.assertRaises(KarstVersionConflictError) as ctx:
                store.issue_route_sheet(
                    sheet_id="RS-DRIFT",
                    request_id="REQ-DRIFT",
                    schedule=[{"cave_id": "X", "rank": 1}],
                    brief={"brief_id": "REQ-DRIFT"},
                    revalidation={},
                    carry_scope=CARRY_SCOPE_FRESH,
                    rerun_reason="",
                    journal_payload={"kind": "ROUTE_SHEET_ISSUE"},
                    expected_config_hash="stale-hash-not-current",
                )
            self.assertEqual(ctx.exception.code, "STALE_POLICY_VERSION")
            # Both tables stay untouched after rollback.
            self.assertIsNone(store.get_route_sheet_by_request("REQ-DRIFT"))
            self.assertEqual(len(store.fetch_journal_entries(limit=1000)), before_journal)
            self.assertEqual(store.get_active_policy().config_hash, seed.config_hash)
        finally:
            store.close()

    def test_unknown_sheet_returns_not_found_envelope(self) -> None:
        result = self.pipeline.retrieve_route_sheet(sheet_id="RS-DOES-NOT-EXIST")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "ROUTE_SHEET_NOT_FOUND")


if __name__ == "__main__":
    unittest.main()
