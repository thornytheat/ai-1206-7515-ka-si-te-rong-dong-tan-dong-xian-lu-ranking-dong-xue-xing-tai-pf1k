"""Unit tests for karst_policy_vault WAL optimistic version lock and cache invalidation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from caving_karst_rank.cavern_rank_journal import CavernRankJournalService
from caving_karst_rank.flood_surge_rerank import FloodRerankCandidate, FloodSurgeRerankService
from caving_karst_rank.karst_policy_vault import (
    KarstPolicyVaultService,
    PolicyValidationError,
    PublishPolicyRequest,
    RollbackPolicyRequest,
)
from caving_karst_rank.karst_wal_db import KarstVersionConflictError, KarstWalStore
from caving_karst_rank.passage_match_ranker import PassageCandidate, PassageMatchRankerService, RankerConfig
from caving_karst_rank.caver_pref_prep import parse_expedition_brief
from caving_karst_rank.siphon_welford_norm import HydroVector, SiphonWelfordNormService


def _base_policy() -> dict:
    return {
        "policy_id": "karst-test-policy",
        "version": 1,
        "temperature": 1.2,
        "target_slots": 6,
        "sliding_window_size": 3,
        "max_same_morph_in_window": 1,
        "pre_surge_buffer_minutes": 45,
        "morphology_weights": {"shaft": "0.35", "stream": "0.35", "dry_gallery": "0.30"},
        "morphology_bounds": {"shaft": [1, 4], "stream": [1, 4], "dry_gallery": [1, 4]},
        "global_flood_blackouts": [],
    }


class TestKarstPolicyVault(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "karst.sqlite3"
        self.store = KarstWalStore(self.db_path)
        self.ranker = PassageMatchRankerService()
        self.flood = FloodSurgeRerankService()
        self.journal = CavernRankJournalService(self.store)
        self.vault = KarstPolicyVaultService(
            self.store,
            subscribers={
                "passage_match_ranker": self.ranker,
                "flood_surge_rerank": self.flood,
                "cavern_rank_journal": self.journal,
            },
        )
        self.seed = self.vault.ensure_seeded(_base_policy())

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def test_stale_version_rejected_and_cache_invalidated(self) -> None:
        updated = dict(self.seed.payload)
        updated["temperature"] = 1.8
        snap2, _ = self.vault.publish(PublishPolicyRequest(expected_version=1, payload=updated, note="v2"))
        self.assertEqual(snap2.version, 2)

        stale = dict(updated)
        stale["temperature"] = 2.5
        with self.assertRaises(KarstVersionConflictError) as ctx:
            self.vault.publish(PublishPolicyRequest(expected_version=1, payload=stale, note="stale-write"))
        self.assertEqual(ctx.exception.code, "STALE_POLICY_VERSION")
        self.assertEqual(ctx.exception.actual_version, 2)
        self.assertEqual(self.vault.get_active().version, 2)

    def test_publish_rollback_invalidates_downstream_caches(self) -> None:
        # Warm caches in all three subscribers under v1 config_hash
        brief = parse_expedition_brief({"brief_id": "B-WARM", "raw_text": "L2 IPX6 4人 2026-06-15T02:00:00Z"})
        cand = PassageCandidate(
            cave_id="C-WARM",
            name="暖洞",
            morphology="shaft",
            required_srt=1,
            required_waterproof=2,
            max_team_size=8,
            vertical_depth_m=40.0,
            base_match_logit=2.0,
            hydro=HydroVector("C-WARM", 0.2, 100010.0, 2.0, 1.0, 14.0),
        )
        hydro_snap = SiphonWelfordNormService().fit_snapshot([cand.hydro])
        self.ranker.score_single(brief, [cand], hydro_snap, RankerConfig(config_hash=self.seed.config_hash))
        self.flood.rerank(
            [FloodRerankCandidate("C-WARM", "暖洞", "shaft", 2.0)],
            "2026-06-15T02:00:00Z",
            config_hash=self.seed.config_hash,
        )
        self.journal.record_run("B-WARM", self.seed.config_hash, {"top": ["C-WARM"]})
        self.journal.build_digest_summary(self.seed.config_hash)

        self.assertEqual(self.ranker.cache_size, 1)
        self.assertEqual(self.flood.cache_size, 1)
        self.assertEqual(self.journal.cache_size, 1)

        # Publish v2 -> must clear all 3 caches
        p2 = dict(self.seed.payload)
        p2["pre_surge_buffer_minutes"] = 90
        snap2, inv2 = self.vault.publish(PublishPolicyRequest(expected_version=1, payload=p2, note="tighten-surge"))
        self.assertNotEqual(snap2.config_hash, self.seed.config_hash)
        self.assertEqual(inv2.cleared_counts["passage_match_ranker"], 1)
        self.assertEqual(inv2.cleared_counts["flood_surge_rerank"], 1)
        self.assertEqual(inv2.cleared_counts["cavern_rank_journal"], 1)
        self.assertEqual(self.ranker.cache_size, 0)
        self.assertEqual(self.flood.cache_size, 0)
        self.assertEqual(self.journal.cache_size, 0)

        # Warm again under v2, then rollback to v1 -> produces monotonic v3 and clears again
        self.ranker.score_single(brief, [cand], hydro_snap, RankerConfig(config_hash=snap2.config_hash))
        snap3, inv3 = self.vault.rollback(RollbackPolicyRequest(expected_version=2, target_version=1, note="revert"))
        self.assertEqual(snap3.version, 3)
        self.assertEqual(inv3.cleared_counts["passage_match_ranker"], 1)

    def test_unwritable_path_blocker_file_falls_back_gracefully(self) -> None:
        blocker = Path(self.tmpdir.name) / "blocker_regular_file"
        blocker.write_text("not a directory", encoding="utf-8")
        nested_db = blocker / "nested.sqlite"

        degraded_store = KarstWalStore(nested_db)
        try:
            self.assertTrue(degraded_store.degraded)
            self.assertIn("WAL_DEGRADED_FALLBACK", degraded_store.degraded_reason)
            degraded_vault = KarstPolicyVaultService(degraded_store)
            snap = degraded_vault.ensure_seeded(_base_policy())
            self.assertTrue(snap.wal_degraded)
            self.assertEqual(snap.version, 1)
        finally:
            degraded_store.close()

    def test_rejects_infeasible_quota_policy_payload(self) -> None:
        bad = dict(self.seed.payload)
        bad["target_slots"] = 20
        with self.assertRaises(PolicyValidationError) as ctx:
            self.vault.publish(PublishPolicyRequest(expected_version=1, payload=bad))
        self.assertEqual(ctx.exception.code, "INFEASIBLE_TARGET_SLOTS")

    def test_rejects_non_positive_temperature(self) -> None:
        bad = dict(self.seed.payload)
        bad["temperature"] = 0.0
        with self.assertRaises(PolicyValidationError) as ctx:
            self.vault.publish(PublishPolicyRequest(expected_version=1, payload=bad))
        self.assertEqual(ctx.exception.code, "INVALID_TEMPERATURE")

    def test_history_preserves_all_monotonic_revisions(self) -> None:
        p2 = dict(self.seed.payload)
        p2["temperature"] = 1.4
        self.vault.publish(PublishPolicyRequest(expected_version=1, payload=p2))
        self.vault.rollback(RollbackPolicyRequest(expected_version=2, target_version=1))
        history = self.vault.list_history()
        self.assertEqual([h.version for h in history], [1, 2, 3])
        self.assertFalse(history[0].is_active)
        self.assertFalse(history[1].is_active)
        self.assertTrue(history[2].is_active)


if __name__ == "__main__":
    unittest.main()
