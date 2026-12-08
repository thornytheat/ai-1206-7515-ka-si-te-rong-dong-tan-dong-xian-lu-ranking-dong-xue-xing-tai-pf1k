"""Unit tests for flood_surge_rerank half-open UTC hazard windows and surge proximity reranking."""

from __future__ import annotations

import unittest

from caving_karst_rank.flood_surge_rerank import (
    FloodRerankCandidate,
    FloodSurgeRerankService,
    FloodWindowError,
    parse_utc_epoch,
)


class TestFloodSurgeRerank(unittest.TestCase):
    def setUp(self) -> None:
        self.service = FloodSurgeRerankService()

    def test_half_open_utc_window_and_overlap(self) -> None:
        cave_bound = FloodRerankCandidate(
            cave_id="CAVE-BOUND",
            name="临界水洞",
            morphology="stream",
            base_score=3.0,
            flood_windows=({"window_id": "FW-B", "start_utc": "2026-06-15T01:00:00Z", "end_utc": "2026-06-15T02:00:00Z"},),
        )
        cave_overlap = FloodRerankCandidate(
            cave_id="CAVE-OVL",
            name="重叠暗河",
            morphology="stream",
            base_score=2.8,
            flood_windows=(
                {"window_id": "FW-1", "start_utc": "2026-06-15T03:00:00Z", "end_utc": "2026-06-15T05:00:00Z"},
                {"window_id": "FW-2", "start_utc": "2026-06-15T12:00:00+08:00", "end_utc": "2026-06-15T14:00:00+08:00"},
            ),
        )

        # At exact start (01:00Z / 09:00+08:00): [start, end) MUST exclude CAVE-BOUND
        at_start = self.service.rerank([cave_bound, cave_overlap], "2026-06-15T09:00:00+08:00")
        self.assertEqual([ex.cave_id for ex in at_start.excluded], ["CAVE-BOUND"])
        self.assertEqual(len(at_start.overlap_conflicts), 1)
        self.assertEqual(at_start.overlap_conflicts[0].code, "OVERLAP_FLOOD_WINDOW")

        # At exact end (02:00Z): [start, end) MUST allow CAVE-BOUND
        at_end = self.service.rerank([cave_bound], "2026-06-15T02:00:00Z")
        self.assertEqual(len(at_end.excluded), 0)
        self.assertEqual([s.cave_id for s in at_end.surviving], ["CAVE-BOUND"])

    def test_pre_surge_buffer_reranks_dry_cave_above_imminent_stream(self) -> None:
        imminent_stream = FloodRerankCandidate(
            cave_id="CAVE-STREAM",
            name="临涨水洞",
            morphology="stream",
            base_score=2.50,
            flood_windows=({"window_id": "FW-SOON", "start_utc": "2026-06-15T02:15:00Z", "end_utc": "2026-06-15T04:00:00Z"},),
        )
        safe_dry = FloodRerankCandidate(
            cave_id="CAVE-DRY",
            name="安全旱廊",
            morphology="dry_gallery",
            base_score=2.10,
            flood_windows=(),
        )
        res = self.service.rerank(
            [imminent_stream, safe_dry],
            target_entry_time="2026-06-15T02:00:00Z",
            pre_surge_buffer_minutes=45,
        )
        self.assertEqual([item.cave_id for item in res.surviving], ["CAVE-DRY", "CAVE-STREAM"])
        self.assertGreater(res.surviving[1].pre_surge_penalty, 0.0)
        self.assertAlmostEqual(res.surviving[1].minutes_to_next_surge or 0.0, 15.0)

    def test_global_policy_blackouts_exclude_affected_cave(self) -> None:
        safe_cave = FloodRerankCandidate("CAVE-SAFE", "安全洞", "dry_gallery", 2.0)
        blackout_cave = FloodRerankCandidate("CAVE-GZ-02", "青龙暗河", "stream", 3.5)
        res = self.service.rerank(
            [safe_cave, blackout_cave],
            target_entry_time="2026-06-15T02:30:00Z",
            global_blackouts=[
                {
                    "window_id": "GW-1",
                    "cave_id": "CAVE-GZ-02",
                    "start_utc": "2026-06-15T01:30:00Z",
                    "end_utc": "2026-06-15T04:00:00Z",
                }
            ],
        )
        self.assertEqual([e.cave_id for e in res.excluded], ["CAVE-GZ-02"])
        self.assertEqual([s.cave_id for s in res.surviving], ["CAVE-SAFE"])

    def test_utc_normalization_equates_z_and_plus0800(self) -> None:
        iso_z, ep_z = parse_utc_epoch("2026-06-15T02:00:00Z")
        iso_8, ep_8 = parse_utc_epoch("2026-06-15T10:00:00+08:00")
        self.assertEqual(iso_z, iso_8)
        self.assertEqual(ep_z, ep_8)

    def test_cache_hit_and_invalidation_by_config_hash(self) -> None:
        cands = [FloodRerankCandidate("C-1", "一号洞", "shaft", 2.0)]
        r1 = self.service.rerank(cands, "2026-06-15T02:00:00Z", config_hash="h1")
        r2 = self.service.rerank(cands, "2026-06-15T02:00:00Z", config_hash="h1")
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)
        self.assertEqual(self.service.invalidate_cache("h2"), 1)
        r3 = self.service.rerank(cands, "2026-06-15T02:00:00Z", config_hash="h2")
        self.assertFalse(r3.cache_hit)

    def test_rejects_inverted_window_and_negative_buffer(self) -> None:
        bad_cave = FloodRerankCandidate(
            "C-BAD",
            "错窗洞",
            "stream",
            1.0,
            flood_windows=({"window_id": "FW-BAD", "start_utc": "2026-06-15T04:00:00Z", "end_utc": "2026-06-15T04:00:00Z"},),
        )
        with self.assertRaises(FloodWindowError) as ctx_inv:
            self.service.rerank([bad_cave], "2026-06-15T02:00:00Z")
        self.assertEqual(ctx_inv.exception.code, "INVALID_HALF_OPEN_RANGE")

        with self.assertRaises(FloodWindowError) as ctx_buf:
            self.service.rerank([], "2026-06-15T02:00:00Z", pre_surge_buffer_minutes=-5)
        self.assertEqual(ctx_buf.exception.code, "INVALID_BUFFER_MINUTES")


if __name__ == "__main__":
    unittest.main()
