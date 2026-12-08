"""Unit tests for passage_match_ranker numerical stability, calibration, OOD, and batch invariance."""

from __future__ import annotations

import math
import unittest

from caving_karst_rank.caver_pref_prep import parse_expedition_brief
from caving_karst_rank.karst_ranking_eval import compute_ece
from caving_karst_rank.passage_match_ranker import (
    PassageCandidate,
    PassageMatchRankerService,
    RankerConfig,
    RankerInputError,
    compute_helmholtz_free_energy,
    shifted_logsumexp,
    shifted_softmax,
)
from caving_karst_rank.passage_match_ranker.service import decimal_logsumexp_oracle
from caving_karst_rank.siphon_welford_norm import HydroVector, SiphonWelfordNormService


def _sample_caves() -> list[PassageCandidate]:
    return [
        PassageCandidate(
            cave_id="CAVE-A",
            name="竖井甲",
            morphology="shaft",
            required_srt=2,
            required_waterproof=4,
            max_team_size=8,
            vertical_depth_m=90.0,
            base_match_logit=2.4,
            hydro=HydroVector("CAVE-A", 0.25, 100030.0, 4.0, 2.5, 14.0),
        ),
        PassageCandidate(
            cave_id="CAVE-B",
            name="水洞乙",
            morphology="stream",
            required_srt=2,
            required_waterproof=6,
            max_team_size=10,
            vertical_depth_m=45.0,
            base_match_logit=2.1,
            hydro=HydroVector("CAVE-B", 1.80, 100120.0, 11.0, 5.0, 14.5),
        ),
        PassageCandidate(
            cave_id="CAVE-C",
            name="旱廊丙",
            morphology="dry_gallery",
            required_srt=1,
            required_waterproof=2,
            max_team_size=12,
            vertical_depth_m=20.0,
            base_match_logit=1.9,
            hydro=HydroVector("CAVE-C", 0.05, 100010.0, 1.2, 0.8, 15.2),
        ),
    ]


class TestPassageMatchRanker(unittest.TestCase):
    def setUp(self) -> None:
        self.ranker = PassageMatchRankerService()
        self.hydro = SiphonWelfordNormService()

    def test_shifted_logsumexp_softmax_extreme_logits(self) -> None:
        extreme_pos = [500.0, 499.0, 497.0]
        lse_pos = shifted_logsumexp(extreme_pos)
        oracle_pos = decimal_logsumexp_oracle(extreme_pos, precision=50)
        self.assertTrue(math.isfinite(lse_pos))
        self.assertLess(abs(lse_pos - oracle_pos), 1e-6)

        extreme_neg = [-500.0, -502.0, -505.0]
        lse_neg = shifted_logsumexp(extreme_neg)
        oracle_neg = decimal_logsumexp_oracle(extreme_neg, precision=50)
        self.assertTrue(math.isfinite(lse_neg))
        self.assertLess(abs(lse_neg - oracle_neg), 1e-6)

        probs = shifted_softmax([500.0, 498.0, -500.0], temperature=1.0)
        self.assertTrue(all(math.isfinite(p) for p in probs))
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        self.assertGreater(probs[0], probs[1])
        self.assertEqual(probs[2], 0.0)

    def test_batch_invariance_single_vs_padded_batch8(self) -> None:
        caves = _sample_caves()
        hydro_snap = self.hydro.fit_snapshot([c.hydro for c in caves])
        cfg = RankerConfig(config_hash="hash-batch-inv", temperature=1.2)
        target_brief = parse_expedition_brief(
            {"brief_id": "BR-TARGET", "raw_text": "L3 IPX7 6人 竖井 水洞 垂深120m 2026-06-15T02:00:00Z"}
        )

        single_out = self.ranker.score_single(target_brief, caves, hydro_snap, cfg)

        # Build padded batch=8 with mixed-length rows and poisoned padding entries
        poison = PassageCandidate(
            cave_id="PAD-POISON",
            name="填充噪声",
            morphology="stream",
            required_srt=4,
            required_waterproof=8,
            max_team_size=1,
            vertical_depth_m=999.0,
            base_match_logit=-400.0,
            hydro=HydroVector("PAD-POISON", 999.0, 200000.0, 999.0, 999.0, 99.0),
        )
        other_brief = parse_expedition_brief(
            {"brief_id": "BR-OTHER", "raw_text": "L1 IPX2 4人 旱洞 2026-06-15T02:00:00Z"}
        )

        briefs = [other_brief] * 7 + [target_brief]
        padded_rows = [
            [caves[0], poison, None, None],
            [caves[1], caves[2], poison, None],
            [caves[0], None, None, None],
            [caves[2], poison, poison, None],
            [caves[0], caves[1], None, None],
            [caves[1], None, None, None],
            [caves[0], caves[2], None, None],
            [caves[0], caves[1], caves[2], poison],
        ]
        masks = [
            [1, 0, 0, 0],
            [1, 1, 0, 0],
            [1, 0, 0, 0],
            [1, 0, 0, 0],
            [1, 1, 0, 0],
            [1, 0, 0, 0],
            [1, 1, 0, 0],
            [1, 1, 1, 0],
        ]
        batch_out = self.ranker.score_batch(briefs, padded_rows, masks, hydro_snap, cfg)
        row7 = batch_out[7]
        self.assertEqual([r.cave_id for r in row7.results], [r.cave_id for r in single_out.results])
        for r_batch, r_single in zip(row7.results, single_out.results):
            self.assertLess(abs(r_batch.calibrated_score - r_single.calibrated_score), 1e-9)
            self.assertLess(abs(r_batch.free_energy - r_single.free_energy), 1e-9)

    def test_temperature_calibration_and_ood_rejection(self) -> None:
        caves = _sample_caves()
        hydro_snap = self.hydro.fit_snapshot([c.hydro for c in caves])
        ood_cave = PassageCandidate(
            cave_id="CAVE-OOD",
            name="特大洪峰异常洞",
            morphology="stream",
            required_srt=2,
            required_waterproof=8,
            max_team_size=6,
            vertical_depth_m=40.0,
            base_match_logit=9.5,
            hydro=HydroVector("CAVE-OOD", 85.0, 104500.0, 900.0, 60.0, 2.5),
        )
        brief = parse_expedition_brief(
            {"brief_id": "BR-OOD", "raw_text": "L3 IPX8 5人 水洞 垂深100m 2026-06-15T02:00:00Z"}
        )
        cfg = RankerConfig(config_hash="hash-ood", temperature=1.5, ood_free_energy_threshold=-0.35, ood_hydro_norm_limit=3.0)
        out = self.ranker.score_single(brief, caves + [ood_cave], hydro_snap, cfg)

        self.assertEqual([r.cave_id for r in out.rejected_ood], ["CAVE-OOD"])
        self.assertTrue(out.rejected_ood[0].is_ood)
        self.assertTrue(any("OOD_HYDRO_REJECTED" in reason for reason in out.rejected_ood[0].rejection_reasons))

        # Verify temperature scaling lowers ECE on overconfident logits
        raw_logits = [4.0, 3.6, 3.2, -4.5, -5.0, 2.8]
        labels = [1, 0, 1, 0, 0, 0]
        uncalibrated_probs = [1.0 / (1.0 + math.exp(-x)) for x in raw_logits]
        calibrated_probs = [1.0 / (1.0 + math.exp(-(x / 3.0))) for x in raw_logits]
        self.assertLess(compute_ece(calibrated_probs, labels, num_bins=5), compute_ece(uncalibrated_probs, labels, num_bins=5))

    def test_helmholtz_free_energy_decreases_with_higher_logits(self) -> None:
        low_e = compute_helmholtz_free_energy([3.0, 2.5, 2.0], temperature=1.2)
        high_e = compute_helmholtz_free_energy([-1.0, -1.5, -2.0], temperature=1.2)
        self.assertLess(low_e, high_e)

    def test_config_hash_cache_hit_and_invalidation(self) -> None:
        caves = _sample_caves()
        snap = self.hydro.fit_snapshot([c.hydro for c in caves])
        brief = parse_expedition_brief({"brief_id": "BR-CACHE", "raw_text": "L3 IPX7 4人 2026-06-15T02:00:00Z"})
        cfg1 = RankerConfig(config_hash="hash-v1")
        cfg2 = RankerConfig(config_hash="hash-v2")

        first = self.ranker.score_single(brief, caves, snap, cfg1)
        second = self.ranker.score_single(brief, caves, snap, cfg1)
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)

        cleared = self.ranker.invalidate_cache("hash-v2")
        self.assertEqual(cleared, 1)
        third = self.ranker.score_single(brief, caves, snap, cfg2)
        self.assertFalse(third.cache_hit)

    def test_rejects_invalid_temperature_and_empty_logits(self) -> None:
        with self.assertRaises(RankerInputError):
            shifted_logsumexp([])
        with self.assertRaises(RankerInputError):
            shifted_softmax([1.0, 2.0], temperature=0.0)


if __name__ == "__main__":
    unittest.main()
