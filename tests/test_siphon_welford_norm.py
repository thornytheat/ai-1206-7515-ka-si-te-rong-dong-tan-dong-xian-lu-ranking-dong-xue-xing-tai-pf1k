"""Unit tests for siphon_welford_norm single-pass hydrological normalization."""

from __future__ import annotations

import math
import unittest

from caving_karst_rank.siphon_welford_norm import (
    HydroNormError,
    HydroVector,
    SiphonWelfordNormService,
    fit_and_normalize_hydro,
)


class TestSiphonWelfordNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.service = SiphonWelfordNormService(eps=1e-8, clip_limit=8.0)

    def test_large_offset_and_constant_feature_stability(self) -> None:
        vectors = [
            HydroVector("C-1", 1.0, 100000.001, 5.0, 2.0, 14.0),
            HydroVector("C-2", 1.0, 100000.003, 5.0, 2.0, 14.0),
            HydroVector("C-3", 1.0, 100000.005, 5.0, 2.0, 14.0),
            HydroVector("C-4", 1.0, 100000.007, 5.0, 2.0, 14.0),
        ]
        snap, results = fit_and_normalize_hydro(vectors)
        siphon_stats = snap.channels["siphon_level_cm"]
        self.assertGreater(siphon_stats.variance, 0.0)
        self.assertFalse(siphon_stats.is_constant)
        self.assertAlmostEqual(siphon_stats.mean, 100000.004, places=6)

        # Constant channels must emit zero z-score without 0/0 or NaN
        for ch in ("flow_m3_s", "turbidity_ntu", "drip_rate_l_min", "water_temp_c"):
            self.assertIn(ch, snap.constant_channels)
            for res in results:
                self.assertEqual(res.z_features[ch], 0.0)
                self.assertTrue(math.isfinite(res.l2_norm))

        # Siphon z-scores should be symmetric around 0 with zero mean
        z_siphons = [r.z_features["siphon_level_cm"] for r in results]
        self.assertAlmostEqual(sum(z_siphons), 0.0, places=6)
        self.assertAlmostEqual(z_siphons[0], -z_siphons[-1], places=6)

    def test_chan_parallel_merge_matches_single_pass(self) -> None:
        vectors = [
            HydroVector(f"C-{i}", 0.2 * i, 100010.0 + i * 2.5, 1.5 + i, 0.5 + i * 0.3, 13.0 + 0.2 * i)
            for i in range(1, 9)
        ]
        full_snap = self.service.fit_snapshot(vectors)
        left_snap = self.service.fit_snapshot(vectors[:3])
        right_snap = self.service.fit_snapshot(vectors[3:])
        merged_snap = self.service.merge_snapshots(left_snap, right_snap)

        for name in full_snap.channels:
            self.assertAlmostEqual(merged_snap.channels[name].mean, full_snap.channels[name].mean, places=9)
            self.assertAlmostEqual(merged_snap.channels[name].variance, full_snap.channels[name].variance, places=9)

    def test_masked_batch_normalization_isolates_padding_slots(self) -> None:
        ref = [
            HydroVector("R-1", 0.5, 100020.0, 3.0, 1.2, 13.5),
            HydroVector("R-2", 1.5, 100060.0, 9.0, 3.6, 15.5),
        ]
        snap = self.service.fit_snapshot(ref)
        target = HydroVector("T-1", 1.0, 100040.0, 6.0, 2.4, 14.5)
        pad_poison = HydroVector("PAD", 9999.0, 999999.0, 9999.0, 9999.0, 99.0)

        single = self.service.transform_single(target, snap)
        batch_out = self.service.transform_batch_masked(
            batch_vectors=[[target, pad_poison, None], [pad_poison, target, pad_poison]],
            valid_mask=[[1, 0, 0], [0, 1, 0]],
            snapshot=snap,
        )
        self.assertIsNotNone(batch_out[0][0])
        self.assertIsNone(batch_out[0][1])
        self.assertIsNone(batch_out[0][2])
        self.assertIsNone(batch_out[1][0])
        self.assertIsNotNone(batch_out[1][1])
        self.assertEqual(batch_out[0][0].z_features, single.z_features)
        self.assertEqual(batch_out[1][1].z_features, single.z_features)

    def test_extreme_outlier_is_clipped_to_limit(self) -> None:
        ref = [
            HydroVector("R-1", 1.0, 100000.0, 2.0, 1.0, 14.0),
            HydroVector("R-2", 2.0, 100010.0, 4.0, 2.0, 15.0),
        ]
        snap = self.service.fit_snapshot(ref)
        extreme = HydroVector("OOD", 500.0, 150000.0, 5000.0, 300.0, 40.0)
        res = self.service.transform_single(extreme, snap)
        for val in res.z_features.values():
            self.assertLessEqual(abs(val), 8.0)

    def test_rejects_empty_corpus_and_non_finite_values(self) -> None:
        with self.assertRaises(HydroNormError) as ctx_empty:
            self.service.fit_snapshot([])
        self.assertEqual(ctx_empty.exception.code, "EMPTY_HYDRO_CORPUS")

        with self.assertRaises(HydroNormError) as ctx_nan:
            self.service.fit_snapshot([HydroVector("BAD", float("nan"), 100000.0, 1.0, 1.0, 14.0)])
        self.assertEqual(ctx_nan.exception.code, "NON_FINITE_HYDRO_VALUE")

    def test_rejects_mismatched_mask_dimensions(self) -> None:
        snap = self.service.fit_snapshot([HydroVector("R-1", 1.0, 100000.0, 2.0, 1.0, 14.0)])
        with self.assertRaises(HydroNormError) as ctx:
            self.service.transform_batch_masked([[HydroVector("A", 1.0, 100000.0, 2.0, 1.0, 14.0)]], [[1, 0]], snap)
        self.assertEqual(ctx.exception.code, "MASK_ROW_MISMATCH")


if __name__ == "__main__":
    unittest.main()
