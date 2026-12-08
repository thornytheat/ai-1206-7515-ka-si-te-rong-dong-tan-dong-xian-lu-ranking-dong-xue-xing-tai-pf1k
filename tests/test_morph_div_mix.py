"""Unit tests for morph_div_mix Hamilton quota conservation and sliding-window scattering."""

from __future__ import annotations

import unittest
from decimal import Decimal

from caving_karst_rank.morph_div_mix import (
    MorphDivMixService,
    MorphMixError,
    MorphQuotaPolicy,
    RankedMorphItem,
    allocate_hamilton_quotas,
)


class TestMorphDivMix(unittest.TestCase):
    def setUp(self) -> None:
        self.service = MorphDivMixService()

    def test_hamilton_quota_exact_conservation(self) -> None:
        weights = {
            "shaft": Decimal("0.35"),
            "stream": Decimal("0.35"),
            "dry_gallery": Decimal("0.30"),
        }
        bounds = {"shaft": (1, 5), "stream": (1, 5), "dry_gallery": (1, 5)}
        for total in (3, 5, 7, 10, 11):
            alloc = allocate_hamilton_quotas(total, weights, bounds)
            self.assertEqual(sum(alloc.values()), total)
            for key, count in alloc.items():
                lo, hi = bounds[key]
                self.assertGreaterEqual(count, lo)
                self.assertLessEqual(count, hi)

        # Specific non-divisible check: 7 * 0.35 = 2.45, 7 * 0.35 = 2.45, 7 * 0.30 = 2.10 -> 3, 2, 2 or 2, 3, 2
        alloc_7 = allocate_hamilton_quotas(7, weights, bounds)
        self.assertEqual(sum(alloc_7.values()), 7)

    def test_sliding_window_prevents_consecutive_same_morphology(self) -> None:
        items = [
            RankedMorphItem("S-1", "竖井1", "shaft", 9.5),
            RankedMorphItem("S-2", "竖井2", "shaft", 9.0),
            RankedMorphItem("S-3", "竖井3", "shaft", 8.5),
            RankedMorphItem("W-1", "水洞1", "stream", 7.8),
            RankedMorphItem("W-2", "水洞2", "stream", 7.2),
            RankedMorphItem("D-1", "旱洞1", "dry_gallery", 6.5),
            RankedMorphItem("D-2", "旱洞2", "dry_gallery", 6.1),
        ]
        policy = MorphQuotaPolicy(
            target_slots=6,
            sliding_window_size=3,
            max_same_morph_in_window=1,
            weights={"shaft": Decimal("0.34"), "stream": Decimal("0.33"), "dry_gallery": Decimal("0.33")},
            bounds={"shaft": (1, 3), "stream": (1, 3), "dry_gallery": (1, 3)},
        )
        res = self.service.mix(items, policy)
        self.assertTrue(res.conservation_verified)
        self.assertEqual(len(res.ordered_items), 6)
        self.assertEqual(res.window_relaxations, 0)

        morphs = [item.morphology for item in res.ordered_items]
        for start in range(len(morphs) - 2):
            window = morphs[start : start + 3]
            self.assertEqual(len(set(window)), 3, f"Window {window} exceeded morphology cap")

    def test_sparse_morphology_pool_tops_up_and_preserves_count(self) -> None:
        items = [
            RankedMorphItem("S-1", "竖井1", "shaft", 5.0),
            RankedMorphItem("S-2", "竖井2", "shaft", 4.5),
            RankedMorphItem("S-3", "竖井3", "shaft", 4.0),
            RankedMorphItem("W-1", "水洞1", "stream", 3.5),
        ]
        policy = MorphQuotaPolicy(target_slots=4, sliding_window_size=2, max_same_morph_in_window=1)
        res = self.service.mix(items, policy)
        self.assertEqual(len(res.ordered_items), 4)
        self.assertTrue(res.conservation_verified)

    def test_zero_target_slots_returns_empty_conservation(self) -> None:
        alloc = allocate_hamilton_quotas(0, {"shaft": Decimal("0.5"), "stream": Decimal("0.5")})
        self.assertEqual(alloc, {"shaft": 0, "stream": 0})

    def test_infeasible_bounds_raise_explicit_error(self) -> None:
        with self.assertRaises(MorphMixError) as ctx:
            allocate_hamilton_quotas(
                5,
                {"shaft": Decimal("0.5"), "stream": Decimal("0.5")},
                bounds={"shaft": (3, 4), "stream": (3, 4)},
            )
        self.assertEqual(ctx.exception.code, "INFEASIBLE_QUOTA_BOUNDS")

    def test_invalid_window_size_raises_error(self) -> None:
        policy = MorphQuotaPolicy(target_slots=2, sliding_window_size=0)
        with self.assertRaises(MorphMixError) as ctx:
            self.service.mix([RankedMorphItem("A", "洞A", "shaft", 1.0)], policy)
        self.assertEqual(ctx.exception.code, "INVALID_WINDOW_SIZE")


if __name__ == "__main__":
    unittest.main()
