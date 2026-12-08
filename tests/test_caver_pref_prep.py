"""Unit tests for caver_pref_prep expedition brief normalization."""

from __future__ import annotations

import unittest

from caving_karst_rank.caver_pref_prep import (
    CANONICAL_MORPHOLOGIES,
    CaverPrefPrepService,
    PrepInputError,
    RawLeaderRequest,
    parse_expedition_brief,
)


class TestCaverPrefPrep(unittest.TestCase):
    def setUp(self) -> None:
        self.service = CaverPrefPrepService()

    def test_parses_clean_chinese_and_english_brief(self) -> None:
        brief = self.service.parse(
            RawLeaderRequest(
                brief_id="B-01",
                raw_text="L3 队员6人 IPX7 竖井 水洞 垂深120m 2026-06-15T10:00:00+08:00",
            )
        )
        self.assertEqual(brief.srt_level, 3)
        self.assertEqual(brief.waterproof_grade, 7)
        self.assertEqual(brief.headcount, 6)
        self.assertAlmostEqual(brief.max_vertical_m, 120.0)
        self.assertEqual(brief.preferred_morphologies, ("shaft", "stream"))
        self.assertEqual(brief.target_entry_utc, "2026-06-15T02:00:00Z")
        self.assertFalse(brief.is_degraded)

    def test_strips_bom_zero_width_fullwidth_and_converts_feet(self) -> None:
        brief = parse_expedition_brief(
            {
                "brief_id": "B-02",
                "raw_text": "\ufeff\u200bＳＲＴ－Ｌ２｜队员：８人｜防浸水：涉水级｜偏好：竖井、暗河｜最大垂深：400ft｜入洞：2026-06-15T02:00:00Z",
            }
        )
        self.assertEqual(brief.srt_level, 2)
        self.assertEqual(brief.waterproof_grade, 6)
        self.assertEqual(brief.headcount, 8)
        self.assertAlmostEqual(brief.max_vertical_m, 400.0 * 0.3048, places=4)
        self.assertEqual(brief.preferred_morphologies, ("shaft", "stream"))
        self.assertEqual(brief.target_entry_utc, "2026-06-15T02:00:00Z")

    def test_degraded_missing_fields_trigger_explicit_fallbacks(self) -> None:
        brief = self.service.parse(
            {
                "brief_id": "B-03",
                "raw_text": "领队备注：暂无明确人数，单绳未知，防水随便，洞型随意",
            }
        )
        self.assertTrue(brief.is_degraded)
        codes = {d.code for d in brief.diagnostics}
        self.assertIn("FALLBACK_HEADCOUNT", codes)
        self.assertIn("FALLBACK_SRT_LEVEL", codes)
        self.assertIn("FALLBACK_WATERPROOF", codes)
        self.assertIn("FALLBACK_MORPHOLOGIES", codes)
        self.assertEqual(brief.preferred_morphologies, CANONICAL_MORPHOLOGIES)

    def test_explicit_fields_override_raw_text(self) -> None:
        brief = self.service.parse(
            RawLeaderRequest(
                brief_id="B-04",
                raw_text="L1 IPX2 2人 旱洞",
                srt_level="expedition",
                waterproof_rating="siphon_dive",
                preferred_morphologies=("shaft", "dry_gallery"),
                headcount=5,
                max_vertical_m=210.0,
                target_entry_time="2026-06-15T04:00:00+02:00",
            )
        )
        self.assertEqual(brief.srt_level, 4)
        self.assertEqual(brief.waterproof_grade, 8)
        self.assertEqual(brief.headcount, 5)
        self.assertEqual(brief.preferred_morphologies, ("shaft", "dry_gallery"))
        self.assertEqual(brief.target_entry_utc, "2026-06-15T02:00:00Z")

    def test_rejects_empty_brief_id_and_invalid_timestamp(self) -> None:
        with self.assertRaises(PrepInputError) as ctx_id:
            self.service.parse({"brief_id": "   ", "raw_text": "L2"})
        self.assertEqual(ctx_id.exception.code, "MISSING_BRIEF_ID")

        with self.assertRaises(PrepInputError) as ctx_ts:
            self.service.parse({"brief_id": "B-05", "target_entry_time": "not-a-timestamp"})
        self.assertEqual(ctx_ts.exception.code, "INVALID_TIMESTAMP")

    def test_rejects_out_of_range_headcount_and_unknown_morphology(self) -> None:
        with self.assertRaises(PrepInputError) as ctx_hc:
            self.service.parse({"brief_id": "B-06", "headcount": 99})
        self.assertEqual(ctx_hc.exception.code, "OUT_OF_RANGE_HEADCOUNT")

        with self.assertRaises(PrepInputError) as ctx_morph:
            self.service.parse({"brief_id": "B-07", "preferred_morphologies": ["lava_tube"]})
        self.assertEqual(ctx_morph.exception.code, "UNKNOWN_MORPHOLOGY")


if __name__ == "__main__":
    unittest.main()
