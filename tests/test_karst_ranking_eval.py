"""Unit tests for karst_ranking_eval offline ranking and empty/all-negative safety."""

from __future__ import annotations

import unittest

from caving_karst_rank.karst_ranking_eval import (
    EvalCase,
    EvalInputError,
    KarstRankingEvalService,
    compute_ece,
    compute_morph_ild,
    compute_ndcg_at_k,
)


class TestKarstRankingEval(unittest.TestCase):
    def setUp(self) -> None:
        self.service = KarstRankingEvalService()

    def test_empty_relevant_and_all_negative_buckets_safe(self) -> None:
        cases = [
            EvalCase(
                query_id="Q-OK",
                ranked_ids=("C1", "C2", "C3"),
                morphologies=("shaft", "stream", "dry_gallery"),
                relevant_ids=("C1", "C3"),
                relevance_grades={"C1": 3.0, "C3": 2.0},
                predicted_probs=(0.85, 0.25, 0.70),
                binary_labels=(1, 0, 1),
            ),
            EvalCase(
                query_id="Q-EMPTY-REL",
                ranked_ids=("C1", "C2"),
                morphologies=("shaft", "stream"),
                relevant_ids=(),
                relevance_grades={},
                predicted_probs=(0.4, 0.3),
                binary_labels=(0, 0),
            ),
            EvalCase(
                query_id="Q-ALL-NEG",
                ranked_ids=("C4", "C5"),
                morphologies=("stream", "dry_gallery"),
                relevant_ids=("C99",),
                relevance_grades={"C4": 0.0, "C5": 0.0},
                predicted_probs=(0.2, 0.1),
                binary_labels=(0, 0),
            ),
            EvalCase(
                query_id="Q-EMPTY-CAND",
                ranked_ids=(),
                morphologies=(),
                relevant_ids=("C1",),
            ),
        ]
        report = self.service.evaluate(cases, k=3)
        self.assertEqual(report.total_queries, 4)
        self.assertEqual(report.evaluated_queries, 1)
        self.assertEqual(report.empty_relevant_count, 1)
        self.assertEqual(report.all_negative_count, 1)
        self.assertEqual(report.empty_candidates_count, 1)

        statuses = {c.query_id: c.status for c in report.case_results}
        self.assertEqual(statuses["Q-OK"], "OK")
        self.assertEqual(statuses["Q-EMPTY-REL"], "EMPTY_RELEVANT")
        self.assertEqual(statuses["Q-ALL-NEG"], "ALL_NEGATIVE")
        self.assertEqual(statuses["Q-EMPTY-CAND"], "EMPTY_CANDIDATES")
        # Means are computed strictly over active OK queries without dragging down by empty buckets
        self.assertAlmostEqual(report.mean_mrr, 1.0, places=6)
        self.assertAlmostEqual(report.mean_recall_at_k, 1.0, places=6)

    def test_ndcg_perfect_vs_swapped_order(self) -> None:
        grades = {"C1": 3.0, "C2": 1.0}
        perfect = compute_ndcg_at_k(["C1", "C2", "C3"], grades, k=3)
        swapped = compute_ndcg_at_k(["C3", "C2", "C1"], grades, k=3)
        self.assertAlmostEqual(perfect, 1.0, places=6)
        self.assertLess(swapped, perfect)

    def test_morph_ild_measures_diversity(self) -> None:
        diverse = compute_morph_ild(["shaft", "stream", "dry_gallery"], k=3)
        monotone = compute_morph_ild(["shaft", "shaft", "shaft"], k=3)
        self.assertAlmostEqual(diverse, 1.0, places=6)
        self.assertAlmostEqual(monotone, 0.0, places=6)

    def test_ece_zero_for_perfectly_calibrated_bins(self) -> None:
        ece = compute_ece([0.95, 0.95, 0.05, 0.05], [1, 1, 0, 0], num_bins=10)
        self.assertAlmostEqual(ece, 0.05, places=6)

    def test_all_empty_queries_return_zero_means(self) -> None:
        report = self.service.evaluate(
            [EvalCase("Q-0", (), (), ())],
            k=3,
        )
        self.assertEqual(report.evaluated_queries, 0)
        self.assertEqual(report.mean_ndcg_at_k, 0.0)
        self.assertEqual(report.mean_mrr, 0.0)

    def test_rejects_invalid_k_and_ece_length_mismatch(self) -> None:
        with self.assertRaises(EvalInputError):
            self.service.evaluate([], k=0)
        with self.assertRaises(EvalInputError):
            compute_ece([0.5, 0.6], [1])


if __name__ == "__main__":
    unittest.main()
