"""Offline karst ranking metrics with safe empty-relevant and all-negative handling."""

from __future__ import annotations

import math
from typing import Sequence

from .contracts import EvalCase, EvalCaseResult, EvalInputError, EvalSuiteReport


def compute_ndcg_at_k(
    ranked_ids: Sequence[str],
    grades: dict[str, float],
    k: int,
) -> float:
    """Compute normalized discounted cumulative gain at cutoff k."""
    if k < 1:
        raise EvalInputError("INVALID_K", f"k must be >= 1, got {k}")
    dcg = 0.0
    for idx, cid in enumerate(ranked_ids[:k]):
        rel = max(0.0, float(grades.get(cid, 0.0)))
        if rel > 0.0:
            dcg += (math.pow(2.0, rel) - 1.0) / math.log2(idx + 2.0)

    ideal_rels = sorted((max(0.0, float(v)) for v in grades.values()), reverse=True)[:k]
    idcg = 0.0
    for idx, rel in enumerate(ideal_rels):
        if rel > 0.0:
            idcg += (math.pow(2.0, rel) - 1.0) / math.log2(idx + 2.0)
    if idcg <= 0.0:
        return 0.0
    return dcg / idcg


def compute_morph_ild(morphologies: Sequence[str], k: int) -> float:
    """Compute pairwise intra-list morphology diversity (fraction of differing pairs) in top-k."""
    window = list(morphologies[:k])
    n = len(window)
    if n < 2:
        return 0.0
    total_pairs = n * (n - 1) // 2
    diff_pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            if window[i] != window[j]:
                diff_pairs += 1
    return diff_pairs / float(total_pairs)


def compute_ece(probs: Sequence[float], labels: Sequence[int], num_bins: int = 10) -> float:
    """Compute Expected Calibration Error across equal-width probability bins."""
    if len(probs) != len(labels):
        raise EvalInputError("ECE_LENGTH_MISMATCH", "probs and labels must have equal length")
    if not probs:
        return 0.0
    if num_bins < 1:
        raise EvalInputError("INVALID_BINS", "num_bins must be >= 1")

    bins: list[list[tuple[float, int]]] = [[] for _ in range(num_bins)]
    for p, y in zip(probs, labels):
        clamped = max(0.0, min(1.0, float(p)))
        idx = min(num_bins - 1, int(clamped * num_bins))
        bins[idx].append((clamped, 1 if int(y) > 0 else 0))

    total = float(len(probs))
    ece = 0.0
    for bucket in bins:
        if not bucket:
            continue
        avg_conf = sum(p for p, _ in bucket) / len(bucket)
        avg_acc = sum(y for _, y in bucket) / len(bucket)
        ece += (len(bucket) / total) * abs(avg_acc - avg_conf)
    return ece


class KarstRankingEvalService:
    """Computes offline ranking, morphology diversity, and calibration metrics safely."""

    def evaluate(
        self,
        cases: Sequence[EvalCase],
        k: int = 5,
        ece_bins: int = 10,
    ) -> EvalSuiteReport:
        if k < 1:
            raise EvalInputError("INVALID_K", f"k must be >= 1, got {k}")

        case_results: list[EvalCaseResult] = []
        active_ndcg: list[float] = []
        active_mrr: list[float] = []
        active_recall: list[float] = []
        active_ild: list[float] = []
        active_viol: list[float] = []
        all_probs: list[float] = []
        all_labels: list[int] = []

        empty_rel = 0
        empty_cand = 0
        all_neg = 0

        for case in cases:
            if case.predicted_probs and len(case.predicted_probs) == len(case.binary_labels):
                all_probs.extend(case.predicted_probs)
                all_labels.extend(case.binary_labels)

            rel_set = set(case.relevant_ids)
            eff_grades = dict(case.relevance_grades)
            for rid in rel_set:
                if rid not in eff_grades:
                    eff_grades[rid] = 1.0

            positive_rel_ids = {cid for cid, g in eff_grades.items() if g > 0.0}
            positive_in_candidates = [cid for cid in case.ranked_ids if cid in positive_rel_ids]

            ild = compute_morph_ild(case.morphologies, k=k)
            viol_rate = (
                float(case.window_violations) / float(len(case.ranked_ids))
                if case.ranked_ids
                else 0.0
            )

            if not case.ranked_ids:
                empty_cand += 1
                case_results.append(
                    EvalCaseResult(
                        query_id=case.query_id,
                        status="EMPTY_CANDIDATES",
                        ndcg_at_k=0.0,
                        mrr=0.0,
                        recall_at_k=0.0,
                        morph_ild=0.0,
                        window_violation_rate=0.0,
                    )
                )
                continue

            if not positive_rel_ids:
                empty_rel += 1
                case_results.append(
                    EvalCaseResult(
                        query_id=case.query_id,
                        status="EMPTY_RELEVANT",
                        ndcg_at_k=0.0,
                        mrr=0.0,
                        recall_at_k=0.0,
                        morph_ild=ild,
                        window_violation_rate=viol_rate,
                    )
                )
                continue

            if not positive_in_candidates:
                all_neg += 1
                case_results.append(
                    EvalCaseResult(
                        query_id=case.query_id,
                        status="ALL_NEGATIVE",
                        ndcg_at_k=0.0,
                        mrr=0.0,
                        recall_at_k=0.0,
                        morph_ild=ild,
                        window_violation_rate=viol_rate,
                    )
                )
                continue

            ndcg = compute_ndcg_at_k(case.ranked_ids, eff_grades, k=k)
            mrr = 0.0
            for idx, cid in enumerate(case.ranked_ids):
                if cid in positive_rel_ids:
                    mrr = 1.0 / float(idx + 1)
                    break
            hits_at_k = sum(1 for cid in case.ranked_ids[:k] if cid in positive_rel_ids)
            recall = hits_at_k / float(len(positive_rel_ids))

            case_results.append(
                EvalCaseResult(
                    query_id=case.query_id,
                    status="OK",
                    ndcg_at_k=ndcg,
                    mrr=mrr,
                    recall_at_k=recall,
                    morph_ild=ild,
                    window_violation_rate=viol_rate,
                )
            )
            active_ndcg.append(ndcg)
            active_mrr.append(mrr)
            active_recall.append(recall)
            active_ild.append(ild)
            active_viol.append(viol_rate)

        evaluated = len(active_ndcg)
        ece_val = compute_ece(all_probs, all_labels, num_bins=ece_bins)
        return EvalSuiteReport(
            k=k,
            total_queries=len(cases),
            evaluated_queries=evaluated,
            empty_relevant_count=empty_rel,
            empty_candidates_count=empty_cand,
            all_negative_count=all_neg,
            mean_ndcg_at_k=(sum(active_ndcg) / evaluated) if evaluated else 0.0,
            mean_mrr=(sum(active_mrr) / evaluated) if evaluated else 0.0,
            mean_recall_at_k=(sum(active_recall) / evaluated) if evaluated else 0.0,
            mean_morph_ild=(sum(active_ild) / evaluated) if evaluated else 0.0,
            mean_window_violation_rate=(sum(active_viol) / evaluated) if evaluated else 0.0,
            ece=ece_val,
            case_results=tuple(case_results),
        )


def evaluate_karst_queries(cases: Sequence[EvalCase], k: int = 5) -> EvalSuiteReport:
    """Convenience helper to evaluate offline karst ranking queries."""
    return KarstRankingEvalService().evaluate(cases, k=k)
