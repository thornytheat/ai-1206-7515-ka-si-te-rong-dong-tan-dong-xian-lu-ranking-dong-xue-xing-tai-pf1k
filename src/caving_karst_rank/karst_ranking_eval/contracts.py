"""Contracts for offline NDCG@k, MRR, Recall@k, morphology ILD, and ECE evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class EvalInputError(ValueError):
    """Raised on malformed evaluation benchmarks or invalid k cutoffs."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


@dataclass(frozen=True)
class EvalCase:
    """Single offline query benchmark record."""

    query_id: str
    ranked_ids: tuple[str, ...]
    morphologies: tuple[str, ...]
    relevant_ids: tuple[str, ...]
    relevance_grades: dict[str, float] = field(default_factory=dict)
    predicted_probs: tuple[float, ...] = ()
    binary_labels: tuple[int, ...] = ()
    window_violations: int = 0

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> EvalCase:
        qid = str(payload.get("query_id", "")).strip()
        if not qid:
            raise EvalInputError("MISSING_QUERY_ID", "EvalCase query_id cannot be empty")
        grades_raw = payload.get("relevance_grades") or {}
        grades = {str(k): float(v) for k, v in grades_raw.items()}
        return cls(
            query_id=qid,
            ranked_ids=tuple(str(x) for x in (payload.get("ranked_ids") or ())),
            morphologies=tuple(str(x) for x in (payload.get("morphologies") or ())),
            relevant_ids=tuple(str(x) for x in (payload.get("relevant_ids") or ())),
            relevance_grades=grades,
            predicted_probs=tuple(float(x) for x in (payload.get("predicted_probs") or ())),
            binary_labels=tuple(int(x) for x in (payload.get("binary_labels") or ())),
            window_violations=int(payload.get("window_violations", 0)),
        )


@dataclass(frozen=True)
class EvalCaseResult:
    """Per-query evaluation metrics with explicit degenerate bucket status."""

    query_id: str
    status: str
    ndcg_at_k: float
    mrr: float
    recall_at_k: float
    morph_ild: float
    window_violation_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "status": self.status,
            "ndcg_at_k": round(self.ndcg_at_k, 6),
            "mrr": round(self.mrr, 6),
            "recall_at_k": round(self.recall_at_k, 6),
            "morph_ild": round(self.morph_ild, 6),
            "window_violation_rate": round(self.window_violation_rate, 6),
        }


@dataclass(frozen=True)
class EvalSuiteReport:
    """Aggregated offline evaluation metrics across active vs degenerate buckets."""

    k: int
    total_queries: int
    evaluated_queries: int
    empty_relevant_count: int
    empty_candidates_count: int
    all_negative_count: int
    mean_ndcg_at_k: float
    mean_mrr: float
    mean_recall_at_k: float
    mean_morph_ild: float
    mean_window_violation_rate: float
    ece: float
    case_results: tuple[EvalCaseResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "total_queries": self.total_queries,
            "evaluated_queries": self.evaluated_queries,
            "empty_relevant_count": self.empty_relevant_count,
            "empty_candidates_count": self.empty_candidates_count,
            "all_negative_count": self.all_negative_count,
            "mean_ndcg_at_k": round(self.mean_ndcg_at_k, 6),
            "mean_mrr": round(self.mean_mrr, 6),
            "mean_recall_at_k": round(self.mean_recall_at_k, 6),
            "mean_morph_ild": round(self.mean_morph_ild, 6),
            "mean_window_violation_rate": round(self.mean_window_violation_rate, 6),
            "ece": round(self.ece, 6),
            "case_results": [c.to_dict() for c in self.case_results],
        }
