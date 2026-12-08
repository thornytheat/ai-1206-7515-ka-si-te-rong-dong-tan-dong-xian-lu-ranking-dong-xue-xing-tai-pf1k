"""Offline karst ranking and calibration evaluation suite subpackage."""

from .contracts import (
    EvalCase,
    EvalCaseResult,
    EvalInputError,
    EvalSuiteReport,
)
from .service import (
    KarstRankingEvalService,
    compute_ece,
    compute_morph_ild,
    compute_ndcg_at_k,
    evaluate_karst_queries,
)

__all__ = [
    "EvalCase",
    "EvalCaseResult",
    "EvalInputError",
    "EvalSuiteReport",
    "KarstRankingEvalService",
    "compute_ece",
    "compute_morph_ild",
    "compute_ndcg_at_k",
    "evaluate_karst_queries",
]
