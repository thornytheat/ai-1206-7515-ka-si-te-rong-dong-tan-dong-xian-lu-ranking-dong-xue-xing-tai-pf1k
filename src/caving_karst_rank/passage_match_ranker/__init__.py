"""Batch-invariant passage match ranker, temperature calibration, and free-energy OOD guard."""

from __future__ import annotations

from .contracts import (
    BatchScoreItem,
    PassageCandidate,
    PassageScoreResult,
    RankerConfig,
    RankerInputError,
)
from .service import (
    PassageMatchRankerService,
    compute_helmholtz_free_energy,
    shifted_logsumexp,
    shifted_softmax,
)

__all__ = [
    "BatchScoreItem",
    "PassageCandidate",
    "PassageMatchRankerService",
    "PassageScoreResult",
    "RankerConfig",
    "RankerInputError",
    "compute_helmholtz_free_energy",
    "shifted_logsumexp",
    "shifted_softmax",
]
