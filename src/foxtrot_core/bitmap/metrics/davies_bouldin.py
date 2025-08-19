"""bitmap.metrics.davies_bouldin
================================

Davies–Bouldin Index

A *lower-is-better* cluster validity metric that evaluates the average
similarity between each cluster and its most similar one, based on the
ratio of intra-cluster scatter to inter-cluster separation.

This module is a **thin wrapper** around
:func:`sklearn.metrics.davies_bouldin_score` so it can be auto-discovered
by the dynamic :pymod:`bitmap.metrics` registry.
"""
from __future__ import annotations

# std-lib imports
from typing import Sequence

# third-party imports
import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import davies_bouldin_score  # type: ignore

__metric_name__ = "davies_bouldin_score"

# --------------------------------------------------------------------------- #
# Public entry-point required by the bitmap.metrics registry
# --------------------------------------------------------------------------- #


def metric(
    X: NDArray[np.floating],
    labels: NDArray[np.integer],
    **_: Sequence[object],
) -> float:
    """Compute the Davies–Bouldin index for *X* / *labels*.

    Returns ``np.nan`` for degenerate inputs (empty dataset or fewer than
    two clusters) and suppresses unexpected runtime errors to keep
    interactive sessions alive.
    """
    if X.size == 0 or np.unique(labels).size < 2:
        return float("nan")

    try:
        return float(davies_bouldin_score(X, labels))
    except Exception:  # pragma: no cover
        return float("nan")


__all__: list[str] = ["metric"]
