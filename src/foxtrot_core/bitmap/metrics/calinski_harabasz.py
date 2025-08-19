"""bitmap.metrics.calinski_harabasz
===================================

Calinski–Harabasz index

Calinski–Harabasz *score* – a cluster validity metric that compares the
ratio of between-cluster dispersion to within-cluster dispersion.  A
higher value indicates better-defined, well-separated clusters.

This is a **thin wrapper** around :func:`sklearn.metrics.calinski_harabasz_score`
that integrates with the dynamic metric registry.
"""
from __future__ import annotations

# std-lib imports
from typing import Sequence

# third-party imports
import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import calinski_harabasz_score  # type: ignore

__metric_name__ = "calinski_harabasz_score"

# --------------------------------------------------------------------------- #
# Public entry-point required by the bitmap.metrics registry
# --------------------------------------------------------------------------- #


def metric(
    X: NDArray[np.floating],
    labels: NDArray[np.integer],
    **_: Sequence[object],
) -> float:
    """Compute the Calinski–Harabasz index for *X* / *labels*.

    Returns ``np.nan`` for degenerate inputs (empty dataset or a single
    cluster) and swallows any unexpected runtime errors to avoid killing
    interactive sessions.
    """
    if X.size == 0 or np.unique(labels).size < 2:
        return float("nan")

    try:
        return float(calinski_harabasz_score(X, labels))
    except Exception:  # pragma: no cover
        return float("nan")


__all__: list[str] = ["metric"]
