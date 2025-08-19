"""bitmap.metrics.silhouette
============================

Mean Silhouette Score

Mean Silhouette *score* – evaluates how similar each sample is to its own
cluster compared to other clusters.  Values range from **–1** (poor
clustering) to **+1** (dense and well‑separated clusters); near‑zero
indicates overlapping clusters.

This is a minimal wrapper around
:func:`sklearn.metrics.silhouette_score` that plugs into the dynamic
metric registry.
"""
from __future__ import annotations

# std‑lib imports
from typing import Sequence

# third‑party imports
import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import silhouette_score  # type: ignore

__metric_name__ = "silhouette_score"

# --------------------------------------------------------------------------- #
# Public API – required signature for the bitmap.metrics registry
# --------------------------------------------------------------------------- #


def metric(
    X: NDArray[np.floating],
    labels: NDArray[np.integer],
    **_: Sequence[object],
) -> float:
    """Return the mean Silhouette coefficient or ``np.nan`` when undefined.

    The score is undefined if the dataset is empty or if there is fewer
    than two distinct clusters.  Any unexpected exceptions are converted
    to ``np.nan`` to preserve notebook interactivity.
    """
    if X.size == 0 or np.unique(labels).size < 2:
        return float("nan")

    try:
        return float(silhouette_score(X, labels))
    except Exception:  # pragma: no cover – never crash interactive sessions
        return float("nan")


__all__: list[str] = ["metric"]
