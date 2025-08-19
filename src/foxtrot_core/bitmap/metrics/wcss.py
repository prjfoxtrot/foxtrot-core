"""
bitmap.metrics.wcss
===================

Within-Cluster Sum of Squares (WCSS)

WCSS measures cluster compactness – the sum of squared distances between
each sample and the centroid of its assigned cluster.  Smaller values
indicate tighter, hence typically “better”, clusters.

This metric is **only meaningful for K-Means**.  Accordingly,
``__needs_algo__`` restricts applicability to the *kmeans* algorithm so
that other back-ends are ignored.

Performance note
----------------
The caller (e.g. :pymeth:`bitmap.evaluation.evaluate_config`) may supply
``inertia`` – the K-Means‐computed WCSS value – via ``**extras``.
If provided, we return it directly and avoid recomputation.
"""
from __future__ import annotations

# std-lib imports
from typing import Sequence

# third-party imports
import numpy as np
from numpy.typing import NDArray

__metric_name__ = "wcss"
__needs_algo__ = {"kmeans"}  # must match the registry's lower-case algo key

# --------------------------------------------------------------------------- #
# Public API – expected by the bitmap.metrics registry                        #
# --------------------------------------------------------------------------- #


def metric(
    X: NDArray[np.floating],
    labels: NDArray[np.integer],
    *,
    inertia: float | None = None,
    **_: Sequence[object],
) -> float:
    """Compute WCSS for *X* / *labels*.

    Parameters
    ----------
    X
        Feature matrix ``(n_samples, n_features)``.
    labels
        Cluster labels ``(n_samples,)`` where noise points are ``-1``.
    inertia
        Pre-computed WCSS value (optional).  If supplied, it is returned
        directly.
    **_
        Ignored – placeholder for future extras.

    Returns
    -------
    float
        WCSS value.  Returns *NaN* if no labelled points are present.
    """
    # ── Fast path: caller already supplied the value ────────────────────────
    if inertia is not None:
        return float(inertia)

    # ── Exclude noise points (label == -1) ─────────────────────────────────
    mask = labels != -1
    if not np.any(mask):
        return float("nan")

    X = X[mask]
    labels = labels[mask]

    unique_labels: NDArray[np.integer] = np.unique(labels)
    if unique_labels.size == 0:
        return float("nan")

    # ── Σ over clusters of Σ squared distances to centroid ────────────────
    wcss = 0.0
    for cid in unique_labels:
        pts = X[labels == cid]
        if pts.size == 0:
            continue
        centroid = pts.mean(axis=0)
        # squared Euclidean distances without the unnecessary sqrt/square
        sq_dists = np.square(pts - centroid).sum(axis=1)
        wcss += float(sq_dists.sum())

    return wcss


__all__: list[str] = ["metric"]
