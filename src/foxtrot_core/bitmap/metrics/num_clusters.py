"""bitmap.metrics.num_clusters
==============================

Number of Clusters

**Number of Clusters** – a trivial metric that reports how many distinct
(non‑noise) clusters were discovered by the clustering algorithm.

This helper integrates with the dynamic metric registry and therefore
must conform to the single‑export contract:

* ``__metric_name__`` – human‑readable identifier (defaults to filename).
* ``__needs_algo__`` – optional set of algorithm names (empty ⇒ valid for
  all).
* ``def metric(X, labels, **extras) -> float`` – calculation function.
"""
from __future__ import annotations

# third‑party imports
import numpy as np
from numpy.typing import NDArray

__metric_name__ = "num_clusters"
__needs_algo__: set[str] = set()  # universally applicable

# --------------------------------------------------------------------------- #
# Public entry‑point
# --------------------------------------------------------------------------- #


def metric(
    X: NDArray[np.floating],  # noqa: N803 – public API matches registry contract
    labels: NDArray[np.integer],
    **_extras: object,
) -> float:
    """Return the count of clusters with label ≥ 0.

    Parameters
    ----------
    X
        Feature matrix (unused, required for API consistency).
    labels
        1‑D array of cluster labels, where *‑1* denotes noise.
    **_extras
        Ignored (placeholder for future keyword args).

    Returns
    -------
    float
        Number of distinct clusters as a *float*.  Returns ``0.0`` when
        no non‑noise points are present.
    """
    # Mask noise (‑1) and early‑exit if none remain.
    non_noise = labels[labels >= 0]
    if non_noise.size == 0:
        return 0.0

    return float(np.unique(non_noise).size)


__all__: list[str] = ["metric"]
