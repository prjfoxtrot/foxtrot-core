"""
foxtrot_core.bitmap.algorithms.hdbscan
======================================

HDBSCAN (hierarchical density‑based spatial clustering) wrapper.

This plug‑in exposes:

* ``perform_hdbscan_clustering`` – canonical entry‑point used by
  :pymeth:`bitmap.algorithms.perform_algorithm_by_name`.
* ``__param_schema__`` – machine‑readable hyper‑parameter metadata for the
  UI.

Notes
-----
Noise points are labelled ``-1`` in the returned ``labels`` array.
"""
from __future__ import annotations

# std‑lib imports
import time
from typing import Any, Mapping

# third‑party imports
import numpy as np
from hdbscan import HDBSCAN

__all__ = ["perform_hdbscan_clustering", "__param_schema__"]

__algo_name__ = "hdbscan"  # discovered by the algorithms registry

# --------------------------------------------------------------------------- #
# Entry‑point                                                                 #
# --------------------------------------------------------------------------- #


def perform_hdbscan_clustering(
    X: np.ndarray,
    params: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, int, float]:
    """Cluster *X* with HDBSCAN.

    Parameters
    ----------
    X
        2‑D feature matrix ``(n_samples, n_features)``.
    params
        Hyper‑parameters forwarded to :class:`hdbscan.HDBSCAN`.
        Missing keys fall back to the defaults defined in
        :pydata:`__param_schema__`.

    Returns
    -------
    labels
        1‑D array of cluster labels (noise == ``-1``).
    n_clusters
        Number of **non‑noise** clusters.
    runtime
        Seconds spent inside this function.
    """
    if params is None:  # allow call‑sites to omit the mapping
        params = {}

    # ---- resolve hyper‑parameters -----------------------------------------
    min_cluster_size: int = params.get("min_cluster_size", 5)
    min_samples: int = params.get("min_samples", min_cluster_size)
    csel_eps: float = params.get("cluster_selection_epsilon", 0.0)
    alpha: float = params.get("alpha", 1.0)
    n_jobs: int = params.get("n_jobs", 1)

    # ---- run HDBSCAN -------------------------------------------------------
    t0 = time.perf_counter()
    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        cluster_selection_epsilon=csel_eps,
        alpha=alpha,
        n_jobs=n_jobs,
    )
    labels: np.ndarray = clusterer.fit_predict(X)
    runtime: float = time.perf_counter() - t0

    # ---- derive metadata ---------------------------------------------------
    n_clusters: int = len(set(labels)) - (1 if -1 in labels else 0)
    return labels, n_clusters, runtime


# --------------------------------------------------------------------------- #
# Hyper‑parameter schema (consumed by the UI)                                 #
# --------------------------------------------------------------------------- #
__param_schema__: dict[str, dict[str, Any]] = {
    "min_cluster_size": {
        "kind": "int",
        "default": 5,
        "min": 2,
        "max": 256,
        "step": 1,
    },
    "min_samples": {
        "kind": "int",
        "default": 5,
        "min": 1,
        "max": 256,
        "step": 1,
    },
    "cluster_selection_epsilon": {
        "kind": "float",
        "default": 0.0,
        "min": 0.0,
        "max": 10.0,
        "step": 0.1,
    },
    "alpha": {
        "kind": "float",
        "default": 1.0,
        "min": 0.0,
        "max": 5.0,
        "step": 0.1,
    },
}
