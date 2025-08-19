"""
foxtrot_core.bitmap.algorithms.dbscan
=====================================

DBSCAN clustering with three execution modes.

Execution modes
---------------
* **standard** – vanilla scikit‑learn implementation.
* **optimized** – builds a radius‑neighbour graph once, then runs DBSCAN on
  the pre‑computed sparse distances (≈ 4‑8× faster on CPU).
* **gpu** – RAPIDS cuML implementation (requires CUDA).

Exports
-------
* :func:`perform_dbscan_clustering`
* :data:`__param_schema__`

Noise points are labelled **‑1** (scikit‑learn convention).
"""
from __future__ import annotations

# std‑lib imports
import time
from typing import Any, Mapping

# third‑party imports
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors, sort_graph_by_row_values

from ..config import RAPIDS_AVAILABLE

if RAPIDS_AVAILABLE:  # guard CUDA‑specific imports
    import cudf  # type: ignore
    from cuml.cluster import DBSCAN as cuDBSCAN

__algo_name__ = "dbscan"
__all__ = ["perform_dbscan_clustering", "__param_schema__"]

# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #


def _run_gpu(X: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """cuML implementation."""
    if not RAPIDS_AVAILABLE:
        raise RuntimeError("GPU implementation requested but RAPIDS is not available.")
    return (
        cuDBSCAN(eps=eps, min_samples=min_samples)  # type: ignore[arg-type]
        .fit_predict(cudf.DataFrame(X))
        .to_numpy()
    )


def _run_optimized(
    X: np.ndarray,
    eps: float,
    min_samples: int,
    algo: str,
    leaf_size: int,
    n_jobs: int,
) -> np.ndarray:
    """CPU path using a pre‑computed sparse distance graph."""
    nbrs = NearestNeighbors(
        radius=eps,
        algorithm=algo,
        leaf_size=leaf_size,
        n_jobs=n_jobs,
    ).fit(X)

    dist_graph = nbrs.radius_neighbors_graph(X, eps, mode="distance")
    dist_graph = sort_graph_by_row_values(dist_graph, copy=False)

    return DBSCAN(
        eps=eps,
        min_samples=min_samples,
        metric="precomputed",
        n_jobs=n_jobs,
    ).fit_predict(dist_graph)


def _run_standard(
    X: np.ndarray,
    eps: float,
    min_samples: int,
    algo: str,
    leaf_size: int,
    n_jobs: int,
) -> np.ndarray:
    """Vanilla scikit‑learn path."""
    return DBSCAN(
        eps=eps,
        min_samples=min_samples,
        algorithm=algo,
        leaf_size=leaf_size,
        n_jobs=n_jobs,
    ).fit_predict(X)


# --------------------------------------------------------------------------- #
# Public API                                                                  #
# --------------------------------------------------------------------------- #


def perform_dbscan_clustering(
    X: np.ndarray,
    params: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, int, float]:
    """Cluster *X* with DBSCAN.

    Parameters
    ----------
    X
        2‑D feature matrix ``(n_samples, n_features)``. For the *gpu* path the
        array **must** be C‑contiguous and of type ``float32``/``float64``.
    params
        Hyper‑parameters::

            eps             float   – neighbourhood radius (same unit as *X*)
            min_samples     int     – minimum core points
            implementation  str     – ``"standard" | "optimized" | "gpu"``
            algorithm_type  str     – NN search backend for CPU paths
            leaf_size       int     – leaf size for *ball_tree* / *kd_tree*
            n_jobs          int     – parallel jobs for scikit‑learn NN layer

    Returns
    -------
    labels
        1‑D array of cluster IDs (noise == ‑1).
    n_clusters
        Number of **non‑noise** clusters.
    runtime
        Seconds spent inside the function.
    """
    if params is None:
        params = {}

    eps = float(params.get("eps", 0.5))
    min_samples = int(params.get("min_samples", 5))
    impl = str(params.get("implementation", "standard")).lower()
    algo = str(params.get("algorithm_type", "auto"))
    leaf_size = int(params.get("leaf_size", 30))
    n_jobs = int(params.get("n_jobs", 1))

    t0 = time.perf_counter()

    if impl == "gpu":
        labels = _run_gpu(X, eps, min_samples)
    elif impl == "optimized":
        labels = _run_optimized(X, eps, min_samples, algo, leaf_size, n_jobs)
    elif impl == "standard":
        labels = _run_standard(X, eps, min_samples, algo, leaf_size, n_jobs)
    else:
        raise ValueError(
            f"Unknown implementation '{impl}'. Choose from 'standard', 'optimized', or 'gpu'."
        )

    n_clusters = int(len(np.unique(labels)) - (1 if -1 in labels else 0))
    runtime = time.perf_counter() - t0
    return labels, n_clusters, runtime


# --------------------------------------------------------------------------- #
# Parameter‑grid schema                                                       #
# --------------------------------------------------------------------------- #
__param_schema__ = {
    "eps": {"kind": "float", "default": 4.0, "min": 0.1, "max": 10.0, "step": 0.1},
    "min_samples": {"kind": "int", "default": 6, "min": 1, "max": 128, "step": 1},
    "implementation": {
        "kind": "cat",
        "default": "standard",
        "options": ["standard", "optimized", "gpu"],
    },
    "algorithm_type": {
        "kind": "cat",
        "default": "auto",
        "options": ["auto", "ball_tree", "kd_tree", "brute"],
        "show_if": {"implementation": ["standard", "optimized"]},
    },
    "leaf_size": {
        "kind": "int",
        "default": 30,
        "min": 10,
        "max": 100,
        "step": 10,
        "show_if": {
            "implementation": ["standard", "optimized"],
            "algorithm_type": ["ball_tree", "kd_tree"],
        },
        "sweepable": False,
    },
    "n_jobs": {
        "kind": "int",
        "default": -1,
        "min": -1,
        "max": 64,
        "step": 1,
        "show_if": {"implementation": ["standard", "optimized"]},
        "sweepable": False,
    },
}
