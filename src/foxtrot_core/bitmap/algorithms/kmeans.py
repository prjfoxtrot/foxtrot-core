"""
foxtrot_core.bitmap.algorithms.kmeans
====================================

CPU‑/GPU‑aware K‑Means clustering with an optional mini‑batch variant.

Exposes :func:`perform_kmeans_clustering`, returning
``(labels, wcss, runtime_sec)`` where **wcss** is the within‑cluster
sum of squares (*aka* inertia).  GPU support is provided via RAPIDS
cuML if available.
"""
from __future__ import annotations

# std‑lib imports
import time
from typing import Any, Dict, Tuple

# third‑party imports
import numpy as np
from joblib import parallel_backend
from sklearn.cluster import KMeans as SKLearnKMeans, MiniBatchKMeans

# local imports
from ..config import RAPIDS_AVAILABLE

if RAPIDS_AVAILABLE:
    from cuml.cluster import KMeans as CuKMeans  # pragma: no cover – optional
    import cudf  # type: ignore  # pragma: no cover – optional

__all__ = ["perform_kmeans_clustering"]
__algo_name__ = "kmeans"  # discovered by bitmap.algorithms registry

# --------------------------------------------------------------------------- #
# Defaults                                                                    #
# --------------------------------------------------------------------------- #
_RANDOM_STATE = 42  # deterministic reproducibility

# --------------------------------------------------------------------------- #
# Public API                                                                   #
# --------------------------------------------------------------------------- #


def perform_kmeans_clustering(
    X: np.ndarray,
    params: Dict[str, Any] | None = None,
) -> Tuple[np.ndarray, float, float]:
    """K‑Means entry‑point.

    Parameters
    ----------
    X
        2‑D feature matrix ``(n_samples, n_features)``.
    params
        Mapping of hyper‑parameters.  Supported keys:

        * ``implementation`` – ``{"standard", "mini-batch", "gpu"}`` (default ``standard``)
        * ``n_clusters`` – positive integer (default ``8``)
        * ``init_method`` – initialisation strategy (default ``"k-means++"``)
        * ``max_iter`` – maximum iterations (default ``300``)
        * ``batch_size`` – mini‑batch size (only relevant for ``mini-batch``)

    Returns
    -------
    (labels, wcss, runtime_sec)
        *labels* – 1‑D array of cluster IDs (``-1`` reserved for noise)
        *wcss* – within‑cluster sum of squares (inertia)
        *runtime_sec* – time spent inside the algorithm (seconds)
    """
    if params is None:
        params = {}

    impl = params.get("implementation", "standard").lower()
    n_clusters = int(params.get("n_clusters", 8))
    init_method = params.get("init_method", "k-means++")
    max_iter = int(params.get("max_iter", 300))
    batch_size = int(params.get("batch_size", 1024))

    t0 = time.time()

    # --------------------------------------------------------------------- #
    # GPU implementation (RAPIDS cuML)                                      #
    # --------------------------------------------------------------------- #
    if impl == "gpu":
        if not RAPIDS_AVAILABLE:
            raise RuntimeError(
                "GPU implementation requested but RAPIDS/cuML is not available."
            )

        km = CuKMeans(
            n_clusters=n_clusters,
            init=init_method,
            max_iter=max_iter,
            random_state=_RANDOM_STATE,
        )
        labels = km.fit_predict(cudf.DataFrame(X)).to_numpy()
        wcss = float(getattr(km, "inertia_", np.nan))

    # --------------------------------------------------------------------- #
    # Mini‑batch CPU implementation                                         #
    # --------------------------------------------------------------------- #
    elif impl == "mini-batch":
        km = MiniBatchKMeans(
            n_clusters=n_clusters,
            init=init_method,
            batch_size=batch_size,
            max_iter=max_iter,
            random_state=_RANDOM_STATE,
        )
        # thread‑based parallelism maximises BLAS usage without fork‑bombing
        with parallel_backend("threading"):
            labels = km.fit_predict(X)
        wcss = float(km.inertia_)

    # --------------------------------------------------------------------- #
    # Standard (full) CPU implementation                                    #
    # --------------------------------------------------------------------- #
    else:
        km = SKLearnKMeans(
            n_clusters=n_clusters,
            init=init_method,
            max_iter=max_iter,
            n_init="auto",
            algorithm="elkan",
            random_state=_RANDOM_STATE,
        )
        labels = km.fit_predict(X)
        wcss = float(km.inertia_)

    runtime_sec = time.time() - t0
    return labels, wcss, runtime_sec


# --------------------------------------------------------------------------- #
# GUI schema                                                                  #
# --------------------------------------------------------------------------- #
__param_schema__ = {
    "n_clusters": {
        "kind": "int",
        "default": 3,
        "min": 1,
        "max": 64,
        "step": 1,
    },
    "implementation": {
        "kind": "cat",
        "default": "standard",
        "options": ["standard", "mini-batch", "gpu"],
    },
    "batch_size": {
        "kind": "int",
        "default": 1024,
        "min": 256,
        "max": 8192,
        "step": 256,
        "show_if": {"implementation": ["mini-batch"]},
        "sweepable": False,
    },
    "max_iter": {
        "kind": "int",
        "default": 300,
        "min": 50,
        "max": 2000,
        "step": 50,
        "sweepable": False,
    },
}
