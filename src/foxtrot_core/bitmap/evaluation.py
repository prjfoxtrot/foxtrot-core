"""
foxtrot_core.bitmap.evaluation
==============================

Stateless helper to cluster **one** configuration on **one** frame size and
compute the requested clustering‑quality metrics.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import UndefinedMetricWarning

from .algorithms import perform_dbscan_clustering, perform_kmeans_clustering
from .metrics import _REGISTRY

__all__: list[str] = ["evaluate_config"]

# --------------------------------------------------------------------------- #
# helpers                                                                     #
# --------------------------------------------------------------------------- #


def _enabled_metrics(cfg: Mapping[str, Any]) -> set[str]:
    """Return the metric names *explicitly* enabled for *cfg*.

    When the incoming config omits the ``enabled_metrics`` key the complete
    metric registry is enabled.
    """
    selected = cfg.get("enabled_metrics")
    return set(selected) if selected is not None else set(_REGISTRY)


# --------------------------------------------------------------------------- #
# public API                                                                  #
# --------------------------------------------------------------------------- #


def evaluate_config(cfg: Dict[str, Any], df: pd.DataFrame) -> Dict[str, Any]:
    """Cluster *df* under *cfg* and compute the selected metrics.

    Parameters
    ----------
    cfg
        Parameter dictionary.

        **Required keys**

        - ``algorithm`` – ``"kmeans"`` | ``"dbscan"`` (plus algorithm hyper‑params)

        **Optional keys**

        - ``enabled_metrics``      (list[str]) subset of ``bitmap.metrics``
        - ``return_clustered_df``  (bool) include the labelled DataFrame(s)
        - ``x_min`` … ``y_max``    (int)   crop window, inclusive
    df
        Feature matrix for exactly **one** frame size. Must contain the
        columns ``Offset``, ``X``, ``Y`` plus any numeric feature columns.

    Returns
    -------
    dict
        Scalar metrics plus bookkeeping fields::

            {"num_clusters": int, "elapsed_time": float, ...}

        Extra keys when ``return_clustered_df`` is *True*::

            {"df": DataFrame, "clustered_df": DataFrame}
    """
    want_df = bool(cfg.get("return_clustered_df", False))
    enabled = _enabled_metrics(cfg)

    # --------------------------------------------------------------------- #
    # 1) Crop window                                                        #
    # --------------------------------------------------------------------- #
    x_min = cfg.get("x_min", 0)
    x_max = cfg.get("x_max", df["X"].max())
    y_min = cfg.get("y_min", 0)
    y_max = cfg.get("y_max", df["Y"].max())

    df_view = df.loc[df["X"].between(x_min, x_max) & df["Y"].between(y_min, y_max)]
    if df_view.empty:
        return {"error": "crop_box_empty", "num_clusters": 0, "elapsed_time": 0.0}

    # Ensure we do **not** mutate the caller's DataFrame
    df_view = df_view.copy()

    # --------------------------------------------------------------------- #
    # 2) Clustering                                                         #
    # --------------------------------------------------------------------- #
    algorithm = str(cfg["algorithm"]).lower()
    feature_cols = [c for c in df_view.columns if c not in {"Offset", "Cluster"}]
    features = df_view[feature_cols].to_numpy()

    if algorithm == "kmeans":
        labels, inertia, runtime = perform_kmeans_clustering(features, cfg)
        n_clusters = int(cfg["n_clusters"])
    elif algorithm == "dbscan":
        labels, n_clusters, runtime = perform_dbscan_clustering(features, cfg)
        inertia = np.nan
    else:  # defensive – fail fast
        raise ValueError(f"Unsupported algorithm '{cfg['algorithm']}'")

    df_view["Cluster"] = labels

    # --------------------------------------------------------------------- #
    # 3) Metric computation                                                 #
    # --------------------------------------------------------------------- #
    valid_mask = labels != -1  # exclude DBSCAN noise
    X_valid, y_valid = features[valid_mask], labels[valid_mask]

    results: Dict[str, float] = {}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
        for name, (func, needs) in _REGISTRY.items():
            if name not in enabled or (needs and algorithm not in needs):
                results[name] = np.nan
                continue
            try:
                results[name] = float(
                    inertia if name == "wcss" else func(X_valid, y_valid)
                )
            except Exception:  # pragma: no cover – metric failed
                results[name] = np.nan

    # --------------------------------------------------------------------- #
    # 4) Assemble output                                                    #
    # --------------------------------------------------------------------- #
    out: Dict[str, Any] = {
        "num_clusters": n_clusters,
        "elapsed_time": runtime,
        **results,
    }

    if want_df:
        out["df"] = df_view
        out["clustered_df"] = df_view[["Offset", "X", "Y", "Cluster"]].copy()

    return out
