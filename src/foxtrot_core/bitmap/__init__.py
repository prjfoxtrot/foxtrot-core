"""
foxtrot_core.bitmap
===================

Mapping ⇢ feature engineering ⇢ clustering ⇢ plotting.

This init module keeps imports **lazy** so running
``python -m foxtrot_core.bitmap --help`` or importing the package does
not pull optional heavy dependencies (e.g. ``hdbscan``, ``matplotlib``).

Public Re-exports
-----------------
Utilities
    ``compute_data_hash`` , ``calculate_features`` , ``evaluate_clustering``

Algorithms
    ``perform_kmeans_clustering`` , ``perform_dbscan_clustering``

Metrics
    ``csr_index``

Plotting
    ``set_plot_style`` , ``plot_clusters`` , ``plot_clustering_metrics``

UI Shortcuts
    ``file_picker`` , ``dashboard_runner`` , ``metric_plot``

Environment
    ``RAPIDS_AVAILABLE``  (boolean reported by :mod:`bitmap.config`)

Examples
--------
>>> from foxtrot_core.bitmap import calculate_features  # doctest: +SKIP
>>> df = calculate_features([1, 2, 3], frame_size=128)   # doctest: +SKIP
"""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version as _pkg_version
from typing import Dict, Tuple


def _detect_version() -> str:
    """Return the installed package version (robust to name variants)."""
    for name in ("foxtrot-core", "foxtrot_core"):
        try:
            return _pkg_version(name)
        except PackageNotFoundError:
            continue
    return "0.0.0+local"


__version__: str = _detect_version()

_LAZY_ATTRS: Dict[str, Tuple[str, str]] = {
    "RAPIDS_AVAILABLE": ("foxtrot_core.bitmap.config", "RAPIDS_AVAILABLE"),
    "compute_data_hash": ("foxtrot_core.bitmap.features", "compute_data_hash"),
    "calculate_features": ("foxtrot_core.bitmap.features", "calculate_features"),
    "perform_kmeans_clustering": (
        "foxtrot_core.bitmap.algorithms.kmeans",
        "perform_kmeans_clustering",
    ),
    "perform_dbscan_clustering": (
        "foxtrot_core.bitmap.algorithms.dbscan",
        "perform_dbscan_clustering",
    ),
    "csr_index": ("foxtrot_core.bitmap.metrics", "csr_index"),
    "evaluate_clustering": ("foxtrot_core.bitmap.evaluation", "evaluate_config"),
    "set_plot_style": ("foxtrot_core.bitmap.plotting.styles", "set_plot_style"),
    "plot_clusters": ("foxtrot_core.bitmap.plotting.clusters_plot", "plot_clusters"),
    "plot_clustering_metrics": (
        "foxtrot_core.bitmap.plotting.metrics_plot",
        "plot_clustering_metrics",
    ),
    "file_picker": ("foxtrot_core.bitmap.ui.sources.file_picker", "file_picker"),
    "dashboard_runner": (
        "foxtrot_core.bitmap.ui.runners.dashboard_runner",
        "dashboard_runner",
    ),
    "metric_plot": ("foxtrot_core.bitmap.ui.posts.metric_plot", "metric_plot"),
}


def __getattr__(name: str):
    """PEP 562 — resolve lazy attributes on first access."""
    mod_attr = _LAZY_ATTRS.get(name)
    if mod_attr is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod, attr = mod_attr
    module = __import__(mod, fromlist=[attr])
    return getattr(module, attr)


def __dir__():
    """Include lazy re-exports in tab-completion."""
    return sorted(set(list(globals().keys()) + list(_LAZY_ATTRS.keys())))


__all__ = [
    "__version__",
    "RAPIDS_AVAILABLE",
    "compute_data_hash",
    "calculate_features",
    "perform_kmeans_clustering",
    "perform_dbscan_clustering",
    "csr_index",
    "evaluate_clustering",
    "set_plot_style",
    "plot_clusters",
    "plot_clustering_metrics",
    "file_picker",
    "dashboard_runner",
    "metric_plot",
]
