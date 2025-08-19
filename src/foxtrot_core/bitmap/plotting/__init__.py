"""
foxtrot_core.bitmap.plotting
============================

Public namespace for bitmap-related plotting helpers.

This sub-package centralises common matplotlib styling and convenience
functions used throughout *foxtrot-core*. The most frequently accessed
utilities are re-exported here so callers can import them directly::

    from foxtrot_core.bitmap.plotting import (
        set_plot_style,
        plot_clusters,
        plot_clustering_metrics,
    )

* **set_plot_style** – apply one of the predefined matplotlib presets
  (``"IEEE"`` or ``"Standard"``).
* **plot_clusters** – scatter-plot labelled clusters for a single
  configuration.
* **plot_clustering_metrics** – visualise quality metrics across a
  hyper-parameter sweep.
"""
from __future__ import annotations

from typing import Any, Callable


def _lazy(mod: str, name: str) -> Callable[..., Any]:
    """Return a thunk that imports ``mod`` and calls ``name`` on first use."""

    def _wrap(*args: Any, **kwargs: Any) -> Any:
        m = __import__(mod, fromlist=[name])
        return getattr(m, name)(*args, **kwargs)

    _wrap.__name__ = name
    _wrap.__qualname__ = name
    return _wrap


set_plot_style = _lazy("foxtrot_core.bitmap.plotting.styles", "set_plot_style")
plot_clusters = _lazy("foxtrot_core.bitmap.plotting.clusters_plot", "plot_clusters")
plot_clustering_metrics = _lazy(
    "foxtrot_core.bitmap.plotting.metrics_plot", "plot_clustering_metrics"
)

__all__: list[str] = ["set_plot_style", "plot_clusters", "plot_clustering_metrics"]
