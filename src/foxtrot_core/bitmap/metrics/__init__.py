"""
foxtrot_core.bitmap.metrics
===========================

Public namespace for bitmap-related metrics.

Any ``*.py`` file placed in this folder is auto-discovered as a **metric
plug-in**. Each plug-in must expose:

* ``__metric_name__`` *(str, optional)* – human-readable identifier
  (defaults to the module file-name).
* ``__needs_algo__`` *(Collection[str], optional)* – algorithms the metric
  is **valid for**. An empty collection marks the metric as universally
  applicable.
* ``metric(X: np.ndarray, labels: np.ndarray, **extras) -> float`` – the
  calculation function.

The registry is built eagerly at import-time. Other packages – most
notably :pymeth:`foxtrot_core.bitmap.evaluation.evaluate_config` – query it
at run-time to compute only those metrics requested by the UI.

Utility
-------
:func:`compute_metrics_by_name` – recompute a subset of metrics without
rerunning the clustering algorithm.
"""
from __future__ import annotations

# std-lib imports
import importlib
import pkgutil
import sys
from typing import Callable, Sequence

# third-party imports
import numpy as np

MetricFn = Callable[..., float]

# --------------------------------------------------------------------------- #
# Registry build (eager)                                                      #
# --------------------------------------------------------------------------- #
_REGISTRY: dict[str, tuple[MetricFn, set[str]]] = {}
_pkg = sys.modules[__name__]  # for re-exporting metric callables

for info in pkgutil.iter_modules(__path__):  # type: ignore[name-defined]
    module = importlib.import_module(f"{__name__}.{info.name}")

    name: str = getattr(module, "__metric_name__", info.name)
    needs: set[str] = set(getattr(module, "__needs_algo__", []))
    fn: MetricFn = getattr(module, "metric")

    _REGISTRY[name] = (fn, needs)
    # re-export for `from foxtrot_core.bitmap.metrics import xyz`
    setattr(_pkg, name, fn)

# Public alias – hides implementation detail of the leading underscore
REGISTRY = _REGISTRY


def compute_metrics_by_name(
    X: "np.ndarray",
    labels: "np.ndarray",
    names: Sequence[str],
) -> dict[str, float]:
    """Compute a subset of registered metrics by *name*.

    Parameters
    ----------
    X, labels
        Feature matrix and corresponding cluster labels (noise == -1).
    names
        Iterable of metric names to evaluate.

    Returns
    -------
    dict
        Mapping ``name → value``. Any metric that raises is coerced to
        ``np.nan`` to preserve interactive workflows.
    """
    out: dict[str, float] = {}
    for name in names:
        try:
            fn = REGISTRY[name][0]
            out[name] = float(fn(X, labels))
        except Exception:  # never kill the notebook
            out[name] = float("nan")
    return out


__all__: list[str] = sorted(list(REGISTRY) + ["REGISTRY", "compute_metrics_by_name"])
