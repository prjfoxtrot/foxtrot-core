"""
foxtrot_core.bitmap.algorithms
==============================

Public namespace for bitmap-related clustering algorithms.

Any ``*.py`` file placed in this folder is auto-discovered as an
**algorithm plug-in** (by filename). Import is **lazy**: we avoid
importing the module (and thus optional heavy dependencies) until the
algorithm is actually invoked.

Each plug-in should expose:

* ``__algo_name__`` *(str, optional)* – human-readable identifier
  (defaults to the module file-name).
* ``perform_<algo>_clustering(X: np.ndarray, params: dict) -> tuple[np.ndarray, int, float]``
  – the canonical entry-point. The suffix *<algo>* should match
  ``__algo_name__``. A generic ``perform_clustering`` is also accepted.

Utility
-------
:func:`perform_algorithm_by_name` – dispatches *X* through a named algorithm.

Implementation Notes
--------------------
We **do not** import plug-ins at package import-time. We:
  1) enumerate module names under this package,
  2) build a lazy wrapper per algorithm,
  3) import the real module only upon first call.

This keeps ``python -m foxtrot_core.bitmap --help`` from failing if an
optional backend (e.g. ``hdbscan``) isn’t installed.
"""
from __future__ import annotations

# std-lib imports
import importlib
import pkgutil
import sys
from types import ModuleType
from typing import Callable

# third-party imports
import numpy as np

AlgoFn = Callable[[np.ndarray, dict[str, object]], tuple[np.ndarray, int, float]]

# --------------------------------------------------------------------------- #
# Discovery (filename-based, no imports)                                      #
# --------------------------------------------------------------------------- #
_pkg = sys.modules[__name__]  # for re-exporting lazy wrappers

# Map algo_name → wrapper_fn
_REGISTRY: dict[str, AlgoFn] = {}
# Keep explicit export names for __all__
_EXPORT_NAMES: set[str] = set()


def _resolve_entrypoint(mod: ModuleType) -> AlgoFn | None:
    """Return the callable entry-point from an imported module.

    Preference order
    ----------------
    1) ``perform_clustering``
    2) First ``perform_*_clustering`` attribute

    Parameters
    ----------
    mod
        Imported algorithm module.

    Returns
    -------
    callable or ``None``
        The selected entry-point, or ``None`` if none were found.
    """
    fn = getattr(mod, "perform_clustering", None)
    if callable(fn):
        return fn  # type: ignore[return-value]
    for attr in dir(mod):
        if attr.startswith("perform_") and attr.endswith("_clustering"):
            cand = getattr(mod, attr)
            if callable(cand):
                return cand  # type: ignore[return-value]
    return None


def _make_lazy(algo_module_name: str, algo_name: str) -> AlgoFn:
    """Build a lazy wrapper that imports the plugin module on first call."""
    wrapper_name = f"perform_{algo_name}_clustering"

    def _lazy(
        X: np.ndarray, params: dict[str, object] | None = None
    ) -> tuple[np.ndarray, int, float]:
        if params is None:
            params = {}
        try:
            mod = importlib.import_module(f"{__name__}.{algo_module_name}")
        except ModuleNotFoundError as e:  # surface friendly message for missing extras
            raise RuntimeError(
                f"Algorithm '{algo_name}' is unavailable because a dependency is missing "
                f"({e.name}). Install the appropriate extra or dependency."
            ) from e
        fn = _resolve_entrypoint(mod)
        if fn is None:
            raise RuntimeError(
                f"Algorithm module '{algo_module_name}' did not expose a "
                f"'perform_clustering' or 'perform_*_clustering' function."
            )
        return fn(X, params)

    # Help introspection & re-export consistency
    try:
        _lazy.__name__ = wrapper_name  # type: ignore[attr-defined]
        _lazy.__qualname__ = wrapper_name  # type: ignore[attr-defined]
    except Exception:
        pass
    return _lazy  # type: ignore[return-value]


# Enumerate submodules (filenames) without importing them.
for info in pkgutil.iter_modules(__path__):  # type: ignore[name-defined]
    if info.name == "__init__":
        continue
    # Default algo_name from filename; allow module to override at runtime
    algo_name = info.name.lower()

    # Build lazy wrapper & register
    lazy_fn = _make_lazy(info.name, algo_name)
    _REGISTRY[algo_name] = lazy_fn

    # Re-export convenience symbol with conventional name
    export_name = f"perform_{algo_name}_clustering"
    setattr(_pkg, export_name, lazy_fn)
    _EXPORT_NAMES.add(export_name)


# Public alias – hides implementation detail of the leading underscore
REGISTRY = _REGISTRY


def perform_algorithm_by_name(
    algo_name: str,
    X: np.ndarray,
    params: dict[str, object] | None = None,
) -> tuple[np.ndarray, int, float]:
    """Run *X* through the clustering algorithm *algo_name*.

    Parameters
    ----------
    algo_name
        Identifier present in :pydata:`REGISTRY` (case-insensitive).
    X
        2-D feature matrix ``(n_samples, n_features)``.
    params
        Hyper-parameter mapping forwarded verbatim to the algorithm.

    Returns
    -------
    (labels, n_clusters, runtime)
        *labels* – 1-D array of cluster IDs (noise == –1)
        *n_clusters* – number of **non-noise** clusters
        *runtime* – seconds spent inside the algorithm.
    """
    if params is None:
        params = {}
    try:
        fn = REGISTRY[algo_name.lower()]
    except KeyError as exc:  # defensive – fail fast
        raise ValueError(
            f"Unknown algorithm '{algo_name}'. Available: {', '.join(sorted(REGISTRY))}"
        ) from exc
    return fn(X, params)


__all__: list[str] = sorted(_EXPORT_NAMES | {"REGISTRY", "perform_algorithm_by_name"})
