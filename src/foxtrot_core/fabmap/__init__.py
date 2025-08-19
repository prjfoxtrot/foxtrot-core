"""
foxtrot_core.fabmap
===================

Production-ready **fabric map** toolkit.

This package exposes a concise, convenience-focused public API while keeping
import-time costs minimal. All symbols listed under *Public API* are resolved
**lazily** on first access (via :pep:`562`) so importing this subpackage (or
running the umbrella CLI) does not pull optional/heavy dependencies until they
are actually used.

Public API (re-exports)
-----------------------
Algorithms
    * :class:`Tiler <foxtrot_core.fabmap.algorithms.tiler.Tiler>`

Lattice helpers
    * :func:`gen_pattern <foxtrot_core.fabmap.lattice.patterns.gen_pattern>`
    * :func:`bbox <foxtrot_core.fabmap.algorithms.geom.bbox>`
    * :func:`load_offsets <foxtrot_core.fabmap.lattice.io.load_offsets>`
    * :func:`scatter_offsets <foxtrot_core.fabmap.lattice.plot.scatter_offsets>`

UI entry points
    * :func:`launch_tiler_ui`   → ``ui.runners.tiler_runner.tiler_runner``
    * :func:`launch_merge_ui`   → ``ui.runners.merge_runner.merge_runner``

Version policy
--------------
``__version__`` is resolved from installed package metadata. Both distribution
names are supported (``foxtrot_core`` and ``foxtrot-core``). When running
directly from a source tree without installation, the version falls back to
``"0.0.0+local"``.

Examples
--------
>>> from foxtrot_core.fabmap import Tiler, gen_pattern  # doctest: +SKIP
>>> tiler = Tiler(...)                                  # doctest: +SKIP
>>> patt = gen_pattern("checker", size=(8, 8))           # doctest: +SKIP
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
    "Tiler": ("foxtrot_core.fabmap.algorithms.tiler", "Tiler"),
    "gen_pattern": ("foxtrot_core.fabmap.lattice.patterns", "gen_pattern"),
    "bbox": ("foxtrot_core.fabmap.algorithms.geom", "bbox"),
    "load_offsets": ("foxtrot_core.fabmap.lattice.io", "load_offsets"),
    "scatter_offsets": ("foxtrot_core.fabmap.lattice.plot", "scatter_offsets"),
    "launch_tiler_ui": ("foxtrot_core.fabmap.ui.runners.tiler_runner", "tiler_runner"),
    "launch_merge_ui": ("foxtrot_core.fabmap.ui.runners.merge_runner", "merge_runner"),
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
    "Tiler",
    "gen_pattern",
    "bbox",
    "load_offsets",
    "scatter_offsets",
    "launch_tiler_ui",
    "launch_merge_ui",
]
