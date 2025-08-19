"""
foxtrot_core.fabmap.algorithms
==============================

Lightweight façade for *fabmap* algorithm primitives.

Public API
----------
Tiler
    :class:`foxtrot_core.fabmap.algorithms.tiler.Tiler`

This module keeps import-time costs low by resolving heavy symbols lazily
(via :pep:`562`).
"""
from __future__ import annotations

# std-lib imports
from importlib import import_module
from typing import TYPE_CHECKING, Any

__all__: list[str] = ["Tiler"]

# Public name → (module, attribute)
_lazy_map: dict[str, tuple[str, str]] = {
    "Tiler": ("foxtrot_core.fabmap.algorithms.tiler", "Tiler"),
}


def __getattr__(name: str) -> Any:
    """Resolve selected public attributes lazily on first access."""
    mod_attr = _lazy_map.get(name)
    if mod_attr is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod, attr = mod_attr
    return getattr(import_module(mod), attr)


def __dir__() -> list[str]:
    """Augment ``dir()`` with lazily exported names."""
    return sorted(list(globals().keys()) + list(_lazy_map.keys()))


if TYPE_CHECKING:
    # Static analyzers see the real symbols.
    from .tiler import Tiler as Tiler  # noqa: F401
