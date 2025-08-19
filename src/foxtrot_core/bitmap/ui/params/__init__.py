"""
foxtrot_core.bitmap.ui.params
=============================

Namespace initializer for *parameter-grid* widgets.

Each module in this package should expose a factory that returns::

    widget, grid_maker = some_block()

Where
-----
widget : ipywidgets.Widget
    Interactive UI for editing hyper-parameters.
grid_maker() -> list[dict]
    Zero-argument callable returning parameter combinations to evaluate.

Import-time behaviour
---------------------
1. **Eager import** every first-level sibling so any registration code
   (e.g., schema setup) runs exactly once.
2. **Hoist** each symbol listed in a sibling's ``__all__`` into this namespace,
   enabling succinct imports like::

       from foxtrot_core.bitmap.ui import clustering_grid, frame_grid
"""
from __future__ import annotations

import sys
from importlib import import_module
from pkgutil import iter_modules

__all__: list[str] = []
_PKG = sys.modules[__name__]


def _import_and_hoist(module_name: str) -> None:
    """Import *module_name* and lift its public symbols into this namespace."""
    mod = import_module(module_name)
    for name in getattr(mod, "__all__", ()):
        setattr(_PKG, name, getattr(mod, name))
        __all__.append(name)


for _info in iter_modules(__path__):  # type: ignore[name-defined]
    _import_and_hoist(f"{__name__}.{_info.name}")

try:
    from .clustering_grid import clustering_grid  # noqa: F401

    if "clustering_grid" not in __all__:
        __all__.append("clustering_grid")
except Exception:
    pass
