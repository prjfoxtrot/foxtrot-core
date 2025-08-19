"""
foxtrot_core.bitmap.ui
======================

Namespace re-exporter for *bitmap* UI sub-packages.

This module **hoists** public symbols declared in the immediate child packages'
``__all__`` so callers can write succinct imports like::

    from foxtrot_core.bitmap.ui import file_picker, clustering_grid, dashboard_runner, metric_plot

Child packages
--------------
* :mod:`.sources` – widgets that produce input data ``(widget, data_dict)``
* :mod:`.params`  – grid builders ``(widget, grid_maker)``
* :mod:`.runners` – grid executors ``(widget, results_getter)``
* :mod:`.posts`   – post-processing / visualisation widgets
"""
from __future__ import annotations

import sys
from importlib import import_module
from pkgutil import iter_modules

__all__: list[str] = []
_PKG = sys.modules[__name__]


def _hoist(package: str) -> None:
    """Import *package* and lift its public symbols into this namespace."""
    mod = import_module(package)
    for name in getattr(mod, "__all__", ()):
        setattr(_PKG, name, getattr(mod, name))
        __all__.append(name)


for _info in iter_modules(__path__):  # type: ignore[name-defined]
    _hoist(f"{__name__}.{_info.name}")
