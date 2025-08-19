"""
foxtrot_core.bitmap.ui.runners
==============================

Public namespace re-exporter for *bitmap.ui.runners* widgets.

This initializer **hoists** public symbols declared in each first-level
sub-package's ``__all__`` into this namespace so users may import widgets
directly without memorising deeper paths::

    from foxtrot_core.bitmap.ui.runners import dashboard_runner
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
