"""
foxtrot_core.fabmap.ui.sources
==============================

Dynamic re-export of public symbols from every immediate submodule in the
*sources* package. Each submodule must declare an ``__all__`` attribute; all
names listed there become directly importable via::

    from foxtrot_core.fabmap.ui.sources import offset_loader
"""
from __future__ import annotations

# std-lib imports
import pkgutil
import sys
from importlib import import_module
from types import ModuleType

__all__: list[str] = []  # populated dynamically

# Current package module for attribute injection.
_pkg: ModuleType = sys.modules[__name__]


def _hoist(submodule: str) -> None:
    """Import *submodule* and lift all symbols listed in its ``__all__``."""
    mod = import_module(submodule)
    for name in getattr(mod, "__all__", ()):  # gracefully skip empty __all__
        setattr(_pkg, name, getattr(mod, name))
        __all__.append(name)


# Auto-discover and hoist public submodules (skip underscore-prefixed).
for _info in pkgutil.iter_modules(__path__):  # type: ignore[name-defined]
    if _info.name.startswith("_"):
        continue
    _hoist(f"{__name__}.{_info.name}")

# Deterministic order for introspection / tooling.
__all__ = sorted(set(__all__))
