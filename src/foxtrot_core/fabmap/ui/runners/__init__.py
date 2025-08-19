"""
foxtrot_core.fabmap.ui.runners
==============================

Auto-hoisted namespace for every **interactive notebook runner** that ships
with *foxtrot-core*.

Design goals
------------
* **Zero maintenance** – drop a new ``<name>_runner.py`` with an ``__all__``
  and its public symbols are re-exported here.
* **Flat imports** – users can write::

      from foxtrot_core.fabmap.ui.runners import tiler_runner, coords_runner, merge_runner

Private helpers (underscore-prefixed filenames) are ignored.
"""
from __future__ import annotations

# std-lib imports
import pkgutil
import sys
from importlib import import_module
from types import ModuleType
from typing import Iterable

__all__: list[str] = []  # populated dynamically

# Current package object – target for dynamic attribute injection.
_pkg: ModuleType = sys.modules[__name__]


def _public_symbols(mod_name: str) -> Iterable[str]:
    """Return the public symbols defined by *mod_name* (its ``__all__``)."""
    module = import_module(mod_name)
    return getattr(module, "__all__", ())


def _lift(mod_name: str) -> None:
    """Import *mod_name* and hoist its public symbols into this package."""
    module = import_module(mod_name)
    for symbol in _public_symbols(mod_name):
        setattr(_pkg, symbol, getattr(module, symbol))
        __all__.append(symbol)


# Discover immediate submodules and lift their public symbols.
for _info in pkgutil.iter_modules(__path__):  # type: ignore[name-defined]
    if _info.name.startswith("_"):  # skip private helpers
        continue
    _lift(f"{__name__}.{_info.name}")

# Stable, predictable export order
__all__ = sorted(set(__all__))
