"""
foxtrot_core.bitgen.db
======================

Tiny SQLite convenience layer.

Public Re-exports
-----------------
DBBase
    Minimal wrapper around :mod:`sqlite3` with idempotent table creation
    and simple inserts.
"""
from __future__ import annotations

from typing import Any

__all__ = ["DBBase"]

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "DBBase": ("foxtrot_core.bitgen.db.sqlite", "DBBase"),
}


def __getattr__(name: str) -> Any:  # PEP 562
    mod_attr = _LAZY_ATTRS.get(name)
    if mod_attr is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod, attr = mod_attr
    module = __import__(mod, fromlist=[attr])
    return getattr(module, attr)


def __dir__() -> list[str]:
    return sorted(set(list(globals().keys()) + list(_LAZY_ATTRS.keys())))
