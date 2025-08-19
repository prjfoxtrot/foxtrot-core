"""
foxtrot_core.bitgen.pinout
==========================

Light-weight helpers for package-pin information. Re-exports are lazy
to avoid unnecessary imports.

Public Re-exports
-----------------
PinoutBase
    Utility wrapper over a single pin-definition JSON file.
"""
from __future__ import annotations

from typing import Any

__all__ = ["PinoutBase"]

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "PinoutBase": ("foxtrot_core.bitgen.pinout.base", "PinoutBase"),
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
