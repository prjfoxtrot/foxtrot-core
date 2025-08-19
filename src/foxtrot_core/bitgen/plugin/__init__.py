"""
foxtrot_core.bitgen.plugin
==========================

Dynamic plug-in discovery and loading helpers.

Public Re-exports
-----------------
discover
    Return a *name → class* map of installed Foxtrot EDA plug-ins.
load
    Return the plug-in **class** for a given entry-point name.

Notes
-----
Framework code that needs the full base classes should import directly:

    from foxtrot_core.bitgen.plugin.base import PluginBase
"""
from __future__ import annotations

from typing import Any

__all__ = ["discover", "load"]

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "discover": ("foxtrot_core.bitgen.plugin.loader", "discover"),
    "load": ("foxtrot_core.bitgen.plugin.loader", "load"),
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
