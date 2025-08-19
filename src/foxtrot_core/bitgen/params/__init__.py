"""
foxtrot_core.bitgen.params
==========================

Helpers that operate on the ``verilog_parameters`` dicts passed to
Foxtrot fuzzers. All re-exports are lazy to keep import-time minimal.

Public Re-exports
-----------------
build_param_set
    Pack dynamic parameters (with automatic chunking of large binary
    literals) into the canonical structure expected by fuzzers.
"""
from __future__ import annotations

from typing import Any

__all__ = ["build_param_set"]

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "build_param_set": ("foxtrot_core.bitgen.params.base", "build_param_set"),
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
