"""
foxtrot_core.bitgen.fuzz
========================

Light-weight namespace for fuzzer configuration and orchestration.
Avoids importing heavy, EDA-dependent modules at import time.

Public Re-exports
-----------------
FuzzerConfig
    Workspace configuration helper used by fuzzer scripts.
"""
from __future__ import annotations

from typing import Any

__all__ = ["FuzzerConfig"]

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "FuzzerConfig": ("foxtrot_core.bitgen.fuzz.config", "FuzzerConfig"),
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
