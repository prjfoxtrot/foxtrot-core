"""
foxtrot_core.bitgen.config
==========================

Typed accessors for project, part, and EDA configuration files.

Public Re-exports
-----------------
ProjectSettings
    Parsed view of ``project_settings.toml`` (workspace root).
PartSettings
    Parsed view of ``parts/.../part.toml`` (co-located with pinout/fabric).
EDASettings
    Parsed view of ``edas/<tool>/<version>/eda.toml``.
"""
from __future__ import annotations

from typing import Any

__all__ = ["ProjectSettings", "PartSettings", "EDASettings"]

# Lazy attribute map (name → (module, attribute))
_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "ProjectSettings": ("foxtrot_core.bitgen.config.models", "ProjectSettings"),
    "PartSettings": ("foxtrot_core.bitgen.config.models", "PartSettings"),
    "EDASettings": ("foxtrot_core.bitgen.config.models", "EDASettings"),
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
