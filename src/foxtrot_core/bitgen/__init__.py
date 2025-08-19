"""
foxtrot_core.bitgen
===================

Bitstream generation and EDA-tool integration.

This package exposes a small, documented public API surface for workspace
orchestration and plug-in authoring while keeping imports **lazy** so
asking for ``--help`` or importing top-level names does **not** pull in
optional dependencies.

Public Re-exports
-----------------
Workspace & Execution
    ``Fuzzer`` , ``FuzzerConfig`` , ``run_cmd``

Dynamic Parameters
    ``build_param_set``

Plug-ins
    ``PluginBase`` , ``discover`` , ``load`` , ``PinResolverMixin``

Utilities
    ``get_logger``

Notes
-----
All symbols are loaded lazily (PEP 562). This avoids importing things like
database helpers or third-party libraries until they are actually used.

Examples
--------
>>> from foxtrot_core.bitgen import FuzzerConfig, discover
>>> cfg = FuzzerConfig("/path/to/workspace")  # doctest: +SKIP
>>> eps = discover()                           # doctest: +SKIP
"""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version as _pkg_version
from typing import Dict, Tuple


def _detect_version() -> str:
    """Return the installed package version (robust to name variants)."""
    for name in ("foxtrot-core", "foxtrot_core"):
        try:
            return _pkg_version(name)
        except PackageNotFoundError:
            continue
    return "0.0.0+local"


__version__: str = _detect_version()

_LAZY_ATTRS: Dict[str, Tuple[str, str]] = {
    "Fuzzer": ("foxtrot_core.bitgen.fuzz.base", "Fuzzer"),
    "FuzzerConfig": ("foxtrot_core.bitgen.fuzz.config", "FuzzerConfig"),
    "run_cmd": ("foxtrot_core.bitgen.subprocess", "run_cmd"),
    "build_param_set": ("foxtrot_core.bitgen.params", "build_param_set"),
    "PluginBase": ("foxtrot_core.bitgen.plugin.base", "PluginBase"),
    "discover": ("foxtrot_core.bitgen.plugin.loader", "discover"),
    "load": ("foxtrot_core.bitgen.plugin.loader", "load"),
    "PinResolverMixin": ("foxtrot_core.bitgen.plugin.pins", "PinResolverMixin"),
    "get_logger": ("foxtrot_core.bitgen.logging", "get_logger"),
}


def __getattr__(name: str):
    """PEP 562 — resolve lazy attributes on first access."""
    mod_attr = _LAZY_ATTRS.get(name)
    if mod_attr is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod, attr = mod_attr
    module = __import__(mod, fromlist=[attr])
    return getattr(module, attr)


def __dir__():
    """Include lazy re-exports in tab-completion."""
    return sorted(set(list(globals().keys()) + list(_LAZY_ATTRS.keys())))


__all__ = [
    "__version__",
    "Fuzzer",
    "FuzzerConfig",
    "run_cmd",
    "build_param_set",
    "PluginBase",
    "discover",
    "load",
    "PinResolverMixin",
    "get_logger",
]
