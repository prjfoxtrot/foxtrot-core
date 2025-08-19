"""
foxtrot_core.bitlearn.ui.panels.config
======================================

Lightweight, lazy re-export for the BitLearn **Config** panel.

Public API
----------
- launch_config_panel(...)

Notes
-----
Keeps import-time light by deferring the `ipywidgets` import in
``panel.py`` until the first access of ``launch_config_panel``.
"""
from __future__ import annotations

from typing import Dict, Tuple

# name → (module, attribute)
_LAZY_ATTRS: Dict[str, Tuple[str, str]] = {
    "launch_config_panel": (
        "foxtrot_core.bitlearn.ui.panels.config.panel",
        "launch_config_panel",
    ),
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


__all__ = list(_LAZY_ATTRS.keys())
