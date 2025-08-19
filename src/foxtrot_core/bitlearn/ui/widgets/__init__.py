"""
foxtrot_core.bitlearn.ui.widgets
================================

Reusable UI components (ipywidgets) shared across BitLearn panels.

Public Re-exports
-----------------
- ui_style
- header
- card
- row
- hfill
- Breadcrumb

Notes
-----
Defers importing ``ipywidgets`` by lazily loading symbols from
``ui_kit`` on first attribute access.
"""
from __future__ import annotations

from typing import Dict, Tuple

# name → (module, attribute)
_LAZY_ATTRS: Dict[str, Tuple[str, str]] = {
    "ui_style": ("foxtrot_core.bitlearn.ui.widgets.ui_kit", "ui_style"),
    "header": ("foxtrot_core.bitlearn.ui.widgets.ui_kit", "header"),
    "card": ("foxtrot_core.bitlearn.ui.widgets.ui_kit", "card"),
    "row": ("foxtrot_core.bitlearn.ui.widgets.ui_kit", "row"),
    "hfill": ("foxtrot_core.bitlearn.ui.widgets.ui_kit", "hfill"),
    "Breadcrumb": ("foxtrot_core.bitlearn.ui.widgets.ui_kit", "Breadcrumb"),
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
