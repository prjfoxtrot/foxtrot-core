"""
foxtrot_core.bitlearn.ui
========================

Jupyter-based UI entry points and widgets for BitLearn.

Design
------
Provides **lazy** re-exports for panel launchers and common UI-kit
components so notebooks can do:

>>> from foxtrot_core.bitlearn.ui import launch_train_panel, card  # doctest: +SKIP
"""
from __future__ import annotations

from typing import Dict, Tuple

_LAZY_ATTRS: Dict[str, Tuple[str, str]] = {
    # Panels
    "launch_config_panel": (
        "foxtrot_core.bitlearn.ui.panels.config",
        "launch_config_panel",
    ),
    "launch_preprocess_panel": (
        "foxtrot_core.bitlearn.ui.panels.preprocess",
        "launch_preprocess_panel",
    ),
    "launch_test_panel": ("foxtrot_core.bitlearn.ui.panels.test", "launch_test_panel"),
    "launch_train_panel": (
        "foxtrot_core.bitlearn.ui.panels.train",
        "launch_train_panel",
    ),
    # UI kit
    "ui_style": ("foxtrot_core.bitlearn.ui.widgets.ui_kit", "ui_style"),
    "header": ("foxtrot_core.bitlearn.ui.widgets.ui_kit", "header"),
    "card": ("foxtrot_core.bitlearn.ui.widgets.ui_kit", "card"),
    "row": ("foxtrot_core.bitlearn.ui.widgets.ui_kit", "row"),
    "hfill": ("foxtrot_core.bitlearn.ui.widgets.ui_kit", "hfill"),
    "Breadcrumb": ("foxtrot_core.bitlearn.ui.widgets.ui_kit", "Breadcrumb"),
}


def __getattr__(name: str):
    mod_attr = _LAZY_ATTRS.get(name)
    if mod_attr is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod, attr = mod_attr
    module = __import__(mod, fromlist=[attr])
    return getattr(module, attr)


def __dir__():
    return sorted(set(list(globals().keys()) + list(_LAZY_ATTRS.keys())))


__all__ = list(_LAZY_ATTRS.keys())
