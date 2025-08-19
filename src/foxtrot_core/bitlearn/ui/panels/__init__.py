"""
foxtrot_core.bitlearn.ui.panels
===============================

Aggregate namespace for BitLearn UI panels.

Design
------
Exports lightweight, **lazy** accessors to launch individual panels
without importing heavy UI stacks at import time.

Public Re-exports
-----------------
launch_config_panel, launch_preprocess_panel, launch_test_panel, launch_train_panel
"""
from __future__ import annotations

from typing import Dict, Tuple

_LAZY_ATTRS: Dict[str, Tuple[str, str]] = {
    "launch_config_panel": (
        "foxtrot_core.bitlearn.ui.panels.config",
        "launch_config_panel",
    ),
    "launch_preprocess_panel": (
        "foxtrot_core.bitlearn.ui.panels.preprocess",
        "launch_preprocess_panel",
    ),
    "launch_test_panel": (
        "foxtrot_core.bitlearn.ui.panels.test",
        "launch_test_panel",
    ),
    "launch_train_panel": (
        "foxtrot_core.bitlearn.ui.panels.train",
        "launch_train_panel",
    ),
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
