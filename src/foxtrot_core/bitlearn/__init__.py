"""
foxtrot_core.bitlearn
=====================

Machine-learning helpers for FPGA bit-stream data:
preprocessing, training (single run or sweep), and evaluation.

Design
------
This module exposes convenience functions as **lazy** re-exports to avoid
importing TensorFlow or data-science stacks at import time.

Top-level Alias
---------------
For ergonomic imports, the module registers a top-level alias:

>>> import bitlearn  # resolves to foxtrot_core.bitlearn
>>> bitlearn.preprocess_file(...)  # doctest: +SKIP

Public Re-exports
-----------------
``preprocess_file`` , ``train_episode`` , ``train_sweep`` , ``evaluate_episode``

Examples
--------
>>> from foxtrot_core.bitlearn import preprocess_file  # doctest: +SKIP
>>> dst = preprocess_file(Path("raw.json"), tag="train")  # doctest: +SKIP
"""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version as _pkg_version
import sys as _sys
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
_sys.modules.setdefault("bitlearn", _sys.modules[__name__])

_LAZY_ATTRS: Dict[str, Tuple[str, str]] = {
    "preprocess_file": ("foxtrot_core.bitlearn.core.preprocess", "preprocess_file"),
    "train_episode": ("foxtrot_core.bitlearn.core.train", "train_episode"),
    "train_sweep": ("foxtrot_core.bitlearn.core.train", "train_sweep"),
    "evaluate_episode": ("foxtrot_core.bitlearn.core.evaluate", "evaluate_episode"),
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
    "preprocess_file",
    "train_episode",
    "train_sweep",
    "evaluate_episode",
]
