"""
foxtrot_core.bitlearn.core.utils
================================

Utility helpers used by BitLearn core.

Design
------
Exposes **lazy** re-exports to avoid importing optional dependencies
(`py7zr`, etc.) unless needed.

Public Re-exports
-----------------
iter_raw_files, iter_7z_entries, load_json, save_npz
"""
from __future__ import annotations

from typing import Dict, Tuple

_LAZY_ATTRS: Dict[str, Tuple[str, str]] = {
    "iter_raw_files": ("foxtrot_core.bitlearn.core.utils.file_io", "iter_raw_files"),
    "iter_7z_entries": ("foxtrot_core.bitlearn.core.utils.file_io", "iter_7z_entries"),
    "load_json": ("foxtrot_core.bitlearn.core.utils.file_io", "load_json"),
    "save_npz": ("foxtrot_core.bitlearn.core.utils.file_io", "save_npz"),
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
