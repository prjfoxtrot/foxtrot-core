"""
foxtrot_core.bitlearn.ui.panels.preprocess.fs
=============================================

Filesystem discovery helpers for the **Preprocess** panel.

This module provides:
- ``raw_options`` — return a sorted list of ``data/raw/*`` paths as strings
  (ready to feed into an ipywidgets ``Dropdown``).

Notes
-----
- Delegates discovery to ``bitlearn.core.utils.file_io.iter_raw_files``.
- Contains no UI state and performs no I/O side effects at import time.

Public API
----------
- raw_options() -> list[str]

Examples
--------
>>> # doctest: +SKIP
>>> from foxtrot_core.bitlearn.ui.panels.preprocess.fs import raw_options
>>> raw_options()[:2]
['data/raw/sample1.json', 'data/raw/sample2.json']
"""
from __future__ import annotations

from bitlearn.core.utils.file_io import iter_raw_files

__all__ = ["raw_options"]


def raw_options() -> list[str]:
    """
    List available raw dataset files under ``data/raw`` as strings.

    Returns
    -------
    list[str]
        Sorted string paths suitable for widget option lists.
    """
    return sorted(str(p) for p in iter_raw_files())
