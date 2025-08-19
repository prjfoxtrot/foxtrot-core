"""
foxtrot_core.bitmap.ui
======================

Centralised type definitions for the bitmap UI layer.

Centralised *TypedDict* and callable aliases used throughout the bitmap UI
layers. Housing these definitions in a single, tiny module avoids import‑order
cycles between widgets and the core library.

Types
-----
FeatureDict
    One feature‑file entry produced by **file_picker**: a short ``description``
    and a ``set`` of bit ``offsets``.
DataDict
    Composite dictionary returned by every **source** widget. Includes the full
    list of ``offsets``, a list of ``feature_files`` (``FeatureDict``
    instances), and a ``data_hash`` (SHA‑256 digest or empty string).
GridMaker
    Zero‑argument callable returning a parameter grid (``list[dict]``).
ResultsGetter
    Zero‑argument callable returning a :class:`pandas.DataFrame` of clustering
    results.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, TypedDict

import pandas as _pd

# ────────────────────────────────────────────────────────────────
# TypedDict structures
# ────────────────────────────────────────────────────────────────


class FeatureDict(TypedDict):
    """Single feature‑file entry produced by *file_picker*."""

    description: str
    offsets: set[int]


class DataDict(TypedDict):
    """Dictionary returned by every *source* widget."""

    offsets: List[int]
    feature_files: List[FeatureDict]
    data_hash: str


# ────────────────────────────────────────────────────────────────
# Callable aliases
# ────────────────────────────────────────────────────────────────
GridMaker = Callable[[], List[Dict[str, Any]]]
ResultsGetter = Callable[[], _pd.DataFrame]

__all__ = [
    "FeatureDict",
    "DataDict",
    "GridMaker",
    "ResultsGetter",
]
