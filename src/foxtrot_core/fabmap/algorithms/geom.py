"""
foxtrot_core.fabmap.algorithms.geom
===================================

Low-level, NumPy-only geometry helpers.

Public API
----------
bbox
    Compute the tight lattice bounding box around a sequence of offsets.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

__all__: list[str] = ["bbox"]


def bbox(
    offsets: Sequence[int] | np.ndarray,
    *,
    frame_size: int,
) -> tuple[int, int, int, int]:
    """Return the tight bounding box around *offsets*.

    Parameters
    ----------
    offsets
        Iterable of integer offsets (row × *frame_size* + col).
    frame_size
        Number of columns in the lattice; used to decode offsets.

    Returns
    -------
    tuple[int, int, int, int]
        ``(row_min, row_max, col_min, col_max)``

    Raises
    ------
    ValueError
        If *offsets* is empty.
    """
    arr = np.asarray(offsets, dtype=int)
    if arr.size == 0:
        raise ValueError("offset list is empty – cannot compute bbox")

    rows, cols = np.divmod(arr, frame_size)
    return int(rows.min()), int(rows.max()), int(cols.min()), int(cols.max())
