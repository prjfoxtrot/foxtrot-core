"""
foxtrot_core.fabmap.algorithms.tiler
====================================

Vectorised two‑phase *template → area* tiler.

Pure NumPy helper that locates every non‑overlapping placement of a
selected *template* inside a larger *area* on a square lattice.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence

import numpy as np
import pandas as pd

from ..config import cfg
from ..exceptions import AnchorNotFoundError, SelectionError

NDArrayI = np.ndarray  # shorthand for int nd‑arrays


@dataclass(slots=True)
class Tiler:
    """Compute rectangle boxes that tile *template_pts* over *area_pts*."""

    df: pd.DataFrame
    frame_size: int = cfg.frame_size

    # selections – set by caller before :meth:`compute`
    template_pts: NDArrayI | Sequence[int] = field(
        default_factory=lambda: np.empty(0, dtype=int),
    )
    area_pts: NDArrayI | Sequence[int] = field(
        default_factory=lambda: np.empty(0, dtype=int),
    )

    # results – populated by :meth:`compute`
    boxes: List[NDArrayI] = field(init=False, default_factory=list, repr=False)

    # cached arrays (rows / cols per index)
    _gX: NDArrayI = field(init=False, repr=False)
    _gY: NDArrayI = field(init=False, repr=False)

    # ------------------------------------------------------------------ #
    # Lifecycle helpers                                                  #
    # ------------------------------------------------------------------ #
    def __post_init__(self) -> None:  # noqa: D401
        if not {"X", "Y"} <= set(self.df.columns):
            raise ValueError("df must contain integer 'X' and 'Y' columns")

        # Cheap 1‑D views for fast access
        self._gX = self.df["X"].to_numpy(dtype=int, copy=False)
        self._gY = self.df["Y"].to_numpy(dtype=int, copy=False)

    # ------------------------------------------------------------------ #
    # Public API                                                         #
    # ------------------------------------------------------------------ #
    def compute(self) -> None:  # noqa: D401
        """Populate :attr:`boxes` with rectangular offset lists."""
        if not (self.template_pts and self.area_pts):
            raise SelectionError(
                "template_pts and area_pts must be set before compute()"
            )

        tp = np.asarray(self.template_pts, dtype=int)
        ap = np.asarray(self.area_pts, dtype=int)

        # -- template footprint (normalised dr/dc from top‑left) --------
        dr = self._gY[tp] - self._gY[tp].min()
        dc = self._gX[tp] - self._gX[tp].min()
        h_pat, w_pat = dr.max() + 1, dc.max() + 1

        # -- area‑of‑interest bounding window ---------------------------
        r0, r1 = self._gY[ap].min(), self._gY[ap].max()
        c0, c1 = self._gX[ap].min(), self._gX[ap].max()
        rs = slice(max(r0 - h_pat + 1, 0), r1 + 1)
        cs = slice(max(c0 - w_pat + 1, 0), c1 + 1)

        mask = np.zeros((self._gY.max() + 1, self._gX.max() + 1), dtype=bool)
        mask[self._gY[ap], self._gX[ap]] = True

        # ------------------------------------------------------------------
        # Vectorised anchor discovery (robust slice cropping)
        # ------------------------------------------------------------------
        shifted = [
            mask[rs.start + drr : rs.stop + drr, cs.start + dcc : cs.stop + dcc]
            for drr, dcc in zip(dr, dc)
        ]

        # Align all slices to the *smallest* common shape
        min_rows = min(s.shape[0] for s in shifted)
        min_cols = min(s.shape[1] for s in shifted)
        shifted_uniform = [s[:min_rows, :min_cols] for s in shifted]

        anchor_mask = np.logical_and.reduce(shifted_uniform)
        cand_r, cand_c = np.where(anchor_mask)

        # Fallback exhaustive scan (extremely rare)
        if cand_r.size == 0:
            cand_r = np.arange(rs.start, rs.stop)
            cand_c = np.arange(cs.start, cs.stop)

        # ------------------------------------------------------------------
        # Greedy anchor selection (non‑overlapping)
        # ------------------------------------------------------------------
        used = np.zeros_like(mask)
        anchors: list[tuple[int, int]] = []
        for rr, cc in zip(cand_r + rs.start, cand_c + cs.start):
            cells_r, cells_c = rr + dr, cc + dc
            if used[cells_r, cells_c].any():
                continue
            anchors.append((rr, cc))
            used[cells_r, cells_c] = True

        if not anchors:
            raise AnchorNotFoundError("No valid anchors inside the selected area")

        # ------------------------------------------------------------------
        # Convert every anchor into an offset list (tight template box)
        # ------------------------------------------------------------------
        rows_idx = np.arange(h_pat)[:, None]
        cols_idx = np.arange(w_pat)[None, :]
        boxes: list[NDArrayI] = []

        for top, left in anchors:
            rows = top + rows_idx
            cols = left + cols_idx
            offs = (rows * self.frame_size + cols).ravel().astype(int)
            boxes.append(offs)

        self.boxes = boxes
