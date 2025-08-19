"""
foxtrot_core.fabmap.lattice.plot
================================

Stateless Matplotlib helpers for *fabmap* lattice visualisations.  The
module offers two entry‑points:

* :func:`plot_layout` – rich plot with lattice grid, labelled points and
  bounding rectangles.
* :func:`scatter_offsets` – lightweight scatter helper used by the Jupyter
  dashboards.

Both functions return a ready‑to‑use :class:`matplotlib.figure.Figure` so
callers decide whether to ``display(fig)`` inside a notebook or
``fig.savefig(...)`` in headless environments (CI, scripts, …).
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

# ``mplcursors`` is an *optional* dependency – fall back gracefully when it
# is not available (e.g. in CI containers).
try:
    import mplcursors  # type: ignore
except ImportError:  # pragma: no cover – optional runtime extra
    mplcursors = None  # type: ignore

from .geom import bbox

__all__ = [
    "Lattice",
    "plot_layout",
    "scatter_offsets",
]

# ---------------------------------------------------------------------------
# Lightweight lattice descriptor
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Lattice:
    """Geometry descriptor of a lattice grid.

    Parameters
    ----------
    xs
        1‑D *numpy* array mapping ``col → x`` (pixel) coordinates.
    ys
        1‑D *numpy* array mapping ``row → y`` (pixel) coordinates.
    frame_size
        Number of columns in the lattice – required to decode offsets.
    """

    xs: np.ndarray
    ys: np.ndarray
    frame_size: int


# ---------------------------------------------------------------------------
# High‑level layout visualisation
# ---------------------------------------------------------------------------


def plot_layout(
    lattice: Lattice,
    merged: Mapping[str, Sequence[int]],
    *,
    missing: Sequence[int] | None = None,
) -> plt.Figure:
    """Plot labelled offsets and rectangles on a lattice grid.

    Parameters
    ----------
    lattice
        Pre‑computed geometry lookup arrays plus frame width.
    merged
        Mapping ``label → offsets`` where each value is an *iterable* of
        integer offsets.
    missing
        Optional iterable of offsets *inside* any rectangle that are not
        present in *merged* (QA helper).

    Returns
    -------
    matplotlib.figure.Figure
        A fully initialised figure ready for rendering or saving.
    """
    xs, ys, fs = lattice.xs, lattice.ys, lattice.frame_size

    fig, ax = plt.subplots(figsize=(8, 7))

    # ── light background grid ────────────────────────────────────────
    gx, gy = np.meshgrid(xs, ys)
    ax.scatter(gx.ravel(), gy.ravel(), s=1, c="lightgray", alpha=0.25)

    # ── labelled points & bounding boxes ─────────────────────────────
    if merged:
        all_offs = np.fromiter(chain.from_iterable(merged.values()), dtype=int)
        ax.scatter(
            xs[all_offs % fs],
            ys[all_offs // fs],
            s=6,
            c="tab:blue",
            alpha=0.9,
        )

        for offs in merged.values():
            r0, r1, c0, c1 = bbox(offs, frame_size=fs)
            ax.add_patch(
                plt.Rectangle(
                    (xs[c0], ys[r1]),
                    xs[c1] - xs[c0],
                    ys[r0] - ys[r1],
                    fill=False,
                    ec="tab:orange",
                    lw=0.8,
                )
            )

    # ── missing offsets (red crosses) ────────────────────────────────
    if missing:
        miss_arr = np.fromiter(missing, dtype=int)
        ax.scatter(
            xs[miss_arr % fs],
            ys[miss_arr // fs],
            s=12,
            marker="x",
            c="tab:red",
            alpha=0.9,
        )

    # ── cosmetics ────────────────────────────────────────────────────
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.invert_yaxis()
    ax.grid(lw=0.3, ls="--", alpha=0.4)
    ax.set_title("Lattice layout")

    return fig


# ---------------------------------------------------------------------------
# Quick scatter helper (used by notebook Cell 2 replacement)
# ---------------------------------------------------------------------------


def scatter_offsets(
    df,  # pandas.DataFrame – kept un‑annotated to avoid heavy import‑time deps
    *,
    fig_size: tuple[int, int] = (10, 6),
    point_size: int = 10,
    interactive: bool = True,
) -> plt.Figure:
    """Fast scatter plot of raw offsets with optional hover tooltips.

    Parameters
    ----------
    df
        DataFrame with integer columns ``Offset``, ``X`` and ``Y``.
    fig_size
        ``(width, height)`` in inches forwarded to :func:`plt.subplots`.
    point_size
        Diameter of each scatter dot.
    interactive
        If *True* and :pypi:`mplcursors` is installed, hovering a point
        shows ``Offset / X / Y`` values.

    Returns
    -------
    matplotlib.figure.Figure
        The created figure object.
    """
    fig, ax = plt.subplots(figsize=fig_size)

    points = ax.scatter(
        df["X"],
        df["Y"],
        s=point_size,
        c="tab:blue",
        edgecolors="k",
        linewidths=0.5,
    )

    ax.set_title("Initial Distribution of Points")
    ax.set_xlabel("X coordinate")
    ax.set_ylabel("Y coordinate")
    ax.invert_yaxis()
    ax.grid(True, linestyle="--", linewidth=0.7)

    if interactive and mplcursors is not None:
        cursor = mplcursors.cursor(points, hover=True)

        @cursor.connect("add")  # noqa: ANN001 – external callback API
        def _on_add(sel):  # pylint: disable=unused‑argument
            row = df.iloc[sel.index]
            sel.annotation.set_text(
                f"Offset: {row.Offset}\nX: {row.X}\nY: {row.Y}",
            )
            sel.annotation.get_bbox_patch().set(facecolor="white", alpha=0.8)

    return fig
