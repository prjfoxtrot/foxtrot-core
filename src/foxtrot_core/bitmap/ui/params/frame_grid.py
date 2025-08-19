"""foxtrot_core.bitmap.ui.params.frame_grid
===========================================

Widget + helper to build a sweep of ``frame_size`` values (and a mapping
pattern) for clustering runs.

The factory :func:`frame_grid` returns a 2‑tuple::

    ui, grid_maker = frame_grid()

``ui``
    Top‑level :class:`ipywidgets.Widget`. Keeping a reference alive is required
    for interactivity in Jupyter.
``grid_maker()``
    Zero‑argument callable → ``list[dict]`` where each dict has at least
    ``{"frame_size": int, "mapping": str}``.

During construction we keep a live copy of the last *frame_size* sweep in
:pydata:`LAST_FRAME_GRID` so that *runner* blocks may inject it automatically
when the grid lacks a ``frame_size`` key.
"""
from __future__ import annotations

from typing import Any, List, Tuple

import ipywidgets as w
from IPython.display import display

from .._types import GridMaker
from ...mapping import _MAPPERS  # registry of mapping names

__all__ = [
    "frame_grid",
    "LAST_FRAME_GRID",
]

# ─────────────────────────────────────────────────────────────────────────────
# Mutable cache – overwritten every time the grid is (re)built
# ─────────────────────────────────────────────────────────────────────────────
LAST_FRAME_GRID: List[int] = []  # populated by _build


# ----------------------------------------------------------------------------
# Public factory
# ----------------------------------------------------------------------------


def frame_grid() -> Tuple[w.Widget, GridMaker]:
    """Return ``(ui_widget, grid_callable)`` for sweeping *frame_size* values.

    The produced parameter grid has the shape::

        [{"frame_size": 334, "mapping": "row_major"}, ...]
    """

    # ── 1. Widgets ─────────────────────────────────────────────────────────
    start = w.IntText(334, description="Start L:")
    stop = w.IntText(334, description="Stop L:")
    step = w.IntText(1, description="Step:")

    mapping = w.Dropdown(
        options=sorted(_MAPPERS),  # noqa: WPS437 – explicit arg for clarity
        value="row_major",
        description="mapping",
    )

    build_btn = w.Button(description="Build grid", button_style="success")
    out = w.Output()

    grid: List[dict[str, Any]] = []

    # ── 2. Internal callbacks ──────────────────────────────────────────────
    def _build(_=None) -> None:  # noqa: D401 – callback signature fixed by ipywidgets
        """Populate *grid* and :pydata:`LAST_FRAME_GRID` then echo result."""
        try:
            s0, s1 = start.value, stop.value
            st = max(step.value, 1)
            frames = list(range(min(s0, s1), max(s0, s1) + 1, st))

            grid.clear()
            grid.extend({"frame_size": L, "mapping": mapping.value} for L in frames)

            LAST_FRAME_GRID.clear()
            LAST_FRAME_GRID.extend(frames)

            with out:
                out.clear_output()
                print("Sweeping frame sizes:", frames)
        except Exception as exc:  # pragma: no cover – best‑effort diagnostics
            with out:
                out.clear_output()
                print("⚠️", exc)

    build_btn.on_click(_build)
    _build()  # build once at construction

    # ── 3. Assemble UI ─────────────────────────────────────────────────────
    ui = w.VBox([w.HBox([start, stop, step, mapping]), build_btn, out])
    display(ui)

    return ui, (lambda: grid.copy())
