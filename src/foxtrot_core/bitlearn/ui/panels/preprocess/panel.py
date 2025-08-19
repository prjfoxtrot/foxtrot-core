"""
foxtrot_core.bitlearn.ui.panels.preprocess.panel
================================================

Launch the **Preprocess** Jupyter panel for streaming raw datasets into
``preprocessed_<tag>.npz`` files.

This module composes:
- filesystem discovery utilities (``fs.py``)
- reusable view components (``components.py``)
- shared UI kit (``ui_kit.py``)
- the core writer ``bitlearn.core.preprocess.preprocess_file``

Notes
-----
- ``IntText`` is used (not ``BoundedIntText``) to avoid an implicit 100-row cap.
- A non-positive or missing sample count means “use all rows”.

Public API
----------
- ``launch_preprocess_panel(raw_file=None, tag='train', sample_n=None)``

Examples
--------
>>> from foxtrot_core.bitlearn.ui.panels.preprocess import launch_preprocess_panel  # doctest: +SKIP
>>> launch_preprocess_panel()  # doctest: +SKIP
"""
from __future__ import annotations

from pathlib import Path

import ipywidgets as w
from IPython.display import display

from bitlearn.core.preprocess import preprocess_file
from bitlearn.ui.widgets.ui_kit import header, ui_style
from . import fs
from .components import build_cards

__all__ = ["launch_preprocess_panel"]


def launch_preprocess_panel(
    *,
    raw_file: str | Path | None = None,
    tag: str = "train",
    sample_n: int | None = None,
) -> None:
    """
    Launch the modular pre-processing widget.

    Parameters
    ----------
    raw_file
        Optional path to preselect. If omitted, the first discovered file is used.
    tag
        Name used in the output file: ``preprocessed_<tag>.npz``.
    sample_n
        Optional cap on the number of rows. ``None`` or ``<= 0`` means all rows.
    """
    # Static chrome
    title = header("Preprocess Dataset")
    style = ui_style()

    # Widgets
    raw_dd = w.Dropdown(
        options=fs.raw_options(),
        description="Raw file",
        layout={"width": "99%", "margin": "0 4px 0 0"},
        style={"description_width": "initial"},
    )
    if raw_file:
        # Ensure the preselected value exists in the options set.
        val = str(raw_file)
        opts = tuple(raw_dd.options)
        if val not in opts:
            raw_dd.options = opts + (val,)
        raw_dd.value = val

    tag_in = w.Text(
        value=tag,
        description="Tag",
        layout={"width": "180px"},
        style={"description_width": "initial"},
    )

    # Unbounded: no silent cap at 100 like BoundedIntText
    n_in = w.IntText(
        value=sample_n or 0,
        description="Samples (0 = all)",
        layout={"width": "220px"},
        style={"description_width": "initial"},
    )

    refresh_btn = w.Button(description="Refresh", icon="refresh", button_style="info")
    run_btn = w.Button(description="Run", icon="play", button_style="success")
    out = w.Output(layout={"border": "1px solid #ddd", "padding": "6px"})

    # Layout: cards (Run button lives in the bottom control bar)
    cards_row = build_cards(raw_picker=raw_dd, tag_input=tag_in, n_input=n_in)

    # Actions
    def _refresh(_btn) -> None:
        current = raw_dd.value
        opts = fs.raw_options()
        raw_dd.options = opts
        if current in opts:
            raw_dd.value = current

    refresh_btn.on_click(_refresh)

    def _run(_btn) -> None:
        out.clear_output()
        try:
            n_val = int(n_in.value or 0)
            limit = None if n_val <= 0 else n_val

            dst = preprocess_file(
                Path(raw_dd.value),
                tag_in.value.strip() or "train",
                limit,
            )
            with out:
                print("✅ wrote", dst)
        except Exception as exc:  # pragma: no cover - UI path
            with out:
                print("❌", exc)

    run_btn.on_click(_run)

    # Final assembly
    controls = w.HBox([refresh_btn, run_btn])
    root = w.VBox(
        [title, style, cards_row, controls, out],
        layout={"align_items": "stretch"},
    )
    root.add_class("bl-wrap")
    display(root)
