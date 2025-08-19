"""
foxtrot_core.bitlearn.ui.panels.preprocess.components
=====================================================

Composable widget builders for the **Preprocess** panel.

This module provides small, stateless UI helpers that return ipywidgets
containers. All state management, I/O, and callbacks are assembled in
``panel.py`` for a single source of truth.

This module provides:
- ``build_cards`` — two-card row: raw-file picker and options.

Notes
-----
- Widgets only; no side effects. Callbacks and persistence live in
  :mod:`foxtrot_core.bitlearn.ui.panels.preprocess.panel`.
- Import path is resilient to the top-level ``bitlearn`` alias.

Public API
----------
- build_cards(raw_picker, tag_input, n_input)

Examples
--------
>>> import ipywidgets as w  # doctest: +SKIP
>>> raw_dd = w.Dropdown(options=["data.raw"])  # doctest: +SKIP
>>> tag_in = w.Text(value="train")             # doctest: +SKIP
>>> n_in = w.IntText(value=0)                  # doctest: +SKIP
>>> ui = build_cards(raw_picker=raw_dd, tag_input=tag_in, n_input=n_in)  # doctest: +SKIP
"""
from __future__ import annotations

import ipywidgets as w

# Be resilient to either import style (top-level alias vs. package path)
try:  # pragma: no cover
    from bitlearn.ui.widgets.ui_kit import card, row, hfill  # old alias path
except Exception:  # pragma: no cover
    from foxtrot_core.bitlearn.ui.widgets.ui_kit import card, row, hfill  # package path

__all__ = ["build_cards"]


def build_cards(
    *,
    raw_picker: w.Dropdown,
    tag_input: w.Text,
    n_input: w.Widget,  # accept any widget (e.g., IntText or BoundedIntText)
) -> w.Widget:
    """
    Compose the two primary cards for the Preprocess panel.

    The *Run* and *Refresh* buttons are placed outside (bottom control bar)
    to avoid duplicated controls across cards.

    Parameters
    ----------
    raw_picker
        Dropdown listing discovered raw dataset files.
    tag_input
        Text input for the output tag (used in ``preprocessed_<tag>.npz``).
    n_input
        Numeric widget for sample cap (``0``/``None`` = all rows).

    Returns
    -------
    ipywidgets.Widget
        A row with two resizable cards: “Raw dataset” and “Options”.
    """
    raw_card = card("Raw dataset", [raw_picker])
    # Tag and Samples share space proportionally (1:1)
    opts_card = card("Options", [hfill([tag_input, n_input])])
    return row([raw_card, opts_card])
