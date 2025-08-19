"""
foxtrot_core.bitlearn.ui.widgets.ui_kit
=======================================

Reusable UI toolkit for BitLearn Jupyter panels.

This module provides:
- ``ui_style`` — inject a shared `<style>` block for BitLearn widgets.
- ``header`` — render a compact H3 header.
- ``card`` — create a resizable, equal-height card container.
- ``row`` — lay out cards in a responsive row.
- ``hfill`` — place widgets in a single row that proportionally fills width.
- ``Breadcrumb`` — tiny text-style breadcrumb control.

Notes
-----
- Built on ``ipywidgets``; no heavy ML dependencies.
- CSS supports classic/JupyterLab stacks (p-/lm-/jp- prefixed containers).

Public API
----------
- ui_style() -> ipywidgets.HTML
- header(text: str) -> ipywidgets.HTML
- card(title: str, items: Sequence[ip ywidgets.Widget]) -> ipywidgets.VBox
- row(children: Sequence[ip ywidgets.Widget]) -> ipywidgets.Box
- hfill(children: Sequence[ip ywidgets.Widget], ratios=None, gap=8) -> ipywidgets.HBox
- class Breadcrumb
"""
from __future__ import annotations

from typing import Callable, Iterable, List, Sequence, Tuple

import ipywidgets as w

__all__ = ["ui_style", "header", "card", "row", "hfill", "Breadcrumb"]

CARD_WIDTH_PX: int = 520  # roomy default when a row has a single card
MIN_CARD_WIDTH_PX: int = 260  # minimum so resize handles remain usable


def ui_style() -> w.HTML:
    """
    Return the shared `<style>` block for BitLearn widgets.

    The CSS:
    - Creates responsive rows (``.bl-row``) and resizable cards (``.bl-card``).
    - Styles common form widgets to expand to the card width.
    - Turns a Tab's **content area** into a rounded, resizable card (``.bl-tab-card``).

    Returns
    -------
    ipywidgets.HTML
        HTML widget with an embedded `<style>` tag.
    """
    return w.HTML(
        f"""
        <style>
        .bl-wrap {{ overflow-x: hidden !important; }}

        /* Breadcrumb: small, light, text-style buttons */
        .bl-crumb .widget-button {{
          background: none !important;
          border: none !important;
          padding: 0 !important;
          margin: 0 !important;
          color: #6b6b6b !important;
          font-size: 12px !important;
          cursor: pointer !important;
        }}
        .bl-crumb .sep {{ color: #9aa0a6; font-size: 12px; margin: 0 6px; }}

        .bl-row {{
          display: flex;
          flex-wrap: wrap;
          gap: 12px;
          justify-content: flex-start;
          align-items: stretch;
          width: 100%;
          box-sizing: border-box;
        }}

        /* RESIZABLE, NON-GROWING CARDS (dragging works reliably) */
        .bl-card {{
          border: 1px solid var(--jp-border-color2, #ddd);
          border-radius: 6px;
          padding: 10px 12px;
          box-sizing: border-box;

          display: flex;
          flex-direction: column;
          align-self: stretch;

          /* key change: don't flex-grow; let width control size (supports dragging) */
          flex: 0 1 auto;
          width: calc(50% - 6px);        /* two cards: share the row by default */
          min-width: {MIN_CARD_WIDTH_PX}px;
          max-width: 100%;

          resize: horizontal;            /* drag to resize */
          overflow-x: clip !important;   /* hide bars, preserve resize */
          overflow-y: hidden !important;
        }}

        /* one card in the row? start at a nice width instead of 50% */
        .bl-row > .bl-card:only-child {{
          width: {CARD_WIDTH_PX}px;
        }}

        .bl-card .jupyter-widgets-view,
        .bl-card .widget-vbox,
        .bl-card .widget-hbox {{ overflow: hidden !important; max-width: 100% !important; }}

        .bl-card::-webkit-scrollbar {{ width:0 !important; height:0 !important; display:none !important; }}
        .bl-card .bl-card-title {{ margin:0 0 6px 0; font-weight:600; font-size:14px; }}
        .bl-card > .widget-vbox:last-child {{ flex: 1 1 auto; }}
        .bl-card .widget-button {{
          width:100%; margin-bottom:6px; white-space:nowrap !important;
          text-align:left !important; overflow:hidden !important; text-overflow:ellipsis !important;
        }}

        /* NEW: inside cards, common form widgets span full width */
        .bl-card .widget-text,
        .bl-card .widget-dropdown,
        .bl-card .widget-combobox,
        .bl-card .widget-boundedinttext,
        .bl-card .widget-inttext,
        .bl-card .widget-floattext,
        .bl-card .widget-textarea,
        .bl-card .widget-select,
        .bl-card .widget-selectmultiple,
        .bl-card .widget-fileupload,
        .bl-card .widget-colorpicker {{
          width: 100% !important;
          box-sizing: border-box !important;
          min-width: 0 !important;  /* allow shrinking in flex rows */
        }}

        /* ── Tab-as-card: make the Tab body itself a rounded, resizable card ── */
        .bl-tab-card .widget-tab {{ overflow: visible !important; }}

        /* ipywidgets under classic (phosphor) */
        .bl-tab-card .widget-tab > .p-StackedPanel,
        /* ipywidgets under JupyterLab (lumino) */
        .bl-tab-card .widget-tab > .lm-StackedPanel,
        /* Some builds render role=tabpanel directly */
        .bl-tab-card .widget-tab [role="tabpanel"] {{
          border: 1px solid var(--jp-border-color2, #ddd);
          border-radius: 6px;
          padding: 10px 12px;
          box-sizing: border-box;
          display: inline-block;
          width: 720px;
          min-width: {MIN_CARD_WIDTH_PX}px;
          max-width: 100%;
          resize: horizontal;
          overflow-x: clip !important;
          overflow-y: hidden !important;
        }}
        .bl-tab-card .widget-tab [role="tabpanel"] .jupyter-widgets-view,
        .bl-tab-card .widget-tab [role="tabpanel"] .widget-vbox,
        .bl-tab-card .widget-tab [role="tabpanel"] .widget-hbox {{
          overflow: hidden !important;
          max-width: 100% !important;
        }}
        .bl-tab-card .widget-tab > .p-StackedPanel::-webkit-scrollbar,
        .bl-tab-card .widget-tab > .lm-StackedPanel::-webkit-scrollbar,
        .bl-tab-card .widget-tab [role="tabpanel"]::-webkit-scrollbar {{
          width:0 !important; height:0 !important; display:none !important;
        }}
        </style>
        """
    )


def header(text: str) -> w.HTML:
    """
    Return a consistent H3 header with a tight top margin.

    Parameters
    ----------
    text
        Header text.

    Returns
    -------
    ipywidgets.HTML
        HTML widget rendering the header.
    """
    return w.HTML(f"<h3 style='margin-top:0'>{text}</h3>")


def card(title: str, items: Sequence[w.Widget]) -> w.VBox:
    """
    Create a resizable, equal-height card with a title and children.

    Parameters
    ----------
    title
        Card title shown in a compact header area.
    items
        Child widgets rendered inside the card body.

    Returns
    -------
    ipywidgets.VBox
        Card container with BitLearn styling applied.
    """
    title_html = w.HTML(f"<div class='bl-card-title'>{title}</div>")
    content_box = w.VBox(list(items))
    card_box = w.VBox([title_html, content_box])
    card_box.add_class("bl-card")
    return card_box


def row(children: Sequence[w.Widget]) -> w.Box:
    """
    Create a row that aligns cards and equalizes height.

    Parameters
    ----------
    children
        Card widgets to place in a responsive row.

    Returns
    -------
    ipywidgets.Box
        Row container with appropriate CSS class.
    """
    row_box = w.Box(list(children))
    row_box.add_class("bl-row")
    return row_box


def hfill(
    children: Sequence[w.Widget], ratios: Sequence[int] | None = None, gap: int = 8
) -> w.HBox:
    """
    Lay out widgets in a single row that expands to full width.

    Each child grows to fill available space. When ``ratios`` is provided,
    it acts like flex-grow weights (e.g., ``[2, 1, 1]``).

    Parameters
    ----------
    children
        Widgets to place in a horizontal row.
    ratios
        Optional per-child growth weights. Defaults to equal weights.
    gap
        Horizontal gap between children, in pixels.

    Returns
    -------
    ipywidgets.HBox
        Horizontal container with flexible children.
    """
    box = w.HBox(list(children))
    box.layout = w.Layout(
        display="flex", width="100%", align_items="stretch", gap=f"{gap}px"
    )

    n = len(children)
    if n == 0:
        return box

    if ratios is None:
        ratios = [1] * n

    for child, grow in zip(children, ratios):
        # Allow shrinking, share space evenly, avoid intrinsic min-width clipping
        child.layout = child.layout or w.Layout()
        child.layout.flex = f"{int(grow)} 1 0%"
        child.layout.min_width = "0"
        child.layout.width = "auto"
    return box


class Breadcrumb:
    """
    Lightweight breadcrumb with text-style buttons.

    Parameters
    ----------
    on_clicks
        Optional iterable of ``(label, callback)`` pairs to initialize the trail.

    Notes
    -----
    The ``widget`` property exposes the root container for display.
    """

    def __init__(
        self, on_clicks: Iterable[Tuple[str, Callable[[], None]]] | None = None
    ):
        self._box = w.HBox()
        self._box.add_class("bl-crumb")
        if on_clicks:
            self.set(list(on_clicks))

    @property
    def widget(self) -> w.HBox:
        """Return the breadcrumb container widget."""
        return self._box

    def set(self, parts: List[Tuple[str, Callable[[], None]]]) -> None:
        """
        Replace the breadcrumb trail.

        Parameters
        ----------
        parts
            Sequence of ``(label, callback)`` pairs. Each label becomes a
            text-styled button; clicking invokes its callback.
        """
        out: List[w.Widget] = []
        for idx, (label, fn) in enumerate(parts):
            if idx > 0:
                out.append(w.HTML("<span class='sep'>/</span>"))

            btn = w.Button(description=label, layout=w.Layout(width="auto"))
            # Default arg captures the current fn, avoiding late-binding gotcha.
            btn.on_click(lambda _b, cb=fn: cb())
            out.append(btn)

        self._box.children = tuple(out)
