"""
foxtrot_core.bitlearn.ui.panels.config.components
=================================================

Composable, side-effect-free ipywidgets for the **Config** panel.

This module provides:
- ``LabelEditor`` — lightweight container for the dynamic labels editor.
- ``build_dataset_card`` — card with *Experiment title* + *Feature dim*.
- ``build_labels_card`` — dynamic rows for label name/bit-width pairs.
- ``build_cards_row`` — helper to place two cards side by side.

Notes
-----
- Widgets are constructed without performing any disk I/O.
- Imports from the UI kit are resilient to both the old and new package paths.

Public API
----------
- LabelEditor
- build_dataset_card(name_default, dim_default)
- build_labels_card(initial)
- build_cards_row(left, right)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterator, List, Sequence, Tuple

import ipywidgets as w

# Be resilient to either import style
try:  # old path
    from bitlearn.ui.widgets.ui_kit import card, hfill, row
except Exception:  # pragma: no cover - fallback to new path
    from foxtrot_core.bitlearn.ui.widgets.ui_kit import card, hfill, row  # type: ignore

__all__ = ["LabelEditor", "build_dataset_card", "build_labels_card", "build_cards_row"]


@dataclass
class LabelEditor:
    """
    Lightweight facade for a dynamic labels editor.

    Attributes
    ----------
    widget
        Root container to display (card with rows + Add button).
    rows
        Internal list of per-label rows (``w.HBox`` items).
    get_labels
        Callable returning a mapping ``{name: bits}`` (blank names omitted).
    add_row
        Callable that appends an empty name/bits row to the editor.
    """

    widget: w.VBox
    rows: List[w.HBox]
    get_labels: Callable[[], Dict[str, int]]
    add_row: Callable[[], None]


def _make_label_row(
    name: str = "",
    bits: int = 1,
    *,
    on_remove: Callable[[w.HBox], None],
) -> w.HBox:
    """Build one editable label row with name/bits and a delete button."""
    # Inputs (name:bits ~ 2:1)
    name_in = w.Text(value=name, description="name")
    bits_in = w.IntText(
        value=int(bits), description="bits", style={"description_width": "36px"}
    )

    # Fixed-width delete button
    rm_btn = w.Button(icon="trash", tooltip="Delete row")
    rm_btn.layout.width = "34px"

    inputs = hfill([name_in, bits_in], ratios=[2, 1])
    wrapper = w.HBox(
        [inputs, rm_btn],
        layout=w.Layout(width="100%", align_items="center", gap="6px"),
    )

    # Attach direct references to avoid descendant walks later (perf/readability)
    setattr(wrapper, "_bitlearn_name_in", name_in)
    setattr(wrapper, "_bitlearn_bits_in", bits_in)

    def _remove_me(*_):
        on_remove(wrapper)

    rm_btn.on_click(_remove_me)
    return wrapper


def _walk_descendants(root: w.Widget) -> Iterator[w.Widget]:
    """Yield *root* and all descendant widgets (depth-first)."""
    yield root
    children = getattr(root, "children", None)
    if not children:
        return
    for ch in children:
        yield from _walk_descendants(ch)


def build_labels_card(initial: Sequence[Tuple[str, int]]) -> LabelEditor:
    """
    Create the **Labels** editor card with dynamic rows and an **Add** button.

    Parameters
    ----------
    initial
        Sequence of ``(name, bits)`` pairs used to pre-populate the editor.
        When empty, a single blank row is shown.

    Returns
    -------
    LabelEditor
        Container with the assembled card and helpers.
    """
    rows: List[w.HBox] = []

    def _remove(row: w.HBox) -> None:
        rows.remove(row)
        rows_box.children = tuple(rows)  # traitlets prefers tuples

    # Populate
    if initial:
        rows.extend(_make_label_row(n, b, on_remove=_remove) for n, b in initial)
    else:
        rows.append(_make_label_row(on_remove=_remove))

    rows_box = w.VBox(rows)

    add_btn = w.Button(icon="plus", description="Add label", button_style="info")

    def _add(_: w.Button | None = None) -> None:
        rows.append(_make_label_row(on_remove=_remove))
        rows_box.children = tuple(rows)

    add_btn.on_click(_add)

    def _get_labels() -> Dict[str, int]:
        """
        Extract a ``{name: bits}`` mapping from current rows.

        Prefers the direct widget references attached by ``_make_label_row``.
        Falls back to a descendant walk for robustness.
        """
        out: Dict[str, int] = {}
        for r in rows:
            # Fast-path via attributes
            name_w: w.Text | None = getattr(r, "_bitlearn_name_in", None)
            bits_w: w.IntText | None = getattr(r, "_bitlearn_bits_in", None)

            # Robust fallback (in case rows were externally modified)
            if name_w is None or bits_w is None:
                for node in _walk_descendants(r):
                    if name_w is None and isinstance(node, w.Text):
                        name_w = node
                    elif bits_w is None and isinstance(node, w.IntText):
                        bits_w = node
                    if name_w and bits_w:
                        break

            name = (name_w.value if name_w else "").strip()
            if name:
                out[name] = int(bits_w.value if bits_w else 1)
        return out

    body = w.VBox([rows_box, add_btn])
    return LabelEditor(
        widget=card("Labels", [body]), rows=rows, get_labels=_get_labels, add_row=_add
    )


def build_dataset_card(
    name_default: str, dim_default: int
) -> tuple[w.VBox, w.Text, w.IntText]:
    """
    Create the **Dataset** card containing *Experiment title* and *Feature dim*.

    Parameters
    ----------
    name_default
        Initial value for the experiment title field.
    dim_default
        Initial value for the feature-dimension field.

    Returns
    -------
    (card_box, title_input, dim_input)
        The card to display and the two input widgets for external access.
    """
    title_in = w.Text(
        value=name_default,
        description="Experiment title",
        description_tooltip="Human-friendly name used in folder names",
        style={"description_width": "130px"},
    )
    dim_in = w.IntText(
        value=int(dim_default),
        description="Feature dim",
        description_tooltip="Input vector width",
        style={"description_width": "130px"},
    )
    # Small right padding so inputs don't touch the frame when resized.
    body = w.VBox([title_in, dim_in], layout={"padding": "0 8px 0 0"})
    return card("Dataset", [body]), title_in, dim_in


def build_cards_row(left: w.Widget, right: w.Widget) -> w.Widget:
    """Place two cards side by side with equal height and resizable width."""
    return row([left, right])
