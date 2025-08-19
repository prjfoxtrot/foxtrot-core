"""foxtrot_core.bitmap.ui.params.metric_selector
================================================

metric_selector – interactive metric selector widget

Interactive widget for enabling/disabling evaluation metrics discovered in
:pydata:`foxtrot_core.bitmap.metrics._REGISTRY`.

API
---
``metric_selector()`` → ``(ui_widget, get_selected)``

* **ui_widget** – rendered *ipywidgets* hierarchy showing a check‑box for each
  registered metric. Displayed automatically via :func:`IPython.display.display`.
* **get_selected()** – zero‑argument callable returning a *list[str]* of metric
  names currently toggled **on**.

A module‑level helper :func:`selected_metrics` provides direct access to the
last known selection so that other UI blocks can query it without holding a
reference.
"""
from __future__ import annotations

from typing import List, Set, Tuple

import ipywidgets as w
from IPython.display import display

from ...metrics import _REGISTRY  # metric → callable registry

__all__ = ["metric_selector", "selected_metrics"]

# ---------------------------------------------------------------------------
# Internal state
# ---------------------------------------------------------------------------
_SELECTED: Set[str] = set(_REGISTRY)  # start with *all* metrics enabled


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def metric_selector() -> Tuple[w.Widget, callable[[], List[str]]]:  # noqa: D401
    """Return ``(ui_widget, get_selected)`` for metric toggling.

    The widget is displayed immediately on creation.
    """

    # --- build check‑boxes ------------------------------------------------
    checkboxes = [
        w.Checkbox(
            value=True,
            description=metric,
            indent=False,
            layout=w.Layout(width="180px"),
        )
        for metric in sorted(_REGISTRY)
    ]

    def _sync_state(_: object | None = None) -> None:  # noqa: D401
        _SELECTED.clear()
        _SELECTED.update(cb.description for cb in checkboxes if cb.value)

    # wire‑up observers
    for cb in checkboxes:
        cb.observe(_sync_state, "value")

    _sync_state()  # initialise selection

    ui_root = w.VBox([w.HTML("<b>Select metrics:</b>"), w.VBox(checkboxes)])
    display(ui_root)

    return ui_root, lambda: list(_SELECTED)


def selected_metrics() -> List[str]:  # noqa: D401
    """Return the list of metrics currently toggled **on**."""

    return list(_SELECTED)
