"""
foxtrot_core.fabmap.ui.params.tiler_params
==========================================

Widget factories specific to the *tiler_runner* dashboard.

This module exposes a single public helper:

* **shift_pad_widgets** – returns six :class:`ipywidgets.IntText` controls that
  control row/column shift and rectangle padding.

The widgets are created via :pyfunc:`foxtrot_core.fabmap.ui.factory.labelled_int`
to guarantee a consistent look‑and‑feel across all dashboards.
"""

from __future__ import annotations

# third‑party imports
import ipywidgets as wd

# local imports
from ..factory import labelled_int

__all__ = ["shift_pad_widgets"]


def shift_pad_widgets() -> dict[str, wd.IntText]:
    """Create the six *IntText* controls used by the template‑tiling UI.

    Returns
    -------
    dict[str, ipywidgets.IntText]
        Mapping with keys:

        * ``shift_r`` – vertical row shift (↓/↑)
        * ``shift_c`` – horizontal column shift (→/←)
        * ``pad_u`` – upper padding (↑ top)
        * ``pad_d`` – lower padding (↓ bottom)
        * ``pad_l`` – left padding (← left)
        * ``pad_r`` – right padding (→ right)
    """
    build = labelled_int  # local alias for brevity
    return {
        "shift_r": build("Shift ↓/↑ rows:"),
        "shift_c": build("Shift →/← cols:"),
        "pad_u": build("Pad ↑ top:"),
        "pad_d": build("Pad ↓ bottom:"),
        "pad_l": build("Pad ← left:"),
        "pad_r": build("Pad → right:"),
    }
