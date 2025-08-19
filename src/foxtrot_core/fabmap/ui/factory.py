"""foxtrot_core.fabmap.ui.factory
================================

Widget‑factory helpers that give all Jupyter‑notebook runners (tiler, merge,
coords…) a uniform look‑and‑feel.

Why centralise these?
---------------------
* **Theme tweaks propagate instantly** – change a size or font in one place
  and the entire UI updates.
* **Less boilerplate** – runners stay focused on their core logic.
* **Unit‑testable** – factories can be imported in headless mode and their
  default values asserted.

Public helpers
~~~~~~~~~~~~~~
* File‑loader widgets – :func:`offsets_path_widget`,
  :func:`frame_size_widget`, :func:`action_button`
* Micro‑layout and labelled numeric fields – :func:`labelled_int`,
  :func:`hgroup`, :func:`vpanel`
"""
from __future__ import annotations

import ipywidgets as wd

__all__: tuple[str, ...] = (
    # elementary widgets
    "offsets_path_widget",
    "frame_size_widget",
    "action_button",
    # micro‑layout & numeric helpers
    "labelled_int",
    "hgroup",
    "vpanel",
)

# --------------------------------------------------------------------------- #
# Layout constants                                                             #
# --------------------------------------------------------------------------- #
_H_GAP_PX = "6px"
_V_GAP_PX = "4px"
_DEFAULT_OFFSETS_PATH = "offsets/EPF10K20RC208-3_FULL_LUTMASK.off"
_DEFAULT_FRAME_SIZE = 334


# --------------------------------------------------------------------------- #
# Tiny layout shorthands                                                       #
# --------------------------------------------------------------------------- #


def hgroup(*widgets: wd.Widget) -> wd.HBox:  # noqa: D401 – imperative verb is fine
    """Return a horizontal container with a small uniform gap."""
    return wd.HBox(list(widgets), layout=wd.Layout(gap=_H_GAP_PX))


def vpanel(*widgets: wd.Widget) -> wd.VBox:  # noqa: D401
    """Return a vertical container with a small uniform gap."""
    return wd.VBox(list(widgets), layout=wd.Layout(gap=_V_GAP_PX))


# --------------------------------------------------------------------------- #
# Generic labelled numeric field                                               #
# --------------------------------------------------------------------------- #


def labelled_int(
    description: str,
    *,
    value: int = 0,
    width_px: int = 210,
    disabled: bool = False,
) -> wd.IntText:
    """Return an :class:`ipywidgets.IntText` with a left‑aligned label.

    Parameters
    ----------
    description
        Label shown to the left of the numeric field.
    value
        Initial integer value.
    width_px
        Total widget width in *pixels* (default 210, mirroring the legacy
        notebook).
    disabled
        If *True*, render the field as read‑only.
    """
    return wd.IntText(
        value=value,
        description=description,
        disabled=disabled,
        style={"description_width": "initial"},
        layout=wd.Layout(width=f"{width_px}px"),
    )


# --------------------------------------------------------------------------- #
# Specific controls used by Cell 2 replacement                                 #
# --------------------------------------------------------------------------- #


def offsets_path_widget(
    default: str = _DEFAULT_OFFSETS_PATH,
) -> wd.Text:  # noqa: D401
    """Return a wide text box for entering the path to a ``*.off`` offsets file."""
    return wd.Text(
        value=default,
        description="Offsets File:",
        style={"description_width": "initial"},
        layout=wd.Layout(width="600px"),
        tooltip="Path to *.off* (one integer per line)",
    )


def frame_size_widget(
    default: int = _DEFAULT_FRAME_SIZE,
) -> wd.IntText:  # noqa: D401
    """Return a spin‑box for the lattice frame width (bits per row)."""
    return wd.IntText(
        value=default,
        description="Frame Size:",
        style={"description_width": "initial"},
        layout=wd.Layout(width="200px"),
        tooltip="Number of bits in a frame.",
    )


def action_button(
    label: str,
    *,
    style: str = "info",
    tooltip: str = "",
) -> wd.Button:  # noqa: D401
    """Return a coloured push‑button with sane defaults."""
    return wd.Button(
        description=label,
        button_style=style,
        tooltip=tooltip or label,
    )
