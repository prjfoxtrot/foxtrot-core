"""
foxtrot_core.bitmap.plotting.styles
===================================

Centralised matplotlib style presets used by *foxtrot‑core* plotting helpers.

Functions
---------
set_plot_style(style="IEEE")
    Apply one of the predefined matplotlib presets and return a recommended
    figure size in inches.

Notes
-----
The **IEEE** preset forces *black‑only* lines by setting ``axes.prop_cycle`` to
just one colour, ensuring compliance with IEEE conference guidelines even when
callers forget to specify a colour.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from cycler import cycler
from typing import Literal

__all__ = ["set_plot_style"]

Preset = Literal["IEEE", "Standard"]

# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _ieee_rc_params() -> dict[str, object]:
    """Return the rcParams dict for the *IEEE* preset."""
    return {
        "font.size": 20,
        "font.family": "Times New Roman",
        "axes.labelsize": 20,
        "axes.titlesize": 10,
        "xtick.labelsize": 20,
        "ytick.labelsize": 20,
        "legend.fontsize": 20,
        # Force every line to be black – keeps multi‑series plots monochrome.
        "axes.prop_cycle": cycler("color", ["black"]),
    }


def _standard_rc_params() -> dict[str, object]:
    """Return the rcParams dict for the *Standard* preset."""
    return {
        "font.size": 12,
        "font.family": "sans-serif",
        "axes.labelsize": 12,
        "axes.titlesize": 14,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        # Restore matplotlib's default colour cycle.
        "axes.prop_cycle": cycler(
            "color",
            plt.rcParamsDefault["axes.prop_cycle"].by_key()["color"],
        ),
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def set_plot_style(style: Preset = "IEEE") -> tuple[int, int]:
    """Apply *matplotlib* style *style* and return a suggested ``figsize``.

    Parameters
    ----------
    style : {"IEEE", "Standard"}, default "IEEE"
        The style preset to activate.

    Returns
    -------
    (width, height) : tuple[int, int]
        Recommended figure size in inches for the chosen style.

    Examples
    --------
    >>> w, h = set_plot_style("IEEE")
    >>> plt.figure(figsize=(w, h))
    """

    style_upper = style.strip().upper()

    if style_upper == "IEEE":
        plt.rcParams.update(_ieee_rc_params())
        return 8, 6

    # Fallback to *Standard*
    plt.rcParams.update(_standard_rc_params())
    return 10, 6
