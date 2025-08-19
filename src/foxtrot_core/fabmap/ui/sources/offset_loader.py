"""
foxtrot_core.fabmap.ui.sources.offset_loader
===========================================

Interactive widget that loads a single ``*.off`` offsets file and converts it
into a tidy :class:`pandas.DataFrame`.

Typical usage
-------------
>>> ui, get_df, fs_w = offset_loader()   # widgets appear
>>> # click the **Load offsets** button …
>>> df = get_df()                        # DataFrame or *None*
"""
from __future__ import annotations

# std‑lib imports
from pathlib import Path
from typing import Optional, Protocol

# third‑party imports
import ipywidgets as wd
import pandas as pd
from IPython.display import clear_output, display

# local imports
from ...lattice.io import load_offsets
from ..factory import action_button, frame_size_widget, offsets_path_widget, vpanel

__all__ = ["offset_loader"]


class _Getter(Protocol):
    """Callable signature for the DataFrame getter."""

    def __call__(self) -> Optional[pd.DataFrame]:
        ...


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------


def offset_loader() -> tuple[wd.Widget, _Getter, wd.IntText]:
    """Return a *Load offsets* UI and helpers.

    Returns
    -------
    ui
        Top‑level *VBox* widget (already displayed).
    get_df
        Callable that returns the loaded DataFrame (or *None* if loading has
        not yet succeeded).
    frame_size_w
        The internal *IntText* holding the lattice width – hand it to
        ``tiler_runner``.
    """

    # ── widgets ------------------------------------------------------------
    path_w: wd.Text = offsets_path_widget()
    frame_size_w: wd.IntText = frame_size_widget()
    load_btn: wd.Button = action_button("Load offsets", style="success")
    output: wd.Output = wd.Output()

    _df: Optional[pd.DataFrame] = None  # cache captured by *get_df*

    # ── callbacks ----------------------------------------------------------
    def _load(_: Optional[object] = None) -> None:  # noqa: D401
        """Read the offsets file and update the cached DataFrame."""
        nonlocal _df
        with output:
            clear_output(wait=True)
            try:
                _df = load_offsets(path_w.value, frame_size=frame_size_w.value)
            except Exception as exc:  # noqa: BLE001
                print("⚠️", exc)
                _df = None
                return
            print(
                f"✓ loaded {_df.shape[0]:,} offsets from "
                f"‘{Path(path_w.value).name}’"
            )

        # Notify observers (e.g. *tiler_runner*) about potential frame‑size
        # changes by toggling the value briefly.
        frame_size_w.value += 1  # bump
        frame_size_w.value -= 1  # restore

    load_btn.on_click(_load)

    # ── assemble & display -------------------------------------------------
    ui = vpanel(path_w, frame_size_w, load_btn, output)
    display(ui)

    # helper ----------------------------------------------------------------
    def get_df() -> Optional[pd.DataFrame]:
        """Return the currently loaded DataFrame (or *None*)."""

        return _df

    return ui, get_df, frame_size_w
