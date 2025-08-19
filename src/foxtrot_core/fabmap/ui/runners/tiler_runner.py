"""
foxtrot_core.fabmap.ui.runners.tiler_runner
==========================================

Interactive *template → area* tiling dashboard
----------------------------------------------
A polished **ipywidgets** interface that fully replaces the legacy
“Cell 4” notebook block.  It wraps the pure-Python
:class:`foxtrot_core.fabmap.algorithms.tiler.Tiler` and provides an
ergonomic, *run-all-friendly* workflow.

Public helpers
~~~~~~~~~~~~~~
* **`launch(df, frame_size_widget)`**
  Classic one-liner for **already-loaded** data::

      from foxtrot_core.fabmap.ui.runners.tiler_runner import launch
      launch(df, frame_size_w)

* **`tiler_runner(get_df, frame_size_widget)`**
  *Run-All* helper that spawns the UI immediately and activates it as
  soon as *get_df()* yields a :class:`pandas.DataFrame`.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import ipywidgets as wd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import clear_output, display

from ...algorithms.tiler import Tiler
from ..params.tiler_params import shift_pad_widgets
from ..sources.file_picker import json_uploader

__all__ = ["TilerRunner", "launch", "tiler_runner"]


# ────────────────────────── data-classes ────────────────────────────
@dataclass(slots=True)
class _PhaseState:
    """Current selection phase and picked point indices."""

    phase: str | None = None  # "template" | "area" | None
    template_pts: List[int] = field(default_factory=list)
    area_pts: List[int] = field(default_factory=list)

    def clear(self) -> None:
        self.template_pts.clear()
        self.area_pts.clear()
        self.phase = None


# ──────────────────────────── main UI ───────────────────────────────
class TilerRunner:  # pylint: disable=too-many-instance-attributes
    """
    Jupyter UI wrapper around :class:`foxtrot_core.fabmap.algorithms.tiler.Tiler`.

    Parameters
    ----------
    df
        Offsets DataFrame **or** ``None``.  When *None* the UI renders but
        stays disabled until :meth:`update_dataframe` is called by the lazy
        helper.
    frame_size_widget
        Shared :class:`ipywidgets.IntText` holding the lattice width.
    """

    # ───────── construction ──────────────────────────────────────────
    def __init__(self, df: Optional[pd.DataFrame], frame_size_widget: wd.IntText):
        self.df = df
        self._frame_w = frame_size_widget
        self._state = _PhaseState()

        self._tiler: Optional[Tiler] = (
            Tiler(df, frame_size_widget.value) if df is not None else None
        )

        # mpl cache
        self._fig: plt.Figure | None = None
        self._ax: plt.Axes | None = None
        self._rect: plt.Rectangle | None = None
        self._overlay: list[plt.Artist] = []
        self._drag_start: Tuple[float, float] | None = None

        # results
        self._boxes_result: List[List[int]] = []

        # lattice helpers (lazy init)
        self._frame_size = 0
        self._xs = self._ys = np.empty(0, int)
        self._gX = self._gY = np.empty(0, int)

        self._setup_arrays(df)
        self._build_widgets()
        self._frame_w.observe(self._on_frame_size_change, names="value")

    # ───────── geometry helpers ──────────────────────────────────────
    def _setup_arrays(self, df: Optional[pd.DataFrame]) -> None:
        if df is None:
            return
        self._gX = df.X.to_numpy(int)
        self._gY = df.Y.to_numpy(int)
        self._sync_frame()

    def _sync_frame(self) -> None:
        fs = max(1, int(self._frame_w.value))
        if fs == self._frame_size:
            return
        self._frame_size = fs
        self._xs = np.arange(fs)  # horizontal axis – always known

    def _on_frame_size_change(self, _=None) -> None:  # noqa: D401
        old = self._frame_size
        self._sync_frame()

        if self._tiler is not None:
            self._tiler.frame_size = self._frame_size  # keep algo in-sync

        # invalidate stale rectangles if lattice width changed
        if self._boxes_result and self._frame_size != old:
            self._boxes_result.clear()  # discard offsets
            for patch in list(self._ax.patches):
                if patch is not self._rect:
                    patch.remove()
            self._tile_out.clear_output()
            with self._tile_out:
                print("ℹ️  Frame-size changed – run *Tile Grid* again.")

    # ───────── public façade ─────────────────────────────────────────
    @classmethod
    def launch(cls, df: pd.DataFrame, frame_size_widget: wd.IntText) -> "TilerRunner":
        """Classic one-liner when the DataFrame is already available."""
        ui = cls(df, frame_size_widget)
        ui.display()
        return ui

    def display(self) -> None:
        display(self._toolbar, self._status, self._tile_out)
        if self.df is not None:
            self._init_figure()

    # Inject offsets later (used by lazy helper) ----------------------
    def update_dataframe(self, df: pd.DataFrame) -> None:
        """Attach a DataFrame after construction (lazy initialisation)."""
        if self.df is not None:
            return
        self.df = df
        self._setup_arrays(df)
        self._tiler = Tiler(df, self._frame_w.value)
        self._init_figure()
        with self._tile_out:
            clear_output()
            print("✓ offsets loaded – start Template / Area selection")

    # ───────── widget factory ────────────────────────────────────────
    def _build_widgets(self) -> None:  # noqa: C901
        # NB: use keyword *description=* for every widget label
        self._tbtn = wd.ToggleButton(
            description="Template", button_style="success", disabled=True
        )
        self._abtn = wd.ToggleButton(
            description="Area", button_style="info", disabled=True
        )
        self._clr = wd.Button(
            description="Clear Sel", button_style="danger", disabled=True
        )
        self._clr_grid = wd.Button(
            description="Clear Grid", button_style="warning", disabled=True
        )
        self._tile = wd.Button(
            description="Tile Grid", button_style="warning", disabled=True
        )
        self._expo = wd.Button(description="Export Boxes", disabled=True)
        self._load = wd.Button(
            description="Load Boxes", button_style="primary", disabled=True
        )
        self._mode = wd.Dropdown(
            options=["Click", "Drag"],
            value="Drag",
            description="Mode:",
            layout=wd.Layout(width="150px"),
            style={"description_width": "initial"},
            disabled=True,
        )

        self._toolbar = wd.HBox(
            [
                self._tbtn,
                self._abtn,
                self._clr,
                self._clr_grid,
                self._tile,
                self._expo,
                self._load,
                self._mode,
            ]
        )

        self._templ_lbl = wd.Label("template: 0 pts")
        self._area_lbl = wd.Label("area: 0 pts")
        self._status = wd.HBox([self._templ_lbl, self._area_lbl])
        self._tile_out = wd.Output()

        self._file_upl = json_uploader()

        # wiring
        self._tbtn.observe(self._on_toggle, names="value")
        self._abtn.observe(self._on_toggle, names="value")
        self._clr.on_click(self._on_clear_sel)
        self._clr_grid.on_click(self._on_clear_grid)
        self._mode.observe(self._on_mode_change, names="value")
        self._tile.on_click(self._on_tile)
        self._expo.on_click(self._on_export)
        self._load.on_click(self._on_load_clicked)
        self._file_upl.observe(self._on_file_uploaded, names="value")

    # ───────── figure initialiser ────────────────────────────────────
    def _init_figure(self) -> None:
        if self._fig is not None:
            return

        self._fig, self._ax = plt.subplots(figsize=(8, 7))
        self._ax.scatter(self._gX, self._gY, s=2, c="lightgray")
        self._ax.set_xlabel("X")
        self._ax.set_ylabel("Y")
        self._ax.invert_yaxis()
        self._ax.grid(lw=0.3, ls="--", alpha=0.4)
        self._ax.set_title("No selection active")

        self._rect = plt.Rectangle(
            (0, 0), 0, 0, fill=False, ec="lime", lw=1, visible=False
        )
        self._ax.add_patch(self._rect)

        self._fig.canvas.mpl_connect("button_press_event", self._on_press)
        self._fig.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self._fig.canvas.mpl_connect("button_release_event", self._on_release)

        with self._tile_out:
            clear_output()
            display(self._fig)

        # enable controls
        for w in (
            self._tbtn,
            self._abtn,
            self._clr,
            self._clr_grid,
            self._tile,
            self._expo,
            self._load,
        ):
            w.disabled = False
        self._mode.disabled = False

    # ───────── selection helpers & mpl callbacks ─────────────────────
    def _indices_in_rect(self, x0, y0, x1, y1) -> np.ndarray:
        return np.where(
            (self._gX >= min(x0, x1))
            & (self._gX <= max(x0, x1))
            & (self._gY >= min(y0, y1))
            & (self._gY <= max(y0, y1))
        )[0]

    def _pick_point(self, x, y) -> None:
        idx = ((self._gX - x) ** 2 + (self._gY - y) ** 2).argmin()
        tgt, lbl = (
            (self._state.template_pts, self._templ_lbl)
            if self._state.phase == "template"
            else (self._state.area_pts, self._area_lbl)
        )
        if idx in tgt:
            tgt.remove(idx)
        else:
            tgt.append(idx)
        lbl.value = f"{self._state.phase}: {len(tgt)} pts"
        self._redraw_overlays()

    # mpl events -------------------------------------------------------
    def _on_press(self, ev) -> None:  # noqa: D401
        if self._state.phase not in ("template", "area") or ev.inaxes != self._ax:
            return

        if self._mode.value == "Drag" and None not in (ev.xdata, ev.ydata):
            self._drag_start = (ev.xdata, ev.ydata)
            self._rect.set_xy(self._drag_start)
            self._rect.set_visible(True)
            target_lbl = (
                self._templ_lbl if self._state.phase == "template" else self._area_lbl
            )
            target_lbl.value = f"{self._state.phase}: 0 pts"
        elif self._mode.value == "Click":
            self._pick_point(ev.xdata, ev.ydata)

    def _on_motion(self, ev) -> None:  # noqa: D401
        if (
            self._drag_start
            and self._mode.value == "Drag"
            and ev.inaxes == self._ax
            and None not in (ev.xdata, ev.ydata)
        ):
            x0, y0 = self._drag_start
            self._rect.set_width(ev.xdata - x0)
            self._rect.set_height(ev.ydata - y0)
            cnt = self._indices_in_rect(x0, y0, ev.xdata, ev.ydata).size
            target_lbl = (
                self._templ_lbl if self._state.phase == "template" else self._area_lbl
            )
            target_lbl.value = f"{self._state.phase}: {cnt} pts"
            self._fig.canvas.draw_idle()

    def _on_release(self, ev) -> None:  # noqa: D401
        if self._drag_start and self._mode.value == "Drag":
            if None in (ev.xdata, ev.ydata):
                self._rect.set_visible(False)
                self._drag_start = None
                self._fig.canvas.draw_idle()
                return

            x0, y0 = self._drag_start
            self._drag_start = None
            self._rect.set_visible(False)
            sel = self._indices_in_rect(x0, y0, ev.xdata, ev.ydata)
            tgt, lbl = (
                (self._state.template_pts, self._templ_lbl)
                if self._state.phase == "template"
                else (self._state.area_pts, self._area_lbl)
            )
            tgt[:] = sel.tolist()
            lbl.value = f"{self._state.phase}: {len(tgt)} pts"
            self._redraw_overlays()

    # ───────── UI plumbing ───────────────────────────────────────────
    def _on_toggle(self, change) -> None:  # noqa: D401
        if self._fig is None:
            return

        if change["owner"] is self._tbtn and change["new"]:
            self._abtn.value = False
        if change["owner"] is self._abtn and change["new"]:
            self._tbtn.value = False

        self._state.phase = (
            "template" if self._tbtn.value else "area" if self._abtn.value else None
        )
        title = (
            "No selection active"
            if self._state.phase is None
            else f"{self._state.phase.capitalize()} – {self._mode.value}"
        )
        self._ax.set_title(title)
        self._fig.canvas.draw_idle()

    # button callbacks -------------------------------------------------
    def _on_clear_sel(self, _=None) -> None:
        """Clear *template* and *area* selections."""
        self._state.clear()
        self._templ_lbl.value = "template: 0 pts"
        self._area_lbl.value = "area: 0 pts"
        self._redraw_overlays()

    def _on_clear_grid(self, _=None) -> None:
        """Remove **all** orange rectangles and forget cached boxes."""
        self._boxes_result.clear()
        for patch in list(self._ax.patches):
            if patch is not self._rect:
                patch.remove()
        self._fig.canvas.draw_idle()
        with self._tile_out:
            clear_output()
            print("🧹  Grid cleared – ready for a fresh *Tile Grid* run")

    def _on_mode_change(self, change) -> None:  # noqa: D401
        if self._fig is None:
            return
        title = (
            f"{(self._state.phase or 'No selection active').capitalize()} – "
            f"{change['new']}"
        )
        self._ax.set_title(title)
        self._fig.canvas.draw_idle()

    # overlays ---------------------------------------------------------
    def _redraw_overlays(self) -> None:
        for handle in self._overlay:
            handle.remove()
        self._overlay.clear()

        if self._state.template_pts:
            self._overlay.append(
                self._ax.scatter(
                    self._gX[self._state.template_pts],
                    self._gY[self._state.template_pts],
                    c="red",
                    s=20,
                    zorder=3,
                )
            )
        if self._state.area_pts:
            self._overlay.append(
                self._ax.scatter(
                    self._gX[self._state.area_pts],
                    self._gY[self._state.area_pts],
                    c="lime",
                    s=20,
                    zorder=3,
                )
            )
        self._fig.canvas.draw_idle()

    # tiling -----------------------------------------------------------
    def _on_tile(self, _=None) -> None:
        with self._tile_out:
            clear_output()

        if not (self._state.template_pts and self._state.area_pts):
            with self._tile_out:
                print("⚠️ Select both template and area first")
            return

        self._tiler.template_pts = self._state.template_pts
        self._tiler.area_pts = self._state.area_pts

        try:
            self._tiler.compute()
        except RuntimeError as exc:  # noqa: BLE001
            with self._tile_out:
                print("❌", exc)
            return

        self._boxes_result = [offs.tolist() for offs in self._tiler.boxes]
        self._show_shift_pad_panel()
        with self._tile_out:
            print(f"✅ {len(self._boxes_result)} boxes – adjust with controls above")

    # shift / pad panel ------------------------------------------------
    def _show_shift_pad_panel(self) -> None:
        pads = shift_pad_widgets()
        ui = wd.VBox(
            [
                wd.HBox([pads["shift_r"], pads["shift_c"]]),
                wd.HBox(
                    [
                        pads["pad_u"],
                        pads["pad_d"],
                        pads["pad_l"],
                        pads["pad_r"],
                    ]
                ),
            ]
        )
        self._tile_out.clear_output()
        with self._tile_out:
            display(ui)

        def _redraw(_=None) -> None:
            self._draw_boxes(
                self._boxes_result,
                shift_r=pads["shift_r"].value,
                shift_c=pads["shift_c"].value,
                pad_u=pads["pad_u"].value,
                pad_d=pads["pad_d"].value,
                pad_l=pads["pad_l"].value,
                pad_r=pads["pad_r"].value,
            )

        for widget in pads.values():
            widget.observe(_redraw, names="value")
        _redraw()

    # rectangle drawer -------------------------------------------------
    def _draw_boxes(  # noqa: C901, PLR0913
        self,
        boxes: Sequence[Sequence[int]],
        *,
        shift_r: int = 0,
        shift_c: int = 0,
        pad_u: int = 0,
        pad_d: int = 0,
        pad_l: int = 0,
        pad_r: int = 0,
    ) -> None:
        """
        Redraw the orange rectangles.
        When the user loads a JSON file *before* any offsets were plotted
        we might not have a Y-axis yet – this function bootstraps it.
        """
        self._sync_frame()

        for patch in list(self._ax.patches):
            if patch is not self._rect:
                patch.remove()

        fs = self._frame_size
        if fs <= 0 or not boxes:
            self._fig.canvas.draw_idle()
            return

        # Bootstrap lattice height on first run
        if self._ys.size == 0:
            max_row = max(o // fs for b in boxes for o in b)
            self._ys = np.arange(max_row + 1)

        max_row = self._ys.size - 1

        # guard-rail – abort if any box would breach left/right limits
        for b in boxes:
            cols = np.fromiter((o % fs for o in b), int)
            if cols.min() < 0 or cols.max() >= fs:
                with self._tile_out:
                    clear_output(wait=True)
                    print(
                        "❌  Shift / pad pushed a box beyond grid bounds "
                        "– reduce the values."
                    )
                return

        # draw rectangles
        for b in boxes:
            rows = np.fromiter((o // fs for o in b), int)
            cols = np.fromiter((o % fs for o in b), int)
            r0, r1, c0, c1 = rows.min(), rows.max(), cols.min(), cols.max()

            r0 = r0 - pad_u - shift_r
            r1 = r1 + pad_d - shift_r
            c0 = c0 - pad_l + shift_c
            c1 = c1 + pad_r + shift_c

            if r1 > max_row:
                extra = r1 - max_row
                self._ys = np.r_[
                    self._ys, np.arange(self._ys[-1] + 1, self._ys[-1] + 1 + extra)
                ]
                max_row = r1

            # columns are fixed – silently skip rectangles that overflow
            if c0 < 0 or c1 >= fs:
                continue

            self._ax.add_patch(
                plt.Rectangle(
                    (self._xs[c0], self._ys[r1]),
                    self._xs[c1] - self._xs[c0],
                    self._ys[r0] - self._ys[r1],
                    fill=False,
                    ec="tab:orange",
                    lw=0.8,
                )
            )
        self._fig.canvas.draw_idle()

    # export / import --------------------------------------------------
    def _on_export(self, _=None) -> None:
        if not self._boxes_result:
            with self._tile_out:
                clear_output()
                print("Run *Tile Grid* first")
            return
        fname = f"boxes_{int(time.time())}.json"
        Path(fname).write_text(
            json.dumps(self._boxes_result, indent=2), encoding="utf-8"
        )
        with self._tile_out:
            clear_output()
            print(f"💾 Saved {len(self._boxes_result)} boxes → {fname}")

    def _on_load_clicked(self, _=None) -> None:
        with self._tile_out:
            clear_output()
            print("Pick exported *.json* ↓")
            display(self._file_upl)

    def _on_file_uploaded(self, _=None) -> None:
        data = self._file_upl.value
        if not data:
            return
        uploaded = next(iter(data.values())) if isinstance(data, dict) else data[0]
        buf = uploaded["content"]
        buf = buf if isinstance(buf, bytes) else buf.tobytes()
        self._boxes_result = [list(sub) for sub in json.loads(buf.decode())]
        self._show_shift_pad_panel()

        # reset upload widget (widgets-7 & widgets-8 compatible)
        try:
            self._file_upl.value.clear()  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            self._file_upl.value = ()
        self._file_upl._counter = 0  # pylint: disable=protected-access


# ───────── helper factories ──────────────────────────────────────────
launch = TilerRunner.launch


def _lazy_impl(get_df, fs_w):
    """
    Lazy-loader helper used by :func:`tiler_runner`.

    It spawns the UI immediately and injects the DataFrame as soon as
    *get_df()* returns a value.
    """
    runner = TilerRunner(df=get_df(), frame_size_widget=fs_w)
    runner.display()

    def _inject(_=None):
        df = get_df()
        if df is not None and runner.df is None:
            runner.update_dataframe(df)

    _inject()
    fs_w.observe(_inject, names="value")

    if hasattr(get_df, "__self__") and isinstance(get_df.__self__, wd.Widget):
        get_df.__self__.observe(_inject)  # type: ignore[arg-type]

    return runner, lambda: runner._boxes_result or None


def tiler_runner(get_df, frame_size_widget):
    """*Run-All*-friendly helper – returns ``(runner, boxes_getter)``."""
    return _lazy_impl(get_df, frame_size_widget)
