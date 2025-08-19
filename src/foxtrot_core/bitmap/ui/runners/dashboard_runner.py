"""
foxtrot_core.bitmap.ui.runners.dashboard_runner
==============================================

Public factory for the **bitmap.ui.runners.dashboard** widget.

Jupyter‑friendly dashboard that executes a clustering **parameter grid** in a
background :class:`concurrent.futures.ThreadPoolExecutor`, while streaming an
interactive progress‑bar and (optionally) live console logs.

Typical usage
-------------
>>> ui, get_results = dashboard_runner(data_dict, make_grid, workers=24)

Parameters
~~~~~~~~~~
* **data** – :class:`~foxtrot_core.bitmap.ui._types.DataDict` produced by
  *file_picker* (must contain the key ``offsets``).
* **grid_maker** – zero‑argument callable returning an *iterable* of parameter
  dictionaries.
* **workers** – max. parallel threads for the internal pool (default = 8).
* **live_logging** – if *True* (default) verbose per‑job messages are emitted
  to the widget; if *False* only the progress bar updates.

Returns
~~~~~~~
``ui``
    Top‑level :class:`ipywidgets.Widget`. Keep it alive to retain interactivity.
``get_results``
    Zero‑argument callable → ``pandas.DataFrame | None`` with the latest run’s
    metric table (or *None* if no run has completed).
"""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple

import time
import traceback

import ipywidgets as w
import pandas as pd
from IPython.display import display

from .._types import DataDict, GridMaker, ResultsGetter
from ..params.frame_grid import LAST_FRAME_GRID
from ..params.metric_selector import selected_metrics
from ...evaluation import evaluate_config
from ...features import calculate_features
from ...pipeline import ClusteringPipeline

__all__: list[str] = ["dashboard_runner"]

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _merge_frame_sizes(grid: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Ensure every config dict has an explicit ``frame_size`` key.

    If ``frame_size`` is absent from the first element we duplicate the grid
    across all values in :data:`LAST_FRAME_GRID` (falling back to ``[334]`` for
    historical reasons).
    """
    if not grid or "frame_size" in grid[0]:
        return grid

    frames = LAST_FRAME_GRID or [334]
    return [
        {**cfg, "frame_size": int(frame), "mapping": "row_major"}
        for cfg in grid
        for frame in frames
    ]


def _timestamp() -> str:
    """Return the current time formatted as ``[HH:MM:SS]``."""
    return time.strftime("[%H:%M:%S]")


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------


def dashboard_runner(  # noqa: C901 – large but logically cohesive
    data: DataDict,
    grid_maker: GridMaker,
    *,
    workers: int = 8,
    live_logging: bool = True,
) -> Tuple[w.Widget, ResultsGetter]:
    """Build, display **and return** the dashboard widget plus results getter."""

    # ---- 1. Widget controls ------------------------------------------------
    run_btn = w.Button(description="Run grid (dashboard)", button_style="info")

    keep_chk = w.Checkbox(
        value=False,
        description="Keep clustering data",
        indent=False,
        tooltip="Store the full clustered_df for every config (RAM heavy).",
    )
    save_chk = w.Checkbox(
        value=False,
        description="Save metrics",
        indent=False,
        tooltip="Write Parquet + CSV to ./metrics after run.",
    )

    crop_chk = w.Checkbox(value=True, description="Enable cropping", indent=False)
    crop_mode_dd = w.Dropdown(
        options=[("Limit by Y max", "ymax"), ("Limit by #points", "pts")],
        value="ymax",
        description="Crop by:",
    )

    auto_x_chk = w.Checkbox(value=True, description="X max = frame_size", indent=False)
    x_box = w.BoundedIntText(
        value=50, min=1, max=10_000_000, step=1, description="X max:"
    )
    y_box = w.BoundedIntText(
        value=50, min=1, max=10_000_000, step=1, description="Y max:"
    )
    pts_box = w.BoundedIntText(
        value=1_000, min=1, max=1_000_000_000, step=1, description="Max pts:"
    )

    progress_bar = w.IntProgress(value=0)
    progress_label = w.Label()

    console = w.Output(
        layout={
            "height": "240px",
            "overflow": "auto",
            "border": "1px solid silver",
            "display": "block" if live_logging else "none",
        }
    )

    # ---- 2. Internal state -------------------------------------------------
    df_store: Optional[pd.DataFrame] = None
    ui_lock = Lock()

    # ---- 3. Crop‑helper utilities -----------------------------------------
    def _compute_crop_cuts(frame_size: int) -> Tuple[int, int]:
        """Return (x_cut, y_cut) based on the current crop widget values."""
        x_cut = frame_size if auto_x_chk.value else x_box.value

        if crop_mode_dd.value == "ymax":
            return x_cut, y_box.value

        pts_target = max(1, pts_box.value)
        y_cut = max(0, (pts_target // (x_cut + 1)) - 1)
        return x_cut, y_cut

    def _sync_crop_widgets(*_ignored) -> None:  # noqa: D401
        crop_on = crop_chk.value
        mode = crop_mode_dd.value

        auto_x_chk.disabled = not crop_on
        x_box.disabled = (not crop_on) or auto_x_chk.value
        y_box.disabled = (not crop_on) or (mode != "ymax")
        pts_box.disabled = (not crop_on) or (mode != "pts")

    for widget in (crop_chk, auto_x_chk, crop_mode_dd):
        widget.observe(_sync_crop_widgets, names="value")
    _sync_crop_widgets()

    # ---- 4. Logging helper -------------------------------------------------
    def _log(message: str, *, force: bool = False) -> None:
        timestamped = f"{_timestamp()} {message}"
        if live_logging:
            with console:
                print(timestamped)
        elif force:
            print(timestamped)

    # ---- 5. Main *RUN* callback -------------------------------------------
    def _run(_btn=None) -> None:  # noqa: D401
        nonlocal df_store

        if live_logging:
            console.clear_output()

        # -- Sanity checks ---------------------------------------------------
        if not data.get("offsets"):
            _log("❌ No data loaded – run file_picker first.", force=True)
            return
        try:
            base_grid = grid_maker()
        except Exception:  # pragma: no cover – user‑supplied callable
            _log("💥 grid_maker() raised:\n" + traceback.format_exc(), force=True)
            return

        param_grid = _merge_frame_sizes(base_grid)
        if not param_grid:
            _log("❌ Parameter grid is empty – build one first.", force=True)
            return

        # -- Pre-warm imports to avoid first-use imports inside worker threads
        try:
            import importlib

            algos = {str(cfg.get("algorithm", "")).lower() for cfg in param_grid}
            for a in sorted(algos):
                if a:
                    importlib.import_module(f"foxtrot_core.bitmap.algorithms.{a}")
            import foxtrot_core.bitmap.metrics as _metrics  # noqa: F401
        except Exception:
            pass

        # -- Header ----------------------------------------------------------
        metrics_on = selected_metrics()
        progress_bar.max, progress_bar.value = len(param_grid), 0
        progress_label.value = f"0/{progress_bar.max}"

        crop_desc = (
            "OFF"
            if not crop_chk.value
            else (
                f"0–{'L' if auto_x_chk.value else x_box.value},0–{y_box.value}"
                if crop_mode_dd.value == "ymax"
                else f"pts≤{pts_box.value:,}"
            )
        )

        start_wall = time.time()
        _log(
            f"▶ {len(param_grid)} configs • {workers} threads • "
            f"metrics={metrics_on} • crop={crop_desc}",
            force=True,
        )

        # -- Worker functions ------------------------------------------------
        def _do_job(cfg: Dict[str, Any], frame_df: pd.DataFrame):
            if frame_df.empty:
                with ui_lock:
                    progress_bar.value += 1
                    progress_label.value = f"{progress_bar.value}/{progress_bar.max}"
                _log(f"·· L={cfg['frame_size']}: crop window empty – skipped")
                return {
                    "num_clusters": 0,
                    "elapsed_time": 0.0,
                    "error": "crop_box_empty",
                }

            t0 = time.perf_counter()
            x_cut, y_cut = _compute_crop_cuts(cfg["frame_size"])

            extra: Dict[str, Any] = {
                "enabled_metrics": metrics_on,
                "return_clustered_df": keep_chk.value,
                "n_jobs": 1,
            }
            if crop_chk.value:
                extra.update({"x_min": 0, "x_max": x_cut, "y_min": 0, "y_max": y_cut})

            try:
                result = evaluate_config(cfg | extra, frame_df)
            except Exception as exc:
                _log(f"✖ L={cfg['frame_size']} failed: {exc!r}", force=True)
                if live_logging:
                    with console:
                        traceback.print_exc()
                with ui_lock:
                    progress_bar.value += 1
                    progress_label.value = f"{progress_bar.value}/{progress_bar.max}"
                # Return a minimal row so the pipeline can keep going
                return {
                    "num_clusters": float("nan"),
                    "elapsed_time": 0.0,
                    "error": str(exc),
                }

            with ui_lock:
                progress_bar.value += 1
                progress_label.value = f"{progress_bar.value}/{progress_bar.max}"

            _log(
                f"✓ L={cfg['frame_size']}  {time.perf_counter() - t0:,.2f}s  "
                f"#clusters={result.get('num_clusters', 'NA')}"
            )
            return result

        def _build_features(frame_size: int) -> pd.DataFrame:
            """Return a feature dataframe for the given *frame_size*."""
            t0 = time.perf_counter()
            x_cut, y_cut = _compute_crop_cuts(frame_size)

            offsets = (
                [
                    o
                    for o in data["offsets"]
                    if (o % frame_size) <= x_cut and (o // frame_size) <= y_cut
                ]
                if crop_chk.value
                else data["offsets"]
            )
            if not offsets:
                _log(f"·· L={frame_size}: crop window empty – skipped")
                return pd.DataFrame(columns=["Offset", "X", "Y"])

            df = calculate_features(
                offsets, frame_size, feature_files_data=data.get("feature_files", [])
            )
            _log(
                f"·· L={frame_size}: {len(df):,d} rows in {time.perf_counter() - t0:,.2f}s"
            )
            return df

        # -- Run pipeline ----------------------------------------------------
        pipeline = ClusteringPipeline(
            param_grid, _build_features, _do_job, workers=workers
        )
        try:
            df_store = pipeline.run()
        except Exception as exc:  # pragma: no cover – safeguarding UI
            _log(f"💥 FATAL – pipeline aborted: {exc!r}", force=True)
            progress_bar.bar_style = "danger"
            return

        # -- Optional save ---------------------------------------------------
        if save_chk.value and df_store is not None and not df_store.empty:
            try:
                out_dir = Path("metrics")
                out_dir.mkdir(parents=True, exist_ok=True)
                ts = time.strftime("%Y%m%d_%H%M%S")
                pq_file = out_dir / f"metrics_{ts}.parquet"
                csv_file = out_dir / f"metrics_{ts}.csv"

                lite = df_store.drop(columns=["df", "clustered_df"], errors="ignore")
                lite.to_parquet(pq_file, index=False)
                lite.to_csv(csv_file, index=False)
                _log(f"💾 Saved Parquet → {pq_file.resolve()}", force=True)
                _log(f"💾 Saved CSV     → {csv_file.resolve()}", force=True)
            except Exception as exc:  # pragma: no cover – best‑effort save
                _log(f"⚠️  Saving failed: {exc}", force=True)

        progress_bar.bar_style = "success"
        wall = timedelta(seconds=int(time.time() - start_wall))
        _log(f"🎉 Finished all configurations. (wall‑clock {wall})", force=True)

    run_btn.on_click(_run)

    # ---- 6. Layout --------------------------------------------------------
    header = w.HBox([run_btn, keep_chk, save_chk, crop_chk, crop_mode_dd])
    crop_row = w.HBox([auto_x_chk, x_box, y_box, pts_box])
    prog_row = w.HBox([progress_bar, progress_label])
    dashboard = w.VBox([header, crop_row, prog_row, console])

    display(dashboard)
    return dashboard, (lambda: df_store)  # type: ignore[return-value]
