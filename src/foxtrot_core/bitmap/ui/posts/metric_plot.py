"""foxtrot_core.bitmap.ui.posts.metric_plot
===========================================

Interactive explorer for clustering‑quality **metric tables**.

The widget visualises metrics produced by a *foxtrot‑core* parameter sweep
("Last sweep") or loaded from an external Parquet file.  Optional extras
include:

* vertical red guideline at a *Target L* frame‑size;
* *Top‑20* ranking table for the selected metric;
* one‑click export of the current table to Parquet **and** CSV under
  ``./metrics``.

Typical usage
-------------
>>> ui = metric_plot(get_results)  # get_results() -> pd.DataFrame | None

Keep the returned *ui* widget alive to preserve interactivity.
"""
from __future__ import annotations

import datetime as dt
from io import BytesIO
from pathlib import Path
from typing import Callable, Optional

import ipywidgets as w
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

from ...plotting.metrics_plot import plot_clustering_metrics

# ---------------------------------------------------------------------------
# Optional dependency: ipyfilechooser ---------------------------------------
# ---------------------------------------------------------------------------
try:
    from ipyfilechooser import FileChooser  # type: ignore

    _HAS_FILECHOOSER = True
except ImportError:  # pragma: no cover – optional dependency absent
    _HAS_FILECHOOSER = False

# ---------------------------------------------------------------------------
# Public typing alias & re‑exports -----------------------------------------
# ---------------------------------------------------------------------------
ResultsGetter = Callable[[], Optional[pd.DataFrame]]

__all__: list[str] = ["metric_plot"]

# ---------------------------------------------------------------------------
# Helper utilities ----------------------------------------------------------
# ---------------------------------------------------------------------------


def _df_from_upload(upload: w.FileUpload) -> Optional[pd.DataFrame]:
    """Return a DataFrame parsed from an *ipywidgets.FileUpload* widget.

    Compatible with ipywidgets ≤7 (**dict**) and ≥8 (**list[dict]**).  Returns
    *None* if no file is present **or** the content cannot be parsed as Parquet.
    """
    if not upload.value:
        return None

    info = (
        next(iter(upload.value.values()))  # ipywidgets ≤7
        if isinstance(upload.value, dict)
        else upload.value[0]  # ipywidgets ≥8
    )
    content = info.get("content")
    if content is None:
        return None
    try:
        return pd.read_parquet(BytesIO(content))
    except Exception as exc:  # pragma: no cover – best‑effort parse
        print(f"🔴 Could not read uploaded parquet: {exc}")
        return None


def _draw_target_line(target_l: int | None) -> None:
    """Draw a vertical red dashed line at *target_l* in the current plot."""
    if target_l is None:
        return

    fig = plt.gcf()
    if not fig.axes:
        return

    ax = fig.axes[0]
    ax.axvline(
        target_l,
        color="red",
        linestyle="--",
        linewidth=1.2,
        label=f"Target L = {target_l}",
    )
    ax.legend()
    fig.canvas.draw_idle()


# ---------------------------------------------------------------------------
# Public factory ------------------------------------------------------------
# ---------------------------------------------------------------------------


def metric_plot(
    results_get: ResultsGetter,
) -> w.Widget:  # noqa: C901 – large but cohesive
    """Return the interactive metric‑plot widget.

    Parameters
    ----------
    results_get
        Zero‑argument callable returning the latest in‑memory metric table or
        *None* if no sweep has completed yet.
    """

    # ───── Source controls ────────────────────────────────────────────────
    src_toggle = w.ToggleButtons(
        options=[("Last sweep", "mem"), ("Parquet file", "pq")],
        value="mem",
        description="Source:",
    )

    if _HAS_FILECHOOSER:
        pq_picker: w.Widget = FileChooser(
            path=str(Path("metrics").resolve()),
            filter_pattern="*.parquet",
            title="Select Parquet file",
        )
    else:
        pq_upload = w.FileUpload(
            accept=".parquet", multiple=False, description="Upload…"
        )
        pq_path = w.Text(value="", description="Path:", layout=w.Layout(width="280px"))
        pq_picker = w.VBox([pq_upload, pq_path])

    pq_picker.layout.display = "none"

    def _toggle_source(change: dict) -> None:  # noqa: D401
        pq_picker.layout.display = "none" if change["new"] == "mem" else "block"

    src_toggle.observe(_toggle_source, names="value")

    # ───── Style & Target‑L controls ──────────────────────────────────────
    style_dd = w.Dropdown(
        options=[("IEEE (mono)", "IEEE"), ("Standard", "Standard")],
        value="IEEE",
        description="Style:",
    )

    tgt_chk = w.Checkbox(False, description="Target L:")
    tgt_val = w.IntText(
        0, description="L =", disabled=True, layout=w.Layout(width="160px")
    )

    def _toggle_target(change: dict) -> None:  # noqa: D401
        tgt_val.disabled = not change["new"]

    tgt_chk.observe(_toggle_target, names="value")

    # ───── Ranking & Save controls ────────────────────────────────────────
    show_top_chk = w.Checkbox(True, description="Show Top‑20 table")
    rank_dd = w.Dropdown(
        options=[("CSR Index", "csr_index")], value="csr_index", description="Rank by:"
    )
    save_chk = w.Checkbox(False, description="Save data to ./metrics")

    # ───── Plot button & output area ──────────────────────────────────────
    plot_btn = w.Button(description="Plot", button_style="success", icon="play")
    out_box = w.Output()

    # ───── Core callback --------------------------------------------------
    def _on_plot(_: w.Button) -> None:  # noqa: D401 – inner callback
        with out_box:
            out_box.clear_output()

            # ---- Acquire DataFrame -------------------------------------
            if src_toggle.value == "mem":
                df = results_get()
                if df is None or df.empty:
                    print("No results available from the last sweep.")
                    return
            else:  # Parquet source
                if _HAS_FILECHOOSER:
                    sel_path = getattr(pq_picker, "selected", None)
                    if not sel_path:
                        print("Please choose a Parquet file above.")
                        return
                    try:
                        df = pd.read_parquet(sel_path)  # type: ignore[arg-type]
                    except Exception as exc:  # pragma: no cover
                        print(f"🔴 Could not read parquet: {exc}")
                        return
                else:
                    df = _df_from_upload(pq_upload) if pq_upload.value else None
                    if df is None:
                        path = Path(pq_path.value).expanduser()
                        if not path.exists():
                            print(f"🔴 File not found: {path}")
                            return
                        try:
                            df = pd.read_parquet(path)
                        except Exception as exc:  # pragma: no cover
                            print(f"🔴 Could not read parquet: {exc}")
                            return

            # -------------------- Plot ----------------------------------
            target_l = int(tgt_val.value) if tgt_chk.value else None
            metric_col = rank_dd.value

            algo = str(df.get("algorithm", pd.Series(["?"])).iloc[0])
            plot_clustering_metrics(df, algorithm=algo, style=style_dd.value)
            _draw_target_line(target_l)

            # -------------------- Save ----------------------------------
            if save_chk.value:
                out_dir = Path("metrics")
                out_dir.mkdir(parents=True, exist_ok=True)
                stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
                pq_file = out_dir / f"metrics_{stamp}.parquet"
                csv_file = out_dir / f"metrics_{stamp}.csv"

                lite_df = df.drop(columns=["df", "clustered_df"], errors="ignore")
                lite_df.to_parquet(pq_file, index=False)
                lite_df.to_csv(csv_file, index=False)

                # pretty path printing: try relative to CWD
                try:
                    rel_pq = pq_file.relative_to(Path.cwd())
                    rel_csv = csv_file.relative_to(Path.cwd())
                except ValueError:
                    rel_pq, rel_csv = pq_file, csv_file
                print(f"💾 Saved Parquet → {rel_pq}\n💾 Saved CSV     → {rel_csv}")

            # ---------------- Top‑20 ranking ----------------------------
            if show_top_chk.value:
                if metric_col not in df.columns:
                    print(f"Metric '{metric_col}' not present – cannot rank.")
                    return
                top20 = (
                    df.sort_values(metric_col, ascending=True)
                    .head(20)
                    .reset_index(drop=True)
                )
                print(f"\nTop 20 (lowest {metric_col}):")
                display(top20)

    plot_btn.on_click(_on_plot)

    # ───── Layout ---------------------------------------------------------
    header_row = w.HBox([src_toggle, style_dd])
    control_row = w.HBox([tgt_chk, tgt_val, show_top_chk, rank_dd, save_chk, plot_btn])
    widget = w.VBox([header_row, pq_picker, control_row, out_box])

    display(widget)
    return widget
