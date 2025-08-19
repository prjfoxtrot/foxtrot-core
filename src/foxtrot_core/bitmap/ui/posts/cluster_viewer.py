"""
foxtrot_core.bitmap.ui.posts.cluster_viewer
===========================================

Interactive explorer for a clustering **results** table.

Each configuration appears as a row with a **Plot** button that renders the
corresponding labelled scatter plot underneath the list.

Typical usage
-------------
>>> ui, refresh = cluster_viewer(results_getter)  # results_getter -> pd.DataFrame | None
"""
from __future__ import annotations

from typing import Callable, List, Sequence, Tuple

import ipywidgets as w
import pandas as pd
from IPython.display import clear_output, display

from ...plotting.clusters_plot import plot_clusters
from .._types import ResultsGetter

__all__: List[str] = ["cluster_viewer"]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_HEAVY_COLS = {"clustered_df", "df", "elapsed_time"}
_METRIC_COLS = {
    "num_clusters",
    "wcss",
    "silhouette_score",
    "davies_bouldin_score",
    "calinski_harabasz_score",
    "csr_index",
}


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _varying_columns(df: pd.DataFrame) -> Sequence[str]:
    """Return names of *input* columns that vary across *df*."""
    return [
        col
        for col in df.columns
        if col not in _HEAVY_COLS and col not in _METRIC_COLS and df[col].nunique() > 1
    ]


def _build_label(row: pd.Series, varying: Sequence[str]) -> str:
    """Return a concise HTML label for *row*."""
    parts: list[str] = [f"<b>{row['algorithm']}</b>"]
    parts.extend(f"{c}={row[c]}" for c in varying)
    return " | ".join(parts)


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------


def cluster_viewer(
    results_getter: ResultsGetter,
) -> Tuple[w.Widget, Callable[[], None]]:
    """Return ``(ui, refresh)`` widgets for browsing clustering results.

    Parameters
    ----------
    results_getter
        Zero‑argument callable returning a ``pandas.DataFrame`` with one row per
        configuration. The DataFrame **must** contain a ``clustered_df`` column
        with the labelled points for each configuration.

    Notes
    -----
    Call the returned *refresh* function after a new grid run to repopulate the
    list.
    """
    # --- UI elements -------------------------------------------------------
    output = w.Output(layout={"border": "1px solid #ccc", "padding": "4px"})
    rows_box: w.VBox = w.VBox([])  # populated in _rebuild()

    style_dd = w.Dropdown(
        options=[("IEEE", "IEEE"), ("Standard", "Standard")],
        value="IEEE",
        description="Style:",
    )
    refresh_btn = w.Button(description="Refresh list", button_style="info")

    # --- Internal callbacks ------------------------------------------------
    def _plot(idx: int) -> None:
        with output:
            clear_output()
            df = results_getter()
            if df is None or df.empty:
                print("No results yet – run clustering first.")
                return

            row = df.iloc[idx]
            clusters = row.get("clustered_df")
            if clusters is None or clusters.empty:
                print(
                    "clustered_df missing for that configuration.\n"
                    "Run the grid with 'Keep clustering data' enabled."
                )
                return

            plot_clusters(row.to_dict(), style=style_dd.value)

    def _rebuild(*_ignored) -> None:  # noqa: D401
        df = results_getter()
        if df is None or df.empty:
            rows_box.children = [w.Label("No results yet – run clustering first.")]
            return

        # Require at least one non‑empty clustered_df -----------------------
        if "clustered_df" not in df.columns or df["clustered_df"].isna().all():
            rows_box.children = [
                w.HTML(
                    "⚠️ <i>No clustered data available.</i> "
                    "Re‑run the grid with <b>'Keep clustering data'</b> ticked.",
                    layout=w.Layout(margin="4px 0 8px 0"),
                )
            ]
            return

        varying = _varying_columns(df)
        children: list[w.Widget] = []
        for idx, row in df.iterrows():
            btn = w.Button(
                description="Plot",
                button_style="success",
                layout=w.Layout(width="60px"),
            )
            btn.on_click(lambda _, i=idx: _plot(i))
            lbl = w.HTML(_build_label(row, varying), layout=w.Layout(flex="1 1 auto"))
            children.append(w.HBox([btn, lbl]))
        rows_box.children = children

    # --- Wire‑up & initial build ------------------------------------------
    _rebuild()
    refresh_btn.on_click(_rebuild)

    ui = w.VBox([style_dd, refresh_btn, rows_box, output])
    display(ui)
    return ui, _rebuild
