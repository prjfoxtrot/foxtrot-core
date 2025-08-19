"""
foxtrot_core.bitmap.plotting.clusters_plot
=========================================

Interactive scatter plot visualising spatial clusters detected in the
bitstream mapping process.

Functions
---------
plot_clusters(params: Mapping[str, Any], style: str = "IEEE") -> None
    Render a 2-D scatter plot of clusters, optionally colouring each
    cluster and enabling interactive tooltips via *mplcursors* when
    available.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import pandas as pd

try:
    import mplcursors  # type: ignore
except ImportError:  # pragma: no cover – optional dependency
    mplcursors = None

from .styles import set_plot_style

__all__: list[str] = [
    "plot_clusters",
]

_TOOL_STYLE_IEEE = "IEEE"  # canonical name for the IEEE plot style


def plot_clusters(params: Mapping[str, Any], style: str = _TOOL_STYLE_IEEE) -> None:
    """Scatter-plot clustered bitstream coordinates.

    Parameters
    ----------
    params
        Mapping containing at minimum::

            * **clustered_df** – ``pd.DataFrame`` with columns ``X``, ``Y``,
              ``Cluster`` (+ ``Offset`` for tooltips).
            * **num_clusters** – *int* number of distinct clusters (including
              noise).
            * **algorithm** – *str* clustering algorithm name for the title.

    style
        Either ``"IEEE"`` or ``"Standard"``. Influences figure size, colour
        palette and grid style.

    Notes
    -----
    If *mplcursors* is installed, hover tooltips will display the point's
    offset and cluster ID.
    """
    clusters = params.get("clustered_df")  # type: ignore[assignment]
    n_clusters: int | None = params.get("num_clusters")
    algo: str = params.get("algorithm", "Algorithm")

    if clusters is None or clusters.empty:
        print("🚫 Clustered dataframe is empty – nothing to plot.")
        return

    required_cols = {"X", "Y", "Cluster"}
    if not required_cols.issubset(clusters.columns):
        print(f"🚫 Dataframe missing mandatory columns: {', '.join(required_cols)}.")
        return

    # ------------------------------------------------------------------ #
    # Styling
    # ------------------------------------------------------------------ #
    figsize = set_plot_style(style)
    marker_size = 10 if style.upper() == _TOOL_STYLE_IEEE else 20

    # Determine colour mapping
    if style.upper() == _TOOL_STYLE_IEEE or n_clusters == 1:
        colors: str | pd.Series = "black"
        cmap: dict[int, str] | None = None
    else:
        tableau = list(mcolors.TABLEAU_COLORS.values())
        cmap = {
            c: tableau[i % len(tableau)]
            for i, c in enumerate(sorted(clusters["Cluster"].unique()))
        }
        cmap[-1] = "grey"  # noise
        colors = clusters["Cluster"].map(cmap)

    # ------------------------------------------------------------------ #
    # Plot
    # ------------------------------------------------------------------ #
    plt.figure(figsize=figsize)
    scatter = plt.scatter(
        clusters["X"],
        clusters["Y"],
        s=marker_size,
        c=colors,
        edgecolors="k",
        linewidths=0.5,
    )
    plt.gca().invert_yaxis()

    title = (
        "Bitstream 2-Dimensional Mapping"
        if (n_clusters or 1) == 1
        else f"{algo} Clusters (k = {n_clusters})"
    )
    plt.title(title)
    plt.xlabel("X Coordinate (within frame)")
    plt.ylabel("Y Coordinate (frame index)")
    plt.grid(
        True,
        linestyle="--",
        linewidth=0.7 if style.upper() == _TOOL_STYLE_IEEE else 1.0,
    )

    # Interactive tooltips – only when mplcursors is present
    if mplcursors is not None:
        cursor = mplcursors.cursor(scatter, hover=True)

        @cursor.connect("add")  # noqa: D401 – callback definition
        def _on_add(sel):  # noqa: D401 – internal callback
            row = clusters.iloc[sel.index]
            sel.annotation.set_text(f"Offset: {row.Offset}\nCluster: {row.Cluster}")
            sel.annotation.get_bbox_patch().update(facecolor="white", alpha=0.8)

    # Legend (disabled for IEEE style or single-cluster view)
    if cmap and style.upper() != _TOOL_STYLE_IEEE and (n_clusters or 1) > 1:
        handles = [
            mlines.Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=cmap[c],
                label="Noise" if c == -1 else f"Cluster {c}",
                markersize=6,
            )
            for c in sorted(cmap)
        ]
        plt.legend(handles=handles, frameon=True)

    plt.tight_layout()
    plt.show()
