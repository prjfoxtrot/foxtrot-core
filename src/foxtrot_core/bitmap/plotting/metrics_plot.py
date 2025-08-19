"""foxtrot_core.bitmap.plotting.metrics_plot
============================================

Visualise clustering‑quality metrics across hyper‑parameter sweeps.

The helper is **metric‑agnostic**: any numeric metric registered under
``foxtrot_core.bitmap.metrics`` that appears as a column in the input
:class:`pandas.DataFrame` will be plotted.

* **Line plots** are rendered when exactly **one** parameter varies.
* **Heat maps** are rendered when exactly **two** parameters vary.

If more than two parameters vary, a warning is issued because the result
cannot be visualised in two dimensions.

"""
from __future__ import annotations

from typing import Final
import logging
import warnings

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd

from .styles import set_plot_style
from ..metrics import _REGISTRY

try:
    # seaborn is only required for the (optional) heat‑map visualisation
    import seaborn as sns  # type: ignore
except ImportError:  # pragma: no cover
    sns = None  # noqa: N816 — allow lower‑case alias
    warnings.warn(
        "seaborn is not installed – heat‑map visualisation will be disabled.",
        RuntimeWarning,
        stacklevel=2,
    )

__all__: list[str] = ["plot_clustering_metrics"]

_LOG: Final[logging.Logger] = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

_IGNORE_COLS_BASE: Final[set[str]] = {
    # heavy or auxiliary outputs that should never be considered inputs
    "df",
    "clustered_df",
    "elapsed_time",
    "data_hash",
}
# include all registered metric names so we only pick up swept *inputs*
_IGNORE_COLS: Final[set[str]] = _IGNORE_COLS_BASE.union(_REGISTRY.keys())


def _swept_params(df: pd.DataFrame) -> list[str]:
    """Return the list of input‑parameter columns whose values change."""
    return [c for c in df.columns if c not in _IGNORE_COLS and df[c].nunique() > 1]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def plot_clustering_metrics(
    metrics_df: pd.DataFrame,
    algorithm: str | None = None,
    *,
    style: str = "IEEE",
) -> None:
    """Plot all clustering metrics contained in *metrics_df*.

    Parameters
    ----------
    metrics_df : pandas.DataFrame
        One row per configuration, with columns for each swept parameter,
        plus one column per metric (as registered under
        :pymod:`foxtrot_core.bitmap.metrics`).
    algorithm : str | None, optional
        Optional algorithm name (e.g. ``"KMeans"`` or ``"DBSCAN"``). Currently
        unused but kept for backward‑compatibility.
    style : {"IEEE", "Standard"}, default "IEEE"
        Selects the matplotlib style applied by
        :func:`~foxtrot_core.bitmap.plotting.set_plot_style`.
    """
    # 1) Configure style and obtain the recommended figure size
    figsize = set_plot_style(style)

    # 2) Detect which parameters were swept
    swept = _swept_params(metrics_df)
    if not swept:
        warnings.warn("No varying parameters found – nothing to plot.", stacklevel=2)
        return

    # 3) Discover which metric columns are present (registry ∩ columns)
    metrics = [
        name
        for name in _REGISTRY
        if name in metrics_df.columns and metrics_df[name].notna().any()
    ]
    if not metrics:
        warnings.warn("No metric columns found in DataFrame.", stacklevel=2)
        return

    # ---------------------------------------------------------------------
    # 4A) One‑parameter sweep  →  line plots
    # ---------------------------------------------------------------------
    if len(swept) == 1:
        param = swept[0]
        df_sorted = metrics_df.sort_values(param)
        x = df_sorted[param]

        plt.figure(figsize=figsize)
        for name in metrics:
            plt.plot(
                x,
                df_sorted[name],
                label=name.replace("_", " ").title(),
                marker="o",
                markersize=4,
            )

        plt.xlabel("$L$" if param == "frame_size" else param)
        plt.ylabel("Metric value")
        plt.title(f"Clustering metrics vs {param}")
        plt.legend()
        plt.grid(True, linestyle="--", linewidth=0.7 if style == "IEEE" else 1.0)
        plt.gca().yaxis.set_major_locator(MaxNLocator(integer=True))
        plt.tight_layout()
        plt.show()
        return

    # ---------------------------------------------------------------------
    # 4B) Two‑parameter sweep  →  heat maps
    # ---------------------------------------------------------------------
    if len(swept) == 2:
        if sns is None:
            warnings.warn(
                "seaborn missing – cannot render heat maps. "
                "Install seaborn or restrict the sweep to a single parameter.",
                stacklevel=2,
            )
            return

        p1, p2 = swept
        for name in metrics:
            pivot = metrics_df.pivot(index=p1, columns=p2, values=name)
            if pivot.empty or pivot.isna().all().all():
                continue

            plt.figure(figsize=figsize)
            sns.heatmap(
                pivot,
                annot=True,
                fmt=".3f",
                cmap="viridis",
                cbar_kws={"label": name.replace("_", " ").title()},
            )
            plt.title(f"{name.replace('_', ' ').title()} ({p1} vs {p2})")
            plt.xlabel(p2)
            plt.ylabel(p1)
            plt.tight_layout()
            plt.show()
        return

    # ---------------------------------------------------------------------
    # 4C) More than two swept parameters  →  cannot visualise
    # ---------------------------------------------------------------------
    warnings.warn(
        "More than two parameters were swept – unable to visualise directly: "
        + ", ".join(swept),
        stacklevel=2,
    )
