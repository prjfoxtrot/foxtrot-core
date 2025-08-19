"""bitmap.metrics.csr_index
===========================

Cluster‑Shape‑Rectangularity (CSR) index

Cluster‑Shape‑Rectangularity (CSR) *index* – a composite score that
quantifies how well a set of clusters would map onto an FPGA’s rigid
grid layout.  The three components are weighted and combined
log‑arithmically:

* **Rectangularity** – penalises intra‑cluster point patterns that deviate
  from a regular rectangle‑shaped grid.
* **Grid alignment** – rewards centroid positions that themselves form a
  grid with uniform spacing.
* **Shape consistency** – encourages clusters to have a similar outline
  (measured via the directed Hausdorff distance).

The final score is ``log1p(w_r * R + w_g * G + w_s * S)`` so that larger
errors are smoothed but still distinguishable.
"""
from __future__ import annotations

# std‑lib imports
from typing import Sequence

# third‑party imports
import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import directed_hausdorff  # type: ignore

__metric_name__ = "csr_index"

# --------------------------------------------------------------------------- #
# Core helpers
# --------------------------------------------------------------------------- #


def _rectangularity(points: NDArray[np.floating]) -> float:
    """Return a *lower‑is‑better* rectangularity error for *points*."""
    ux, uy = np.unique(points[:, 0]), np.unique(points[:, 1])
    if ux.size < 2 or uy.size < 2:
        return 1.0  # degenerate → perfect rectangle

    exp_x, exp_y = np.median(np.diff(ux)), np.median(np.diff(uy))
    xs_err = np.std(np.diff(ux) - exp_x)
    ys_err = np.std(np.diff(uy) - exp_y)

    row_sizes = np.array([np.sum(points[:, 1] == y) for y in uy])
    col_sizes = np.array([np.sum(points[:, 0] == x) for x in ux])

    return float(np.mean([xs_err, ys_err, np.std(row_sizes), np.std(col_sizes)]))


def _compute_csr_index(
    X: NDArray[np.floating],
    labels: NDArray[np.integer],
    *,
    weight_rect: float = 1.0,
    weight_grid: float = 0.1,
    weight_size: float = 0.1,
) -> float:
    """Vectorised implementation of the CSR index.

    Parameters
    ----------
    X, labels
        Dataset and corresponding cluster labels (‑1 marks noise).
    weight_rect, weight_grid, weight_size
        Scalars to tune the influence of each component.  The defaults
        work well for typical FPGA placement scenarios.
    """
    # ── Filter noise ────────────────────────────────────────────────────
    mask = labels != -1
    if not np.any(mask):
        return float("nan")

    X = X[mask]
    labels = labels[mask]

    if X.shape[0] < 4:
        return float("nan")

    uniq: NDArray[np.integer] = np.unique(labels)
    if uniq.size < 2:
        return float("nan")

    clusters: dict[int, NDArray[np.floating]] = {lbl: X[labels == lbl] for lbl in uniq}
    centroids = np.vstack([pts.mean(axis=0) for pts in clusters.values()])

    # ─ Rectangularity ──────────────────────────────────────────────────
    rect_score = float(np.mean([_rectangularity(pts) for pts in clusters.values()]))

    # ─ Shape consistency (Hausdorff) ───────────────────────────────────
    ref_pts = clusters[int(uniq[0])] - centroids[0]
    shape_consistency = float(
        np.mean(
            [
                directed_hausdorff(clusters[int(lbl)] - centroids[i], ref_pts)[0]
                for i, lbl in enumerate(uniq)
            ]
        )
    )

    # ─ Grid alignment of centroids ─────────────────────────────────────
    if centroids.shape[0] > 1:
        ux, uy = np.unique(centroids[:, 0]), np.unique(centroids[:, 1])
        if ux.size > 1:
            exp_x = np.median(np.diff(ux))
            grid_x_err = np.std(np.diff(ux) - exp_x)
        else:
            grid_x_err = 0.0

        if uy.size > 1:
            exp_y = np.median(np.diff(uy))
            grid_y_err = np.std(np.diff(uy) - exp_y)
        else:
            grid_y_err = 0.0

        grid_err = float(
            np.mean([grid_x_err, grid_y_err])
            + abs(centroids.shape[0] - ux.size * uy.size)
        )
    else:
        grid_err = 1.0

    composite = (
        weight_rect * rect_score
        + weight_grid * grid_err
        + weight_size * shape_consistency
    )
    return float(np.log1p(composite))


# --------------------------------------------------------------------------- #
# Public API – thin wrapper for registry integration
# --------------------------------------------------------------------------- #


def metric(
    X: NDArray[np.floating],
    labels: NDArray[np.integer],
    **_: Sequence[object],
) -> float:
    """Entry‑point expected by :pypi:`bitmap.metrics` registry."""
    return _compute_csr_index(X, labels)


__all__: list[str] = ["metric", "_compute_csr_index"]
