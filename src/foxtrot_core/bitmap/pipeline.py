"""
foxtrot_core.bitmap.pipeline
===========================

Thread‑pool orchestrator for clustering parameter grids.

This module provides :class:`ClusteringPipeline`, a lightweight helper that
executes a list of clustering configurations in parallel while ensuring each
*frame size* is feature‑engineered exactly **once**.

Responsibilities
----------------
* Accept a **parameter grid** (``Iterable[dict]``).
* Build features via ``build_features(frame_size)`` **once per distinct
  ``frame_size``**.
* Run ``run_once(config, features_df)`` for every configuration.
* Aggregate results into a tidy :class:`pandas.DataFrame` with a strict
  1‑to‑1 mapping between input configs and output rows – runtime errors are
  captured in an ``"error"`` column.

All work fan‑outs through :class:`concurrent.futures.ThreadPoolExecutor`.
The class is *stateless* and therefore safely reusable.
"""
from __future__ import annotations

import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Iterable, Sequence

import pandas as pd

__all__ = ["ClusteringPipeline"]

LOG = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------
DataFrameBuilder = Callable[[int], "pd.DataFrame"]
ConfigRunner = Callable[[dict[str, Any], "pd.DataFrame"], dict[str, Any]]


class ClusteringPipeline:
    """Parallel, *frame‑aware* execution of a clustering parameter grid."""

    def __init__(
        self,
        param_grid: Iterable[dict[str, Any]],
        build_features: DataFrameBuilder,
        run_once: ConfigRunner,
        workers: int | None = None,
    ) -> None:
        self._param_grid: list[dict[str, Any]] = list(param_grid)
        self._build_features = build_features
        self._run_once = run_once
        self._workers = (
            workers if workers is not None else min(32, len(self._param_grid) or 1)
        )

    # ---------------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------------
    def run(self) -> pd.DataFrame:
        """Execute the full grid and return a tidy DataFrame."""
        grouped = self._group_by_frame()
        results: list[dict[str, Any]] = []

        with ThreadPoolExecutor(max_workers=self._workers) as executor:
            futures = {
                executor.submit(self._process_frame, frame_size, cfgs): frame_size
                for frame_size, cfgs in grouped.items()
            }
            for fut in as_completed(futures):
                try:
                    results.extend(fut.result())
                except Exception as exc:  # pragma: no cover – robust against worker crashes
                    LOG.exception("Worker handling frame_size=%s failed", futures[fut])
                    results.append({"frame_size": futures[fut], "error": str(exc)})

        return pd.DataFrame(results, copy=False)

    # ---------------------------------------------------------------------
    # Internal helpers
    # ---------------------------------------------------------------------
    def _group_by_frame(self) -> dict[int, list[dict[str, Any]]]:
        """Group the parameter grid by ``frame_size`` for efficient reuse."""
        groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for cfg in self._param_grid:
            try:
                groups[int(cfg["frame_size"])].append(cfg)
            except (KeyError, ValueError) as exc:
                LOG.warning("Skipping config without valid 'frame_size': %s", exc)
        return groups

    def _process_frame(
        self, frame_size: int, configs: Sequence[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Process all *configs* for one *frame_size* and return result dicts."""
        try:
            features_df = self._build_features(
                frame_size
            )  # expensive – build once per L
        except Exception as exc:  # pragma: no cover – keep pool alive on heavy failures
            LOG.exception("Feature building failed for frame_size=%s", frame_size)
            return [
                {**cfg, "error": f"build_features failed: {exc}"} for cfg in configs
            ]

        outputs: list[dict[str, Any]] = []
        for cfg in configs:
            try:
                metrics = self._run_once(cfg, features_df)
            except Exception as exc:  # robust: never crash the pool
                LOG.debug("run_once errored for cfg=%s: %s", cfg, exc)
                metrics = {"error": str(exc)}
            outputs.append({**cfg, **metrics})
        return outputs
