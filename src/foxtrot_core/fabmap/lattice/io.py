"""
foxtrot_core.fabmap.lattice.io
================================

Pure parsing / marshalling helpers shared by interactive UIs and headless
scripts — **no widget or plotting dependencies**.

Highlights
----------
* Offset files (one integer per line) → tidy :class:`pandas.DataFrame`
* Label JSONs (``{label: [offset, …]}``) → immutable :class:`MergedLabels`
"""
from __future__ import annotations

# std-lib imports
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

# third-party imports
import pandas as pd

# local imports
from ..config import cfg
from ..exceptions import OffsetsFileError

__all__: tuple[str, ...] = (
    "load_offsets",
    "offsets_to_dataframe",
    "MergedLabels",
    "merge_json_files",
)

# --------------------------------------------------------------------------- #
# Offsets → DataFrame                                                         #
# --------------------------------------------------------------------------- #


def load_offsets(
    path: str | Path,
    *,
    frame_size: int | None = None,
    sort: bool = True,
) -> pd.DataFrame:
    """Return a tidy :class:`pandas.DataFrame` from *path*.

    Parameters
    ----------
    path
        Text file containing one integer offset per line.
    frame_size
        Lattice width. Defaults to :pyattr:`cfg.frame_size` when *None*.
    sort
        If *True* (default) sort offsets ascending before conversion.

    Returns
    -------
    pandas.DataFrame
        Columns: ``Offset``, ``X``, ``Y``, ``Index``.

    Raises
    ------
    OffsetsFileError
        If the file cannot be read or contains non‑integer lines.
    """
    fs = frame_size or cfg.frame_size

    try:
        raw_lines = Path(path).read_text(encoding="utf-8").splitlines()
        offsets: list[int] = [int(line.strip()) for line in raw_lines if line.strip()]
    except Exception as exc:  # pragma: no cover – I/O or parsing errors
        raise OffsetsFileError(path, exc) from exc

    if sort:
        offsets.sort()

    return offsets_to_dataframe(offsets, fs)


def offsets_to_dataframe(offsets: Sequence[int], frame_size: int) -> pd.DataFrame:
    """Convert *offsets* into a tidy DataFrame with integer ``X`` / ``Y`` columns."""
    offs = list(map(int, offsets))
    xs = [o % frame_size for o in offs]
    ys = [o // frame_size for o in offs]
    return pd.DataFrame(
        {
            "Offset": offs,
            "X": xs,
            "Y": ys,
            "Index": range(len(offs)),
        }
    )


# --------------------------------------------------------------------------- #
# Label‑JSON merging utilities                                                #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class MergedLabels:
    """Immutable mapping of *label → set(offsets)* with convenience helpers."""

    labels: Mapping[str, set[int]]

    # --------------------------------------------------------------------- #
    # Public helpers                                                        #
    # --------------------------------------------------------------------- #
    def as_lists(self) -> dict[str, list[int]]:
        """Return a copy with sorted *lists* instead of *sets* (JSON‑friendly)."""
        return {label: sorted(offsets) for label, offsets in self.labels.items()}

    def to_json(self, **json_kwargs) -> str:  # noqa: D401
        """Return :pyattr:`as_lists` dumped as a pretty‑printed JSON string."""
        return json.dumps(
            self.as_lists(),
            **{"indent": 2, "sort_keys": True, **json_kwargs},
        )


# --------------------------------------------------------------------------- #
# Public façade                                                               #
# --------------------------------------------------------------------------- #


def merge_json_files(paths: Iterable[str | Path]) -> MergedLabels:
    """Union‑merge many *label → offsets* JSON files into a :class:`MergedLabels`.

    Parameters
    ----------
    paths
        Iterable of JSON file paths.

    Returns
    -------
    MergedLabels
        Mapping with integer offsets kept as *sets* for O(1) membership checks.
    """
    merged: dict[str, set[int]] = {}

    for path in paths:
        try:
            data: Mapping[str, Sequence[int]] = json.loads(Path(path).read_text())
        except Exception as exc:  # noqa: BLE001
            raise OffsetsFileError(path, exc) from exc

        for label, offsets in data.items():
            merged.setdefault(label, set()).update(map(int, offsets))

    return MergedLabels(merged)
