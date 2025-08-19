"""
foxtrot_core.bitmap.features
============================

Feature‑engineering utilities.

Public API
----------
calculate_features
    Convert bit *offsets* into a feature :class:`pandas.DataFrame`.
compute_data_hash
    Deterministic SHA‑256 of the *offsets* file **plus** any auxiliary
    feature files.

Notes
-----
* All heavy numeric work is vectorised with *NumPy*.
* No external state is mutated; every helper is a pure function.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .mapping import get_mapper

__all__ = ["calculate_features", "compute_data_hash"]

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------
_OFFSET = "Offset"
_X, _Y = "X", "Y"
_CLUSTER = "Cluster"


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def calculate_features(
    offsets: Sequence[int],
    frame_size: int,
    *,
    chunk_size: int = 1,  # reserved – placeholder for future chunk processing
    feature_files_data: list[dict[str, object]] | None = None,
    preprocess: dict[str, object] | None = None,
    mapping: str | Callable[[int], Tuple[int, int]] = "row_major",
) -> pd.DataFrame:
    """Convert **bit offsets** to a tidy :class:`pandas.DataFrame`.

    Parameters
    ----------
    offsets:
        Iterable of integer bit‑offsets.
    frame_size:
        Number of bits per *row* (or per *column* depending on *mapping*).
    chunk_size:
        Reserved for future chunk‑wise processing – currently ignored.
    feature_files_data:
        List of ``{"description": str, "offsets": set[int]}`` dictionaries.
    preprocess:
        Optional dictionary::

            {"scale": bool, "pca": bool, "n_components": int}
    mapping:
        *Name* of a registered mapper (``row_major``, ``column_major``,
        ``square_snake`` …) **or** a custom callable
        ``f(offset:int) -> tuple[int, int]``.

    Returns
    -------
    pandas.DataFrame
        Table with at least the columns ``Offset, X, Y`` and any additional
        one‑hot features or principal components.
    """
    feature_files_data = feature_files_data or []
    preprocess = preprocess or {}

    # ---- mapping ---------------------------------------------------------
    mapper = (
        get_mapper(mapping, frame_size=frame_size)
        if isinstance(mapping, str)
        else mapping
    )

    xy = np.fromiter(
        (coord for off in offsets for coord in mapper(off)),
        dtype=np.int64,
        count=len(offsets) * 2,
    ).reshape(-1, 2)

    df = pd.DataFrame({_OFFSET: offsets, _X: xy[:, 0], _Y: xy[:, 1]})

    # ---- auxiliary one‑hot features -------------------------------------
    for feat in feature_files_data:
        desc, offs = feat["description"], feat["offsets"]
        df[str(desc)] = df[_OFFSET].isin(offs).astype(int)

    # ---- optional preprocessing ----------------------------------------
    numeric_cols = df.select_dtypes(include=[np.number]).columns.difference(
        {_OFFSET, _CLUSTER}
    )

    if preprocess.get("scale"):
        df[numeric_cols] = StandardScaler().fit_transform(df[numeric_cols])

    if preprocess.get("pca"):
        n_components = min(len(numeric_cols), int(preprocess.get("n_components", 2)))
        pca_arr = PCA(n_components=n_components, random_state=0).fit_transform(
            df[numeric_cols]
        )
        pc_cols = [f"PC{i+1}" for i in range(n_components)]
        pc_df = pd.DataFrame(pca_arr, columns=pc_cols, index=df.index)

        df = pd.concat([df[[_OFFSET]], pc_df], axis=1)
        # expose first two PCs for plotting convenience
        df[_X] = pc_df["PC1"]
        df[_Y] = pc_df["PC2"] if n_components > 1 else 0

    return df


# ---------------------------------------------------------------------------
# Hashing utilities
# ---------------------------------------------------------------------------


def _update_hash_from_file(sha: "hashlib._Hash", path: Path) -> None:  # type: ignore[name-defined]
    """Stream *path* into *sha* in 8 KiB chunks."""
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8192), b""):
            sha.update(chunk)


def compute_data_hash(
    offsets_fp: str | Path, feature_fps: Sequence[str | Path]
) -> str | None:
    """Return a deterministic SHA‑256 digest of *all* supplied files.

    Any missing file aborts the process and returns :pydata:`None`.

    Parameters
    ----------
    offsets_fp:
        File containing the primary bit offsets.
    feature_fps:
        Iterable of paths to auxiliary feature files.

    Returns
    -------
    str | None
        Hex‑encoded SHA‑256 digest or *None* if a file is missing.
    """
    offsets_path = Path(offsets_fp)
    feature_paths = [Path(p) for p in feature_fps]

    missing = [p for p in (offsets_path, *feature_paths) if not p.exists()]
    if missing:
        print(f"⚠️  Missing file(s): {', '.join(map(str, missing))} – hashing aborted.")
        return None

    sha256 = hashlib.sha256()
    _update_hash_from_file(sha256, offsets_path)
    for fp in sorted(feature_paths):
        _update_hash_from_file(sha256, fp)

    return sha256.hexdigest()
