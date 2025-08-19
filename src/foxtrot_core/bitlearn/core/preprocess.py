"""
foxtrot_core.bitlearn.core.preprocess
=====================================

Stream raw datasets (CSV · NPZ · JSON · 7-Zip) into compact NumPy tensors.

This module provides:
- ``preprocess_file`` — convert a raw file into ``data/preprocessed/preprocessed_<tag>.npz``.
- ``DatasetPreprocessor`` — thin wrapper class suitable for UI/CLI wiring.

Notes
-----
- Heavy deps are kept minimal; JSON streaming uses ``ijson`` if available.
- Label bit-vectors may be given as strings like ``64'hDEADBEEF`` or lists of
  0/1 values. All arrays are stored as ``uint8`` for Keras compatibility.

Public API
----------
- preprocess_file(raw_file, out_tag, sample_n=None)
- DatasetPreprocessor(cfg, raw_file).run(tag, sample_n=None)

Examples
--------
>>> # doctest: +SKIP
>>> from pathlib import Path
>>> dst = preprocess_file(Path("data/raw/train.json"), out_tag="train")
>>> dst
PosixPath('data/preprocessed/preprocessed_train.npz')
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import IO, Iterator, Optional

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bitlearn.core.config import DatasetConfig
from bitlearn.core.utils.file_io import iter_7z_entries, save_npz

__all__ = ["DatasetPreprocessor", "preprocess_file"]

# ---------------------------------------------------------------------------

_PRE_DIR = Path("data/preprocessed")
Bits = NDArray[np.uint8]

# ───────────────────────── bit-vector helper ──────────────────────────── #
def _hex_to_bits(val: str) -> Bits:
    """
    Convert a Verilog-style hex literal or plain hex string into a bit-vector.

    Accepts:
    - Verilog width-prefixed form: ``<width>'h<HEX>`` (e.g., ``64'hDEADBEEF``)
    - Plain hex: ``0x...`` / ``0X...`` / ``...``

    Returns
    -------
    numpy.ndarray
        Vector of 0/1 with dtype ``uint8`` and length equal to the declared
        width (Verilog form) or ``len(hex)*4`` (plain hex).
    """
    s = val.strip()
    if "'" in s:  # "<width>'h<HEX>"
        width_str, rest = s.split("'", 1)
        width = int(width_str)
        hx = rest[1:]  # drop h/H/x/X
    else:
        s_low = s.lower()
        hx = s[2:] if s_low.startswith("0x") else s
        width = len(hx) * 4

    bits_str = bin(int(hx, 16))[2:].zfill(width)
    # fromiter is faster + produces exact dtype/length
    return np.fromiter(
        (1 if b == "1" else 0 for b in bits_str), dtype=np.uint8, count=width
    )


# ───────────────────────── JSON helper (stand-alone files) ─────────────── #
def _iter_json_records(fp: IO[str]) -> Iterator[dict]:
    """
    Yield JSON records from a file in one of three tolerant formats.

    Supported inputs
    ----------------
    - JSON object (yields values): ``{ "id1": {...}, "id2": {...}, ... }``
    - JSON array: ``[{...}, {...}, ...]``
    - ND-JSON: one JSON object per line (fallback uses ``ast.literal_eval``)
    """
    import ast  # local import: keep module import light
    import json

    try:
        import ijson  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("ijson is required to stream JSON files") from exc

    first = fp.read(1)
    fp.seek(0)

    if first == "{":
        yield from (val for _key, val in ijson.kvitems(fp, ""))
    elif first == "[":
        yield from ijson.items(fp, "item")
    else:  # ND-JSON, be tolerant
        for line in fp:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                # Last resort for Python-literal-ish lines
                yield ast.literal_eval(line)


# ───────────────────────── streaming JSON → NumPy ──────────────────────── #
def _load_json_stream(
    stream: IO[str], *, limit: Optional[int]
) -> tuple[Bits, dict[str, Bits]]:
    """Stream records from *stream* and return (X, labels) as uint8 arrays."""
    feats: list[list[int] | Bits] = []
    labels: dict[str, list[Bits]] = {}

    for idx, rec in enumerate(_iter_json_records(stream)):
        # Flexible keying for common schemas
        fkey = "X" if "X" in rec else ("feature" if "feature" in rec else "bit_values")
        lkey = "labels" if "labels" in rec else "y"

        feats.append(rec[fkey])

        if not labels:  # initialize label buckets on first record
            for k in rec[lkey]:
                labels[k] = []

        for k, v in rec[lkey].items():
            if isinstance(v, str):
                labels[k].append(_hex_to_bits(v))
            else:
                labels[k].append(np.asarray(v, dtype=np.uint8))

        if limit is not None and idx + 1 >= limit:
            break

    X = np.asarray(feats, dtype=np.uint8)
    y = {k: np.asarray(v, dtype=np.uint8) for k, v in labels.items()}
    return X, y


# ───────────────────────── loader dispatcher ───────────────────────────── #
def _load_raw(path: Path, *, limit: Optional[int]) -> tuple[Bits, dict[str, Bits]]:
    """
    Load raw dataset from NPZ/CSV/JSON/7z into ``uint8`` tensors.

    Parameters
    ----------
    path
        Path to a ``.npz``, ``.csv``, ``.json``, or ``.7z`` file.
    limit
        Optional row cap (``None``/``0`` = all). When sampling NPZ/CSV,
        a reproducible random subset is chosen without replacement.

    Returns
    -------
    (X, y)
        ``X`` is ``(n_samples, n_features)``; ``y`` is a dict of label arrays.
    """
    sx = path.suffix.lower()

    # —— NPZ ——————————————————————————————————————————————— #
    if sx == ".npz":
        npz = np.load(path)
        X = np.asarray(npz["X"], dtype=np.uint8)
        y = {k: np.asarray(npz[k], dtype=np.uint8) for k in npz.files if k != "X"}
        if limit and limit < len(X):
            idx = np.random.default_rng(0).choice(len(X), limit, replace=False)
            X = X[idx]
            y = {k: v[idx] for k, v in y.items()}
        return X, y

    # —— CSV ——————————————————————————————————————————————— #
    if sx == ".csv":
        df = pd.read_csv(path)
        lbl_cols = [c for c in df.columns if c.startswith("label_")]
        X = df.drop(columns=lbl_cols).to_numpy(dtype=np.uint8)
        y = {c: df[c].to_numpy(dtype=np.uint8) for c in lbl_cols}
        if limit and limit < len(X):
            idx = np.random.default_rng(0).choice(len(X), limit, replace=False)
            X = X[idx]
            y = {k: v[idx] for k, v in y.items()}
        return X, y

    # —— stand-alone JSON ——————————————————————————————— #
    if sx == ".json":
        with path.open("r", encoding="utf-8") as fp:
            return _load_json_stream(fp, limit=limit)

    # —— .7z archive ——————————————————————————————————————— #
    if sx == ".7z":
        feats: list[list[int] | Bits] = []
        labels: dict[str, list[Bits]] = {}

        for idx, rec in enumerate(iter_7z_entries(path)):
            fkey = (
                "X" if "X" in rec else ("feature" if "feature" in rec else "bit_values")
            )
            lkey = "labels" if "labels" in rec else "y"

            feats.append(rec[fkey])

            if not labels:
                for k in rec[lkey]:
                    labels[k] = []

            for k, v in rec[lkey].items():
                if isinstance(v, str):
                    labels[k].append(_hex_to_bits(v))
                else:
                    labels[k].append(np.asarray(v, dtype=np.uint8))

            if limit is not None and idx + 1 >= limit:
                break

        X = np.asarray(feats, dtype=np.uint8)
        y = {k: np.asarray(v, dtype=np.uint8) for k, v in labels.items()}
        return X, y

    # —— unknown format ———————————————————————————————— #
    raise ValueError(f"Unsupported raw format: {sx}")


# ───────────────────────── public API ──────────────────────────────────── #
def preprocess_file(
    raw_file: Path, out_tag: str, sample_n: Optional[int] = None
) -> Path:
    """
    Stream ``raw_file`` → tensors and write ``preprocessed_<tag>.npz``.

    Parameters
    ----------
    raw_file
        Input file path (``.npz``, ``.csv``, ``.json``, ``.7z``).
    out_tag
        Tag used in the output filename.
    sample_n
        Optional row cap (``None``/``0`` = all).

    Returns
    -------
    pathlib.Path
        Path to the written NPZ under ``data/preprocessed/``.
    """
    X, y = _load_raw(raw_file, limit=sample_n)
    out = _PRE_DIR / f"preprocessed_{out_tag}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)  # ensure target dir exists
    save_npz(out, X, y)
    return out


@dataclass
class DatasetPreprocessor:
    """
    Thin orchestrator used by the UI/CLI to run preprocessing.

    Parameters
    ----------
    cfg
        Dataset configuration (currently unused; reserved for future hooks).
    raw_file
        Path to the raw dataset file.
    """

    cfg: DatasetConfig
    raw_file: Path

    def run(self, tag: str, sample_n: Optional[int] = None) -> Path:
        """
        Execute preprocessing using bound paths.

        Parameters
        ----------
        tag
            Output tag for the NPZ file.
        sample_n
            Optional row cap (``None``/``0`` = all).

        Returns
        -------
        pathlib.Path
            Written NPZ path.
        """
        return preprocess_file(self.raw_file, tag, sample_n)
