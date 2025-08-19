"""
foxtrot_core.bitgen.params.base
===============================

Helpers for building the *dynamic-params* dictionaries consumed by
:pyclass:`foxtrot_core.bitgen.fuzz.base.Fuzzer`.

* Tool-agnostic – never references specific EDA flows.
* Automatically splits oversized **binary** Verilog literals so that no
  single parameter exceeds the vendor 1 Mibit limit.

Examples
--------
>>> build_param_set(
...     0,
...     N=8,
...     INIT="262144'b0101...",
...     chunk_keys=("INIT",),   # force INIT → INIT_CHUNKS
... )["verilog_parameters"]["INIT_CHUNKS"][0].endswith("0101")
True
"""
from __future__ import annotations

import re
from typing import Any, Sequence

__all__ = ["build_param_set"]

# --------------------------------------------------------------------------- #
# Module-level constants
# --------------------------------------------------------------------------- #
MAX_BITS_PER_PARAMETER: int = 1_000_000  # ≈ 1 Mibit – Vivado/Quartus hard limit

# Pre-compiled Verilog literal pattern: <width>'[bBoOdDhH]<digits>
_BIT_LITERAL_RE = re.compile(
    r"^(?P<width>\d+)'[bBoOdDhH][0-9a-fA-F_xXzZ]+$",
    flags=re.ASCII,
)

# --------------------------------------------------------------------------- #
# Private helpers
# --------------------------------------------------------------------------- #
def _bit_length(literal: str) -> int:
    """Return the declared bit-width of *literal* or ``0`` if not a Verilog literal."""
    match = _BIT_LITERAL_RE.match(literal.replace("_", ""))
    return int(match["width"]) if match else 0


def _split_binary_literal(literal: str, chunk_bits: int) -> list[str]:
    """Return *literal* split into ≤ *chunk_bits* slices (LSB first).

    Literals in radices other than binary are returned unchanged. Callers must
    convert those to binary first if they require chunking.

    Parameters
    ----------
    literal
        Verilog literal (e.g. ``262144'b0101…``).
    chunk_bits
        Maximum slice width in bits.

    Returns
    -------
    list[str]
        Sliced literals, each annotated with its individual bit-width.
    """
    clean = literal.replace("_", "")
    match = _BIT_LITERAL_RE.match(clean)
    if not match:
        return [literal]  # malformed → bail out

    # correct radix check: character immediately after the apostrophe
    radix = clean.split("'")[1][0].lower()
    if radix != "b":
        return [literal]  # not binary → no splitting

    total_bits = int(match["width"])
    digits = clean.split("'")[1][1:]  # strip "<width>'b"
    slices = [digits[i : i + chunk_bits] for i in range(0, total_bits, chunk_bits)]
    return [f"{len(chunk)}'b{chunk}" for chunk in slices]


# --------------------------------------------------------------------------- #
# Public helper
# --------------------------------------------------------------------------- #
def build_param_set(
    index: int,
    /,
    *,
    chunk_bits: int = MAX_BITS_PER_PARAMETER,
    chunk_keys: Sequence[str] | None = None,
    **parameters: Any,
) -> dict[str, Any]:
    """Return the canonical ``dynamic_params`` dict expected by Foxtrot fuzzers.

    Parameters
    ----------
    index
        Value for ``param_index`` (typically ``0``, ``1``, …).
    chunk_bits
        Upper bound for any literal. Lower it to *force* chunking.
    chunk_keys
        Parameter names that **must** be chunked even when shorter than
        *chunk_bits* (e.g. designs that always expect ``*_CHUNKS`` lists).
    **parameters
        Arbitrary key/value pairs forwarded to the backend tool.

    Returns
    -------
    dict[str, Any]
        ``{"param_index": index, "verilog_parameters": { … }}``.
    """
    if chunk_bits <= 0:
        raise ValueError("chunk_bits must be > 0")

    mandatory_chunks = set(chunk_keys or ())
    packed: dict[str, Any] = {}

    for key, value in parameters.items():
        # Pre-chunked keys or non-string values are copied verbatim.
        if key.endswith("_CHUNKS") or not isinstance(value, str):
            packed[key] = value
            continue

        bit_count = _bit_length(value)
        needs_split = (bit_count > chunk_bits) or (key in mandatory_chunks)

        if needs_split:
            packed[f"{key}_CHUNKS"] = _split_binary_literal(value, chunk_bits)
        else:
            packed[key] = value

    return {"param_index": index, "verilog_parameters": packed}
