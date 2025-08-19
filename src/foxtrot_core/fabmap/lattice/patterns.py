"""
foxtrot_core.fabmap.lattice.patterns
===================================

Human‑readable label pattern generators.

Public helpers
--------------
* :func:`gray_code`
* :func:`gen_pattern`
"""
from __future__ import annotations

__all__: list[str] = [
    "gray_code",
    "gen_pattern",
]


# ---------------------------------------------------------------------------
# Low‑level utilities
# ---------------------------------------------------------------------------


def gray_code(n: int) -> int:  # noqa: D401
    """Return the Gray‑coded representation of *n*."""
    return n ^ (n >> 1)


def _numeric_seq(start: int, count: int, prefix: str = "") -> list[str]:
    """Return a ``[prefix<start>, … prefix<start+count-1>]`` sequence."""
    return [f"{prefix}{start + i}" for i in range(count)]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def gen_pattern(
    kind: str, count: int, prefix: str = ""
) -> list[str]:  # noqa: C901, D401
    """Generate *count* labels according to *kind*.

    This helper mirrors the **legacy behaviour** exactly and therefore keeps
    some intentionally quirky edge‑cases (e.g. *alpha* wraps at *Z*).

    Supported ``kind`` values
    -------------------------
    ========  ================================================
    seq_zero  ``X0, X1, X2…``
    seq_one   ``X1, X2, X3…``
    num_zero  ``0, 1, 2…``
    num_one   ``1, 2, 3…``
    alpha     ``A, B, C…`` (wraps after *Z*)
    gray_zero Gray‑code starting at **0**
    gray_one  Gray‑code starting at **1**
    bit_flip  ``1, 0, 3, 2…`` (LSB flipped)
    alt       ``0, n/2, 1, n/2+1…`` (alternating halves)
    ========  ================================================

    Parameters
    ----------
    kind
        Pattern identifier (see table above).
    count
        Number of labels to generate.
    prefix
        Optional string prepended to every label (only used for *seq* / *gray* /
        *bit_flip* / *alt* patterns).

    Returns
    -------
    list[str]
        The generated label list.
    """
    if kind == "seq_zero":
        return _numeric_seq(0, count, prefix)
    elif kind == "seq_one":
        return _numeric_seq(1, count, prefix)
    elif kind == "num_zero":
        return _numeric_seq(0, count)
    elif kind == "num_one":
        return _numeric_seq(1, count)
    elif kind == "alpha":
        # Cap at 26 to stay within ASCII uppercase.
        return [chr(65 + i) for i in range(min(count, 26))]
    elif kind == "gray_zero":
        return [f"{prefix}{gray_code(i)}" for i in range(count)]
    elif kind == "gray_one":
        return [f"{prefix}{1 ^ gray_code(i)}" for i in range(count)]
    elif kind == "bit_flip":
        return [f"{prefix}{i ^ 1}" for i in range(count)]
    elif kind == "alt":
        half = count // 2
        return [
            f"{prefix}{(i // 2) if i % 2 == 0 else (i // 2 + half)}"
            for i in range(count)
        ]
    else:
        # Fallback – mirrors *seq_zero* legacy default.
        return _numeric_seq(0, count, prefix)
