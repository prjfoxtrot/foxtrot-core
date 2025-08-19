"""foxtrot_core.bitmap.mapping
============================

Offset‑to‑coordinate mapper registry.

The public helper :func:`get_mapper` returns a *callable* that maps a bit
*offset* (int) → *(x, y)* coordinates (**tuple[int, int]**).

* Built‑ins cover the most common scan patterns.
* Users can register additional patterns via :func:`register`.
"""
from __future__ import annotations

from math import sqrt
from typing import Callable, Dict, Tuple

__all__ = [
    "register",
    "get_mapper",
]

# ---------------------------------------------------------------------------
# _Registry helpers
# ---------------------------------------------------------------------------
_MAPPERS: Dict[str, Callable[..., Callable[[int], Tuple[int, int]]]] = {}


def register(
    name: str,
) -> Callable[
    [Callable[..., Callable[[int], Tuple[int, int]]]],
    Callable[..., Callable[[int], Tuple[int, int]]],
]:
    """Decorator – add *factory* ``fn`` to the internal registry under *name*.

    The decorated *factory* must accept **keyword arguments** matching those
    requested by :func:`get_mapper` (currently only ``frame_size``) and return
    a mapping function ``f(offset:int) -> tuple[int, int]``.
    """

    def _wrap(fn: Callable[..., Callable[[int], Tuple[int, int]]]):
        _MAPPERS[name] = fn
        return fn

    return _wrap


def get_mapper(name: str, **kw) -> Callable[[int], Tuple[int, int]]:
    """Return the mapper *callable* identified by *name*.

    Parameters
    ----------
    name
        Registry key of the mapper factory (e.g. ``"row_major"``).
    **kw
        Keyword arguments forwarded to the factory – *typically*
        ``frame_size=int``.

    Raises
    ------
    KeyError
        If *name* is not present in the registry.
    """
    try:
        factory = _MAPPERS[name]
    except KeyError as err:
        raise KeyError(
            f"Unknown mapper '{name}'. Available: {', '.join(sorted(_MAPPERS))}"
        ) from err
    return factory(**kw)


# ---------------------------------------------------------------------------
# Built‑in mappers
# ---------------------------------------------------------------------------


@register("row_major")
def _row_major(*, frame_size: int) -> Callable[[int], Tuple[int, int]]:
    """Standard left‑to‑right, top‑to‑bottom scan."""

    return lambda off: (off % frame_size, off // frame_size)


@register("column_major")
def _column_major(*, frame_size: int) -> Callable[[int], Tuple[int, int]]:
    """Top‑to‑bottom, left‑to‑right scan (the transpose of *row_major*)."""

    return lambda off: (off // frame_size, off % frame_size)


@register("square_snake")
def _square_snake(*, frame_size: int) -> Callable[[int], Tuple[int, int]]:
    """Bidirectional *snake* traversal across a square frame.

    The *frame_size* must be a perfect square (``side×side``). Rows indexed by
    an **odd** *y* coordinate are traversed in reverse (right‑to‑left) creating
    a continuous *zig‑zag* path that avoids long seek jumps between the end of
    one row and the beginning of the next.
    """

    side = int(sqrt(frame_size))
    if side * side != frame_size:
        raise ValueError("square_snake requires a perfect‑square frame_size")

    def _map(off: int) -> Tuple[int, int]:
        y, x = divmod(off, side)
        if y % 2:  # snake‑back on odd rows
            x = side - 1 - x
        return x, y

    return _map
