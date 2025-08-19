"""
foxtrot_core.fabmap.exceptions
==============================

Centralised exception hierarchy for **fabmap**.

Callers can either:

* catch :class:`FabmapError` to intercept *all* domain‑specific problems,
  or
* catch a more specific subclass when they need different handling.

Hierarchy
---------
FabmapError
├─ SelectionError        – user failed to mark template/area properly
├─ AnchorNotFoundError   – Tiler could not place any anchor
└─ OffsetsFileError      – offsets file unreadable / malformed
"""

from __future__ import annotations

from pathlib import Path

__all__: tuple[str, ...] = (
    "FabmapError",
    "SelectionError",
    "AnchorNotFoundError",
    "OffsetsFileError",
)


class FabmapError(Exception):
    """Base‑class for all fabmap domain exceptions."""


class SelectionError(FabmapError, ValueError):
    """Raised when template/area selections are incomplete or invalid."""


class AnchorNotFoundError(FabmapError):
    """Raised when :class:`foxtrot_core.fabmap.algorithms.tiler.Tiler` fails
    to place any anchor inside the green mask.
    """


class OffsetsFileError(FabmapError):
    """Raised when an offsets file cannot be read or parsed."""

    def __init__(self, path: str | Path, original_exc: Exception) -> None:  # noqa: D401
        super().__init__(f"Failed to read offsets file '{path}': {original_exc}")
        self.path: str | Path = path
        # Preserve the original traceback for easier debugging.
        self.__cause__ = original_exc
