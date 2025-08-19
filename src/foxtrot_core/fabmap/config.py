"""
foxtrot_core.fabmap.config
==========================

Central configuration for **fabmap** (immutable defaults + runtime tweaks).

Highlights
----------
* `Config` dataclass – single source of default parameters (frozen & slot-based).
* Module-level singleton **cfg** – live, mutable configuration object.
* :func:`set_frame_size` – runtime helper that updates *future* computations.

Typical usage
-------------
>>> from foxtrot_core.fabmap.config import cfg, set_frame_size
>>> cfg.frame_size
3232
>>> set_frame_size(4096)          # affects new Tiler() instances
>>> cfg.frame_size
4096
"""
from __future__ import annotations

from dataclasses import dataclass, replace

__all__ = [
    "cfg",
    "Config",
    "get_config",
    "set_frame_size",
]

# --------------------------------------------------------------------------- #
# Immutable container                                                         #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class Config:
    """
    Bundle of user-tweakable defaults for *fabmap*.

    Attributes
    ----------
    frame_size
        Default lattice width (number of columns).
    """

    frame_size: int = 3232

    # syntactic sugar for ad-hoc copies
    def replace(self, **kwargs) -> "Config":  # noqa: D401
        """Return a *new* :class:`Config` with **kwargs** overrides."""
        return replace(self, **kwargs)


# --------------------------------------------------------------------------- #
# Module-level singleton (initial defaults)                                   #
# --------------------------------------------------------------------------- #
_cfg = Config()

# Public alias expected across the codebase
cfg: Config = _cfg  # lowercase for historic reasons (ignore N816)

# --------------------------------------------------------------------------- #
# Public helpers                                                              #
# --------------------------------------------------------------------------- #
def get_config() -> Config:  # noqa: D401
    """Return the *current* read-only configuration."""
    return _cfg


def set_frame_size(value: int) -> None:
    """
    Change the default lattice *frame_width* **globally**.

    Parameters
    ----------
    value
        New frame size (positive integer). Existing objects keep their own
        copy; only *future* initialisations will see the updated width.

    Raises
    ------
    ValueError
        If *value* is not a positive integer.
    """
    if value < 1:
        raise ValueError("frame_size must be a positive integer")

    global _cfg, cfg  # keep both names in sync
    _cfg = _cfg.replace(frame_size=int(value))
    cfg = _cfg
