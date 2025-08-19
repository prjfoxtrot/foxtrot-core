"""
foxtrot_core.fabmap.lattice.geom
================================

Lightweight re-export of :pyfunc:`bbox` so callers can simply write::

    from foxtrot_core.fabmap.lattice import bbox
"""
from __future__ import annotations

# Public re-export – keeps lattice helpers together without pulling in the
# heavier algorithms package at import-time.
from ..algorithms.geom import bbox

__all__: list[str] = ["bbox"]
