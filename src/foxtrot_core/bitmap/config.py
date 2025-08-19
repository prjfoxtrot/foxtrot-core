"""
foxtrot_core.bitmap.config
==========================

Runtime-level configuration utilities and optional RAPIDS GPU support
detection.

When RAPIDS cuML is importable, ``RAPIDS_AVAILABLE`` is set to ``True`` and a
debug log entry is emitted; otherwise the flag is ``False``.
"""
from __future__ import annotations

import logging

LOG = logging.getLogger(__name__)

__all__ = ["RAPIDS_AVAILABLE"]

try:
    # Attempt to import cuML clustering classes to confirm RAPIDS presence.
    from cuml.cluster import KMeans as _cuKMeans, DBSCAN as _cuDBSCAN  # noqa: F401

    RAPIDS_AVAILABLE: bool = True
    LOG.debug("RAPIDS cuML backend detected – GPU acceleration enabled for clustering.")
except ImportError:  # pragma: no cover – keep CPU-only CI light
    RAPIDS_AVAILABLE = False
    LOG.debug("RAPIDS cuML not found – falling back to CPU-only mode.")
