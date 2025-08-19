"""
foxtrot_core.logging
====================

Light-weight logging helper that sets a sensible default format
and exposes :func:`get_logger` as the sole public entry point.

Importing this module is effectively side-effect free: the call to
:pyfunc:`logging.basicConfig` is idempotent, so repeated imports
will not alter global logging state.
"""
from __future__ import annotations

import logging
import sys
from typing import Final

_LOG_FORMAT: Final = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"

logging.basicConfig(
    level=logging.INFO,
    format=_LOG_FORMAT,
    handlers=[logging.StreamHandler(sys.stderr)],
)

__all__ = ["get_logger"]


def get_logger(name: str) -> logging.Logger:
    """Return a logger pre-configured with the project’s default format."""
    return logging.getLogger(name)
