"""
foxtrot_core.bitgen.plugin.loader
─────────────────────────────────
Discovery utilities for Foxtrot EDA-tool plug-ins.

Each plug-in advertises itself in its *pyproject.toml* via:

    [project.entry-points."foxtrot.plugins"]
    quartus_ii90 = "foxtrot_quartus_ii90.eda_plugin:QuartusPlugin"

Public API
----------
* :func:`discover` – return a *name → class* map of all installed plug-ins.
* :func:`load`     – return the plug-in **class** for a given entry-point name.
"""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import logging
from typing import Dict, Type

from .base import PluginBase

__all__ = ["discover", "load"]

log = logging.getLogger(__name__)

# Memoised mapping returned by :func:`discover`.
_CACHE: Dict[str, Type[PluginBase]] = {}


def _is_valid_plugin(obj: object) -> bool:
    """Return ``True`` when *obj* is a :class:`PluginBase` subclass."""
    return isinstance(obj, type) and issubclass(obj, PluginBase)


def discover() -> Dict[str, Type[PluginBase]]:
    """
    Return a *name → class* mapping of every installed plug-in.

    The result is **memoised**, so subsequent calls run in *O(1)*.
    Invalid or broken entry-points are skipped with a *warning*.
    """
    if _CACHE:  # Fast-path: cached result
        return _CACHE

    for ep in importlib_metadata.entry_points(group="foxtrot.plugins"):
        try:
            cls = ep.load()
        except Exception as exc:  # pragma: no cover
            log.warning("Skipped plug-in %s – import failed (%s)", ep.name, exc)
            continue

        if _is_valid_plugin(cls):
            _CACHE[ep.name] = cls
        else:
            log.debug("Entry-point %s ignored – not a PluginBase subclass", ep.name)

    return _CACHE


def load(name: str) -> Type[PluginBase]:
    """
    Return the **class** for the plug-in registered under *entry-point* ``name``.

    Raises
    ------
    KeyError
        When *name* does not correspond to any discovered plug-in.
    """
    return discover()[name]
