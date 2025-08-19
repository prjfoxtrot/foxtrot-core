"""
foxtrot_core.fabmap.ui
======================

Convenience aggregator for Jupyter-notebook UI helpers.

Re-exports
----------
* Sub-module alias :pydata:`factories` – :mod:`foxtrot_core.fabmap.ui.factory`
* Individual widget factories:
  :pyfunc:`offsets_path_widget`, :pyfunc:`frame_size_widget`,
  :pyfunc:`action_button`, :pyfunc:`labelled_int`, :pyfunc:`hgroup`,
  :pyfunc:`vpanel`
* Data-source helper: :pyfunc:`offset_loader`

Interactive runners (*tiler*, *merge*, *coords*) live in
:mod:`foxtrot_core.fabmap.ui.runners`.
"""
from __future__ import annotations

# local imports (lightweight)
from . import factory as factories  # re-exported for ergonomic access
from .factory import (  # noqa: F401
    action_button,
    frame_size_widget,
    hgroup,
    labelled_int,
    offsets_path_widget,
    vpanel,
)
from .sources.offset_loader import offset_loader  # noqa: F401

__all__: tuple[str, ...] = (
    "factories",
    "offsets_path_widget",
    "frame_size_widget",
    "action_button",
    "labelled_int",
    "hgroup",
    "vpanel",
    "offset_loader",
)
