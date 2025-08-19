"""
foxtrot_core.fabmap.ui.sources.file_picker
==========================================

Lightweight helper that standardises creation of :class:`ipywidgets.FileUpload`
widgets limited to JSON files. Higher‑level UI runners import this instead of
duplicating constructor arguments.

Public API
----------
* :func:`json_uploader` – returns a pre‑configured *FileUpload* widget.
"""

from __future__ import annotations

# std-lib imports
from typing import Any

# third-party imports
import ipywidgets as wd

__all__: list[str] = ["json_uploader"]


def json_uploader(**kwargs: Any) -> wd.FileUpload:  # noqa: D401
    """Return a *FileUpload* widget restricted to ``.json`` files.

    Parameters
    ----------
    **kwargs
        Extra keyword arguments forwarded verbatim to
        :class:`ipywidgets.FileUpload`.

    Returns
    -------
    ipywidgets.FileUpload
        A widget with ``accept='.json'`` and ``multiple=True`` presets.
    """
    return wd.FileUpload(accept=".json", multiple=True, **kwargs)
