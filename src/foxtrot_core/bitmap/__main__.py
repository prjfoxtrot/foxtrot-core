"""
foxtrot_core.bitmap.__main__
============================

Typer-based CLI entry point for the **Bitmap** subpackage.

This module is a thin wrapper around ``foxtrot_core.bitmap.cli`` to keep
the entry point consistent and import-time costs low. Data-science
libraries (NumPy/Pandas/Matplotlib/etc.) are imported lazily inside the
actual command implementations.

Usage
-----
From a shell::

    # show Bitmap help
    python -m foxtrot_core.bitmap --help

    # build features and save to Parquet
    python -m foxtrot_core.bitmap features offsets.off -L 128 -m row_major -o features.parquet
"""
from __future__ import annotations

from .cli import main as _cli_main

__all__ = ["main"]


def main() -> None:
    """Run the Bitmap CLI."""
    _cli_main()


if __name__ == "__main__":
    main()
