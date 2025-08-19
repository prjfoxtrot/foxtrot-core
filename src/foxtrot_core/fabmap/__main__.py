"""
foxtrot_core.fabmap.__main__
============================

Typer-based CLI entry point for the **FabMap** subpackage.

This is a minimal shim that delegates to ``foxtrot_core.fabmap.cli``.
Plotting and numerical stacks are imported on demand inside individual
commands (tiler, coords, scatter, plot-layout, etc.) to keep startup fast.

Usage
-----
From a shell::

    # show FabMap help
    python -m foxtrot_core.fabmap --help

    # generate coordinate-label JSON from boxes JSON
    python -m foxtrot_core.fabmap coords boxes.json -o coords.json
"""
from __future__ import annotations

from .cli import main as _cli_main

__all__ = ["main"]


def main() -> None:
    """Run the FabMap CLI."""
    _cli_main()


if __name__ == "__main__":
    main()
