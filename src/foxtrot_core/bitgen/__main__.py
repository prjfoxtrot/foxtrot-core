"""
foxtrot_core.bitgen.__main__
============================

Typer-based CLI entry point for the **BitGen** subpackage.

This module intentionally contains only a tiny wrapper that delegates to
``foxtrot_core.bitgen.cli``. Heavy/optional dependencies remain lazily
imported inside the CLI commands so that a simple ``--help`` stays fast.

Usage
-----
From a shell::

    # show BitGen help
    python -m foxtrot_core.bitgen --help

    # run the active fuzzer in a workspace
    python -m foxtrot_core.bitgen run -w /path/to/workspace [-o override.toml]

Notes
-----
- Keep this file minimal to avoid import-time side effects.
- The underlying CLI handles errors and exit codes.
"""
from __future__ import annotations

from .cli import main as _cli_main

__all__ = ["main"]


def main() -> None:
    """Run the BitGen CLI."""
    _cli_main()


if __name__ == "__main__":
    main()
