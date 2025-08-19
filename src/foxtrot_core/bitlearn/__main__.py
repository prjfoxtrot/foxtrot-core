"""
foxtrot_core.bitlearn.__main__
==============================

Typer-based CLI entry point for the **BitLearn** subpackage.

This wrapper forwards execution to ``foxtrot_core.bitlearn.cli``.
TensorFlow and other heavy dependencies are imported lazily inside the
CLI commands so the module stays light unless you actually run training
or evaluation.

Usage
-----
From a shell::

    # show BitLearn help
    python -m foxtrot_core.bitlearn --help

    # train a single episode
    python -m foxtrot_core.bitlearn train data/preprocessed/train.npz --epochs 50 --batch-size 64
"""
from __future__ import annotations

from .cli import main as _cli_main

__all__ = ["main"]


def main() -> None:
    """Run the BitLearn CLI."""
    _cli_main()


if __name__ == "__main__":
    main()
