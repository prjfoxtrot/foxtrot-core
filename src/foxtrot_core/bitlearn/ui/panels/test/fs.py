"""
foxtrot_core.bitlearn.ui.panels.test.fs
=======================================

Filesystem helpers for the **Test** panel.

Pure discovery utilities used to locate sweeps, runs, label folders, and
preprocessed datasets. No widgets or UI state live here.

This module provides:
- ``is_run_dir`` — check if a path looks like a training run.
- ``label_dirs`` — list label subdirs inside a run.
- ``scan_experiments`` — find standalone runs and runs inside sweeps.
- ``npz_options`` — enumerate available preprocessed NPZ files.

Notes
-----
- Conventions assume the standard BitLearn layout:
  ``experiments/`` and ``data/preprocessed/`` relative to CWD.

Public API
----------
- is_run_dir(p: Path) -> bool
- label_dirs(run_dir: Path) -> list[Path]
- scan_experiments() -> tuple[list[Path], dict[Path, list[Path]]]
- npz_options() -> list[str]
"""
from __future__ import annotations

from pathlib import Path

# Rooted at the working directory to match the rest of BitLearn
EXP_DIR: Path = Path("experiments")
PRE_DIR: Path = Path("data") / "preprocessed"

__all__ = (
    "EXP_DIR",
    "PRE_DIR",
    "is_run_dir",
    "label_dirs",
    "scan_experiments",
    "npz_options",
)


def is_run_dir(p: Path) -> bool:
    """Return ``True`` if *p* contains ≥1 label subdir with ``model.keras``."""
    if not p.is_dir():
        return False
    return any(
        (child / "model.keras").exists() for child in p.iterdir() if child.is_dir()
    )


def label_dirs(run_dir: Path) -> list[Path]:
    """Return label subdirectories inside *run_dir* that contain ``model.keras``."""
    return sorted(
        (
            child
            for child in run_dir.iterdir()
            if child.is_dir() and (child / "model.keras").exists()
        ),
        key=lambda x: x.name,
    )


def scan_experiments() -> tuple[list[Path], dict[Path, list[Path]]]:
    """
    Discover experiment folders under ``experiments/``.

    Returns
    -------
    (standalone_runs, sweeps_map)
        ``standalone_runs`` is a list of run directories directly under
        ``experiments/``. ``sweeps_map`` maps each ``sweep_*`` directory to
        its list of contained run directories.
    """
    standalone: list[Path] = []
    sweeps: dict[Path, list[Path]] = {}

    if not EXP_DIR.exists():
        return standalone, sweeps

    for p in sorted(EXP_DIR.iterdir()):
        if not p.is_dir():
            continue
        if p.name.startswith("sweep_"):
            runs = [d for d in sorted(p.iterdir()) if is_run_dir(d)]
            if runs:
                sweeps[p] = runs
        elif is_run_dir(p):
            standalone.append(p)

    return standalone, sweeps


def npz_options() -> list[str]:
    """Return all ``data/preprocessed/**/*.npz`` paths as strings (recursive, sorted)."""
    if not PRE_DIR.exists():
        return []
    return sorted(str(p) for p in PRE_DIR.rglob("*.npz"))
