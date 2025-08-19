"""
foxtrot_core.bitlearn.ui.panels.config.fs
=========================================

Filesystem + YAML helpers for the Config panel.

This module provides small, UI-agnostic utilities to read/merge YAML,
normalize `labels` inputs, and compute default values for the panel.

Notes
-----
- Strictly stateless: **no** widgets or UI state.
- YAML is read/written with ``yaml.safe_*`` and kept human-friendly.
- Non-mapping / empty YAML loads are treated as ``{}`` for resilience.

Public API
----------
- load_yaml(path)
- merge_dataset_block(cfg_path, name, feature_dim, labels)
- normalize_labels(labels)
- defaults_from_yaml(cfg_path, experiment_title=None, feature_dim=None, labels=None)

Examples
--------
>>> # doctest: +SKIP
>>> cfg = load_yaml(Path("config.yaml"))
>>> name, dim, lbls = defaults_from_yaml(cfg_path=Path("config.yaml"))
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import yaml

__all__ = [
    "load_yaml",
    "merge_dataset_block",
    "normalize_labels",
    "defaults_from_yaml",
]


def load_yaml(path: Path) -> dict:
    """
    Load YAML from *path*.

    Returns an empty dict if the file is missing or if the top-level
    YAML object is not a mapping.

    Parameters
    ----------
    path
        YAML file path.

    Returns
    -------
    dict
        Parsed mapping (possibly empty).
    """
    try:
        data = yaml.safe_load(path.read_text())
    except FileNotFoundError:
        return {}
    except Exception:
        # Surface parse errors to the caller; keep behavior explicit.
        raise
    return data if isinstance(data, dict) else {}


def merge_dataset_block(
    *,
    cfg_path: Path,
    name: str,
    feature_dim: int,
    labels: Dict[str, int] | Iterable[Tuple[str, int]],
) -> dict:
    """
    Merge only the **dataset** section in ``cfg_path`` and write the file.

    The field ``dataset.name`` is treated as the **Experiment Title** in the UI.

    Parameters
    ----------
    cfg_path
        YAML file to update (created if absent).
    name
        Experiment title to persist under ``dataset.name``. If falsy, preserves
        the existing name or falls back to ``"experiment"``.
    feature_dim
        Input feature width (coerced to ``int``).
    labels
        Mapping or iterable of ``(name, bits)`` pairs. Values are coerced to ``int``.

    Returns
    -------
    dict
        The updated in-memory YAML object (post-write).
    """
    current = load_yaml(cfg_path)
    current.setdefault("dataset", {})

    lbl_list = normalize_labels(labels)
    lbl_map = {k: int(v) for k, v in lbl_list}

    current["dataset"].update(
        {
            "name": (name or current["dataset"].get("name") or "experiment"),
            "feature_dim": int(feature_dim),
            "labels": lbl_map,
        }
    )

    cfg_path.write_text(
        yaml.safe_dump(
            current,
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
            indent=2,
        )
    )
    return current


def normalize_labels(
    labels: Dict[str, int] | Iterable[Tuple[str, int]] | None
) -> List[Tuple[str, int]]:
    """
    Normalize labels to a list of ``(name, bits)`` tuples.

    Parameters
    ----------
    labels
        Either a dict of ``name → bits`` or an iterable of pairs.
        ``None`` or empty values result in an empty list.

    Returns
    -------
    list of tuple
        Normalized list of ``(name, int(bits))``.
    """
    if not labels:
        return []
    if isinstance(labels, dict):
        return [(str(k), int(v)) for k, v in labels.items()]
    return [(str(n), int(b)) for n, b in labels]


def defaults_from_yaml(
    *,
    cfg_path: Path,
    experiment_title: str | None = None,
    feature_dim: int | None = None,
    labels: Dict[str, int] | Iterable[Tuple[str, int]] | None = None,
) -> tuple[str, int, List[Tuple[str, int]]]:
    """
    Compute UI defaults with precedence: kwargs override YAML.

    Parameters
    ----------
    cfg_path
        YAML file to read for defaults.
    experiment_title
        Optional override for the experiment title.
    feature_dim
        Optional override for feature dimension.
    labels
        Optional override for labels (dict or iterable of pairs).

    Returns
    -------
    tuple
        ``(experiment_title, feature_dim, labels_list)`` where:
        - ``experiment_title`` is ``str`` (``""`` if missing),
        - ``feature_dim`` is ``int`` (defaults to ``128`` if missing),
        - ``labels_list`` is ``List[Tuple[str, int]]``.
    """
    cfg = load_yaml(cfg_path)
    ds = cfg.get("dataset", {}) if isinstance(cfg.get("dataset", {}), dict) else {}

    name = experiment_title if experiment_title is not None else (ds.get("name") or "")
    dim = int(feature_dim if feature_dim is not None else ds.get("feature_dim", 128))
    lbls = normalize_labels(labels if labels is not None else ds.get("labels", {}))

    return name, dim, lbls
