"""
foxtrot_core.bitlearn.ui.panels.config.panel
============================================

High-level assembly for the **Config** editor panel.

This module composes:
- YAML helpers (``fs.py``)
- Card components (``components.py``)
- Shared UI kit elements (``ui_kit.py``)

Public API
----------
- launch_config_panel(cfg_path=Path("config.yaml"), experiment_title=None, dataset_name=None,
  feature_dim=None, labels=None)

Notes
-----
- ``dataset.name`` in YAML is surfaced as **Experiment title** in the UI.
- Only the ``dataset`` block is merged and written on save, preserving other keys.

Examples
--------
>>> # doctest: +SKIP
>>> from foxtrot_core.bitlearn.ui.panels.config.panel import launch_config_panel
>>> launch_config_panel(cfg_path="config.yaml")
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Tuple

import ipywidgets as w
from IPython.display import display

# Be resilient to either import style for the UI kit
try:
    from bitlearn.ui.widgets.ui_kit import header, ui_style  # old path
except ImportError:  # pragma: no cover
    from foxtrot_core.bitlearn.ui.widgets.ui_kit import header, ui_style  # new path

from .components import build_cards_row, build_dataset_card, build_labels_card
from .fs import defaults_from_yaml, merge_dataset_block

__all__ = ["launch_config_panel"]


def launch_config_panel(
    *,
    cfg_path: str | Path = Path("config.yaml"),
    experiment_title: str | None = None,
    # Back-compat alias (overrides YAML but is superseded by experiment_title)
    dataset_name: str | None = None,
    feature_dim: int | None = None,
    labels: Dict[str, int] | Iterable[Tuple[str, int]] | None = None,
) -> None:
    """
    Launch the configuration editor widget (modular, card-based layout).

    Parameters
    ----------
    cfg_path
        Path to the YAML file to read/write.
    experiment_title
        Optional session-default for ``dataset.name`` shown as **Experiment title**.
    dataset_name
        Deprecated alias for ``experiment_title`` (kept for back-compat).
    feature_dim
        Optional session-default for ``dataset.feature_dim``.
    labels
        Optional session-default for label bit-widths as ``{name: bits}`` or
        an iterable of ``(name, bits)`` tuples.

    Returns
    -------
    None
        Displays the interactive panel in Jupyter.
    """
    cfg_path = Path(cfg_path)

    # Resolve the preferred experiment_title (support legacy kwarg).
    experiment_title = (
        experiment_title if experiment_title is not None else dataset_name
    )

    # Compute defaults with kwargs > YAML resolution.
    name_def, dim_def, labels_def = defaults_from_yaml(
        cfg_path=cfg_path,
        experiment_title=experiment_title,
        feature_dim=feature_dim,
        labels=labels,
    )

    # Static chrome
    title = header("Project Configuration")
    style = ui_style()

    # Cards
    ds_card, txt_title, int_dim = build_dataset_card(name_def, dim_def)
    lbl_editor = build_labels_card(labels_def)

    # Controls & status
    save_btn = w.Button(
        description="Save",
        icon="save",
        button_style="success",
        tooltip="Write dataset settings to YAML",
    )
    status_out = w.Output(layout={"border": "1px solid #ddd", "padding": "6px"})

    def _on_save_click(_: w.Button) -> None:
        """Persist the Dataset block to the YAML file and report status."""
        status_out.clear_output()
        try:
            merge_dataset_block(
                cfg_path=cfg_path,
                name=txt_title.value,
                feature_dim=int_dim.value,
                labels=lbl_editor.get_labels(),
            )
            with status_out:
                print("✅ Saved →", cfg_path)
        except Exception as exc:  # keep broad to surface any YAML/IO errors in UI
            with status_out:
                print("❌", exc)

    save_btn.on_click(_on_save_click)

    # Assemble
    root = w.VBox(
        [
            title,
            style,
            build_cards_row(ds_card, lbl_editor.widget),
            save_btn,
            status_out,
        ],
        layout={"align_items": "stretch"},
    )
    root.add_class("bl-wrap")
    display(root)
