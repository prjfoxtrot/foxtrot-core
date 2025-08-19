"""
foxtrot_core.bitlearn.ui.panels.train.components
================================================

UI components for the **Train / Sweep** panel (plain tabs; no framed/expandable tabs).

This module builds a tabbed layout and returns a typed bundle of widgets for the
controller in ``panel.py``. Tab content is intentionally unstyled so it renders
consistently across classic Jupyter and JupyterLab frontends.

What’s here
-----------
- Data tab           → dataset selector + **Refresh** button
- Hyper-params tab   → LR / Batch / Epochs / Sample-n (fluid rows)
- Model & CBs tab    → hidden layers + Early-Stopping / ReduceLR toggles

Public API
----------
- build_train_ui(init_cfg, **overrides) -> TrainUI

Examples
--------
>>> # doctest: +SKIP
>>> ui = build_train_ui(init_cfg={"training": {}, "model": {}})
>>> display(ui.tabs, ui.run_btn, ui.out)
"""
from __future__ import annotations

# stdlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

# third-party
import ipywidgets as w

# local
from .helpers import npz_options

__all__ = ["TrainUI", "build_train_ui"]


@dataclass
class TrainUI:
    """
    Strongly-typed bundle of train widgets used by the controller.

    Attributes
    ----------
    ds_dd
        Dataset NPZ dropdown.
    refresh_btn
        Refresh datasets (re-scans filesystem).
    lr_txt, ep_txt, bs_txt, samp_txt
        Hyper-parameter inputs (text for flexible list/sweep syntax).
    arch_txt
        Hidden-layer layout string (e.g., ``"{512,256}"``).
    es_chk, esp_txt
        Early-Stopping toggle and patience.
    rlr_chk, rlp_txt, rlf_txt
        Reduce-LR toggle, patience, and factor.
    tabs
        Top-level Tab widget containing the three sections.
    run_btn
        Primary action button for the controller.
    out
        Output area for logs/messages.
    """

    # Data
    ds_dd: w.Dropdown
    refresh_btn: w.Button
    # Hyper-params
    lr_txt: w.Text
    ep_txt: w.Text
    bs_txt: w.Text
    samp_txt: w.Text
    # Model & callbacks
    arch_txt: w.Text
    es_chk: w.Checkbox
    esp_txt: w.Text
    rlr_chk: w.Checkbox
    rlp_txt: w.Text
    rlf_txt: w.Text
    # Containers
    tabs: w.Tab
    # Actions/outputs
    run_btn: w.Button
    out: w.Output


def build_train_ui(
    *,
    init_cfg: Dict,
    dataset_path: Optional[str | Path] = None,
    lrs: Optional[str] = None,
    epochs: Optional[str] = None,
    batches: Optional[str] = None,
    architectures: Optional[str] = None,
    samples: Optional[str] = None,
    es_patience: Optional[str] = None,
    rlr_patience: Optional[str] = None,
    rlr_factor: Optional[str] = None,
    use_es: Optional[bool] = None,
    use_rlr: Optional[bool] = None,
) -> TrainUI:
    """
    Build the Train panel UI and return references to all interactive widgets.

    Parameters
    ----------
    init_cfg
        Dict with at least ``training`` and ``model`` sections used for defaults.
    dataset_path
        Optional dataset NPZ path to preselect/append to the dropdown.
    lrs, epochs, batches, architectures, samples
        Optional override strings for the corresponding fields. If ``None``,
        values are derived from ``init_cfg``.
    es_patience, rlr_patience, rlr_factor
        Optional override strings for callback params.
    use_es, use_rlr
        Optional booleans to force-enable/disable the callbacks.

    Returns
    -------
    TrainUI
        A typed bundle of widgets to be wired by the controller.
    """

    def _pref(
        override: Optional[str | bool], section: Dict, key: str, fallback: object
    ) -> str:
        """Resolve a text default: explicit override → section[key] → fallback."""
        val = override if override is not None else section.get(key, fallback)
        return str(val)

    # ── Data tab ───────────────────────────────────────────────────── #
    ds_dd = w.Dropdown(
        options=npz_options(),
        description="dataset",
        style={"description_width": "initial"},
    )
    if dataset_path:
        p = str(dataset_path)
        if p not in ds_dd.options:
            ds_dd.options = list(ds_dd.options) + [p]
        ds_dd.value = p

    # Dropdown grows/shrinks; keep inside the row
    ds_dd.layout.flex = "1 1 0%"
    ds_dd.layout.min_width = "0"
    ds_dd.layout.width = "auto"

    # Fixed-width refresh button
    refresh_btn = w.Button(description="Refresh", icon="refresh", button_style="info")
    refresh_btn.layout.width = "180px"
    refresh_btn.layout.min_width = "180px"
    refresh_btn.layout.flex = "0 0 180px"

    data_row = w.HBox([ds_dd, refresh_btn], layout={"align_items": "center"})
    data_tab = w.VBox([data_row])

    # ── Hyper-params tab (fluid rows) ──────────────────────────────── #
    lr_txt = w.Text(
        _pref(lrs, init_cfg.get("training", {}), "learning_rate", "1e-3"),
        description="learning rates",
    )
    ep_txt = w.Text(
        _pref(epochs, init_cfg.get("training", {}), "epochs", "10"),
        description="epochs",
    )
    bs_txt = w.Text(
        _pref(batches, init_cfg.get("training", {}), "batch_size", "64"),
        description="batch sizes",
    )
    samp_txt = w.Text(
        _pref(samples, init_cfg.get("training", {}), "sample_n", ""),
        description="# samples",
    )

    for wdg in (lr_txt, bs_txt, ep_txt, samp_txt):
        wdg.layout.flex = "1 1 0%"
        wdg.layout.min_width = "0"
        wdg.layout.width = "auto"

    row1 = w.HBox([lr_txt, bs_txt])
    row2 = w.HBox([ep_txt, samp_txt])
    hp_tab = w.VBox([row1, row2])

    # ── Model & callbacks tab ──────────────────────────────────────── #
    arch_txt = w.Text(
        _pref(architectures, init_cfg.get("model", {}), "hidden_layers", "{512,256}"),
        description="hidden layers",
    )
    arch_txt.layout.flex = "1 1 0%"
    arch_txt.layout.min_width = "0"
    arch_txt.layout.width = "auto"

    # Resolve toggles with explicit kwarg > init_cfg > defaults
    es_default = bool(init_cfg.get("training", {}).get("use_es", True))
    rlr_default = bool(init_cfg.get("training", {}).get("use_rlr", True))
    es_chk = w.Checkbox(
        es_default if use_es is None else bool(use_es), description="Early-Stopping"
    )
    esp_txt = w.Text(
        _pref(es_patience, init_cfg.get("training", {}), "es_patience", "100"),
        description="ES patience",
    )

    rlr_chk = w.Checkbox(
        rlr_default if use_rlr is None else bool(use_rlr), description="Reduce-LR"
    )
    rlp_txt = w.Text(
        _pref(rlr_patience, init_cfg.get("training", {}), "rlr_patience", "50"),
        description="RLR patience",
    )
    rlf_txt = w.Text(
        _pref(rlr_factor, init_cfg.get("training", {}), "rlr_factor", "0.8"),
        description="RLR factor",
    )

    # Auto-hide extras when toggles are off (ensure initial state is applied)
    def _sync_es(_=None) -> None:
        esp_txt.layout.display = None if es_chk.value else "none"

    def _sync_rlr(_=None) -> None:
        disp = None if rlr_chk.value else "none"
        rlp_txt.layout.display = disp
        rlf_txt.layout.display = disp

    es_chk.observe(_sync_es, "value")
    rlr_chk.observe(_sync_rlr, "value")
    _sync_es()
    _sync_rlr()

    # Keep checkboxes compact; inputs expand
    es_chk.layout.flex = "0 0 auto"
    esp_txt.layout.flex = "1 1 0%"
    esp_txt.layout.min_width = "0"
    esp_txt.layout.width = "auto"

    rlr_chk.layout.flex = "0 0 auto"
    for wdg in (rlp_txt, rlf_txt):
        wdg.layout.flex = "1 1 0%"
        wdg.layout.min_width = "0"
        wdg.layout.width = "auto"

    mdl_tab = w.VBox(
        [
            arch_txt,
            w.HTML("<b>Callbacks</b>"),
            w.HBox([es_chk, esp_txt]),
            w.HBox([rlr_chk, rlp_txt, rlf_txt]),
        ]
    )

    # ── Tabs (plain) ───────────────────────────────────────────────── #
    tabs = w.Tab(children=[data_tab, hp_tab, mdl_tab])
    tabs.set_title(0, "Data")
    tabs.set_title(1, "Hyper-params")
    tabs.set_title(2, "Model & CBs")

    run_btn = w.Button(description="Run", button_style="success")
    out = w.Output()

    return TrainUI(
        ds_dd=ds_dd,
        refresh_btn=refresh_btn,
        lr_txt=lr_txt,
        ep_txt=ep_txt,
        bs_txt=bs_txt,
        samp_txt=samp_txt,
        arch_txt=arch_txt,
        es_chk=es_chk,
        esp_txt=esp_txt,
        rlr_chk=rlr_chk,
        rlp_txt=rlp_txt,
        rlf_txt=rlf_txt,
        tabs=tabs,
        run_btn=run_btn,
        out=out,
    )
