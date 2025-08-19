"""
foxtrot_core.bitlearn.ui.panels.train.panel
===========================================

High-level assembly for the **Train / Sweep** panel.

Composes
--------
- ``helpers.py`` — parsing, cfg I/O, dataset discovery, factories, progress
- ``components.py`` — tabbed widget layout
- ``ui_kit.py`` — shared header + style
- ``bitlearn.core.train.train_episode`` — execution

Folder naming
-------------
- Sweep root: ``experiments/sweep_<experiment_title>_<STAMP>/``
- Episode run: ``experiments[/sweep_...]/run_<experiment_title>_<STAMP>_<TAG>/``

UX fixes in this version
------------------------
- **Refresh** button to re-scan ``data/preprocessed/*.npz`` without reopening panel.
- No duplicate outputs (single, dedicated progress area).
- No horizontal scrollbar while training: status & print logs wrap.
- Nothing hidden behind the progress bar: we avoid using the bar's ``description``.

Public API
----------
- ``launch_train_panel(...)`` — render the training UI and run/sweep models.

Notes
-----
- YAML is reloaded at run-time to honor latest edits from the Config panel.
- A **per-run config snapshot** is written before each episode.
- Global YAML (``training`` / ``model``) is updated after completion.
"""
from __future__ import annotations

# stdlib
import datetime
import re
from pathlib import Path

# third-party
import ipywidgets as w
from IPython.display import display

# local (be resilient to both import roots)
try:
    from bitlearn.ui.widgets.ui_kit import header, ui_style  # old path
except Exception:  # pragma: no cover
    from foxtrot_core.bitlearn.ui.widgets.ui_kit import header, ui_style  # new path

from bitlearn.core.config import TrainingConfig
from bitlearn.core.train import train_episode as _train_ep
from .helpers import (
    BASE_DIR,
    CFG_DEFAULT,
    EXP_DIR,
    TrainProgress,
    callbacks_factory,
    load_cfg,
    model_builder_factory,
    npz_options,  # used by Refresh
    parse_arch,
    parse_floats,
    parse_ints,
    progress_total,
    resolve_labels_for_npz,
    snapshot_run_cfg,
    sweep_combos,
    write_back_global_training,
)
from .components import build_train_ui

__all__ = ["launch_train_panel"]


def _slug(text: str) -> str:
    """Return a filesystem-safe slug for folder names."""
    s = (text or "").strip().replace(" ", "_")
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s) or "experiment"


def launch_train_panel(  # noqa: C901 — UI/controller glue
    *,
    config_path: str | Path | None = None,
    dataset_path: str | Path | None = None,
    lrs: str | None = None,
    epochs: str | None = None,
    batches: str | None = None,
    architectures: str | None = None,
    samples: str | None = None,
    es_patience: str | None = None,
    rlr_patience: str | None = None,
    rlr_factor: str | None = None,
    use_es: bool | None = None,
    use_rlr: bool | None = None,
) -> None:
    """
    Launch the training/sweep widget.

    Behavior
    --------
    - Reloads YAML on run to reflect latest config.
    - Writes a per-run config snapshot before training each episode.
    - Updates global YAML (``training`` / ``model``) after completion.
    """
    # Static chrome
    title = header("Train / Sweep")
    style = ui_style()
    # Extra CSS: wrap long prints & status; kill horizontal scrollbars in Output
    extra_css = w.HTML(
        "<style>"
        ".bl-wrap .bl-status{white-space:normal;word-break:break-all;}"
        ".bl-wrap .jp-OutputArea-output pre{white-space:pre-wrap;word-break:break-word;}"
        "</style>"
    )

    # Load config once for UI defaults
    cfg_path = Path(config_path or CFG_DEFAULT)
    init_cfg = load_cfg(cfg_path)

    # Build widgets (includes a Refresh button next to dataset dropdown)
    ui = build_train_ui(
        init_cfg=init_cfg,
        dataset_path=dataset_path,
        lrs=lrs,
        epochs=epochs,
        batches=batches,
        architectures=architectures,
        samples=samples,
        es_patience=es_patience,
        rlr_patience=rlr_patience,
        rlr_factor=rlr_factor,
        use_es=use_es,
        use_rlr=use_rlr,
    )

    # Wire up Refresh: re-scan data/preprocessed and preserve selection where possible.
    def _refresh(_btn) -> None:
        cur = ui.ds_dd.value
        opts = npz_options()
        ui.ds_dd.options = opts
        # prefer keeping the current selection if it still exists, else keep first item (if any)
        if cur in opts:
            ui.ds_dd.value = cur
        elif opts:
            ui.ds_dd.value = opts[0]

    ui.refresh_btn.on_click(_refresh)

    # Dedicated progress area (prevents duplicate Output widgets in the cell)
    progress_area = w.VBox([])

    # Run handler
    def _run(_btn):  # noqa: C901
        ui.out.clear_output()
        progress_area.children = ()  # clear previous run’s progress UI

        # Reload YAML to reflect latest config
        cfg = load_cfg(cfg_path)

        # Resolve labels based on selected dataset + YAML
        if not ui.ds_dd.value:
            with ui.out:
                print("❌ Please select a dataset (.npz) from data/preprocessed/.")
            return
        ds_path = Path(ui.ds_dd.value)
        labels = resolve_labels_for_npz(ds_path, cfg)
        if not labels:
            with ui.out:
                print("❌ No labels found in dataset / YAML.")
            return

        # Parse hyper-params (string inputs can be sweeps)
        lr_list = parse_floats(ui.lr_txt.value)
        ep_list = parse_ints(ui.ep_txt.value)
        bs_list = parse_ints(ui.bs_txt.value)
        arch_list = parse_arch(ui.arch_txt.value)
        samp_list = parse_ints(ui.samp_txt.value or "")

        try:
            es_pat = int(float(ui.esp_txt.value))
            r_pat = int(float(ui.rlp_txt.value))
            r_fac = float(ui.rlf_txt.value)
        except Exception:
            with ui.out:
                print("❌ Invalid callback parameters.")
            return

        # Sweep setup
        combos = list(
            sweep_combos(lr_list, bs_list, ep_list, samp_list or None, arch_list)
        )
        is_sweep = len(combos) > 1
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

        exp_title = cfg["dataset"].get("name", "experiment")
        exp_slug = _slug(exp_title)

        # Root folder naming
        run_root = EXP_DIR / (f"sweep_{exp_slug}_{stamp}" if is_sweep else "")
        run_root.mkdir(parents=True, exist_ok=True)

        # Progress UI (accurate total for mixed epochs)
        total_steps = progress_total(labels, combos)
        pbar = w.IntProgress(min=0, max=total_steps, layout={"width": "80%"})
        status = w.HTML("")  # HTML wraps; avoid truncation & scrollbars
        status.layout.width = "100%"
        status.add_class("bl-status")
        progress_area.children = (pbar, status)

        # Iterate sweep
        for combo in combos:
            arch = list(combo.layers)

            # Swap-in builder/callbacks for current arch & settings
            def _builder(in_d, out_b, *, lr: float, _layers=arch):
                return model_builder_factory(list(_layers))(in_d, out_b, lr)

            def _std_cbs():
                return callbacks_factory(
                    use_es=ui.es_chk.value,
                    es_patience=es_pat,
                    use_rlr=ui.rlr_chk.value,
                    rlr_factor=r_fac,
                    rlr_patience=r_pat,
                )()

            # Patch train module hooks
            import bitlearn.core.train as _tmod  # local to avoid import at module import-time

            _tmod._build_model = _builder  # type: ignore[attr-defined]
            _tmod._std_callbacks = _std_cbs  # type: ignore[attr-defined]

            tag = f"arch{'x'.join(map(str, arch))}_lr{combo.lr}_bs{combo.batch}_ep{combo.epochs}"
            if combo.sample_n:
                tag += f"_ns{combo.sample_n}"

            # Episode/run directory naming
            run_name = f"run_{exp_slug}_{stamp}_{tag}"
            run_dir = (run_root / run_name) if is_sweep else (EXP_DIR / run_name)
            run_dir.mkdir(parents=True, exist_ok=True)

            # Snapshot YAML for this run *before* training
            snapshot_run_cfg(
                cfg,
                run_dir,
                lr=combo.lr,
                epochs=combo.epochs,
                batch=combo.batch,
                sample_n=combo.sample_n,
                layers=arch,
                ds_path=ds_path,
                labels=labels,
                use_es=ui.es_chk.value,
                es_pat=es_pat,
                use_rlr=ui.rlr_chk.value,
                rlr_pat=r_pat,
                rlr_fac=r_fac,
            )

            # Train each label
            tr_cfg = TrainingConfig(
                dataset_npz=ds_path,
                output_dir=run_dir,
                epochs=combo.epochs,
                batch_size=combo.batch,
                learning_rate=combo.lr,
                sample_n=combo.sample_n or None,
            )
            for lbl in labels:
                _train_ep(
                    tr_cfg,
                    single_label=lbl,
                    extra_cb=TrainProgress(pbar, status, f"{lbl}[{tag}]", combo.epochs),
                )

        # Done
        pbar.bar_style = "success"
        pbar.description = "done"
        status.value = "✓ training complete"

        # Persist widget hyper-parameters to the global YAML (strings preserved)
        write_back_global_training(
            cfg_path,
            cfg,
            lr_txt=ui.lr_txt.value,
            ep_txt=ui.ep_txt.value,
            bs_txt=ui.bs_txt.value,
            samp_txt=ui.samp_txt.value,
            es_pat_txt=ui.esp_txt.value,
            rlr_pat_txt=ui.rlp_txt.value,
            rlr_fac_txt=ui.rlf_txt.value,
            use_es=ui.es_chk.value,
            use_rlr=ui.rlr_chk.value,
            arch_txt=ui.arch_txt.value,
        )
        with ui.out:
            root_shown = (
                run_root.relative_to(BASE_DIR)
                if is_sweep
                else EXP_DIR.relative_to(BASE_DIR)
            )
            print("✅ results:", root_shown)
            print("💾 hyper-parameters saved to", cfg_path)

    ui.run_btn.on_click(_run)

    # Assemble (single Output + a fixed progress area to avoid duplicate displays)
    root = w.VBox(
        [
            title,
            style,
            extra_css,
            ui.tabs,
            w.HBox([ui.run_btn]),  # keep actions tidy if more buttons are added later
            progress_area,
            ui.out,
        ],
        layout={"align_items": "stretch"},
    )
    root.add_class("bl-wrap")
    display(root)
