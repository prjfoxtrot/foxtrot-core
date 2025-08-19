"""
foxtrot_core.bitlearn.ui.panels.test.panel
==========================================

High-level assembly for the **Test / Evaluate** panel.

Supports evaluating:
- one **Label** (single model directory)
- a whole **Run** (all labels in a run directory)
- a whole **Sweep** (all runs × labels under a sweep_* directory)

For each evaluated label, the evaluator writes:

- ``<label_dir>/test/metrics.json``
- ``<label_dir>/test/errors.csv``

and the panel prints a concise summary per target.

Notes
-----
- Heavy/runtime deps (TensorFlow) are imported lazily via the evaluate API.
- This module contains UI/state wiring only; filesystem discovery lives in
  sibling ``fs.py`` and view builders in ``components.py``.

Public API
----------
- launch_test_panel(model_path=None, test_npz=None)

Examples
--------
>>> from foxtrot_core.bitlearn.ui.panels.test import launch_test_panel  # doctest: +SKIP
>>> launch_test_panel()  # doctest: +SKIP
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import ipywidgets as w
from IPython.display import display

# Be resilient to either import style
try:
    from bitlearn.core.evaluate import evaluate_episode  # old path
    from bitlearn.ui.widgets.ui_kit import header, ui_style, card  # old path
except Exception:  # pragma: no cover
    from foxtrot_core.bitlearn.core.evaluate import evaluate_episode  # new path
    from foxtrot_core.bitlearn.ui.widgets.ui_kit import (  # new path
        header,
        ui_style,
        card,
    )

from . import fs
from .components import (
    BuildResult,
    build_breadcrumb,
    build_root_view,
    build_run_view,
    build_sweep_view,
)

__all__ = ["launch_test_panel"]


# ───────────────────────────── types/state ───────────────────────────── #
@dataclass
class PanelState:
    """
    Mutable navigation state for the panel.

    Attributes
    ----------
    level
        0 = root, 1 = runs-for-sweep, 2 = labels-for-run.
    group
        "sweeps" | "standalone" | None.
    sweep
        Selected sweep directory (if any).
    run
        Selected run directory (if any).
    label
        Selected label directory (if any).
    """

    level: int = 0
    group: str | None = None
    sweep: Optional[Path] = None
    run: Optional[Path] = None
    label: Optional[Path] = None


# ───────────────────────────── entry point ───────────────────────────── #
def launch_test_panel(
    *,
    model_path: str | Path | None = None,
    test_npz: str | Path | None = None,
) -> None:
    """
    Launch the Test/Evaluate panel.

    Parameters
    ----------
    model_path
        Optional preselection. Can point to a label dir, a run dir, a sweep dir,
        or a ``model.keras`` file.
    test_npz
        Optional preselection for the test NPZ in ``data/preprocessed/``.
    """
    state = PanelState()

    # ── chrome ──
    title = header("Evaluate Model")
    style = ui_style()
    bc_container = w.HBox()
    view_box = w.VBox()

    # Scope selector (set by level)
    scope_tb = w.ToggleButtons(
        options=[], description="Scope", layout={"width": "auto"}
    )

    # Test-set dropdown (styled like the Preprocess panel)
    ds_dd = w.Dropdown(
        options=fs.npz_options(),
        description="Test set",
        style={"description_width": "initial"},
        layout={"width": "99%", "margin": "0 4px 8px 0"},
    )
    testset_card = card("Test set", [ds_dd])

    # Threshold control (exposed; evaluator defaults to 0.5)
    thr_in = w.FloatSlider(
        value=0.5,
        min=0.0,
        max=1.0,
        step=0.01,
        readout_format=".2f",
        description="Threshold",
        style={"description_width": "initial"},
        layout={"width": "99%", "margin": "0 4px 0 0"},
    )
    threshold_card = card("Decision threshold", [thr_in])

    # Respect provided test_npz if it lives under preprocessed dir
    if test_npz:
        try:
            t = str(test_npz)
            if (
                Path(t).resolve().parent == fs.PRE_DIR.resolve()
                and t not in ds_dd.options
            ):
                ds_dd.options = list(ds_dd.options) + [t]
            ds_dd.value = t
        except Exception:
            pass

    # Footer actions / status
    refresh_btn = w.Button(description="Refresh", icon="refresh", button_style="info")
    eval_btn = w.Button(
        description="Evaluate", icon="check", button_style="success", disabled=True
    )
    selected_lbl = w.HTML("<i>No target selected.</i>")
    out = w.Output(layout={"border": "1px solid #ddd", "padding": "6px"})
    pbar = w.IntProgress(min=0, max=1, value=0, layout={"width": "60%"})
    pbar.layout.display = "none"

    # ───────────────────────── breadcrumb ───────────────────────── #
    def _render_breadcrumb() -> None:
        crumb = build_breadcrumb(
            group=state.group,
            level=state.level,
            sweep=state.sweep,
            run=state.run,
            go_root=lambda: set_level(0),
            go_sweep=lambda s: set_level(1, sweep=s),
            go_run=lambda r: set_level(2, run=r),
        )
        bc_container.children = (crumb.widget,)

    def set_group(group: str | None) -> None:
        state.group = group

    def goto_run(run_dir: Path) -> None:
        if run_dir.parent.name.startswith("sweep_"):
            set_group("sweeps")
            state.sweep = run_dir.parent
        else:
            set_group("standalone")
            state.sweep = None
        set_level(2, run=run_dir)

    def goto_sweep(sweep_dir: Path) -> None:
        set_group("sweeps")
        set_level(1, sweep=sweep_dir)

    # ───────────── helpers (scope & enablement) ───────────── #
    def _targets_for_scope() -> list[Path]:
        """Return the list of label directories to evaluate for the current scope."""
        if scope_tb.value == "label":
            return [state.label] if state.label else []
        if scope_tb.value == "run":
            return fs.label_dirs(state.run) if state.run else []
        if scope_tb.value == "sweep":
            if not state.sweep:
                return []
            runs = [d for d in sorted(state.sweep.iterdir()) if fs.is_run_dir(d)]
            labels: list[Path] = []
            for r in runs:
                labels.extend(fs.label_dirs(r))
            return labels
        return []

    def _update_enablement(*_):
        if scope_tb.value == "label":
            eval_btn.disabled = state.label is None
        elif scope_tb.value == "run":
            eval_btn.disabled = state.run is None
        elif scope_tb.value == "sweep":
            eval_btn.disabled = state.sweep is None
        else:
            eval_btn.disabled = True

    scope_tb.observe(_update_enablement, "value")

    # ───────────── builders per level ───────────── #
    def build_level0() -> BuildResult:
        standalone, sweeps = fs.scan_experiments()
        return build_root_view(
            standalone_runs=standalone,
            sweeps_map=sweeps,
            on_run=goto_run,
            on_sweep=goto_sweep,
        )

    def build_level1(sweep_dir: Path) -> BuildResult:
        runs = [d for d in sorted(sweep_dir.iterdir()) if fs.is_run_dir(d)]
        return build_sweep_view(sweep_dir=sweep_dir, runs=runs, on_run=goto_run)

    def build_level2(run_dir: Path) -> BuildResult:
        def _on_label_change(p: Path) -> None:
            state.label = p
            _update_enablement()
            selected_lbl.value = f"<b>Selected:</b> {p}"

        labels = fs.label_dirs(run_dir)
        return build_run_view(
            run_dir=run_dir, labels=labels, on_label_change=_on_label_change
        )

    # ───────────── level switcher ───────────── #
    def set_level(
        level: int,
        *,
        sweep: Optional[Path] = None,
        run: Optional[Path] = None,
    ) -> None:
        state.level = level

        if sweep is not None:
            state.sweep = sweep
        elif state.group != "sweeps" or level < 1:
            state.sweep = None

        if run is not None:
            state.run = run
        elif level < 2:
            state.run = None

        state.label = None
        selected_lbl.value = "<i>No target selected.</i>"

        if level == 0:
            br = build_level0()
            scope_tb.options = []
            scope_tb.value = None
        elif level == 1 and state.group == "sweeps" and (sweep or state.sweep):
            br = build_level1(Path(sweep or state.sweep))  # type: ignore[arg-type]
            scope_tb.options = ["sweep"]
            scope_tb.value = "sweep"
            selected_lbl.value = f"<b>Selected sweep:</b> {state.sweep}"
        elif level == 2 and (run or state.run):
            br = build_level2(Path(run or state.run))  # type: ignore[arg-type]
            opts = ["label", "run"] + (["sweep"] if state.group == "sweeps" else [])
            scope_tb.options = opts
            scope_tb.value = "label"
        else:
            br = BuildResult(widget=w.HTML("<i>Invalid state</i>"))
            scope_tb.options = []
            scope_tb.value = None

        view_box.children = (br.widget,)
        _render_breadcrumb()
        _update_enablement()

    # ───────────── preselect path (if provided) ───────────── #
    def apply_preselect(mp: Optional[Path]) -> None:
        if mp is None:
            set_group(None)
            set_level(0)
            return

        p = mp
        try:
            if p.name == "model.keras":
                p = p.parent
        except Exception:
            pass

        if (p / "model.keras").exists():  # label dir
            parent_run = p.parent
            if parent_run.parent.name.startswith("sweep_"):
                set_group("sweeps")
                state.sweep = parent_run.parent
            else:
                set_group("standalone")
                state.sweep = None
            set_level(2, run=parent_run)
            return

        if fs.is_run_dir(p):  # run dir
            if p.parent.name.startswith("sweep_"):
                set_group("sweeps")
                state.sweep = p.parent
            else:
                set_group("standalone")
                state.sweep = None
            set_level(2, run=p)
            return

        if p.is_dir() and p.name.startswith("sweep_"):  # sweep dir
            set_group("sweeps")
            set_level(1, sweep=p)
            return

        set_group(None)
        set_level(0)

    preselect_path: Optional[Path] = None
    if model_path:
        try:
            preselect_path = Path(model_path)
        except Exception:
            preselect_path = None
    apply_preselect(preselect_path)

    # ───────────── actions ───────────── #
    def _refresh(_):
        # Rebuild the current view and refresh NPZ options without losing selection.
        cur_level = int(state.level)
        cur_npz = ds_dd.value
        ds_dd.options = fs.npz_options()
        if cur_npz in ds_dd.options:
            ds_dd.value = cur_npz
        set_level(cur_level, sweep=state.sweep, run=state.run)

    refresh_btn.on_click(_refresh)

    def _evaluate(_):
        out.clear_output()
        targets = _targets_for_scope()
        if not targets:
            with out:
                print("❌ Nothing to evaluate for the chosen scope.")
            return
        if not ds_dd.value:
            with out:
                print("❌ Please select a test set (.npz) from data/preprocessed/.")
            return

        pbar.min = 0
        pbar.max = len(targets)
        pbar.value = 0
        pbar.bar_style = ""
        pbar.description = ""
        pbar.layout.display = None

        ok, fail = 0, 0
        for lbl_dir in targets:
            try:
                res = evaluate_episode(
                    Path(lbl_dir), Path(ds_dd.value), threshold=float(thr_in.value)
                )
                ok += 1
                with out:
                    print(
                        f"✅ {lbl_dir} → "
                        f"acc={res.metrics['accuracy']:.3f} "
                        f"f1={res.metrics['f1']:.3f} "
                        f"errors={res.n_errors}/{res.n_samples} "
                        f"({res.metrics['label_error_rate']:.3%}) "
                        f"[{res.errors_csv}]"
                    )
            except Exception as exc:
                fail += 1
                with out:
                    print(f"❌ {lbl_dir}: {exc}")
            finally:
                pbar.value += 1

        pbar.bar_style = "success"
        with out:
            print(f"— done —  ok={ok}, failed={fail}")

    eval_btn.on_click(_evaluate)

    # ───────────── assemble ───────────── #
    controls = w.HBox([refresh_btn, eval_btn])

    root = w.VBox(
        [
            title,
            style,
            bc_container,
            view_box,
            w.HTML("<hr style='border:none;border-top:1px solid #ddd;margin:8px 0;'>"),
            w.HBox([scope_tb], layout={"align_items": "center"}),
            w.HBox([testset_card, threshold_card]),
            pbar,
            controls,
            selected_lbl,
            out,
        ],
        layout={"align_items": "stretch"},
    )
    root.add_class("bl-wrap")
    display(root)
