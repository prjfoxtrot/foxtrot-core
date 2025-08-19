"""
foxtrot_core.bitlearn.ui.panels.test.components
===============================================

Composable UI building blocks for the **Test** panel.

These builders create ipywidgets only. They are *pure*: navigation and
side-effects are passed in as callables; no global state is mutated.

This module provides:
- ``BuildResult`` — container for a built view.
- ``build_root_view`` — list standalone runs and sweeps.
- ``build_sweep_view`` — list runs within a sweep.
- ``build_run_view`` — list labels within a run and emit selection.
- ``build_breadcrumb`` — breadcrumb reflecting current location.

Notes
-----
- Lambdas in loops bind defaults (``r=run``) to avoid late binding.
- Imports are resilient to either ``bitlearn`` alias or full package path.

Public API
----------
- BuildResult
- build_root_view(standalone_runs, sweeps_map, on_run, on_sweep)
- build_sweep_view(sweep_dir, runs, on_run)
- build_run_view(run_dir, labels, on_label_change)
- build_breadcrumb(group, level, sweep, run, go_root, go_sweep, go_run)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import ipywidgets as w

# Be resilient to either import style (top-level alias or full dotted path)
try:  # old/alias path
    from bitlearn.ui.widgets.ui_kit import Breadcrumb, card, row
except Exception:  # pragma: no cover
    from foxtrot_core.bitlearn.ui.widgets.ui_kit import Breadcrumb, card, row

__all__ = [
    "BuildResult",
    "build_root_view",
    "build_sweep_view",
    "build_run_view",
    "build_breadcrumb",
]


@dataclass
class BuildResult:
    """
    Container for a view build output.

    Parameters
    ----------
    widget
        Root widget to render for this view.
    initial_label
        If the view selects a label (radio), the initially selected label path.
    radio
        The radio widget (if any) used for label selection.
    """

    widget: w.Widget
    initial_label: Optional[Path] = None
    radio: Optional[w.RadioButtons] = None


def build_root_view(
    *,
    standalone_runs: Sequence[Path],
    sweeps_map: dict[Path, Sequence[Path]],
    on_run: Callable[[Path], None],
    on_sweep: Callable[[Path], None],
) -> BuildResult:
    """
    Return a view with **Standalone runs** and **Sweeps** cards.

    Parameters
    ----------
    standalone_runs
        Direct run directories (each contains one or more label subdirs).
    sweeps_map
        Mapping from sweep directory → sequence of run directories.
    on_run
        Callback invoked when a run is chosen.
    on_sweep
        Callback invoked when a sweep is chosen.

    Returns
    -------
    BuildResult
        Contains the composed row widget with two cards.
    """
    # Standalone runs
    st_items: List[w.Widget] = []
    if standalone_runs:
        for run in standalone_runs:
            btn = w.Button(description=run.name, tooltip=str(run))
            btn.on_click(lambda _b, r=run: on_run(r))  # bind current run
            st_items.append(btn)
    else:
        st_items.append(w.HTML("<i>None</i>"))
    st_card = card("Standalone runs", st_items)

    # Sweeps
    sw_items: List[w.Widget] = []
    if sweeps_map:
        for sw, runs in sweeps_map.items():
            label = f"{sw.name} ({len(runs)} runs)"
            btn = w.Button(description=label, tooltip=str(sw))
            btn.on_click(lambda _b, s=sw: on_sweep(s))  # bind current sweep
            sw_items.append(btn)
    else:
        sw_items.append(w.HTML("<i>None</i>"))
    sw_card = card("Sweeps", sw_items)

    return BuildResult(widget=row([st_card, sw_card]))


def build_sweep_view(
    *,
    sweep_dir: Path,
    runs: Sequence[Path],
    on_run: Callable[[Path], None],
) -> BuildResult:
    """
    Return a single card listing runs for a given sweep.

    Parameters
    ----------
    sweep_dir
        The sweep directory whose runs are being listed.
    runs
        Run directories inside the sweep.
    on_run
        Callback invoked when a run is chosen.

    Returns
    -------
    BuildResult
        Contains a row with one card for the sweep.
    """
    items: List[w.Widget] = []
    if runs:
        for run in runs:
            btn = w.Button(description=run.name, tooltip=str(run))
            btn.on_click(lambda _b, r=run: on_run(r))  # bind current run
            items.append(btn)
    else:
        items.append(w.HTML("<i>This sweep has no runs.</i>"))
    return BuildResult(widget=row([card(f"Runs in {sweep_dir.name}", items)]))


def build_run_view(
    *,
    run_dir: Path,
    labels: Sequence[Path],
    on_label_change: Callable[[Path], None],
) -> BuildResult:
    """
    Return a radio list of labels inside a run and notify on selection.

    Parameters
    ----------
    run_dir
        The run directory containing label subdirectories.
    labels
        Label directories inside the run.
    on_label_change
        Callback invoked with the currently selected label path.

    Returns
    -------
    BuildResult
        Includes the radio widget and the initially selected label.
    """
    if not labels:
        return BuildResult(
            widget=row([card(run_dir.name, [w.HTML("<i>No models in this run.</i>")])])
        )

    # Radio options: (display, value-as-str-path)
    opts = [(d.name, str(d)) for d in labels]
    rb = w.RadioButtons(options=opts, description="Label")

    # Prime selection and emit initial change
    rb.value = opts[0][1]
    on_label_change(Path(rb.value))

    def _on_change(change):
        if change["name"] == "value" and change["new"]:
            on_label_change(Path(change["new"]))

    rb.observe(_on_change, "value")
    return BuildResult(
        widget=row([card(f"Labels in {run_dir.name}", [rb])]),
        initial_label=Path(rb.value),
        radio=rb,
    )


def build_breadcrumb(
    *,
    group: str | None,
    level: int,
    sweep: Optional[Path],
    run: Optional[Path],
    go_root: Callable[[], None],
    go_sweep: Callable[[Path], None],
    go_run: Callable[[Path], None],
) -> Breadcrumb:
    """
    Build a breadcrumb reflecting the current location.

    Rules
    -----
    • Always starts with “Experiments”.
    • If inside a sweep, show the sweep (click → runs view).
    • If at the run level, show the run (click → stay on run).

    Parameters
    ----------
    group
        Logical group name (e.g., ``"sweeps"``) or ``None``.
    level
        Depth level (0=root, 1=sweep, 2=run).
    sweep
        Current sweep directory, if any.
    run
        Current run directory, if any.
    go_root
        Navigates to the root view.
    go_sweep
        Navigates to the runs view for the given sweep.
    go_run
        Navigates to the current run.

    Returns
    -------
    Breadcrumb
        Configured breadcrumb widget.
    """
    bc = Breadcrumb()
    parts: List[Tuple[str, Callable[[], None]]] = [("Experiments", go_root)]

    if group == "sweeps" and sweep is not None:
        parts.append((sweep.name, lambda s=sweep: go_sweep(s)))
    if level >= 2 and run is not None:
        parts.append((run.name, lambda r=run: go_run(r)))

    bc.set(parts)
    return bc
