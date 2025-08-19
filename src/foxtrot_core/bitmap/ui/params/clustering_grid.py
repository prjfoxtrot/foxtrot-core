"""
foxtrot_core.bitmap.ui.params.clustering_grid
=============================================

clustering_grid – smart hyper‑parameter grid builder

Interactive *ipywidgets* UI that assembles a hyper‑parameter grid for clustering
algorithms shipped with **foxtrot_core**. Each algorithm exposes a
``__param_schema__`` dict describing its tunable parameters. This module:

1. **Discovers** all algorithms under ``foxtrot_core.bitmap.algorithms`` that
   define ``__param_schema__``.
2. **Renders** an adaptive form where parameter rows can be *conditional* on
   other parameters (``show_if`` field in the schema).
3. **Builds** the Cartesian product of selected parameter values, returning a
   ``GridMaker`` callable compliant with the bitmap UI contract.

Schema format
-------------
Each parameter entry follows this mini‑schema::

    {
        "kind": "int" | "float" | "cat",
        "default": <value>,
        "step": <number>,              # numeric only
        "sweepable": True | False,     # numeric only
        "options": [...],              # categorical only
        "multi": True | False,         # categorical only
        "show_if": {"other_param": [allowed, ...]}
    }

The ``show_if`` mapping hides a parameter row until *all* prerequisites match.
At *grid build* time, hidden rows are **ignored**.

Return value
------------
``clustering_grid()`` returns ``(ui_widget, grid_maker)`` where

* **ui_widget** – the rendered *ipywidgets* hierarchy (displayed automatically
  when created).
* **grid_maker()** – zero‑arg callable returning a *copy* of the last‑built
  parameter grid (``list[dict]``), so downstream consumers can mutate safely.

"""
from __future__ import annotations

import importlib
import itertools
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Tuple

import ipywidgets as w
import numpy as np
from IPython.display import display

from .._types import GridMaker

__all__ = ["clustering_grid"]

# ---------------------------------------------------------------------------
# Parameter‑schema discovery
# ---------------------------------------------------------------------------

_ALG_DIR = Path(__file__).parent.parent.parent / "algorithms"


def _discover_param_schemas() -> Dict[str, Dict[str, Any]]:
    """Return ``algo_name → schema`` for every algorithm exposing a schema."""
    schemas: Dict[str, Dict[str, Any]] = {}
    for path in _ALG_DIR.glob("*.py"):
        if path.stem == "__init__":
            continue
        mod: ModuleType = importlib.import_module(
            f"foxtrot_core.bitmap.algorithms.{path.stem}"
        )
        if schema := getattr(mod, "__param_schema__", None):
            schemas[path.stem] = schema
    return schemas


_SCHEMAS = _discover_param_schemas()
_ALGOS: List[str] = sorted(_SCHEMAS)
if not _ALGOS:
    raise RuntimeError("No algorithm exposes '__param_schema__'.")

# ---------------------------------------------------------------------------
# Widget‑factory helpers
# ---------------------------------------------------------------------------

_NUM_WIDTH = {
    "label": "145px",
    "value": "80px",
    "stop": "70px",
    "step": "60px",
}


def _build_numeric_row(name: str, meta: Dict[str, Any]) -> Tuple[w.Box, GridMaker]:
    """Return ``(row, getter)`` for *int* / *float* parameters."""

    is_int = meta["kind"] == "int"
    field_cls = w.IntText if is_int else w.FloatText

    def _cast(val: Any):  # pylint: disable=missing-docstring
        return int(val) if is_int else float(val)

    # --- static‑only parameter -------------------------------------------
    if not meta.get("sweepable", True):
        label = w.Label(name, layout=w.Layout(width=_NUM_WIDTH["label"]))
        value_widget = field_cls(
            value=_cast(meta.get("default", 1)),
            layout=w.Layout(width=_NUM_WIDTH["value"]),
        )
        row = w.HBox([label, value_widget])
        return row, lambda v=value_widget: [_cast(v.value)]

    # --- sweepable parameter ---------------------------------------------
    mode_btn = w.ToggleButtons(
        options=["static", "sweep"],
        value="static",
        description=name,
        layout=w.Layout(width=_NUM_WIDTH["label"]),
        style={"button_width": "60px"},
    )

    start = field_cls(
        value=_cast(meta.get("default", 1)),
        layout=w.Layout(width=_NUM_WIDTH["value"]),
    )
    stop = field_cls(
        value=_cast(meta.get("default", 1)),
        layout=w.Layout(width=_NUM_WIDTH["stop"]),
    )
    step = field_cls(
        value=_cast(meta.get("step", 1)),
        layout=w.Layout(width=_NUM_WIDTH["step"]),
    )

    def _sync_state(*_: Any) -> None:  # noqa: D401  # simple callback
        enabled = mode_btn.value == "sweep"
        for widget in (stop, step):
            widget.disabled = not enabled
            widget.layout.opacity = "" if enabled else "0.4"

    _sync_state()
    mode_btn.observe(_sync_state, "value")

    row = w.HBox([mode_btn, start, stop, step])

    def _getter() -> List[Any]:
        if mode_btn.value == "static":
            return [_cast(start.value)]
        rng = np.arange(start.value, stop.value + step.value, step.value)
        return [_cast(v) for v in rng]

    return row, _getter


def _build_categorical_row(name: str, meta: Dict[str, Any]) -> Tuple[w.Box, GridMaker]:
    """Return ``(row, getter)`` for categorical parameters."""

    if meta.get("multi"):
        widget = w.SelectMultiple(
            options=meta["options"],
            value=(meta["default"],),
            description=name,
            rows=min(6, len(meta["options"])),
            layout=w.Layout(width="300px"),
        )
        return widget, lambda wdg=widget: list(wdg.value)

    widget = w.Dropdown(
        options=meta["options"],
        value=meta["default"],
        description=name,
        layout=w.Layout(width="240px"),
    )
    return widget, lambda wdg=widget: [wdg.value]


# ---------------------------------------------------------------------------
# Visibility helpers
# ---------------------------------------------------------------------------


def _conditions_met(param_meta: Dict[str, Any], context: Dict[str, w.Widget]) -> bool:
    """Return *True* if all ``show_if`` prerequisites are satisfied."""

    prerequisites: Dict[str, List[Any]] = param_meta.get("show_if", {})
    for master_name, allowed in prerequisites.items():
        master_widget = context.get(master_name)
        if master_widget is None:
            return False  # master not present yet

        value = getattr(master_widget, "value", None)
        if isinstance(value, (tuple, list, set)):
            if not set(value) & set(allowed):
                return False
        else:
            if value not in allowed:
                return False
    return True


# ---------------------------------------------------------------------------
# Main factory
# ---------------------------------------------------------------------------


def clustering_grid() -> Tuple[w.Widget, GridMaker]:
    """Return ``(ui_widget, grid_maker)``.

    The widget is displayed immediately via :pyfunc:`IPython.display.display`.
    """

    # --- top‑level UI elements ------------------------------------------
    algo_dropdown = w.Dropdown(options=_ALGOS, description="algorithm:")
    rows_box: w.VBox = w.VBox()
    build_button = w.Button(description="Build grid", button_style="success")
    status_out = w.Output(layout=w.Layout(height="45px"))

    # --- dynamic state ---------------------------------------------------
    grid: List[Dict[str, Any]] = []
    rows: Dict[str, Dict[str, Any]] = {}  # name → {widget, getter, meta}

    # -------------------------------------------------------------------
    # Inner helpers
    # -------------------------------------------------------------------
    def _make_row(param_name: str, meta: Dict[str, Any]) -> None:  # noqa: WPS430
        if meta["kind"] in {"int", "float"}:
            widget, getter = _build_numeric_row(param_name, meta)
        elif meta["kind"] == "cat":
            widget, getter = _build_categorical_row(param_name, meta)
        else:
            return  # unsupported kind
        rows[param_name] = {"widget": widget, "getter": getter, "meta": meta}

    def _attach_visibility_observers() -> None:
        for rec in rows.values():
            for child in (
                rec["widget"].children  # type: ignore[attr-defined]
                if isinstance(rec["widget"], w.Box)
                else (rec["widget"],)
            ):
                if getattr(child, "_foxtrot_bound", False):
                    continue
                child.observe(_update_visibility, "value")
                child._foxtrot_bound = True  # type: ignore[attr-defined]

    def _update_visibility(*_: Any) -> None:  # noqa: D401
        for rec in rows.values():
            rec["widget"].layout.display = (
                None
                if _conditions_met(
                    rec["meta"], {k: v["widget"] for k, v in rows.items()}
                )
                else "none"
            )

    def _render_rows(*_: Any) -> None:  # noqa: D401
        rows.clear()
        for pname, pmeta in _SCHEMAS[algo_dropdown.value].items():
            _make_row(pname, pmeta)
        rows_box.children = [rec["widget"] for rec in rows.values()]
        _attach_visibility_observers()
        _update_visibility()

    def _build_grid(*_: Any) -> None:  # noqa: D401
        grid.clear()
        params: Dict[str, List[Any]] = {}
        for pname, rec in rows.items():
            if rec["widget"].layout.display == "none":
                continue  # hidden → ignore
            params[pname] = rec["getter"]()
        if not params:
            with status_out:
                status_out.clear_output()
                print("⚠️  No parameters selected.")
            return
        keys, values = zip(*params.items())
        for combo in itertools.product(*values):
            cfg = dict(zip(keys, combo))
            cfg["algorithm"] = algo_dropdown.value.lower()
            grid.append(cfg)
        with status_out:
            status_out.clear_output()
            print(f"Grid size = {len(grid)}")

    # -------------------------------------------------------------------
    # Wire everything together
    # -------------------------------------------------------------------
    algo_dropdown.observe(_render_rows, "value")
    build_button.on_click(_build_grid)

    _render_rows()  # initial render

    ui_root = w.VBox([algo_dropdown, rows_box, build_button, status_out])
    display(ui_root)

    return ui_root, lambda: grid.copy()
