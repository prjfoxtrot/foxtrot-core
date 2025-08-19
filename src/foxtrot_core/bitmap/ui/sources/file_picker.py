"""foxtrot_core.bitmap.ui.sources.file_picker
=============================================

file_picker – interactive offsets and feature file picker

Interactive widget for selecting an offsets file plus any number of auxiliary
feature files.  After the user presses **Load data**, the function returns
``(ui_widget, data_dict)`` where *data_dict* conforms to
:class:`foxtrot_core.bitmap.ui._types.DataDict`.

Notes
-----
* Located under *sources* because it produces raw input data consumed by
  downstream UI layers.
* Heavy computations (e.g. SHA‑256 digest) are deferred until the user clicks
  **Load data** to avoid unnecessary I/O at import‑time.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import ipywidgets as w
from IPython.display import display

from .._types import DataDict, FeatureDict

__all__: list[str] = ["file_picker"]

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _read_offsets(file_path: str | Path) -> List[int]:
    """Read a ``*.off`` file into a list of integer offsets."""

    path = Path(file_path)
    return [int(line) for line in path.read_text().splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Public widget factory
# ---------------------------------------------------------------------------


def file_picker() -> Tuple[w.Widget, DataDict]:
    """Return the ``(ui_widget, data_dict)`` pair.

    The *data_dict* is populated only **after** the user presses **Load data**.
    """

    # ─ Inputs ──────────────────────────────────────────────────────────────
    off_text = w.Text(
        value="offsets/offsets.off",
        description="Offsets:",
        layout=w.Layout(width="600px"),
    )

    add_button = w.Button(description="Add feature", button_style="info")
    features_box = w.VBox([])

    load_button = w.Button(description="Load data", button_style="success")
    output_area = w.Output()

    # ─ Dynamic feature rows ────────────────────────────────────────────────
    feature_rows: List[w.HBox] = []

    def _add_row(_: object | None = None) -> None:  # noqa: D401 — simple callback
        """Append a new feature‑file row to the UI."""

        f_path = w.Text(value="offsets/LUT.off", description="File:")
        f_desc = w.Text(value="LUT", description="Desc:")
        remove_btn = w.Button(
            description="×",
            button_style="danger",
            layout=w.Layout(width="40px"),
        )

        def _remove(_: object) -> None:
            feature_rows.remove(row)
            features_box.children = list(feature_rows)

        remove_btn.on_click(_remove)
        row = w.HBox([f_path, f_desc, remove_btn])
        feature_rows.append(row)
        features_box.children = list(feature_rows)

    add_button.on_click(_add_row)
    _add_row()  # start with one default row

    # ─ Data container ──────────────────────────────────────────────────────
    data: DataDict = {"offsets": [], "feature_files": [], "data_hash": ""}  # type: ignore[assignment]

    def _load_data(_: object) -> None:  # noqa: D401 — simple callback
        """Populate *data* from the files specified in the widget."""

        with output_area:
            output_area.clear_output()
            try:
                # Read primary offsets
                offsets = sorted(_read_offsets(off_text.value))

                # Read feature files
                feature_list: List[FeatureDict] = []
                feature_paths: List[str] = []
                for row in feature_rows:
                    file_w, desc_w, _ = row.children  # type: ignore[misc]
                    path = str(file_w.value)
                    feature_paths.append(path)
                    feature_list.append(
                        {
                            "description": str(desc_w.value),
                            "offsets": set(_read_offsets(path)),
                        }
                    )

                # Compute data hash (local import avoids circular dependency)
                from ...features import compute_data_hash

                data_hash = compute_data_hash(off_text.value, feature_paths) or ""

                # Update shared dict
                data.update(
                    offsets=offsets, feature_files=feature_list, data_hash=data_hash
                )
                print(
                    f"✓ loaded {len(offsets)} offsets and {len(feature_list)} feature files"
                )
            except Exception as exc:  # pragma: no cover — runtime I/O errors
                print("⚠️", exc)

    load_button.on_click(_load_data)

    # ─ Assemble UI ─────────────────────────────────────────────────────────
    ui_root = w.VBox([off_text, add_button, features_box, load_button, output_area])
    display(ui_root)
    return ui_root, data
