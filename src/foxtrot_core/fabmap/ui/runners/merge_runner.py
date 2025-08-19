"""
foxtrot_core.fabmap.ui.runners.merge_runner
===========================================

Interactive *Merge & Inspect* dashboard
--------------------------------------
A fully‑self‑contained **ipywidgets** UI that replaces the legacy
*Notebook Cell 6* for merging many *label → offsets* JSON files.

Features
~~~~~~~~
* Drag‑&‑drop *n* JSONs, click **Merge & Visualise** – done.
* Built‑in QA checks:
  • duplicate coordinate labels  
  • offsets assigned to ≥ 2 labels  
  • unlabeled positions inside any rectangle
* Live Matplotlib preview – hover a point to see its coordinate label.
* One‑click **Export** of the deduplicated, validated mapping.

Typical notebook flow
---------------------
>>> loader_ui, get_df, fs_w = offset_loader()      # Cell 1 – load offsets
>>> tiler_ui,  get_boxes   = tiler_runner(get_df, fs_w)  # Cell 2 – tile grid
>>> coords_ui, get_labels  = coords_runner(get_boxes, fs_w)  # Cell 3 – coords
>>> merge_ui, merged_getter = merge_runner(frame_size_widget=fs_w)  # Cell 4

Public surface
~~~~~~~~~~~~~~
``merge_runner(frame_size_widget) -> (ui_widget, merged_getter)``
The returned **merged_getter** is a no‑arg callable that yields the most
recent ``dict[str, list[int]]`` (empty until the first successful run).

Compatibility
~~~~~~~~~~~~~
* **ipywidgets 7** *and* **ipywidgets 8** – uploader auto‑detects formats.
* No third‑party deps beyond NumPy / Matplotlib that ship with Jupyter.

Copyright
~~~~~~~~~
© Foxtrot Core Team – 2025
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping, MutableMapping, Sequence, Tuple
import json
import time

import ipywidgets as wd
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import clear_output, display

__all__: tuple[str, ...] = ("merge_runner",)

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _decode(buf: bytes | memoryview) -> Mapping[str, Sequence[int]]:
    """Return a Python mapping parsed from a *label → offsets* JSON buffer."""
    source: bytes = buf.tobytes() if hasattr(buf, "tobytes") else buf  # type: ignore[arg-type]
    return json.loads(source.decode())


def _iter_files(
    uploaded: wd.FileUpload | Mapping[str, Mapping] | Tuple,  # widgets v7 | v8
) -> Iterable[Tuple[str, bytes]]:
    """Yield *(filename, content_bytes)* pairs from **ipywidgets** upload data."""
    if isinstance(uploaded, dict):  # widgets v7
        for name, meta in uploaded.items():
            yield name, meta["content"]  # type: ignore[index]
    else:  # widgets v8
        for uf in uploaded:
            yield getattr(uf, "name", "file"), uf.content  # type: ignore[attr-defined]


def _bbox(offsets: Sequence[int], frame_size: int) -> Tuple[int, int, int, int]:
    """Return tight lattice bounding‑box around *offsets* (row0, row1, col0, col1)."""
    rows = np.fromiter((o // frame_size for o in offsets), int, count=len(offsets))
    cols = np.fromiter((o % frame_size for o in offsets), int, count=len(offsets))
    return int(rows.min()), int(rows.max()), int(cols.min()), int(cols.max())


# ---------------------------------------------------------------------------
# Heavy merge‑and‑plot routine
# ---------------------------------------------------------------------------


def _merge_and_plot(
    file_iter: Iterable[Tuple[str, bytes]],
    frame_size: int,
    msg_out: wd.Output,
    viz_out: wd.Output,
) -> dict[str, list[int]]:
    """Merge JSONs, emit messages & plot. Return the *merged* dict (may be empty)."""
    merged: MutableMapping[str, list[int]] = {}
    offset2lbl: dict[int, str] = {}
    dup_labels: set[str] = set()
    dup_offsets: list[Tuple[int, str, str]] = []

    # 1 ▸ aggregate ----------------------------------------------------
    for fname, content in file_iter:
        try:
            data = _decode(content)
        except Exception as exc:  # noqa: BLE001
            with msg_out:
                print(f"❌ {fname}: JSON decode error → {exc}")
            continue

        for lbl, offs in data.items():
            ints = list(map(int, offs))
            merged.setdefault(lbl, []).extend(ints)
            if lbl in dup_labels or lbl in merged and len(merged[lbl]) > len(ints):
                dup_labels.add(lbl)

            for o in ints:
                prev = offset2lbl.get(o)
                if prev and prev != lbl:
                    dup_offsets.append((o, prev, lbl))
                offset2lbl[o] = lbl

    if not merged:
        with msg_out:
            print("⚠️ No valid JSON content merged.")
        with viz_out:
            clear_output()
        return {}

    # unique, sorted offsets per label
    for k in merged:
        merged[k] = sorted(set(merged[k]))

    # arrays for quick maths
    all_offsets = np.fromiter(offset2lbl, int, count=len(offset2lbl))
    all_rows = all_offsets // frame_size
    all_cols = all_offsets % frame_size

    # 2 ▸ unlabeled positions inside any rectangle --------------------
    missing: list[int] = []
    for offs in merged.values():
        r0, r1, c0, c1 = _bbox(offs, frame_size)
        for rr in range(r0, r1 + 1):
            for cc in range(c0, c1 + 1):
                off = rr * frame_size + cc
                if off not in offset2lbl:  # noqa: SIM102 (explicit for clarity)
                    missing.append(off)
                    offset2lbl[off] = "UNLABELED"

    # 3 ▸ messaging ----------------------------------------------------
    _summarise(msg_out, merged, dup_labels, dup_offsets, missing)

    # 4 ▸ plot ---------------------------------------------------------
    _draw_plot(viz_out, frame_size, merged, missing, all_cols, all_rows, offset2lbl)

    return {k: v[:] for k, v in merged.items()}


# ---------------------------------------------------------------------------
# UI rendering helpers
# ---------------------------------------------------------------------------


def _summarise(
    out: wd.Output,
    merged: Mapping[str, Sequence[int]],
    dup_labels: set[str],
    dup_offsets: Sequence[Tuple[int, str, str]],
    missing: Sequence[int],
) -> None:
    """Emit QA summary into *out*."""
    with out:
        clear_output()
        n_boxes = len(merged)
        n_offsets = sum(len(v) for v in merged.values())
        print(f"✅ Merged {n_boxes} boxes • {n_offsets} offsets")

        if dup_labels:
            ex = ", ".join(sorted(dup_labels)[:6])
            ell = "…" if len(dup_labels) > 6 else ""
            print(f"⚠️ Duplicate coordinate labels merged: {ex}{ell}")

        if dup_offsets:
            o, l1, l2 = dup_offsets[0]
            print(
                f"⚠️ {len(dup_offsets)} offsets belong to ≥ 2 labels "
                f"(e.g. {o} in {l1}/{l2})"
            )

        if missing:
            ex = ", ".join(map(str, missing[:6]))
            ell = "…" if len(missing) > 6 else ""
            print(
                f"❗ {len(missing)} unlabeled positions inside rectangles "
                f"(examples: {ex}{ell})"
            )

        if not (dup_labels or dup_offsets or missing):
            print("🎉 All checks passed – labels unique & boxes complete.")


def _draw_plot(
    out: wd.Output,
    frame_size: int,
    merged: Mapping[str, Sequence[int]],
    missing: Sequence[int],
    all_cols: np.ndarray,
    all_rows: np.ndarray,
    offset2lbl: Mapping[int, str],
) -> None:
    """Render Matplotlib preview into *out*."""
    with out:
        clear_output()
        fig, ax = plt.subplots(figsize=(8, 7))

        ax.scatter(all_cols, all_rows, s=1, c="lightgray", alpha=0.25)
        ax.scatter(all_cols, all_rows, s=6, c="tab:blue", alpha=0.9)

        if missing:
            miss_r = np.fromiter(
                (o // frame_size for o in missing), int, count=len(missing)
            )
            miss_c = np.fromiter(
                (o % frame_size for o in missing), int, count=len(missing)
            )
            ax.scatter(miss_c, miss_r, s=12, c="tab:red", marker="x", alpha=0.9)

        xs = np.arange(frame_size)
        ys = np.arange(int(all_rows.max()) + 1)
        for offs in merged.values():
            r0, r1, c0, c1 = _bbox(offs, frame_size)
            ax.add_patch(
                plt.Rectangle(
                    (xs[c0], ys[r1]),
                    xs[c1] - xs[c0],
                    ys[r0] - ys[r1],
                    fill=False,
                    ec="tab:orange",
                    lw=0.8,
                )
            )

        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.invert_yaxis()
        ax.grid(lw=0.3, ls="--", alpha=0.4)
        ax.set_title("Merged‑JSON preview (hover to see label)")

        # tooltip -----------------------------------------------------
        annot = ax.annotate(
            "",
            xy=(0, 0),
            xytext=(8, 8),
            textcoords="offset points",
            ha="left",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, ec="k", lw=0.5),
        )
        annot.set_visible(False)

        def _hover(event):  # noqa: D401
            if event.inaxes != ax or event.xdata is None:
                annot.set_visible(False)
                fig.canvas.draw_idle()
                return
            cc, rr = int(round(event.xdata)), int(round(event.ydata))
            if 0 <= cc < frame_size and 0 <= rr < ys.size:
                off = rr * frame_size + cc
                lbl = offset2lbl.get(off)
                annot.set_visible(bool(lbl))
                if lbl:
                    annot.xy = (cc, rr)
                    annot.set_text(lbl)
            else:
                annot.set_visible(False)
            fig.canvas.draw_idle()

        fig.canvas.mpl_connect("motion_notify_event", _hover)
        display(fig)


# ---------------------------------------------------------------------------
# Public dashboard factory
# ---------------------------------------------------------------------------


def merge_runner(*, frame_size_widget: wd.IntText):
    """Return *(ui_widget, merged_getter)* for the Merge‑JSON dashboard."""
    # widgets ---------------------------------------------------------
    uploader = wd.FileUpload(accept=".json", multiple=True)
    merge_btn = wd.Button(description="Merge & Visualise", button_style="success")
    export_btn = wd.Button(
        description="Export merged JSON", button_style="warning", disabled=True
    )
    pbar = wd.IntProgress(min=0, max=1, value=0, layout=wd.Layout(width="100%"))
    msg_out = wd.Output(
        layout={
            "border": "1px solid lightgray",
            "max_height": "160px",
            "overflow": "auto",
        }
    )
    viz_out = wd.Output()

    ui = wd.VBox([wd.HBox([uploader, merge_btn, export_btn]), pbar, msg_out, viz_out])
    display(ui)

    merged_cache: dict[str, list[int]] = {}

    # callbacks -------------------------------------------------------
    def _run_merge(_=None):  # noqa: D401, ANN001 – widget callback signature
        files = uploader.value
        with msg_out:
            clear_output()
        if not files:
            with msg_out:
                print("⚠️ Select one or more *.json* files first")
            return

        # progress bar ------------------------------------------------
        pbar.max = len(files)
        pbar.value = 0
        pbar.bar_style = "info"

        def _file_iter():
            for i, item in enumerate(_iter_files(files), 1):
                pbar.value = i
                yield item
            pbar.bar_style = "success"

        merged = _merge_and_plot(
            _file_iter(), frame_size_widget.value, msg_out, viz_out
        )
        merged_cache.clear()
        merged_cache.update(merged)
        export_btn.disabled = not bool(merged)

    def _export_json(_=None):  # noqa: D401, ANN001 – widget callback signature
        if not merged_cache:
            with msg_out:
                print("⚠️ Run merge first.")
            return
        fname = f"merged_boxes_{int(time.time())}.json"
        Path(fname).write_text(json.dumps(merged_cache, indent=2), encoding="utf-8")
        with msg_out:
            print(f"💾 Saved merged JSON → {fname}")

    merge_btn.on_click(_run_merge)
    export_btn.on_click(_export_json)

    return ui, lambda: merged_cache.copy()
