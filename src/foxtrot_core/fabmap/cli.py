"""
foxtrot_core.fabmap.cli
=======================

Production-ready **Typer** CLI for the FabMap toolkit: tiling templates,
deriving coordinate labels, merging label→offset JSONs, light QA checks,
and quick visualization helpers.

Heavy dependencies (NumPy, Pandas, Matplotlib) are imported **lazily** in
command bodies to keep startup fast.

Commands
--------
tiler
    Template → area tiling → rectangle offsets JSON.
coords
    Boxes JSON → coordinate-label JSON.
merge
    Union-merge many label→offset JSON files.
qa-check
    Validate a coordinate JSON (duplicates / gaps).
config set-frame-size
    Override lattice width for the current process.
scatter
    Quick scatter of offsets (``*.off``) to PNG.
plot-layout
    Preview a labelled layout (coords JSON) to PNG.

Examples
--------
Generate coordinate labels from boxes JSON::

    python -m foxtrot_core fabmap coords boxes.json -o coords.json
"""
from __future__ import annotations

# std-lib imports
import json
from enum import Enum
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# third-party imports
import typer

# Typer app
app = typer.Typer(
    help="FabMap CLI — lattice / coords utilities",
    no_args_is_help=True,
)

# ─────────────────────────────── Enums (Typer-safe) ────────────────────────── #


class Pattern(str, Enum):
    """Row/column pattern kinds for coordinate labels."""

    seq_zero = "seq_zero"
    seq_one = "seq_one"
    num_zero = "num_zero"
    num_one = "num_one"
    alpha = "alpha"
    gray_zero = "gray_zero"
    gray_one = "gray_one"
    bit_flip = "bit_flip"
    alt = "alt"


class CoordOrder(str, Enum):
    """Ordering for final coordinate labels."""

    col_row = "col_row"
    row_col = "row_col"


# ───────────────────── helpers (pure-Python; heavy libs inside) ───────────── #


def run_tiler(
    df,
    *,
    frame_size: int,
    template_pts: list[int],
    area_pts: list[int],
) -> List[List[int]]:
    """Run the tiler on a DataFrame of points and return rectangle offsets.

    Parameters
    ----------
    df
        Input DataFrame (columns are defined by the UI selection CSV).
    frame_size
        Lattice width (columns per row).
    template_pts
        Row indices of the template selection.
    area_pts
        Row indices of the area selection.

    Returns
    -------
    list of list of int
        A list of boxes, where each box is a list of integer offsets.
    """
    from .algorithms.tiler import Tiler  # local import (lightweight)

    tiler = Tiler(df, frame_size)
    tiler.template_pts = template_pts
    tiler.area_pts = area_pts
    tiler.compute()
    return [list(map(int, offs)) for offs in tiler.boxes]


def merge_json_to_file(paths: Iterable[str | Path], outfile: str | Path) -> None:
    """Merge many label→offset JSON files and write a single JSON to *outfile*."""
    from .lattice.io import merge_json_files  # local import

    merged = merge_json_files(paths)
    Path(outfile).write_text(
        json.dumps(merged.as_lists(), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _load_boxes(path: str | Path) -> List[List[int]]:
    """Load list-of-boxes (list[list[int]]) from a JSON file."""
    return json.loads(Path(path).read_text())


def _compute_anchor_grid(
    boxes: Sequence[Sequence[int]],
    frame_size: int,
) -> Tuple[List[int], List[int], dict[Tuple[int, int], int]]:
    """Compute (row, col) anchors and their grid indices for each box."""
    anchors = [
        (min(b) // frame_size, min(b) % frame_size, i) for i, b in enumerate(boxes)
    ]
    anchors.sort()
    rows = sorted({r for r, *_ in anchors})
    cols = sorted({c for _, c, _ in anchors})
    r_id = {v: i for i, v in enumerate(rows)}
    c_id = {v: i for i, v in enumerate(cols)}
    grid = {(r_id[r], c_id[c]): idx for r, c, idx in anchors}
    return rows, cols, grid


def _label_boxes(
    boxes: Sequence[Sequence[int]],
    frame_size: int,
    *,
    row_kind: Pattern,
    col_kind: Pattern,
    row_start: int = 0,
    col_start: int = 0,
    order: CoordOrder = CoordOrder.col_row,
    prefix: str = "",
    sep: str = "",
) -> Dict[str, List[int]]:
    """Assign coordinate labels to each box and return a mapping.

    Parameters
    ----------
    boxes
        List of boxes (each a list of integer offsets).
    frame_size
        Lattice width (columns per row).
    row_kind, col_kind
        Pattern kinds for row/column labels.
    row_start, col_start
        Optional numeric starting indices to override pattern numbering.
    order
        Label ordering policy (``col_row`` or ``row_col``).
    prefix, sep
        Optional label prefix and separator.

    Returns
    -------
    dict
        Mapping ``coord_label → sorted(list_of_offsets)``.
    """
    from .lattice.patterns import gen_pattern  # local import (pure-Python)

    rows, cols, grid = _compute_anchor_grid(boxes, frame_size)
    row_labels = gen_pattern(row_kind.value, len(rows))
    col_labels = gen_pattern(col_kind.value, len(cols))
    if row_start:
        row_labels = [
            label.rstrip("0123456789") + str(row_start + i)
            for i, label in enumerate(row_labels)
        ]
    if col_start:
        col_labels = [
            label.rstrip("0123456789") + str(col_start + i)
            for i, label in enumerate(col_labels)
        ]
    labels_map: Dict[str, List[int]] = {}
    for (r, c), idx in grid.items():
        rl, cl = row_labels[r], col_labels[c]
        coord = (
            f"{prefix}{cl}{sep}{rl}"
            if order is CoordOrder.col_row
            else f"{prefix}{rl}{sep}{cl}"
        )
        labels_map[coord] = sorted(map(int, boxes[idx]))
    return labels_map


def _qa_check(labels: Dict[str, List[int]], frame_size: int) -> tuple[int, int]:
    """Return counts of (duplicate offsets, missing offsets) across all labels."""
    import numpy as np
    from .algorithms.geom import bbox

    offset2lbl: Dict[int, str] = {}
    dup_offsets = 0
    for lbl, offs in labels.items():
        for o in offs:
            if o in offset2lbl and offset2lbl[o] != lbl:
                dup_offsets += 1
            offset2lbl[o] = lbl
    missing = 0
    for offs in labels.values():
        r0, r1, c0, c1 = bbox(offs, frame_size=frame_size)
        full = (
            np.arange(r0, r1 + 1)[:, None] * frame_size + np.arange(c0, c1 + 1)[None, :]
        ).ravel()
        missing += int(np.setdiff1d(full, offs, assume_unique=False).size)
    return dup_offsets, missing


# ───────────────────────────────────── commands ────────────────────────────── #


@app.command("tiler", help="Template → area tiling → rectangle offsets JSON")
def tiler_cli(
    input_csv: Path = typer.Argument(
        ..., exists=True, dir_okay=False, readable=True, resolve_path=True
    ),
    template_pts: str = typer.Option(
        ..., "--template", help="Comma-separated row indices of template selection"
    ),
    area_pts: str = typer.Option(
        ..., "--area", help="Comma-separated row indices of area selection"
    ),
    outfile: Path = typer.Option(
        ..., "-o", "--output", dir_okay=False, writable=True, resolve_path=True
    ),
    frame_size: Optional[int] = typer.Option(
        None, "--frame-size", help="Override lattice width (defaults to config)"
    ),
) -> None:
    """Compute tiling rectangles from a selection CSV and write boxes JSON."""
    import pandas as pd  # lazy
    from .config import cfg  # local import so config can import lazily too

    df = pd.read_csv(input_csv)
    fs = frame_size if frame_size is not None else cfg.frame_size
    boxes = run_tiler(
        df,
        frame_size=fs,
        template_pts=[int(x) for x in template_pts.split(",") if x],
        area_pts=[int(x) for x in area_pts.split(",") if x],
    )
    outfile.write_text(json.dumps(boxes, indent=2), encoding="utf-8")
    typer.secho(f"✅ wrote {outfile}", fg=typer.colors.GREEN)


@app.command("coords", help="Generate coordinate-label JSON from boxes JSON")
def coords_cli(
    boxes_json: Path = typer.Argument(
        ..., exists=True, dir_okay=False, readable=True, resolve_path=True
    ),
    outfile: Path = typer.Option(
        ..., "-o", "--output", dir_okay=False, writable=True, resolve_path=True
    ),
    frame_size: Optional[int] = typer.Option(
        None, "--frame-size", help="Override lattice width (defaults to config)"
    ),
    row_kind: Pattern = typer.Option(Pattern.num_zero, "--row-kind", show_default=True),
    col_kind: Pattern = typer.Option(Pattern.seq_zero, "--col-kind", show_default=True),
    row_start: int = typer.Option(0, "--row-start"),
    col_start: int = typer.Option(0, "--col-start"),
    order: CoordOrder = typer.Option(CoordOrder.col_row, "--order", show_default=True),
    prefix: str = typer.Option("", "--prefix"),
    sep: str = typer.Option("", "--sep"),
) -> None:
    """Assign coordinate labels to each box and write a label→offset JSON file."""
    from .config import cfg  # local import

    boxes = _load_boxes(boxes_json)
    fs = frame_size if frame_size is not None else cfg.frame_size
    labels = _label_boxes(
        boxes,
        fs,
        row_kind=row_kind,
        col_kind=col_kind,
        row_start=row_start,
        col_start=col_start,
        order=order,
        prefix=prefix,
        sep=sep,
    )
    outfile.write_text(json.dumps(labels, indent=2, sort_keys=True), encoding="utf-8")
    typer.secho(f"✅ wrote {outfile}", fg=typer.colors.GREEN)


@app.command("merge", help="Union-merge many label→offset JSONs into one file")
def merge_cli(
    jsons: List[Path] = typer.Argument(
        ..., exists=True, dir_okay=False, readable=True, resolve_path=True
    ),
    output: Path = typer.Option(
        ..., "-o", "--output", dir_okay=False, writable=True, resolve_path=True
    ),
) -> None:
    """Merge multiple coordinate-label JSON files into a single output."""
    if not jsons:
        raise typer.BadParameter("provide at least one input JSON")
    merge_json_to_file(jsons, output)
    typer.secho(f"✅ wrote {output}", fg=typer.colors.GREEN)


@app.command("qa-check", help="Validate a coordinate-label JSON (duplicates / gaps)")
def qa_cli(
    coords_json: Path = typer.Argument(
        ..., exists=True, dir_okay=False, readable=True, resolve_path=True
    ),
    frame_size: Optional[int] = typer.Option(
        None, "--frame-size", help="Override lattice width (defaults to config)"
    ),
) -> None:
    """Run duplicate/missing offset QA checks against a label→offset JSON."""
    from .config import cfg  # local import

    labels: Dict[str, List[int]] = json.loads(coords_json.read_text())
    fs = frame_size if frame_size is not None else cfg.frame_size
    dup, missing = _qa_check(labels, fs)
    if dup or missing:
        typer.echo(
            f"❌  QA failed – {dup} duplicate offsets • {missing} missing offsets"
        )
        raise typer.Exit(code=1)
    typer.echo("✅  All checks passed – labels unique & boxes complete.")


# config group
config_app = typer.Typer(help="Runtime tweaks (process-local defaults)")
app.add_typer(config_app, name="config", help="Runtime tweaks (frame size, etc.)")


@config_app.command(
    "set-frame-size", help="Override default lattice width for this process"
)
def set_frame_size_cmd(
    value: int = typer.Argument(..., min=1, help="Number of columns per lattice row"),
) -> None:
    """Set the process-local default lattice width (columns per row)."""
    from .config import set_frame_size  # local import

    set_frame_size(value)
    from .config import cfg  # re-read to print the new value

    typer.echo(f"frame_size set → {cfg.frame_size}")


# preview helpers (PNG)
@app.command("scatter", help="Quick plot of raw offsets → PNG")
def scatter_cli(
    offsets_file: Path = typer.Argument(
        ..., exists=True, dir_okay=False, readable=True, resolve_path=True
    ),
    outfile: Path = typer.Option(
        ..., "-o", "--output", dir_okay=False, writable=True, resolve_path=True
    ),
    frame_size: Optional[int] = typer.Option(
        None, "--frame-size", help="Override lattice width (defaults to config)"
    ),
    point_size: int = typer.Option(10, "--point-size", show_default=True),
) -> None:
    """Save a quick PNG scatter of raw offsets for visual inspection."""
    from .config import cfg  # local import
    from .lattice.io import load_offsets
    from .lattice.plot import scatter_offsets
    import matplotlib.pyplot as plt  # lazy

    fs = frame_size if frame_size is not None else cfg.frame_size
    df = load_offsets(offsets_file, frame_size=fs)
    fig = scatter_offsets(df, point_size=point_size, interactive=False)
    fig.savefig(outfile, dpi=150, bbox_inches="tight")
    plt.close(fig)
    typer.secho(f"✅ wrote {outfile}", fg=typer.colors.GREEN)


@app.command("plot-layout", help="Preview labelled layout (coords JSON → PNG)")
def plot_layout_cli(
    coords_json: Path = typer.Argument(
        ..., exists=True, dir_okay=False, readable=True, resolve_path=True
    ),
    outfile: Path = typer.Option(
        ..., "-o", "--output", dir_okay=False, writable=True, resolve_path=True
    ),
    frame_size: Optional[int] = typer.Option(
        None, "--frame-size", help="Override lattice width (defaults to config)"
    ),
    missing_offsets: Path
    | None = typer.Option(
        None, "--missing", help="Optional *.off file with missing offsets"
    ),
) -> None:
    """Render a labelled layout preview from a coordinate-label JSON."""
    import numpy as np  # lazy
    from .config import cfg  # local import
    from .lattice.plot import Lattice, plot_layout
    import matplotlib.pyplot as plt  # lazy

    merged: Dict[str, List[int]] = json.loads(coords_json.read_text())

    fs = frame_size if frame_size is not None else cfg.frame_size

    # Collect all offsets to size the lattice
    all_offs = [o for offs in merged.values() for o in offs]
    extra: list[int] | None = None
    if missing_offsets:
        try:
            extra = [
                int(x.strip())
                for x in missing_offsets.read_text().splitlines()
                if x.strip()
            ]
            all_offs.extend(extra)
        except Exception:
            extra = None  # keep non-fatal

    max_row = (max(all_offs) // fs) if all_offs else 0

    xs = np.arange(fs, dtype=int)
    ys = np.arange(max_row + 1, dtype=int)
    lat = Lattice(xs=xs, ys=ys, frame_size=fs)

    fig = plot_layout(lat, merged, missing=extra)
    fig.savefig(outfile, dpi=150, bbox_inches="tight")
    plt.close(fig)
    typer.secho(f"✅ wrote {outfile}", fg=typer.colors.GREEN)


def main() -> None:
    """Entrypoint used by ``python -m foxtrot_core.fabmap`` console script."""
    app()
