<p align="center">
  <img src="https://raw.githubusercontent.com/prjfoxtrot/prjfoxtrot/main/media/foxtrot.png" width="120" alt="Foxtrot logo">
</p>
<h1 align="center">foxtrot_core.fabmap — Fabric Map Toolkit</h1>

<div align="center">

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-green.svg)](../../../LICENSE)

</div>

> **FabMap** turns clouds of configuration-bit *offsets* into structured, coordinate-labelled “maps” of FPGA fabric resources. It includes a fast NumPy tiler, lattice helpers, polished Jupyter dashboards, and a Typer CLI.
> **Default usage:** start from the template notebook in every workspace: `projects/fabmap/0-template/foxtrot_fabmap_tutorial.ipynb`. The CLI is a headless/CI alternative.
> **Mapping note:** FabMap currently assumes a single lattice layout for offset↔(x, y) (row-major–style). If a different mapper (e.g., a “snake” layout) worked best for you in **Bitmap**, it isn’t implemented here yet. The default mapping has worked across devices tested so far.

---

## Table of Contents

1. [Scope](#1-scope)
2. [Quick Start](#2-quick-start)
3. [Command-line Interface](#3-command-line-interface)
4. [Inputs & Outputs / Layout](#4-inputs--outputs--layout)
5. [Package Topography](#5-package-topography)
6. [Public API Surface](#6-public-api-surface)
7. [How-to Guides (FabMap-specific)](#7-how-to-guides-fabmap-specific)
   7.1. [Template → Area tiling (CSV → boxes.json)](#71-template--area-tiling-csv--boxesjson)
   7.2. [Boxes → Coordinate labels (coords.json)](#72-boxes--coordinate-labels-coordsjson)
   7.3. [Merge & QA](#73-merge--qa)
   7.4. [Quick previews (PNG)](#74-quick-previews-png)
   7.5. [Frame size: what it is & how to change it](#75-frame-size-what-it-is--how-to-change-it)
   7.6. [Notebook dashboards](#76-notebook-dashboards)
8. [Contribution Notes](#8-contribution-notes)
9. [Roadmap](#9-roadmap)
10. [License](#10-license)

---

## 1. Scope

`foxtrot_core.fabmap` sits **between** raw bitstream offsets and ML-ready datasets:

* **Template tiling** — locate every occurrence of a hand-picked *template* (e.g. one LUT site) inside a larger *area* using a pure-NumPy greedy anchor algorithm.
* **Coordinate labelling** — assign human-readable labels (“X1Y2”, “A5”, Gray/alpha/seq/num patterns) to each rectangle.
* **Merge & QA** — union-merge sub-tile JSONs, detect duplicates, gaps and overlaps; quick visual checks.
* **Lattice helpers** — offset↔(x, y) conversions, bounding-boxes, label pattern generators, plotting.
* **Headless CLI** — parity with the Jupyter dashboards; automation-friendly.

Everything is **vendor-agnostic**. The only hard requirement is a plain `*.off` file (one integer offset per line) or a CSV with `X,Y` columns.

---

## 2. Quick Start

> Skip to [2.3 Notebook](#23-notebook-recommended-path) if **foxtrot-core[analysis]** is already installed in your workspace.

### 2.1 Prereqs (Ubuntu 22.04)

```bash
sudo apt update \
  && sudo apt install -y python3-venv python3-dev build-essential
```

Create and activate a fresh environment:

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -U pip
```

### 2.2 Install

```bash
# NumPy/Pandas/widgets/plots + CLI
pip install "foxtrot-core[analysis] @ git+https://github.com/prjfoxtrot/foxtrot-core.git"
```

### 2.3 Notebook (recommended path)

Open the template in your workspace:

```
projects/fabmap/0-template/foxtrot_fabmap_tutorial.ipynb
```

It’s a guided, ready-to-run notebook covering loading data, tiling, labeling, merging, QA, and previews.

### 2.4 CLI (umbrella or direct)

```bash
python -m foxtrot_core fabmap --help
# or
python -m foxtrot_core.fabmap --help
```

---

## 3. Command-line Interface

FabMap exposes a Typer app with the following commands:

* `tiler` — Offsets **CSV** → rectangle **boxes** JSON (template → area).
* `coords` — **Boxes** JSON → **coordinate-label** JSON.
* `merge` — Union-merge many labelled JSONs into **one**.
* `qa-check` — Validate a coordinate JSON (no duplicate offsets; no unlabeled points in any box).
* `config set-frame-size` — Override default lattice width (process-local).
* `scatter` — Quick scatter of `*.off` (offsets) → **PNG**.
* `plot-layout` — Preview labelled layout (coords JSON → **PNG**) with optional `--missing` overlay.

---

## 4. Inputs & Outputs / Layout

**Inputs**

* **Offsets (`*.off`)** — one integer per line (bitstream bit index).
* **CSV with `X,Y`** — a tidy table of lattice coordinates (row index acts as the selection index for `tiler`).
* **Boxes JSON** — `[[<offset>, ...], ...]` rectangles for each template occurrence.
* **Coords JSON** — `{ "<label>": [<offset>, ...], ... }`.

**Outputs**

* `boxes.json` — rectangle offsets per occurrence (from `tiler`).
* `coords.json` — labelled mapping (from `coords` or `merge`).
* `*.png` — quick plots from `scatter` / `plot-layout`.

---

## 5. Package Topography

```text
fabmap/
├── README.md
├── __init__.py
├── __main__.py
├── cli.py
├── config.py                # cfg singleton + set_frame_size()
├── exceptions.py
├── algorithms/
│   ├── __init__.py
│   ├── geom.py              # bbox()
│   └── tiler.py             # template→area tiler (NumPy)
├── lattice/
│   ├── __init__.py
│   ├── geom.py              # bbox re-export convenience
│   ├── io.py                # offsets/labels I/O, merge helpers
│   ├── patterns.py          # seq/num/alpha/gray/alt patterns
│   └── plot.py              # scatter_offsets(), plot_layout()
├── ui/
│   ├── __init__.py
│   ├── factory.py           # shared widget builders
│   ├── sources/
│   │   ├── __init__.py
│   │   ├── file_picker.py
│   │   └── offset_loader.py
│   ├── params/
│   │   └── tiler_params.py
│   └── runners/
│       ├── __init__.py
│       ├── tiler_runner.py
│       ├── coords_runner.py
│       └── merge_runner.py
```

---

## 6. Public API Surface

```python
# Config
from foxtrot_core.fabmap.config import cfg, set_frame_size

# Algorithms & lattice helpers
from foxtrot_core.fabmap.algorithms.tiler import Tiler
from foxtrot_core.fabmap.algorithms.geom import bbox
from foxtrot_core.fabmap.lattice.patterns import gen_pattern
from foxtrot_core.fabmap.lattice.io import load_offsets, merge_json_files
from foxtrot_core.fabmap.lattice.plot import scatter_offsets, plot_layout

# Jupyter UIs
from foxtrot_core.fabmap.ui.sources.offset_loader import offset_loader
from foxtrot_core.fabmap.ui.runners.tiler_runner import launch as launch_tiler
from foxtrot_core.fabmap.ui.runners.coords_runner import coords_runner
from foxtrot_core.fabmap.ui.runners.merge_runner import merge_runner
```

---

## 7. How-to Guides (FabMap-specific)

### 7.1 Template → Area tiling (CSV → boxes.json)

CSV must contain at least `X,Y` columns. The **row indices** are used to specify selections:

```bash
python -m foxtrot_core.fabmap tiler data/offsets.csv \
  --template 10,11,12 \
  --area 100,101,102,103 \
  -o boxes.json \
  --frame-size 3232      # default shown by --help
```

What happens: the greedy tiler finds all non-overlapping placements of the *template* inside the *area*, returning tight rectangles as lists of offsets.

### 7.2 Boxes → Coordinate labels (coords.json)

```bash
python -m foxtrot_core.fabmap coords boxes.json -o coords.json \
  --row-kind num_zero --col-kind seq_zero \
  --order col_row --prefix X --sep Y
```

**Pattern kinds** (for `--row-kind` / `--col-kind`):
`seq_zero`, `seq_one`, `num_zero`, `num_one`, `alpha`, `gray_zero`, `gray_one`, `bit_flip`, `alt`.

`--row-start` / `--col-start` let you shift numeric sequences; labels are composed as:

* `prefix + <col> + sep + <row>` when `order=col_row` (default),
* or the reverse for `order=row_col`.

### 7.3 Merge & QA

```bash
python -m foxtrot_core.fabmap merge part-*.json -o merged.json
python -m foxtrot_core.fabmap qa-check merged.json
```

`qa-check` fails if:

* any offset is assigned to ≥ 2 labels, or
* any rectangle (box) has unlabeled gaps internally.

### 7.4 Quick previews (PNG)

```bash
# scatter of raw offsets from *.off
python -m foxtrot_core.fabmap scatter offsets/full.off -o scatter.png

# labelled layout preview; optionally overlay missing offsets
python -m foxtrot_core.fabmap plot-layout coords.json -o layout.png --frame-size 3232
python -m foxtrot_core.fabmap plot-layout coords.json -o layout.png --missing missing.off
```

### 7.5 Frame size: what it is & how to change it

**Frame size** = number of bits per *row* in the 2-D lattice. It affects:

* offset↔(x, y) mapping,
* bounding boxes,
* the scatter and layout previews.

Change it for the **current process**:

```bash
python -m foxtrot_core.fabmap config set-frame-size 4096
```

Programmatically:

```python
from foxtrot_core.fabmap.config import cfg, set_frame_size
print(cfg.frame_size)     # e.g., 3232
set_frame_size(4096)      # affects *future* computations
```

> Existing objects keep their own copy; only **new** operations see the update.

### 7.6 Notebook dashboards

> **Best starting point:** open `projects/fabmap/0-template/foxtrot_fabmap_tutorial.ipynb` in your workspace.
> It’s a complete, runnable flow: load offsets → choose template/area → tile → label → merge → QA → preview.

```python
from foxtrot_core.fabmap.ui.sources.offset_loader import offset_loader
from foxtrot_core.fabmap.ui.runners.tiler_runner import launch as launch_tiler
from foxtrot_core.fabmap.ui.runners.coords_runner import coords_runner
from foxtrot_core.fabmap.ui.runners.merge_runner import merge_runner

loader_ui, get_df, fs_w = offset_loader()          # load *.off → DataFrame
tiler_ui = launch_tiler(get_df(), fs_w)            # template→area tiling
coords_ui, get_labels = coords_runner(lambda: ..., fs_w)
merge_ui, merged_getter = merge_runner(frame_size_widget=fs_w)
```

---

## 8. Contribution Notes

* Keep import-time **side-effects at zero**; Pandas/Matplotlib **inside** functions.
* Public helpers: NumPy-style docstrings. Private glue: concise comments.
* No secrets or absolute paths; prefer environment variables.
* Keep the CLI thin—heavy logic lives under `algorithms/`, `lattice/`, and `ui/`.

---

## 9. Roadmap

* CI/CD and Tests

---

## 10. License

Apache-2.0 — see repository-root `LICENSE`.
