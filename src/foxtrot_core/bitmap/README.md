<p align="center">
  <img src="https://raw.githubusercontent.com/prjfoxtrot/prjfoxtrot/main/media/foxtrot.png" width="120" alt="Foxtrot logo">
</p>
<h1 align="center">foxtrot_core.bitmap — Bitstream Map Toolkit</h1>

<div align="center">

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-green.svg)](../../../LICENSE)

</div>

> **BitMAP** maps bitstream offsets onto 2-D fabric coordinates, engineers features, clusters them (CPU or RAPIDS GPU), and scores quality with a pluggable metrics registry. Ships both a Typer CLI and Jupyter dashboard widgets.
> **Default usage:** start from the template notebook in every workspace: `projects/bitmap/0-template/foxtrot_bitmap_tutorial.ipynb`. The CLI is a headless/CI alternative.

---

## Table of Contents

1. [Scope](#1-scope)
2. [Quick Start](#2-quick-start)
3. [Command-line Interface](#3-command-line-interface)
4. [Inputs & Outputs / Layout](#4-inputs--outputs--layout)
5. [Package Topography](#5-package-topography)
6. [Public API Surface](#6-public-api-surface)
7. [How-to Guides (Bitmap-specific)](#7-how-to-guides-bitmap-specific)
   7.1. [Evaluate one configuration](#71-evaluate-one-configuration)
   7.2. [Sweep a grid (features reused per frame size)](#72-sweep-a-grid-features-reused-per-frame-size)
   7.3. [Notebook dashboards](#73-notebook-dashboards)
   7.4. [Register a custom mapping/metric](#74-register-a-custom-mappingmetric)
   7.5. [Deterministic data hash (offsets + masks)](#75-deterministic-data-hash-offsets--masks)
8. [Contribution Notes](#8-contribution-notes)
9. [Roadmap](#9-roadmap)
10. [License](#10-license)

---

## 1. Scope

`foxtrot_core.bitmap` orchestrates offset-to-fabric mapping and clustering:

* **Feature engineering** — vectorized helpers turn integer offsets into `(X, Y)` (plus one-hot mask features, scaling/PCA).
* **Mapping registry** — built-ins (`row_major`, `column_major`, `square_snake`) + easy `register()` for custom patterns.
* **Parallel grid execution** — `ClusteringPipeline` builds features **once per frame size** and fans out configs in a thread pool.
* **Evaluation** — one-shot clustering + metric suite (silhouette, Davies–Bouldin, Calinski–Harabasz, WCSS, FPGA-specific **CSR**).
* **Jupyter UI** — pick files, build grids, run with live progress, explore metric plots and cluster scatter.
* **Optional GPU** — auto-switch to RAPIDS cuML when available (`RAPIDS_AVAILABLE = True`).

---

## 2. Quick Start

> Skip to [2.3 Notebook](#23-notebook-recommended-path) if **foxtrot-core[analysis]** or **foxtrot-core[analysis,rapids]** is already installed in your workspace.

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
# CPU features + clustering, widgets, plots
pip install "foxtrot-core[analysis] @ git+https://github.com/prjfoxtrot/foxtrot-core.git"

# Optional GPU path (RAPIDS cuML for clustering)
pip install --extra-index-url https://pypi.nvidia.com \
  "foxtrot-core[analysis,rapids] @ git+https://github.com/prjfoxtrot/foxtrot-core.git"
```

> **GPU notes (Linux only):**
>
> * RAPIDS wheels in this repo target **CUDA 12.x** (`cudf/cuml cu12 25.8.*`) and **require** the NVIDIA PyPI index.
> * Ensure your NVIDIA driver supports CUDA 12.x.

### 2.3 Notebook (recommended path)

Open the template in your workspace:

```
projects/bitmap/0-template/foxtrot_bitmap_tutorial.ipynb
```

It’s a guided, ready-to-run notebook that covers loading offsets, building features, clustering, and plotting.

### 2.4 CLI (umbrella or direct)

```bash
python -m foxtrot_core bitmap --help
# or
python -m foxtrot_core.bitmap --help
```

### 2.5 Sanity check

```bash
python -m foxtrot_core bitmap info
# RAPIDS available: True/False
# Mappings: row_major, column_major, square_snake
```

---

## 3. Command-line Interface

```bash
python -m foxtrot_core bitmap --help
```

**Commands**

* `version` — show foxtrot-core version (bitmap module).
* `info` — environment info (GPU availability, mapping names).
* `mappings` — list known mapping names.
* `features` — offsets → features (CSV/Parquet).

  * Options: `-L/--frame-size`, `-m/--mapping`, repeatable `-M/--mask "name=path"`, `--scale`, `--pca`, `--n-components`, `-o/--out`.
* `eval` — evaluate **one** configuration **or** run a small sweep.

  * Options: `-L/--frame-size` *(required unless `--frames-list`)*, `--frames-list "64,128"`, `--algo {kmeans,dbscan}`, then:

    * **kmeans:** `--k` *(single)* or `--k-list "2,3,4"`
    * **dbscan:** `--eps`/`--min-samples` *(single)* or `--eps-list "2.0,4.0,6.0"` / `--min-samples-list "4,6,8"`
    * Common: `--metrics "*"`, `--keep-clustering-data`, `--cluster-csv`, `-o/--out` *(save metrics table)*, `-j/--workers`.
* `sweep` — sweep a small grid and save a metrics table.

  * Options: `-L/--frames "64,128"`, `-m/--mapping`, `-a/--algo`, then `--k` list **or** `--eps`/`--min-samples` lists, `--metrics`, `-j/--workers`, `-o/--out`, `--keep-clustering-data`, `--save-full`.
* `plot-metrics` — plot metrics from Parquet/CSV (`--style` = `IEEE` default).
* `plot-clusters` — plot clustered points from **CSV/Parquet** (`--style` = `IEEE`).
* `hash` — deterministic SHA-256 over offsets + masks (for provenance/caching).

Examples:

```bash
# Build features with two mask layers and PCA(2) to Parquet
python -m foxtrot_core bitmap features offsets.off -L 256 -m column_major \
  -M "roi_a=masks/roi_a.off" -M "roi_b=masks/roi_b.off" --scale --pca --n-components 2 \
  -o data/features.parquet

# Save a single evaluation's metrics row (for later plotting)
python -m foxtrot_core bitmap eval offsets.off -L 128 -m row_major \
  -a dbscan --eps 4.0 --min-samples 6 \
  -o metrics/one_eval.parquet

# Keep clustered DataFrame in a single eval (writes sidecars under <out>.assets/)
python -m foxtrot_core bitmap eval offsets.off -L 128 -m row_major \
  -a kmeans --k 3 --keep-clustering-data \
  -o metrics/one_eval_full.parquet

# Mini-sweep directly from `eval` (vary frames and/or params)
python -m foxtrot_core bitmap eval offsets.off \
  --frames-list 330,331,332,333,334 \
  -m row_major -a kmeans --k-list 2,3,4 \
  -o metrics/eval_mini_sweep.parquet

# DBSCAN sweep over frames × eps × min_samples; slim metrics table (default)
python -m foxtrot_core bitmap sweep offsets.off -L 64,128 -m row_major \
  -a dbscan --eps 2.0,4.0,6.0 --min-samples 4,6,8 \
  -o metrics.parquet

# KMeans sweep that *keeps* heavy columns and writes them out
python -m foxtrot_core bitmap sweep offsets.off -L 64,128 -m row_major \
  -a kmeans --k 2,3,4 \
  --keep-clustering-data --save-full \
  -o metrics/sweep_full.parquet

# Clustered scatter from CSV
python -m foxtrot_core bitmap plot-clusters clustered.csv --algo DBSCAN --k 7
```

---

## 4. Inputs & Outputs / Layout

**Inputs**

* `offsets.off` — plain text, one integer per line (commas allowed).
* `masks/*.off` — same format; become one-hot feature columns when passed via `--mask "name=path"`.

**Feature table (CSV/Parquet)**

* Always includes `Offset`, `X`, `Y`.
* May include mask one-hots (column per `--mask`) and, if enabled, PCA columns `PC1`, `PC2`, … (`X/Y` are then set to first two PCs for convenient plotting).

**Clustered points table (CSV/Parquet)**

```
Offset, X, Y, Cluster
...
```

* Produced explicitly via `--cluster-csv` (single eval), or implicitly as **Parquet sidecars** when using `--keep-clustering-data`:

  * Sidecars live under `<out>.assets/`, e.g. `sweep_full.assets/row4_clustered_df.parquet`.
  * The main metrics table stores **relative paths** to these sidecars.

**Metrics table (Parquet/CSV)**

* One row per configuration, including bookkeeping (`frame_size`, `mapping`, algorithm hyper-params), runtime, and metric columns (silhouette, DBI, CH, WCSS, CSR…).
* Errors are captured in an `error` column; successful rows include `num_clusters`.
* **Saving heavy columns (`df`, `clustered_df`)**

  * By default, outputs drop `df` and `clustered_df` to keep files small.
  * **`eval`:** pass `--keep-clustering-data` with `-o/--out` to persist heavy results as **Parquet sidecars** under `<out>.assets/`, with **relative paths** in the main table.
  * **`sweep`:** pass **both** `--keep-clustering-data` **and** `--save-full` to persist heavy results as sidecars under `<out>.assets/`, with **relative paths** in the main table.

**Metrics table (Parquet/CSV)**

* One row per configuration, including bookkeeping (`frame_size`, `mapping`, algorithm hyper-params), runtime, and metric columns (silhouette, DBI, CH, WCSS, CSR…).
* Errors are captured in an `error` column; successful rows include `num_clusters`.
* **Saving heavy columns (`df`, `clustered_df`)**

  * By default, outputs drop `df` and `clustered_df` to keep files small.
  * **`eval`:** pass `--keep-clustering-data` and `-o/--out` to persist heavy results as **sidecar Parquet files** under `<out>.assets/`, with **relative paths** stored in the main table.
  * **`sweep`:** pass **both** `--keep-clustering-data` **and** `--save-full` to persist heavy results as sidecars under `<out>.assets/`, with **relative paths** stored in the main table.

---

## 5. Package Topography

```text
bitmap/
├── README.md
├── __init__.py
├── __main__.py
├── cli.py
├── config.py
├── features.py
├── evaluation.py
├── mapping.py
├── pipeline.py
├── algorithms/
│   ├── __init__.py
│   ├── dbscan.py
│   ├── hdbscan.py
│   └── kmeans.py
├── metrics/
│   ├── __init__.py
│   ├── calinski_harabasz.py
│   ├── csr_index.py
│   ├── davies_bouldin.py
│   ├── num_clusters.py
│   ├── silhouette.py
│   └── wcss.py
├── plotting/
│   ├── __init__.py
│   ├── clusters_plot.py
│   └── metrics_plot.py
└── ui/
    ├── __init__.py
    ├── _types.py
    ├── sources/
    │   ├── __init__.py
    │   └── file_picker.py
    ├── params/
    │   ├── __init__.py
    │   ├── clustering_grid.py
    │   ├── frame_grid.py
    │   └── metric_selector.py
    ├── runners/
    │   ├── __init__.py
    │   └── dashboard_runner.py
    └── posts/
        ├── __init__.py
        ├── cluster_viewer.py
        └── metric_plot.py
```

---

## 6. Public API Surface

```python
# Mapping
from foxtrot_core.bitmap.mapping import register, get_mapper

# Feature engineering
from foxtrot_core.bitmap.features import calculate_features, compute_data_hash

# Evaluation & orchestration
from foxtrot_core.bitmap.evaluation import evaluate_config
from foxtrot_core.bitmap.pipeline import ClusteringPipeline

# Runtime flags
from foxtrot_core.bitmap.config import RAPIDS_AVAILABLE

# Plotting helpers (pure-matplotlib)
from foxtrot_core.bitmap.plotting.metrics_plot import plot_clustering_metrics
from foxtrot_core.bitmap.plotting.clusters_plot import plot_clusters
```

---

## 7. How-to Guides (Bitmap-specific)

### 7.1 Evaluate one configuration

```python
from foxtrot_core.bitmap.features import calculate_features
from foxtrot_core.bitmap.evaluation import evaluate_config

offs = [0, 1, 2, 3, 1024, 1025]  # toy example
df = calculate_features(offs, frame_size=128, mapping="row_major")

cfg = {"algorithm": "kmeans", "n_clusters": 6, "enabled_metrics": ["silhouette", "wcss"]}
res = evaluate_config(cfg, df)
print(res["num_clusters"], res["silhouette"], res["wcss"])
```

**CLI one-liner to save a single-row metrics file:**

```bash
python -m foxtrot_core bitmap eval offsets.off -L 256 -m row_major \
  -a kmeans --k 6 -o metrics/k6_L256.parquet
```

**Also keep clustered DataFrame (writes sidecars under `<out>.assets/`):**

```bash
python -m foxtrot_core bitmap eval offsets.off -L 256 -m row_major \
  -a kmeans --k 6 --keep-clustering-data \
  -o metrics/k6_L256_full.parquet
```

**Mini-sweep via `eval` (frames and/or params):**

```bash
# Vary frames and k, reuse features per frame size under the hood
python -m foxtrot_core bitmap eval offsets.off \
  --frames-list 330,331,332,333,334 \
  -m row_major -a kmeans --k-list 2,3,4 \
  -o metrics/eval_mini_sweep.parquet
```

### 7.2 Sweep a grid (features reused per frame size)

```python
from itertools import product
import pandas as pd
from foxtrot_core.bitmap.pipeline import ClusteringPipeline
from foxtrot_core.bitmap.features import calculate_features
from foxtrot_core.bitmap.evaluation import evaluate_config

offs = [int(x) for x in open("offsets.off")]
frames = [64, 128]
ks = [3, 4, 5]

grid = [{"algorithm": "kmeans", "n_clusters": k, "frame_size": L, "mapping": "row_major"}
        for L, k in product(frames, ks)]

def build_features(L): return calculate_features(offs, L, mapping="row_major")
def run_once(cfg, feats): return evaluate_config(cfg, feats)

df: pd.DataFrame = ClusteringPipeline(grid, build_features, run_once).run()
df.to_parquet("metrics.parquet", index=False)
```

**CLI counterpart (with optional full records):**

```bash
# Slim metrics (default)
python -m foxtrot_core bitmap sweep offsets.off -L 64,128 -m row_major \
  -a dbscan --eps 2.0,4.0,6.0 --min-samples 4,6,8 \
  -o metrics/dbscan_grid.parquet

# Full records including df/clustered_df sidecars
python -m foxtrot_core bitmap sweep offsets.off -L 64,128 -m row_major \
  -a kmeans --k 3,4,5 \
  --keep-clustering-data --save-full \
  -o metrics/kmeans_grid_full.parquet
```

**Plot clusters from a sweep sidecar (no CSV conversion needed):**

```bash
# 1) Inspect the table to see available sidecars (look at the 'clustered_df' column)
python - <<'PY'
import pandas as pd
t = pd.read_parquet("metrics/kmeans_grid_full.parquet")
print(t[["frame_size","algorithm","n_clusters","clustered_df"]])
PY

# 2) Pick a row (e.g., row index 4) and plot directly from the Parquet sidecar
python -m foxtrot_core bitmap plot-clusters metrics/kmeans_grid_full.assets/row4_clustered_df.parquet --algo KMeans --k 3
```

### 7.3 Notebook dashboards

> **Best starting point:** open `projects/bitmap/0-template/foxtrot_bitmap_tutorial.ipynb` in your workspace.
> It’s a complete, runnable flow: pick files → build grids → run → inspect metrics/plots.

```python
from foxtrot_core.bitmap.ui.sources.file_picker import file_picker
from foxtrot_core.bitmap.ui.params.clustering_grid import clustering_grid
from foxtrot_core.bitmap.ui.params.frame_grid import frame_grid
from foxtrot_core.bitmap.ui.params.metric_selector import metric_selector
from foxtrot_core.bitmap.ui.runners.dashboard_runner import dashboard_runner
from IPython.display import display

ui_files, data = file_picker()
ui_alg, make_alg_grid = clustering_grid()
ui_frames, make_frame_grid = frame_grid()
ui_metrics, get_metrics = metric_selector()

def make_grid():
    grid = []
    for cfg in make_alg_grid():
        for frame in make_frame_grid():
            grid.append({**cfg, **frame, "enabled_metrics": get_metrics()})
    return grid

ui_dash, get_results = dashboard_runner(data, make_grid, workers=8)
display(ui_files, ui_alg, ui_frames, ui_metrics, ui_dash)
```

### 7.4 Register a custom mapping/metric

```python
# 1) Mapping
from foxtrot_core.bitmap.mapping import register, get_mapper

@register("hex_snake")
def _hex_snake(*, frame_size: int):
    def f(off: int): ...
    return f

mapper = get_mapper("hex_snake", frame_size=256)
print(mapper(123))  # -> (x, y)

# 2) Metric (auto-discovered via metrics._REGISTRY)
# foxtrot_core/bitmap/metrics/my_metric.py
__metric_name__ = "my_metric"

def metric(X, labels, **kw) -> float:
    return float(...)
```

### 7.5 Deterministic data hash (offsets + masks)

```bash
python -m foxtrot_core bitmap hash offsets.off \
  -M masks/roi_a.off -M masks/roi_b.off
# prints a SHA-256 digest across all files, or exits non-zero if any is missing
```

---

## 8. Contribution Notes

* Keep import-time light (vectorized NumPy where possible; defer heavy work).
* Public modules: NumPy-style docstrings; helpers can be compact.
* GPU path is optional — never make cuML a hard dependency in import paths.
* Plotting: pure-matplotlib; `mplcursors` is optional for tooltips.
* When adding metrics, ensure they’re robust to noise labels (DBSCAN `-1`).

---

## 9. Roadmap

* CI/CD and Tests

---

## 10. License

Apache-2.0 — see repository-root `LICENSE`.
