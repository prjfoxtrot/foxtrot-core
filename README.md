<!-- badges — swap shields.io for GitHub built‑ins once published -->

<p align="center">
  <img src="https://raw.githubusercontent.com/prjfoxtrot/prjfoxtrot/main/media/foxtrot.png"
       width="120"
       alt="Foxtrot logo">
</p>
<h1 align="center">foxtrot‑core — Project Foxtrot Backend</h1>

<div align="center">

<!-- CI status 
<a href="https://github.com/prjfoxtrot/foxtrot-core/actions/workflows/ci.yml">
  <img src="https://github.com/prjfoxtrot/foxtrot-core/actions/workflows/ci.yml/badge.svg" alt="CI status">
</a>
-->

<!-- Release packaging (wheel upload) -->
<a href="https://github.com/prjfoxtrot/foxtrot-core/actions/workflows/release-python.yml">
  <img src="https://github.com/prjfoxtrot/foxtrot-core/actions/workflows/release-python.yml/badge.svg?" alt="Package & Release status">
</a>

<!-- Code scanning 
<a href="https://github.com/prjfoxtrot/foxtrot-core/actions/workflows/codeql-analysis.yml">
  <img src="https://github.com/prjfoxtrot/foxtrot-core/actions/workflows/codeql-analysis.yml/badge.svg" alt="CodeQL analysis">
</a>
-->

<!-- Latest tag -->
<a href="https://github.com/prjfoxtrot/foxtrot-core/releases">
  <img src="https://img.shields.io/github/v/release/prjfoxtrot/foxtrot-core?include_prereleases" alt="Latest release">
</a>

<!-- Licence -->
<a href="LICENSE">
  <img src="https://img.shields.io/badge/License-Apache%202.0-green.svg" alt="License: Apache-2.0">
</a>

</div>

> **Foxtrot‑core** is the Python backbone of the Project Foxtrot. It facilitates bitstream reverse-engineering through four cohesive sub‑packages:
>
> | Phase (⌘)       | Sub‑package             | Purpose in the pipeline                                                                       |
> | --------------- | ----------------------- | --------------------------------------------------------------------------------------------- |
> | **⌘ Bit‑Gen**   | `foxtrot_core.bitgen`   | Reproducible parameter sweeps that drive vendor EDA tools and log every artefact into SQLite. |
> | **⌘ Bit‑MAP**   | `foxtrot_core.bitmap`   | Map raw bit‑offsets to 2‑D fabric coordinates via clustering & metrics analysis.                       |
> | **⌘ Fab‑MAP**   | `foxtrot_core.fabmap`   | Discover the device‑specific coordinate system and visualise resource overlays. |
> | **⌘ Bit‑Learn** | `foxtrot_core.bitlearn` | Build datasets & **TensorFlow** models that predict fabric features from bits.       |

The runtime is surfaced in two ways:

* **VS Code extension** – rich UI, tree views, notebooks & webviews.
* **CLI** – `python -m foxtrot_core …` for batch/CI environments.

---

## Table of Contents

1. [Requirements](#requirements)
2. [Directory map](#directory-map)
3. [Quick start](#quick-start)
4. [Sub‑package highlights](#sub-package-highlights)
5. [CLI entry‑points](#cli-entry‑points)
6. [Workspace layout](#workspace-layout)
7. [Contributing](#contributing)
8. [Versioning](#versioning)
9. [Roadmap](#roadmap)
10. [License](#license)

---

## Requirements

**Supported OS:** Linux only — tested on **Ubuntu 22.04 LTS (Jammy, x86_64)**.

| Component             | Supported / Tested           | Notes                                                                 |
| --------------------- | ---------------------------- | --------------------------------------------------------------------- |
| **Python**            | 3.9 – 3.12 (3.10 recommended) | Use a virtual environment (`python -m venv .venv && source .venv/bin/activate`). |
| **CPU stack**         | via `analysis` extra          | NumPy, pandas, SciPy, scikit-learn, matplotlib, ipywidgets, ipympl…   |
| **TensorFlow (CPU)**  | via `cpu` extra               | Installs `tensorflow>=2.15` wheels (no CUDA required).                |
| **TensorFlow (GPU)**  | via `gpu` extra               | Installs `tensorflow[and-cuda]>=2.15` Linux wheels (CUDA 12.x runtime). |
| **RAPIDS (GPU)**      | via `rapids` extra            | `cuml-cu12==25.8.*`, `cudf-cu12==25.8.*`, `cupy-cuda12x`. Requires a CUDA-12.x-compatible NVIDIA driver and the NVIDIA PyPI index. |
| **Jupyter widgets**   | `ipywidgets>=7.6` *(see note)*| Tutorials mention ≥8; pick one policy and keep README + `pyproject.toml` consistent. |

---

## Directory map

```text
foxtrot-core/
├─ src/foxtrot_core/
│  ├─ __init__.py
│  ├─ bitgen/
│  ├─ bitmap/
│  ├─ fabmap/
│  └─ bitlearn/
├─ tests/                    # coming soon
├─ pyproject.toml
├─ CHANGELOG.md
├─ README.md
├─ LICENSE
└─ docs/ or mkdocs.yml       # coming soon
```

---

## Quick start

> For day-to-day users, the **VS Code extension** [`prjfoxtrot`](https://github.com/prjfoxtrot/prjfoxtrot) handles wheels and virtual-env setup. Use the commands below if you’re working directly with this package.

### A · Install from Git (recommended)

Create a fresh environment:

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -U pip
```

Install **foxtrot-core** with the extras you need:

```bash
# CPU-only analysis stack
pip install "foxtrot-core[analysis] @ git+https://github.com/prjfoxtrot/foxtrot-core.git"

# + TensorFlow on CPU
pip install "foxtrot-core[analysis,cpu] @ git+https://github.com/prjfoxtrot/foxtrot-core.git"

# + TensorFlow on GPU (Linux, CUDA 12.x wheels)
pip install "foxtrot-core[analysis,gpu] @ git+https://github.com/prjfoxtrot/foxtrot-core.git"

# + RAPIDS (GPU clustering) => requires NVIDIA PyPI index
pip install --extra-index-url https://pypi.nvidia.com \
  "foxtrot-core[analysis,rapids] @ git+https://github.com/prjfoxtrot/foxtrot-core.git"

# Full stack (TF GPU + RAPIDS)
pip install --extra-index-url https://pypi.nvidia.com \
  "foxtrot-core[analysis,gpu,rapids] @ git+https://github.com/prjfoxtrot/foxtrot-core.git"
```

> **GPU notes (Linux only):**
>
> * TensorFlow `gpu` wheels bundle the CUDA runtime for Linux; ensure your NVIDIA driver supports CUDA **12.x**.
> * RAPIDS wheels (`cudf/cuml cu12 25.8.*`) **require** the NVIDIA index and a CUDA-12.x-compatible driver.

---

### B · Build the wheel yourself (contributor workflow)

**1 · Clone repos side-by-side**

```bash
mkdir -p ~/dev && cd ~/dev
git clone https://github.com/prjfoxtrot/prjfoxtrot.git
git clone https://github.com/prjfoxtrot/foxtrot-core.git
cd foxtrot-core
```

**2 · Build the wheel (Python ≥ 3.10)**

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -U pip build wheel
python -m build --wheel
```

**3 · Bundle the wheel into the extension (Dev-Mode)**

```bash
cp dist/foxtrot_core-*.whl ../prjfoxtrot/plugins-bundled/
```

**4 · Launch the extension & run a smoke test**

```bash
cd ../prjfoxtrot
code .
```

*(Press **F5** → “Extension Development Host” in VS Code.)*

**Optional · CLI smoke test**

```bash
python -m foxtrot_core bitgen run -w /path/to/foxtrot-workspace -o /tmp/override.toml
```

A successful run produces a time-stamped results folder and one row in `bitstreams.db`. Subsequent phases (BitMAP, FabMAP, BitLearn) can consume those artefacts.

> **Plug-ins live at** [`prjfoxtrot`](https://github.com/prjfoxtrot) — for example, [`foxtrot-vivado-2024`](https://github.com/prjfoxtrot/foxtrot-vivado-2024) and [`foxtrot-quartus-ii90`](https://github.com/prjfoxtrot/foxtrot-quartus-ii90).

---

## Sub‑package highlights

| Sub‑package    | Key capabilities                                                                                                   |
| -------------- | ------------------------------------------------------------------------------------------------------------------ |
| **`bitgen`**   | • Parallel fuzzer orchestration<br>• Six‑verb plug‑in contract (`create_project` …)<br>• SQLite artefact store     |
| **`bitmap`**   | • Vectorised feature builders<br>• Pluggable mapping / clustering / metric registry                                |
| **`fabmap`**   | • Device‑specific coordinate discovery<br>• Resource‑overlay visualiser (matplotlib)                               |
| **`bitlearn`** | • Dataset builder & TensorFlow helpers<br>• Model training                                                            |

Each sub‑package carries its own in‑depth README under `src/foxtrot_core/<name>/README.md`.

---

## CLI entry-points

Foxtrot exposes a **single umbrella CLI**; each sub-package is a subcommand.

```bash
# Umbrella help
python -m foxtrot_core --help

# Per-package help
python -m foxtrot_core bitgen --help
python -m foxtrot_core bitlearn --help
python -m foxtrot_core fabmap --help
python -m foxtrot_core bitmap --help
```

### BitGen (fuzzing architecture)

```bash
# Run the active fuzzer in a workspace (optional override TOML)
python -m foxtrot_core bitgen run -w /path/to/workspace [-o /path/to/override.toml]

# List installed EDA plug-ins (entry-points)
python -m foxtrot_core bitgen plugins

# Inspect what would run for a workspace
python -m foxtrot_core bitgen inspect -w /path/to/workspace [-o override.toml]
```

### Bitmap (mapping ⇢ features ⇢ clustering ⇢ plots)

```bash
# Build features from offsets
python -m foxtrot_core bitmap features offsets.off -L 128 -m row_major -o features.parquet

# Evaluate ONE config
python -m foxtrot_core bitmap eval offsets.off -L 128 -m row_major --algo kmeans --k 3 --cluster-csv clusters.csv --keep-clustering-data

# Evaluate Multiple configs
python -m foxtrot_core bitmap eval offsets.off --frames-list 330,331,332,333,334,335,336 -m row_major --algo kmeans --k 3 --out results.parquet

# Plot metrics from a saved table
python -m foxtrot_core bitmap plot-metrics results.parquet

# Plot clusters from a saved table
python -m foxtrot_core bitmap plot-clusters clusters.csv
```

### FabMap (lattice / coords utilities)

```bash
# Template → area tiling → rectangle offsets JSON
python -m foxtrot_core fabmap tiler points.csv --template 1,2,3 --area 10,11,12 -o boxes.json

# Generate coordinate-label JSON from boxes JSON
python -m foxtrot_core fabmap coords boxes.json -o coords.json
```

### BitLearn (preprocess · train · test)

```bash
# Preprocess a raw file → data/preprocessed/preprocessed_<tag>.npz
python -m foxtrot_core bitlearn preprocess data/raw/train.json --tag train

# Train one episode on a dataset NPZ
python -m foxtrot_core bitlearn train data/preprocessed/preprocessed_train.npz --epochs 50 --batch-size 64

# Sweep learning-rates × epochs (optionally multiple NPZs)
python -m foxtrot_core bitlearn sweep --lrs "{1e-3,5e-4}" --epochs "{20,50}" --npz data/preprocessed/preprocessed_train.npz

# Evaluate a label/run/sweep on a test NPZ
python -m foxtrot_core bitlearn test experiments/run_* data/preprocessed/preprocessed_test.npz
```

---

## Workspace layout

```text
foxtrot-workspace/
├─ devices/<mfg>/<family>/<part>/    # pinout.json, fabric.json, part.toml
├─ edas/<tool>/<ver>/eda.toml        # paths & flags for Vivado/Quartus/ISE
├─ fuzzers/...                       # parameter‑sweep scripts & templates
├─ projects/
│  ├─ bitmap/…                       # notebooks & Parquet caches
│  ├─ fabmap/…
│  └─ bitlearn/…
├─ project_settings.toml             # active tool / fuzzer config
└─ part_settings.toml                # active FPGA part
```

The VS Code command **Foxtrot › Create Workspace** scaffolds this tree and installs all wheels into a fresh `.venv/`.

---

## Contributing

1. **Fork & clone**

   ```bash
   git clone https://github.com/<your‑user>/foxtrot-core.git
   cd foxtrot-core
   git switch -c feat/<topic>          # or fix/<issue‑id>, docs/<area>, …
   ```

2. **Set up the dev tool‑chain** *(one‑liner)*

   ```bash
   python -m venv .venv && source .venv/bin/activate && pip install -e .[dev] && pre-commit install
   ```

3. **Pre‑commit checklist**

   1. Format & lint `ruff check . --fix && black .`
   2. Tests `pytest`
   3. Build wheel `python -m build --wheel`
   4. **Bump version** in `pyproject.toml` if adding a feature or fix.
   5. **Commit** using *Conventional Commits* — `feat(bitmap): add k‑medoids mapper`, `fix(bitgen): honour $TMP path (#42)`.
   6. **Push & open a PR** — GitHub Actions will run lint + wheel build.

4. **PR etiquette**

* Keep changes focused and under ≈ 400 LoC when practical.
* Draft PRs are welcome — they trigger CI and invite early feedback.
* Explain **why** the change is needed, not just what it does.

5. **Tagging & releases**

| Artefact             | Tag format            | Example               |
| -------------------- | --------------------- | --------------------- |
| Python wheel / sdist | `foxtrot-core-vX.Y.Z` | `foxtrot-core-v0.3.0` |

1. Cut a release branch: `git switch -c release/foxtrot-core-v0.3.0`
2. Update version + `CHANGELOG.md`.
3. Merge → **annotated tag** and push **only** the tag:

   ```bash
   git tag -a foxtrot-core-v0.3.0 -m "foxtrot-core 0.3.0"
   git push origin foxtrot-core-v0.3.0
   ```
4. CI uploads the wheel to a published GitHub Release.

---

## Versioning

Follows [Semantic Versioning 2.0](https://semver.org/).

* While < 1.0, **minor** bumps (`0.X.Y`) *may* break APIs.
* From 1.0 onward, only **major** bumps may break APIs.

Upgrade hints live in each `CHANGELOG.md`.

---

## Roadmap

* **End‑to‑end tests** – integrate vendor tools in CI via containerised runners.

---

## License

`foxtrot‑core` is licensed under the **Apache License 2.0** (SPDX: `Apache‑2.0`).
See the repository‑root [`LICENSE`](LICENSE) for the full text.
