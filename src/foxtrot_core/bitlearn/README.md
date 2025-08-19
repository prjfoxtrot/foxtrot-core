<p align="center">
  <img src="https://raw.githubusercontent.com/prjfoxtrot/prjfoxtrot/main/media/foxtrot.png" width="120" alt="Foxtrot logo">
</p>
<h1 align="center">foxtrot_core.bitlearn — Bit-stream Learning Toolkit</h1>

<div align="center">

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-green.svg)](../../../LICENSE)

</div>

> **BitLearn** turns raw bit-stream records into tensors, trains per-label neural nets, and evaluates them with bit-wise and label-level metrics. It also ships polished Jupyter UI panels for a click-through workflow.
> **Default usage:** start from the template notebook in every workspace: `projects/bitlearn/0-template/foxtrot_bitlearn_tutorial.ipynb`. The CLI is a headless/CI alternative.

---

## Table of Contents

1. [Scope](#1-scope)
2. [Quick Start](#2-quick-start)
3. [Command-line Interface](#3-command-line-interface)
4. [Inputs & Outputs / Layout](#4-inputs--outputs--layout)
5. [Package Topography](#5-package-topography)
6. [Public API Surface](#6-public-api-surface)
7. [How-to Guides (BitLearn-specific)](#7-how-to-guides-bitlearn-specific)
   7.1. [End-to-end (script/CLI) in \~10 lines](#71-end-to-end-scriptcli-in-10-lines)
   7.2. [Notebook dashboards](#72-notebook-dashboards)
   7.3. [Datasets (Hugging Face) & placement](#73-datasets-hugging-face--placement)
   7.4. [Using `config.yaml` (UI semantics)](#74-using-configyaml-ui-semantics)
8. [Contribution Notes](#8-contribution-notes)
9. [Roadmap](#9-roadmap)
10. [License](#10-license)

---

## 1. Scope

`foxtrot_core.bitlearn` provides:

* **Preprocessing** — stream `.json` / `.csv` / `.npz` / `.7z` into `data/preprocessed/preprocessed_<tag>.npz`.
* **Training** — per-label Keras MLPs with Early-Stopping & Reduce-LR (`model.keras`, history, metrics).
* **Evaluation** — TP/TN/FP/FN across all bits, precision/recall/F1/accuracy, and **label-level** error rate; plus per-sample error listings.
* **Jupyter UI** — panels for config, preprocess, train/sweep, and test.

> Canonical usage is via **scripts / notebooks**; the CLI is a convenient alternative for smoke tests, CI, or automation.

---

## 2. Quick Start

> Skip to [2.3 Notebook](#23-notebook-recommended-path) if **foxtrot-core[analysis,cpu]** or **foxtrot-core[analysis,gpu]** is already installed in your workspace.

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
# Minimal CLINumPy/Pandas/widgets/plots + TensorFlow **CPU**
pip install "foxtrot-core[analysis,cpu] @ git+https://github.com/prjfoxtrot/foxtrot-core.git"

# GPU training (TensorFlow CUDA wheels for Linux; requires compatible NVIDIA/CUDA 12.x)
pip install "foxtrot-core[analysis,gpu] @ git+https://github.com/prjfoxtrot/foxtrot-core.git"
```

> **Notes:**
> • The `analysis` extra brings the data-science stack used by the UI (NumPy, pandas, ipywidgets, ipympl/matplotlib, etc.).
> • The `cpu` / `gpu` extras add **TensorFlow**;

### 2.3 Notebook (recommended path)

Open the workspace template:

```
projects/bitlearn/0-template/foxtrot_bitlearn_tutorial.ipynb
```

It’s a guided, runnable flow: configure → preprocess → train (or sweep) → test.

### 2.4 CLI (umbrella or direct)

```bash
python -m foxtrot_core bitlearn --help
# or
python -m foxtrot_core.bitlearn --help
```

---

## 3. Command-line Interface

Mounted under the umbrella app:

```bash
python -m foxtrot_core bitlearn --help
```

**Commands**

* `preprocess RAW_FILE --tag <tag> [--sample-n N]`
  Write `data/preprocessed/preprocessed_<tag>.npz`.

* `train DATASET_NPZ [--epochs E --lr LR --batch-size B --sample-n N --name RUN --out DIR --cfg config.yaml]`
  Trains per-label models. Outputs in `experiments/run_<…>/LABEL/`.
  (`--cfg` is used only to read the *experiment title* for folder naming.)

* `sweep [--lrs LIST] [--epochs LIST] [--npz PATH ...] [--batch-size B] [--sample-n N] [--out DIR]`
  Grid over **learning rates × epoch counts × (optional) multiple NPZs**.
  Lists accept **comma** or **set-literal** syntax, e.g. `--lrs "1e-3,1e-4"` or `--lrs "{1e-3,5e-4,1e-4}"`.

* `test TARGET TEST_NPZ [--thr P]`
  Evaluate a **label dir**, a **run dir** (all labels), or a **sweep dir** (all runs × labels).
  Writes `test/metrics.json` + `test/errors.csv` under each label.

Examples:

```bash
python -m foxtrot_core bitlearn preprocess data/raw/lut_dataset_SLICEM.json --tag train --sample-n 1000
python -m foxtrot_core bitlearn train data/preprocessed/preprocessed_train.npz --epochs 50 --batch-size 64
python -m foxtrot_core bitlearn sweep --lrs "{1e-3,5e-4}" --epochs "{20,50}" --npz data/preprocessed/preprocessed_train.npz
python -m foxtrot_core bitlearn test experiments/run_* data/preprocessed/preprocessed_test.npz --thr 0.5
```

---

## 4. Inputs & Outputs / Layout

**Workspace**

```
data/
  raw/            # original files (JSON / 7z / NPZ / CSV)
  preprocessed/   # auto-written NPZs: preprocessed_<tag>.npz
experiments/
  run_<...>/      # one training episode
    <LABEL>/
      model.keras
      history.npy
      history.png
      metrics.json          # last-epoch scalars
      test/
        metrics.json        # evaluation metrics (see Metrics below)
        errors.csv          # per-sample mismatches
sweep_<stamp>/
  episode_<npz>_<lr>_<epochs>/
    <LABEL>/
      ...
```

> **Note:** When training from the **UI Train panel**, each run directory also contains a **per-run `config.yaml` snapshot**. The pure-CLI path does not emit this file.

**NPZ structure**

* `X`: `uint8` features `[N, D]`
* one array per label (e.g. `LC1`, `LC2`) with shape `[N, bits]` (or `[N]` for 1-bit)

**Raw schema notes**

* feature key may be `"X"`, `"feature"`, or `"bit_values"`
* labels key may be `"labels"` or `"y"`
* label values may be numeric arrays **or** hex strings like `64'hDEADBEEF` (auto-decoded)

---

## 5. Package Topography

```text
bitlearn/
├── README.md
├── __init__.py
├── __main__.py
├── cli.py
├── core/
│   ├── __init__.py
│   ├── config.py       # Pydantic configs (DatasetConfig, TrainingConfig, …)
│   ├── preprocess.py   # loaders (.json/.csv/.npz/.7z) → preprocessed_<tag>.npz
│   ├── train.py        # train_episode / train_sweep (Keras)
│   └── evaluate.py     # metrics + errors.csv
├── ui/
│   ├── __init__.py
│   ├── widgets/…
│   └── panels/
│       ├── config/…        # config editor (writes dataset block in config.yaml)
│       ├── preprocess/…
│       ├── train/…         # writes per-run config.yaml
│       └── test/…
└── core/utils/
    ├── __init__.py
    └── file_io.py      # tolerant JSON, 7-Zip streaming, NPZ saver
```

---

## 6. Public API Surface

```python
# Configs
from foxtrot_core.bitlearn.core.config import DatasetConfig, TrainingConfig, ConfigBundle

# Pipeline
from foxtrot_core.bitlearn.core.preprocess import preprocess_file
from foxtrot_core.bitlearn.core.train import train_episode, train_sweep
from foxtrot_core.bitlearn.core.evaluate import evaluate_episode

# Jupyter UI panels (exported by bitlearn.ui.panels.__init__)
from foxtrot_core.bitlearn.ui.panels import (
    launch_config_panel,
    launch_preprocess_panel,
    launch_train_panel,
    launch_test_panel,
)
```

---

## 7. How-to Guides (BitLearn-specific)

### 7.1 End-to-end (script/CLI) in \~10 lines

```python
from pathlib import Path
from foxtrot_core.bitlearn.core.preprocess import preprocess_file
from foxtrot_core.bitlearn.core.train import train_episode
from foxtrot_core.bitlearn.core.evaluate import evaluate_episode
from foxtrot_core.bitlearn.core.config import TrainingConfig

train_npz = preprocess_file(Path("data/raw/lut_dataset_SLICEM.json"), "train", sample_n=1000)
test_npz  = preprocess_file(Path("data/raw/synthetic_lut_dataset_SLICEM.7z"), "test", sample_n=10000)

cfg = TrainingConfig(dataset_npz=train_npz, output_dir=Path("experiments/run_demo"), epochs=50, batch_size=64, learning_rate=1e-3)
train_episode(cfg)

evaluate_episode(Path("experiments/run_demo"), test_npz)
```

CLI equivalent:

```bash
python -m foxtrot_core bitlearn preprocess data/raw/lut_dataset_SLICEM.json --tag train --sample-n 1000
python -m foxtrot_core bitlearn preprocess data/raw/synthetic_lut_dataset_SLICEM.7z --tag test --sample-n 10000
python -m foxtrot_core bitlearn train data/preprocessed/preprocessed_train.npz --epochs 50 --batch-size 64
python -m foxtrot_core bitlearn test experiments/run_demo data/preprocessed/preprocessed_test.npz
```

### 7.2 Notebook dashboards

> Open the template notebook:
> `projects/bitlearn/0-template/foxtrot_bitlearn_tutorial.ipynb`
> It’s a complete, runnable flow: set up `config.yaml` → preprocess → train (or sweep) → test → inspect outputs.

```python
from foxtrot_core.bitlearn.ui.panels import (
    launch_config_panel, launch_preprocess_panel, launch_train_panel, launch_test_panel
)

launch_config_panel(
    experiment_title="ARTIX7_SLICEM",
    feature_dim=256,
    labels={"LC1":64,"LC2":64,"LC3":64}
)
launch_preprocess_panel(tag="train", raw_file="data/raw/lut_dataset_SLICEM.json", sample_n=1000)
launch_preprocess_panel(tag="test",  raw_file="data/raw/synthetic_lut_dataset_SLICEM.7z", sample_n=10000)
launch_train_panel()
launch_test_panel(test_npz="data/preprocessed/preprocessed_test.npz")
```

### 7.3 Datasets (Hugging Face) & placement

* Hugging Face hub: `https://huggingface.co/datasets/prjfoxtrot/prjfoxtrot-datasets`
* Place these files under `data/raw/` in your workspace:

  ```
  lut_dataset_SLICEL.json
  lut_dataset_SLICEM.json
  synthetic_lut_dataset_SLICEL.7z
  synthetic_lut_dataset_SLICEM.7z
  ```
* The [VS Code extension repo](https://github.com/prjfoxtrot/prjfoxtrot) also mirrors them via submodule + LFS.

### 7.4 Using `config.yaml` (UI semantics)

* The **Config panel** reads/writes only the **`dataset`** block in `config.yaml`:

  ```yaml
  dataset:
    name: "ARTIX7_SLICEM"    # shown as “Experiment title”
    feature_dim: 256
    labels: { LC1: 64, LC2: 64, LC3: 64 }
  ```

  Saving **merges** this block, preserving any other keys you keep in the file.
* The **Train panel**:

  * Resolves labels to train from the selected NPZ (optionally filtered by `dataset.labels` in YAML).
  * Before each run, writes a **per-run `config.yaml` snapshot** (training/model params + architecture) into the run directory.
* Arg alias: `experiment_title` is preferred; `dataset_name` is kept for back-compat.

---

## 8. Contribution Notes

* Keep import-time light; heavy libs only inside functions.
* Public functions get NumPy-style docstrings; helpers can be concise.
* Fix RNG seeds when sampling; never shuffle in-place.
* Tests: small synthetic fixtures; avoid GPU where not needed.

---

## 9. Roadmap

* CI/CD and Tests

---

## 10. License

Apache-2.0 — see repository-root `LICENSE`.
