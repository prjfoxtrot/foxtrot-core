<p align="center">
  <img src="https://raw.githubusercontent.com/prjfoxtrot/prjfoxtrot/main/media/foxtrot.png" width="120" alt="Foxtrot logo">
</p>
<h1 align="center">foxtrot_core.bitgen — Bitstream Generator Toolkit</h1>

<div align="center">

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-green.svg)](../../../LICENSE)

</div>

> **BitGen** orchestrates reproducible parameter sweeps, talks to vendor EDA tools through a tiny contract, and writes all run artefacts in a predictable layout so results can be analyzed offline or surfaced in the VS Code extension.

---

## Table of Contents

1. [Scope](#1-scope)
2. [Quick Start](#2-quick-start)
3. [Command-line Interface](#3-command-line-interface)
4. [Inputs & Outputs / Layout](#4-inputs--outputs--layout)
5. [Package Topography](#5-package-topography)
6. [Public API Surface](#6-public-api-surface)
7. [How-to Guides (BitGen-specific)](#7-how-to-guides-bitgen-specific)
   7.1. [Run a Fuzzer Programmatically (canonical)](#71-run-a-fuzzer-programmatically-canonical)
   7.2. [Write a New EDA Plugin](#72-write-a-new-eda-plugin)
       7.2.1. [Plugin template — directory map](#721-plugin-template--directory-map)
       7.2.2. [Invariant helper contract](#722-invariant-helper-contract)
8. [Contribution Notes](#8-contribution-notes)
9. [Roadmap](#9-roadmap)
10. [License](#10-license)

---

## 1. Scope

`foxtrot_core.bitgen` glues together three concerns every Foxtrot *fuzzer* needs:

* **Experiment orchestration** & parallel-friendly execution
* **EDA tool integration** via a tiny, vendor-agnostic *plugin* contract
* **Run artefacts** in a workspace layout the VS Code extension understands

> **Canonical usage** is via a **fuzzer script** (Python). The CLI is a convenient **alternative** for smoke tests, automation, and CI.

---

## 2. Quick Start

> Skip to [2.3 Vendor Tools](#23-vendor-tools-external) if **foxtrot-core** is already installed in your workspace.

### 2.1 Prereqs (Ubuntu 22.04)

```bash
sudo apt update \
  && sudo apt install -y python3-venv python3-dev build-essential
```

### 2.2 Install (from Git)

Create and activate a fresh virtual env:

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -U pip
```

Install **foxtrot-core** (BitGen works with the base package):

```bash
# Minimal CLI (BitGen only)
pip install "foxtrot-core @ git+https://github.com/prjfoxtrot/foxtrot-core.git"

# Optional: add data-science stack (plots/widgets used by notebooks)
pip install "foxtrot-core[analysis] @ git+https://github.com/prjfoxtrot/foxtrot-core.git"
```

### 2.3 Vendor tools (external)

BitGen **does not** ship EDA tools. Install and license your vendor toolchain(s) separately.  
Configure them in **`edas/<tool>/<ver>/eda.toml`**, then point to that folder from `project_settings.toml` via `active_eda`.

**Vivado 2024.x (native Linux)**
```toml
# edas/vivado/2024/eda.toml
[eda]
plugin          = "vivado_2024"                         # entry-point name (foxtrot.plugins)
tcl_executable  = "/opt/Xilinx/Vivado/2024.2/bin/vivado"
use_wine        = false
wine_executable = "/usr/bin/wine"
````

**Quartus II 9.0 (Windows-only via WINE)**

```toml
# edas/quartus/ii90/eda.toml
[eda]
plugin          = "quartus_ii90"
tcl_executable  = "/home/you/opt/altera/90/quartus/bin/quartus_sh.exe"
use_wine        = true
wine_executable = "/usr/bin/wine"
```

> Ensure the corresponding Foxtrot EDA plugin is installed (entry-point group `foxtrot.plugins`, e.g. `foxtrot-vivado-2024`).
> Verify your setup with:
>
> ```bash
> python -m foxtrot_core bitgen plugins
> python -m foxtrot_core bitgen doctor -w /path/to/workspace
> ```


### 2.4 Smoke test (CLI)

```bash
# Umbrella help
python -m foxtrot_core --help

# BitGen help and plugin discovery
python -m foxtrot_core bitgen --help
python -m foxtrot_core bitgen plugins

# Validate a workspace (paths, files, permissions)
python -m foxtrot_core bitgen doctor -w /path/to/workspace
```

---

## 3. Command-line Interface

BitGen is mounted under the umbrella CLI:

```bash
# Umbrella help
python -m foxtrot_core --help

# BitGen help
python -m foxtrot_core bitgen --help
```

**Commands**

* `run` — Execute the workspace’s **active fuzzer** (from `project_settings.toml`), optionally applying an `--override` TOML.

  ```bash
  python -m foxtrot_core bitgen run -w /work/foo -o /tmp/override.toml
  ```
* `plugins` — List discovered **EDA backends** (entry-point group `foxtrot.plugins`).

  ```bash
  python -m foxtrot_core bitgen plugins
  # Discovered EDA plugins:
  #   • my_vendor_2025        my_vendor_pkg.plugin:MyVendorPlugin
  ```

  If no plugins are listed, install one (e.g., `pip install "foxtrot-vivado-2024 @ git+https://github.com/prjfoxtrot/foxtrot-vivado-2024.git"`) or check the entry-point group `foxtrot.plugins`.

* `inspect` — Print a quick summary of **what would run** for a workspace.

  ```bash
  python -m foxtrot_core bitgen inspect -w /work/foo [-o /tmp/bench.toml]
  # Workspace        : /work/foo
  # Active fuzzer    : fuzzers/1-generic/.../script/generic-lc-lut-1-cell_mask.py
  # Script path      : /work/foo/fuzzers/.../script/generic-lc-lut-1-cell_mask.py
  # Active part      : parts/amd/artix7/XC7A100TCSG324
  #   part.toml      : parts/amd/artix7/XC7A100TCSG324/part.toml
  #   pinout.json    : parts/amd/artix7/XC7A100TCSG324/pinout.json
  #   fabric.json    : parts/amd/artix7/XC7A100TCSG324/fabric.json (unused)
  # Active EDA       : edas/vivado/2024
  #   plugin         : vivado_2024
  #   tcl_executable : /opt/Xilinx/Vivado/2024.2/bin/vivado
  #   use_wine       : false
  #   wine_executable: /usr/bin/wine
  # DB path          : bitstreams.db
  ```

* `doctor` — Validate workspace pointers and required files; exits non-zero on errors (good for CI).

  ```bash
  python -m foxtrot_core bitgen doctor -w /work/foo [-o /tmp/override.toml]
  # ✔ Fuzzer script: /work/foo/fuzzers/.../script/generic-lc-lut-1-cell_mask.py
  # ✔ Part folder:   /work/foo/parts/amd/artix7/XC7A100TCSG324
  # ✔ part.toml:     /work/foo/parts/amd/artix7/XC7A100TCSG324/part.toml
  # ✔ pinout.json:   /work/foo/parts/amd/artix7/XC7A100TCSG324/pinout.json
  # • fabric.json (optional) not found: /work/foo/parts/amd/artix7/XC7A100TCSG324/fabric.json
  # ✔ EDA folder:    /work/foo/edas/vivado/2024
  # ✔ eda.toml:      /work/foo/edas/vivado/2024/eda.toml
  # ✔ TCL executable:/opt/Xilinx/Vivado/2024.2/bin/vivado
  # ✔ DB folder writable: /work/foo
  ```

---

## 4. Inputs & Outputs / Layout

**Workspace layout (minimal):**

```
<workspace>/
├── parts/<vendor>/<family>/<part>/
│   ├── part.toml          # part metadata (names paths to pinout.json / fabric.json)
│   ├── pinout.json        # grid / pins schema (see below)
│   └── fabric.json        # optional; reserved for future use
├── edas/<tool>/<ver>/
│   └── eda.toml           # plugin id, tool path, WINE flags
├── fuzzers/
│   └── 1-generic/
│       ├── hdl/           # HDL templates (Verilog/Jinja2)
│       ├── script/        # Python fuzzer(s)
│       └── config/        # design-set JSON, defaults, etc.
├── project_settings.toml   # pointers to active part/EDA/fuzzer + db path
└── bitstreams.db           # or wherever project_settings.toml points
```

**One run produces (under the fuzzer’s output dir):**

```
<fuzzer>/output/<name>_<YYYYMMDD-HHMMSS>/
├── hdl/               # rendered HDL
├── *.log              # live vendor tool output
├── *.bit / *.rbf …    # vendor bitstream
├── netlist.<ext>
└── placement.csv      # BEL,LOC,NET,VALUE (cross-vendor, 4 columns)
```

> **Outputs are vendor-neutral where possible.** In particular, `placement.csv` is a 4-column, cross-vendor CSV: `BEL,LOC,NET,VALUE`.

---

## 5. Package Topography

```text
bitgen/
├── README.md
├── __init__.py
├── __main__.py
├── cli.py
├── logging.py
├── subprocess.py
├── config/
│   ├── __init__.py
│   └── models.py
├── db/
│   ├── __init__.py
│   └── sqlite.py
├── fuzz/
│   ├── __init__.py
│   ├── base.py
│   ├── config.py
│   └── runner.py
├── params/
│   ├── __init__.py
│   └── base.py
├── pinout/
│   ├── __init__.py
│   └── base.py
└── plugin/
    ├── __init__.py
    ├── base.py
    ├── loader.py
    ├── pins.py
    └── tcl.py
```

---

## 6. Public API Surface

```python
# Workspace & execution
from foxtrot_core.bitgen.fuzz.base import Fuzzer
from foxtrot_core.bitgen.fuzz.config import FuzzerConfig
from foxtrot_core.bitgen.subprocess import run_cmd  # live tee + timeout, WINE-aware

# Dynamic parameter helpers
from foxtrot_core.bitgen.params import build_param_set

# Plugin authoring
from foxtrot_core.bitgen.plugin.base import PluginBase
from foxtrot_core.bitgen.plugin.loader import discover, load
from foxtrot_core.bitgen.plugin.pins import PinResolverMixin
```

---

## 7. How-to Guides (BitGen-specific)

### 7.1 Run a Fuzzer Programmatically (canonical)

Fuzzer scripts are plain Python modules. The canonical pattern is:

```python
# script/my_fuzzer.py
from __future__ import annotations
from typing import Dict, List
from foxtrot_core.bitgen.fuzz.base import Fuzzer
from foxtrot_core.bitgen.params import build_param_set

def analyze_results(fuzzer: Fuzzer, dynamic_params: List[Dict]) -> None:
    # Inspect fuzzer.results (successful runs) and persist extra columns into SQLite:
    fuzzer.save_results_to_db(
        extra_cols=lambda r: {"note": "ok"},
        dynamic_params=dynamic_params,
    )

def main() -> None:
    fuzzer = Fuzzer(__file__)           # auto-discovers workspace; loads config/<design>.json
    cfg = fuzzer.config
    vp = cfg.verilog_parameters

    # Example: two complementary INIT patterns; long literals are auto-chunked if needed
    p0 = build_param_set(0, N=int(vp.get("N", 64)), K=int(vp.get("K", 4)),
                         INIT="16'b0000_1111_0000_1111")
    p1 = build_param_set(1, N=int(vp.get("N", 64)), K=int(vp.get("K", 4)),
                         INIT="16'b1111_0000_1111_0000")

    fuzzer.run_experiment(
        dynamic_params_list=[[p0, p1]],  # one group with two runs
        analyze_results_func=analyze_results,
        cleanup=False,
        num_processes=2,
    )

if __name__ == "__main__":
    main()
```

Real examples mirror this pattern:

* **LUT SRAM mask** — `generic-lc-lut-1-cell_mask.py`
* **Random-all LUT** — `generic-lc-lut-4-rand_all.py`

### Workspace configuration files

BitGen resolves settings by following **pointers** in `project_settings.toml`
to the active **part** and **EDA** folders.

#### A) project_settings.toml (workspace root)

```toml
[project]
active_part   = "parts/altera/flex10K/EPF10K20RC208-3"
active_fuzzer = "fuzzers/1-generic/1-lc/1-lut/generic-lc-lut-1-cell_mask/script/generic-lc-lut-1-cell_mask.py"
db_path       = "bitstreams.db"
active_eda    = "edas/quartus/ii90"
````

* Paths are relative to the **workspace root**.
* This file is updated by the VS Code extension, but can be edited manually.
* The CLI reads only this file; it then loads the referenced `part.toml` and `eda.toml`.

#### B) parts/<…>/part.toml

```toml
[part]
name            = "EPF10K20RC208-3"
vendor          = "altera"     # e.g., "altera" | "amd"
pin_definitions = "pinout.json"
fabric_params   = "fabric.json"  # present for forward-compat (may be unused today)
cfg_start_byte  = 0xA8
cfg_end_byte    = 0x6E3F
```

* `pin_definitions` and `fabric_params` are **relative to the part folder**.
* `fabric.json` is currently **not consumed** by BitGen; kept for future phases.

#### C) edas/<…>/eda.toml

```toml
[eda]
plugin          = "vivado_2024"                            # entry-point name
tcl_executable  = "/opt/Xilinx/Vivado/2024.2/bin/vivado"   # or quartus_sh(.exe)
use_wine        = false                                    # true if Windows-only tool
wine_executable = "/usr/bin/wine"
```

**Examples**

```toml
# edas/vivado/2024/eda.toml
[eda]
plugin          = "vivado_2024"
tcl_executable  = "/opt/Xilinx/Vivado/2024.2/bin/vivado"
use_wine        = false
wine_executable = "/usr/bin/wine"

# edas/quartus/ii90/eda.toml
[eda]
plugin          = "quartus_ii90"
tcl_executable  = "/home/you/opt/altera/90/quartus/bin/quartus_sh.exe"
use_wine        = true
wine_executable = "/usr/bin/wine"
```

> The `plugin` must match an **installed** Foxtrot EDA plugin entry-point (group `foxtrot.plugins`), e.g. `foxtrot-vivado-2024`.

#### D) pins schema (pinout.json)

Minimal shape (vendor-neutral):

```json
{
  "scale_factor": [54, 54],
  "locations": [
    { "name": "PIN_7",  "behavior": "inout", "X": 0,  "Y": 7  },
    { "name": "PIN_79", "behavior": "clk",   "X": 27, "Y": 53 }
  ]
}
```

**Per-location fields**

| key            | type    | notes                                           |
| -------------- | ------- | ----------------------------------------------- |
| `name`         | string  | Package pin (e.g., `K17`, `PIN_7`).             |
| `behavior`     | string  | `inout` \| `input` \| `clk` (extend as needed). |
| `X`, `Y`       | integer | Grid coordinates in device space.               |

#### E) Optional override

You can temporarily override **only** keys under `[project]` using a
short-lived file:

```toml
# override.toml
[project]
active_part = "parts/amd/artix7/XC7A100TCSG324"
active_eda  = "edas/vivado/2024"
```

Run with:

```bash
python -m foxtrot_core bitgen run -w /work/foo -o /tmp/override.toml
```

---

### 7.2 Write a New EDA Plugin

Start from the **official template**:
[https://github.com/prjfoxtrot/foxtrot-edaplugin-template](https://github.com/prjfoxtrot/foxtrot-edaplugin-template)

The template is a *minimal, working* skeleton — replace the TODOs with your tool’s CLI calls and TCL helpers, then package it as a wheel with a `foxtrot.plugins` entry-point.

#### 7.2.1 Plugin template — directory map

```text
foxtrot-edaPlugin-template/
├─ src/foxtrot_edaPlugin_template/
│  ├─ __init__.py
│  ├─ eda_plugin.py
│  └─ scripts/tcl/
│     ├─ project_setup.tcl
│     ├─ constraints_pins.tcl
│     ├─ constraints_locs.tcl
│     ├─ tool_options.tcl
│     ├─ run_flow.tcl
│     └─ placement_export.tcl
├─ pyproject.toml
├─ CHANGELOG.md
├─ README.md
├─ LICENSE
└─ .gitignore
```

#### 7.2.2 Invariant helper contract

| Phase              | TCL helper(s)                                  | Method in `eda_plugin.py`                 |
| ------------------ | ---------------------------------------------- | ----------------------------------------- |
| **1 Setup**        | `project_setup.tcl`                            | `create_project()`                        |
| **1 Constraints**  | `constraints_pins.tcl`, `constraints_locs.tcl` | `add_constraints()`                       |
| **2 Tool options** | `tool_options.tcl`                             | `configure_tool()`                        |
| **3 Build**        | `run_flow.tcl`                                 | `build()`                                 |
| **4 Artefacts**    | `placement_export.tcl`                         | `bitstream()`, `netlist()`, `placement()` |

Expose your plug-in via entry-point in `pyproject.toml`:

```toml
[project.entry-points."foxtrot.plugins"]
acme_tool = "foxtrot_acme_tool.eda_plugin:AcmeToolPlugin"
```

Use `PinResolverMixin` to convert Foxtrot pin-specs → `{package_pin: port_name}`, and `PluginBase.sh()`/`run_cmd()` for robust process execution (live logs; WINE support via `project_settings.toml`).

---

## 8. Contribution Notes

* Keep **import-time** dependencies minimal (stdlib where possible)
* CLI stays thin; heavy logic belongs in `fuzz/` or `plugin/`
* Use **ruff** and unit tests for new functionality
* Docstrings: public modules → NumPy style; private helpers → concise comments

---

## 9. Roadmap

* CI/CD and Tests

---

## 10. License

Apache-2.0 — see repository-root `LICENSE`.
