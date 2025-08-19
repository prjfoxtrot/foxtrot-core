"""foxtrot_core.bitgen.fuzz.base
================================

Experiment orchestration for every Foxtrot fuzzer script.

Key responsibilities
--------------------
1. **Experiment management** – spawn *N × M* parameter-sets (optionally
   in parallel) and collect their *result dictionaries*.
2. **Analysis hook** – call a user-supplied callback exactly **once**
   per *successful* group of runs.
3. **Persistence** – store artefacts + metadata in a **SQLite** database.
"""
from __future__ import annotations

import multiprocessing
import shutil
from pathlib import Path
from typing import Any, Callable, Dict

from foxtrot_core.bitgen.db.sqlite import DBBase
from foxtrot_core.bitgen.fuzz.config import FuzzerConfig
from foxtrot_core.bitgen.fuzz.runner import run_single_iteration
from foxtrot_core.bitgen.logging import get_logger

log = get_logger(__name__)

__all__: list[str] = ["Fuzzer"]


def _read_bin(path: str | None) -> bytes | None:
    """Return *path* as bytes or **None** when unreadable."""
    if not path:
        return None
    try:
        return Path(path).read_bytes()
    except Exception as exc:  # pragma: no cover
        log.warning("Could not read %s (%s)", path, exc)
        return None


class Fuzzer:
    """High-level experiment driver used by every user script."""

    def __init__(
        self,
        script_path: str | Path,
        *,
        cfg: FuzzerConfig | None = None,
    ) -> None:
        import sys

        if cfg is None:
            main_mod = sys.modules.get("__main__")
            cfg = getattr(main_mod, "_foxtrot_cfg", None)  # type: ignore[attr-defined]

        self.script_path = Path(script_path).resolve()
        self.fuzzer_dir: Path = self.script_path.parent.parent
        self.fuzzer_name: str = self.fuzzer_dir.name
        self.config: FuzzerConfig = (
            cfg
            if cfg is not None
            else FuzzerConfig(self._find_workspace(self.fuzzer_dir))
        )
        self.config.load_design(self.fuzzer_dir, design_name="base")

        # runtime state – cleared on every run_experiment() invocation
        self.results: list[Dict[str, Any]] = []
        self._seen_ids: set[str] = set()

    def run_experiment(
        self,
        dynamic_params_list: list[list[dict[str, Any]]],
        *,
        cleanup: bool = False,
        num_processes: int | None = None,
        analyze_results_func: Callable[["Fuzzer", list[dict[str, Any]]], None]
        | None = None,
        run_override: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Launch an experiment grid defined by *dynamic_params_list*."""
        if not dynamic_params_list:
            raise ValueError("dynamic_params_list must contain ≥1 group")

        # workspace output
        out_root = self.fuzzer_dir / "output"
        out_root.mkdir(exist_ok=True)
        initial_dirs = set(out_root.iterdir()) if cleanup else set()

        # jobs
        jobs: list[dict[str, Any]] = []
        for gidx, group in enumerate(dynamic_params_list):
            for pset in group:
                jobs.append(
                    {
                        "fuzzer_name": self.fuzzer_name,
                        "fuzzer_dir": str(self.fuzzer_dir),
                        "config": self.config,
                        "param_set": pset,
                        "group_idx": gidx,
                        "param_index": pset.get("param_index", -1),
                    }
                )

        # concurrency
        if num_processes is None:
            num_processes = max(1, multiprocessing.cpu_count() - 1)

        results_by_group: dict[int, list[dict[str, Any]]] = {
            g: [] for g in range(len(dynamic_params_list))
        }
        analyzed_groups: set[int] = set()

        def _store(result: dict[str, Any]) -> None:
            g = result["group_idx"]
            results_by_group[g].append(result)
            self.results.append(result)

            if (
                analyze_results_func
                and g not in analyzed_groups
                and len(results_by_group[g]) == len(dynamic_params_list[g])
                and all(r.get("success") for r in results_by_group[g])
            ):
                log.info("Analyzing group %d (%d runs)", g, len(results_by_group[g]))
                analyze_results_func(self, dynamic_params_list[g])
                analyzed_groups.add(g)

        if run_override:
            for job in jobs:
                try:
                    res = run_override(job["param_set"]) | {
                        "group_idx": job["group_idx"],
                        "param_index": job["param_index"],
                    }
                except Exception as exc:  # pragma: no cover
                    res = {"success": False, "error": str(exc), **job}
                _store(res)
        else:
            from concurrent.futures import ProcessPoolExecutor, as_completed

            with ProcessPoolExecutor(max_workers=num_processes) as executor:
                future_map = {
                    executor.submit(run_single_iteration, job): job for job in jobs
                }
                for future in as_completed(future_map):
                    try:
                        _store(future.result())
                    except Exception as exc:  # pragma: no cover
                        log.error("run_single_iteration crashed: %s", exc)
                        j = future_map[future]
                        _store(
                            {
                                "success": False,
                                "error": str(exc),
                                "group_idx": j["group_idx"],
                                "param_index": j["param_index"],
                                "params": j["param_set"],
                            }
                        )

        if not any(r.get("success") for r in self.results):
            raise RuntimeError("No successful runs at all.")

        if cleanup:
            for d in set(out_root.iterdir()) - initial_dirs:
                shutil.rmtree(d, ignore_errors=True)

        return self.results

    def save_results_to_db(
        self,
        *,
        extra_cols: Callable[[dict[str, Any]], Dict[str, Any]] | None = None,
        dynamic_params: list[dict[str, Any]] | None = None,
    ) -> None:
        """Persist *successful* runs into the workspace-level SQLite database."""
        if not self.results:
            raise RuntimeError("run_experiment() has not been called")

        rows = (
            self.results
            if dynamic_params is None
            else [
                r
                for r in self.results
                if any(
                    all(item in r["params"].items() for item in dp.items())
                    for dp in dynamic_params
                )
            ]
        )
        if not rows:
            log.warning("No matching rows → nothing written.")
            return

        db_path = self.config.project.db_path
        table = self.fuzzer_name.replace("-", "_")

        schema: dict[str, str] = {
            "id": "TEXT PRIMARY KEY",
            "timestamp": "TEXT",
            "design_name": "TEXT",
            "fuzzer": "TEXT",
            "plugin": "TEXT",
            "part": "TEXT",
            "success": "INTEGER",
            "error": "TEXT",
            "elapsed_time": "REAL",
            "bitstream": "BLOB",
            "netlist": "BLOB",
            "placement_file": "BLOB",
            "offsets_file": "BLOB",
        }
        if extra_cols:
            schema.update({k: "TEXT" for k in extra_cols({}).keys()})

        with DBBase(db_path) as db:
            db.create_table(table, schema)

            for res in rows:
                if res["id"] in self._seen_ids or not res.get("success"):
                    continue

                record: dict[str, Any] = {
                    "id": res["id"],
                    "timestamp": res["timestamp"],
                    "design_name": res["design_name"],
                    "fuzzer": self.fuzzer_name,
                    "plugin": str(self.config.eda.plugin),
                    "part": self.config.part.name,
                    "success": int(res["success"]),
                    "error": res.get("error"),
                    "elapsed_time": res.get("elapsed_time"),
                }

                paths = res.get("paths", {})
                record["bitstream"] = _read_bin(paths.get("bitstream"))
                record["netlist"] = _read_bin(paths.get("netlist"))
                record["placement_file"] = _read_bin(paths.get("placement"))
                record["offsets_file"] = _read_bin(paths.get("offsets"))

                if extra_cols:
                    record.update(extra_cols(res))

                db.insert(table, record)
                self._seen_ids.add(res["id"])

    @staticmethod
    def _find_workspace(start: Path) -> Path:
        """Return the first parent containing *project_settings.toml*."""
        for path in [start, *start.parents]:
            if (path / "project_settings.toml").exists():
                return path
        return start


# --------------------------------------------------------------------- #
# End of module
# --------------------------------------------------------------------- #
