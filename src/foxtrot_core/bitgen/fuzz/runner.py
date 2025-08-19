"""
foxtrot_core.bitgen.fuzz.runner
===============================

Run a single parameter-set in a worker process.

Key responsibilities
--------------------
• Mirror the source RTL tree into the per-run output directory.
• Render ``*.v.jinja`` templates with merged ``verilog_parameters``.
• Flatten all ``*.v*`` files so the EDA sees exactly the filenames it
  expects.
• Execute the six-verb plug-in contract for the selected EDA backend
  (create_project · add_constraints · configure_tool · build ·
   bitstream · netlist · **placement**).
"""
from __future__ import annotations

import json
import shutil
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Set

from jinja2 import Template

from foxtrot_core.bitgen.logging import get_logger
from foxtrot_core.bitgen.fuzz.config import FuzzerConfig
from foxtrot_core.bitgen.plugin.loader import load
from foxtrot_core.bitgen.subprocess import SubprocessError

log = get_logger(__name__)


def _filter_sector_file(src: Path, dst: Path, valid: Set[int]) -> None:
    """Write *dst* containing only entries whose offsets are in *valid*."""
    data: Dict[str, List[int]] = json.loads(src.read_text())
    for key, offsets in data.items():
        data[key] = [x for x in offsets if int(x) in valid]
    dst.write_text(json.dumps(data, indent=2))


def _safe_link(src: Path, dst: Path) -> None:
    """Create *dst* as a symlink to *src* (copy as fallback on Windows)."""
    if dst.exists():
        return
    try:
        dst.symlink_to(src)
    except OSError:
        shutil.copy2(src, dst)


def _new_plugin(name: str, out_dir: Path, cfg: FuzzerConfig, fuzzer: str) -> Any:
    """Instantiate and return the plug-in identified by *name*."""
    plugin_cls = load(name)
    plugin = plugin_cls(out_dir=out_dir, settings=cfg.eda)  # pass EDASettings

    # Lightweight monkey-patching with extra references expected by plugins.
    plugin.config = cfg  # type: ignore[attr-defined]
    plugin.fuzzer_name = fuzzer  # type: ignore[attr-defined]
    return plugin


def run_single_iteration(job: Dict[str, Any]) -> Dict[str, Any]:
    """Worker entry-point executed in a separate process."""
    cfg: FuzzerConfig = job["config"]
    dyn: Dict[str, Any] = job["param_set"]
    fdir = Path(job["fuzzer_dir"])
    name: str = job["fuzzer_name"]

    if "design_name" in dyn:
        cfg.design_name = dyn["design_name"]  # type: ignore[attr-defined]

    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out_dir = fdir / "output" / f"{name}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1 · copy & render HDL tree
    src_hdl = fdir / "hdl"
    dst_hdl = out_dir / "hdl"
    if not src_hdl.is_dir():
        raise FileNotFoundError(f"No 'hdl' directory in {fdir}")
    shutil.copytree(src_hdl, dst_hdl, dirs_exist_ok=True)

    final_params = {
        **cfg.verilog_parameters,
        **dyn.get("verilog_parameters", {}),
    }
    for tpl in dst_hdl.glob("*.v.jinja"):
        tpl.with_suffix("").write_text(
            Template(tpl.read_text()).render(params=final_params)
        )
        tpl.unlink()

    local_v_files = sorted(dst_hdl.glob("*.v"))

    flat_hdl: List[Path] = []
    for vfile in local_v_files:
        flat = out_dir / vfile.name
        _safe_link(vfile, flat)
        flat_hdl.append(flat)

    # 2 · constraints
    pins = cfg.pin_mappings | dyn.get("pin_mappings", {})
    locs = cfg.location_mappings | dyn.get("location_mappings", {})

    # 3 · result skeleton
    result: Dict[str, Any] = {
        "id": str(uuid.uuid4()),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "design_name": cfg.design_name,
        "params": dyn,
        "success": False,
        "group_idx": job.get("group_idx", -1),
        "param_index": job.get("param_index", -1),
    }

    try:
        plugin_key = str(cfg.eda.plugin).strip().lower()
        plugin = _new_plugin(plugin_key, out_dir, cfg, name)

        # 4 · six-verb flow
        t0 = time.perf_counter()
        plugin.create_project(
            part=cfg.part.name,
            top="top_level",
            hdl_files=flat_hdl,
        )
        plugin.add_constraints(pins=pins, locs=locs)
        plugin.configure_tool()
        plugin.build()
        elapsed = time.perf_counter() - t0

        # 5 · artefacts
        bit = plugin.bitstream()
        net = plugin.netlist()
        plc = plugin.placement()

        cfg_bytes = plugin.bit_to_cfg(bit)  # type: ignore[attr-defined]
        offsets = plugin.cfg_to_offsets(cfg_bytes)  # type: ignore[attr-defined]

        off_path = out_dir / "offsets.off"
        off_path.write_text("\n".join(map(str, offsets)))

        sector_map: Dict[str, str] = {}
        valid_offsets = set(offsets)
        for cand in (fdir / "input").glob("sectors_*.json"):
            dst = out_dir / cand.name
            _filter_sector_file(cand, dst, valid_offsets)
            sector_map[cand.name] = str(dst)

        result.update(
            success=True,
            elapsed_time=elapsed,
            paths={
                "bitstream": str(bit),
                "netlist": str(net),
                "placement": str(plc),
                "offsets": str(off_path),
                "filtered_sectors": sector_map,
            },
            data={"offsets": offsets},
        )

    except SubprocessError as exc:
        log.error("EDA flow failed: %s", exc)
        result["error"] = str(exc)
    except Exception as exc:  # noqa: BLE001
        log.exception("run_single_iteration crashed")
        result["error"] = str(exc)

    return result


# --------------------------------------------------------------------------- #
# End of module
# --------------------------------------------------------------------------- #
