"""
foxtrot_core.bitgen.plugin.base
===============================

A minimal contract every EDA back-end must fulfil.  The contract is
intentionally tiny – only **six mandatory verbs** – yet it still covers
the complete life-cycle of a fuzzing run.

Verbs are grouped into *phases* so it is obvious *when* each method is
supposed to be called.

────────────────────────────────────────────────────────────────────
MANDATORY VERBS (✱)
──────────────────
Phase 1 · INITIALISATION
------------------------
create_project✱(
    *,
    part: str,
    top: str,
    hdl_files: Iterable[pathlib.Path]
) -> None
    • Create or open the project inside the vendor tool.
    • Add every HDL file (absolute paths) given in *hdl_files*.
    • *part* is a vendor string (e.g. “EP4CE15E22C8”).
    • *top* is the top-level entity / module name.

add_constraints✱(
    *,
    pins: Dict[str, str],
    locs: Dict[str, str]
) -> None
    • *pins*  – pin-name → signal label (e.g. "IOB_16" → "clk").
    • *locs*  – cell/net → part location  (LUT/HARDLOGIC to site).
    • Plugins decide how they translate these into their native
      constraint formats (XDC/UCF, SDC, QSF, …).
    • This **replaces** every previous constraint of the same type
      (plugins should start from a clean slate each run).

Phase 2 · TOOL OPTIONS
----------------------
configure_tool(
) -> None
    • Optional. Flip optimisation switches, timing effort, etc.
    • Called *after* add_constraints(), *before* build().
    • Safe to no-op if the tool has nothing extra to configure.

Phase 3 · RUN
-------------
build✱(
) -> None
    • Run synthesis, place-&-route and bitstream generation.
    • Must raise a *sub-class* of `RuntimeError`
      when the vendor tool fails.

Phase 4 · ARTEFACTS
-------------------
bitstream✱(
) -> pathlib.Path
    • Return the **absolute** path to the generated bitstream.
      The file *must* exist when the method returns.

netlist✱(
) -> pathlib.Path
    • Return the **absolute** path to a gate-level netlist
      (post-synth or post-impl – plugin’s choice).

placement✱(
) -> pathlib.Path
    • Return the **absolute** path to *placement.csv* written in the
      cross-vendor four-column format: **BEL,LOC,NET,VALUE**.

────────────────────────────────────────────────────────────────────
OPTIONAL VERBS (may be omitted)
────────────────────────────────────────────────────────────────────
bit_to_cfg(bit)             -> bytes
cfg_to_offsets(cfg)         -> List[int]
offsets_intersection(a,b,o) -> List[int]
offsets_subtract(base,rm,o) -> List[int]
net_endpoints(netlist,*)    -> Dict[str,List[dict]]

See individual plug-in implementations for concrete examples.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterable, List

from jinja2 import Environment, FileSystemLoader, TemplateNotFound

from ..subprocess import run_cmd

if TYPE_CHECKING:  # Heavy imports avoided at runtime
    from ..config.models import EDASettings

PathList = List[Path]


class PluginBase(ABC):
    """Abstract base class specifying the six-verb plug-in contract."""

    # ─────────────────────────────── phases ──────────────────────────────
    # Phase 1 · INITIALISATION
    # --------------------------------------------------------------------
    @abstractmethod
    def create_project(
        self,
        *,
        part: str,
        top: str,
        hdl_files: Iterable[Path],
    ) -> None:
        """Create or open the vendor project and add *hdl_files*."""

    @abstractmethod
    def add_constraints(
        self,
        *,
        pins: Dict[str, str],
        locs: Dict[str, str],
    ) -> None:
        """Replace the existing pin/location constraints."""

    # Phase 2 · TOOL OPTIONS
    # --------------------------------------------------------------------
    def configure_tool(self) -> None:
        """Optional hook for tool-specific optimisation switches."""
        # Most plug-ins have nothing to tweak; override when needed.

    # Phase 3 · RUN
    # --------------------------------------------------------------------
    @abstractmethod
    def build(self) -> None:
        """Run synthesis, place-&-route and bitstream generation."""

    # Phase 4 · ARTEFACTS
    # --------------------------------------------------------------------
    @abstractmethod
    def bitstream(self) -> Path:
        """Return the absolute path to the generated bitstream."""

    @abstractmethod
    def netlist(self) -> Path:
        """Return the absolute path to the generated gate-level netlist."""

    @abstractmethod
    def placement(self) -> Path:
        """Return the absolute path to *placement.csv* (BEL,LOC,NET,VALUE)."""

    # ─────────────────────── optional extension verbs ────────────────────
    # bit/cfg helpers
    def bit_to_cfg(self, bit: Path) -> bytes:
        ...  # noqa: D401

    def cfg_to_offsets(self, cfg: bytes) -> List[int]:
        ...

    def offsets_intersection(self, a: Path, b: Path, out: Path) -> List[int]:
        ...

    def offsets_subtract(self, base: Path, rm: Path, out: Path) -> List[int]:
        ...

    # net introspection
    def net_endpoints(
        self,
        *,
        netlist: Path,
        json_out: Path | None = None,
    ) -> Dict[str, List[dict]]:
        ...

    # ───────────────────────── infrastructure helpers ────────────────────
    def __init__(self, *, out_dir: Path, settings: "EDASettings") -> None:
        self.out_dir = Path(out_dir)
        self.settings = settings
        self.out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # public helpers
    # ------------------------------------------------------------------ #
    def render_hdl(
        self,
        src_dir: Path,
        targets: List[str],
        ctx: Dict[str, Any],
    ) -> PathList:
        """Render or copy *targets* from *src_dir* into *out_dir/hdl*."""
        dst_root = self.out_dir / "hdl"
        dst_root.mkdir(exist_ok=True)

        jinja_env = Environment(loader=FileSystemLoader(str(src_dir)))

        rendered: PathList = []
        for name in targets:
            dst = dst_root / name
            try:
                jinja_env.get_template(f"{name}.jinja").stream(**ctx).dump(dst)
            except TemplateNotFound:
                dst.write_bytes((src_dir / name).read_bytes())
            rendered.append(dst)

        return rendered

    def sh(self, cmd: List[str], *, log_name: str) -> None:
        """Execute *cmd* inside *out_dir* and tee output to *log_name*."""
        run_cmd(
            cmd,
            cwd=self.out_dir,
            log_file=self.out_dir / log_name,
            wine=self.settings.use_wine,
        )
