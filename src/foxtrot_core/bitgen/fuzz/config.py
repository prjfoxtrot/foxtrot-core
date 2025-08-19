"""
foxtrot_core.bitgen.fuzz.config
===============================

Light-weight helpers for fuzzer configuration (pre-release, strict).
"""
from __future__ import annotations

import json
import tomli as tomllib
from pathlib import Path
from typing import Any, Dict, Optional

from ..config.models import PartSettings, ProjectSettings, EDASettings

__all__ = ["FuzzerConfig"]


class FuzzerConfig:
    """High-level wrapper around workspace-level configuration."""

    # ------------------------------------------------------------------ #
    # construction
    # ------------------------------------------------------------------ #
    def __init__(self, workspace: Path) -> None:
        self.ws: Path = Path(workspace).expanduser().resolve()

        # static configuration files
        self.project: ProjectSettings = ProjectSettings.from_file(
            self.ws / "project_settings.toml"
        )
        self.part: PartSettings = PartSettings.from_file(
            (self.project.active_part / "part.toml").resolve()
        )
        self.eda: EDASettings = EDASettings.from_file(
            (self.project.active_eda / "eda.toml").resolve()
        )

        # runtime design-sets  {design_name → params_dict}
        self._design_sets: Dict[str, Dict[str, Any]] = {}
        self._design_name: str = "base"

    # ------------------------------------------------------------------ #
    # design-set handling
    # ------------------------------------------------------------------ #
    @property
    def design_name(self) -> str:
        """Return the name of the currently active design-set."""
        return self._design_name

    @design_name.setter
    def design_name(self, value: str) -> None:
        self._design_name = value

    def load_design(self, fuzzer_dir: Path, design_name: str = "base") -> None:
        """
        Load *<design_name>_params.json* from *<fuzzer_dir>/config*.
        """
        cfg_file = fuzzer_dir / "config" / f"{design_name}_params.json"
        if not cfg_file.is_file():
            raise FileNotFoundError(cfg_file)

        self._design_sets[design_name] = json.loads(
            cfg_file.read_text(encoding="utf-8")
        )
        self._design_name = design_name

    # ------------------------------------------------------------------ #
    # convenience proxies
    # ------------------------------------------------------------------ #
    @property
    def active(self) -> Dict[str, Any]:
        """Return the active design-set dictionary."""
        return self._design_sets.get(self._design_name, {})

    # TODO(prj‑foxtrot): Remove legacy alias ``active_params`` after v2 deprecation (2025‑07‑21)
    active_params = active  # alias for existing fuzzers

    @property
    def verilog_parameters(self) -> Dict[str, Any]:
        return self.active.get("verilog_parameters", {})

    @property
    def pin_mappings(self) -> Dict[str, str]:
        return self.active.get("pin_mappings", {})

    @property
    def location_mappings(self) -> Dict[str, str]:
        return self.active.get("location_mappings", {})

    # ------------------------------------------------------------------ #
    # override handling
    # ------------------------------------------------------------------ #
    def apply_override(self, override_file: Optional[Path]) -> None:
        """
        Merge an *override TOML* into the live configuration.

        * Every non-empty key in ``[project]`` replaces the base value.
        * Every non-empty key in ``[part]`` replaces the base value.
        * Every non-empty key in ``[eda]`` replaces the base value.
        Path-like strings are converted to ``Path`` for type safety.
        """
        if not override_file or not override_file.is_file():
            return

        data = tomllib.loads(override_file.read_text(encoding="utf-8"))

        # -------- project ------------------------------------------------ #
        proj_delta = {
            k: v for k, v in data.get("project", {}).items() if v not in ("", None)
        }
        if proj_delta:
            self.project = self.project.model_copy(update=proj_delta)  # type: ignore[arg-type]
            # If active_part or active_eda changed, reload dependent models
            if "active_part" in proj_delta:
                self.part = PartSettings.from_file(
                    (self.project.active_part / "part.toml").resolve()
                )
            if "active_eda" in proj_delta:
                self.eda = EDASettings.from_file(
                    (self.project.active_eda / "eda.toml").resolve()
                )

        # -------- part --------------------------------------------------- #
        part_raw = {
            k: v for k, v in data.get("part", {}).items() if v not in ("", None)
        }
        if part_raw:
            path_fields = {"pin_definitions", "fabric_params"}
            for key in path_fields & part_raw.keys():
                part_raw[key] = Path(part_raw[key])
            self.part = self.part.model_copy(update=part_raw)  # type: ignore[arg-type]

        # -------- eda ---------------------------------------------------- #
        eda_raw = {k: v for k, v in data.get("eda", {}).items() if v not in ("", None)}
        if eda_raw:
            path_fields = {"tcl_executable", "wine_executable"}
            for key in path_fields & eda_raw.keys():
                eda_raw[key] = Path(eda_raw[key])
            self.eda = self.eda.model_copy(update=eda_raw)  # type: ignore[arg-type]
