"""
foxtrot_core.bitgen.config.models
=================================

Typed helpers for:
• project_settings.toml          → ProjectSettings (minimal)
• parts/.../part.toml            → PartSettings (colocated pinout/fabric)
• edas/<tool>/<version>/eda.toml → EDASettings (tool config)

Pre-release (strict):
• No legacy keys (e.g., bash_command, tcl_args_flag).
• Project does not embed/merge EDA; it only points to **active_eda**.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import tomli as tomllib
from pydantic import BaseModel, Field

__all__ = ["PartSettings", "ProjectSettings", "EDASettings"]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _load_toml(path: Path) -> Dict[str, Any]:
    """Parse *path* as TOML and return a dict."""
    path = Path(path).resolve()
    with path.open("rb") as f:
        return tomllib.load(f)


# --------------------------------------------------------------------------- #
# Pydantic models
# --------------------------------------------------------------------------- #


class PartSettings(BaseModel):
    """Typed view onto the ``[part]`` table (colocated with pinout/fabric)."""

    name: str
    vendor: str

    # Optional in TOML; default to files colocated with part.toml
    pin_definitions: Optional[Path] = Field(default=None, alias="pin_definitions")
    fabric_params: Optional[Path] = Field(default=None, alias="fabric_params")

    cfg_start_byte: int
    cfg_end_byte: int

    @classmethod
    def from_file(cls, path: Path) -> "PartSettings":
        """Return :class:`PartSettings` parsed from *path* (part.toml)."""
        path = Path(path).resolve()
        data = _load_toml(path)
        payload = data.get("part", data)

        model = cls.model_validate(payload)

        base = path.parent
        if model.pin_definitions is None:
            model.pin_definitions = (base / "pinout.json").resolve()
        else:
            model.pin_definitions = (base / model.pin_definitions).resolve()

        if model.fabric_params is None:
            model.fabric_params = (base / "fabric.json").resolve()
        else:
            model.fabric_params = (base / model.fabric_params).resolve()

        return model


class ProjectSettings(BaseModel):
    """
    Minimal project settings.

    Required *project_settings.toml* keys:
      [project]
      active_part = "parts/<vendor>/<family>/<part>"
      active_eda  = "edas/<tool>/<version>"         # directory; contains eda.toml
      db_path     = "bitstreams.db"
      active_fuzzer = "fuzzers/.../script.py"       # optional
    """

    active_part: Path
    active_eda: Path
    active_fuzzer: Optional[Path] = Field(default=None, alias="active_fuzzer")
    db_path: Path

    # derived
    working_directory: Path

    @classmethod
    def from_file(cls, path: Path) -> "ProjectSettings":
        """Return :class:`ProjectSettings` parsed from *path* (no EDA merge)."""
        path = Path(path).resolve()
        ws_root = path.parent

        proj_raw = _load_toml(path)
        proj = proj_raw.get("project", proj_raw)

        # Provide placeholder for derived field
        tmp = {**proj, "working_directory": str(ws_root)}
        model = cls.model_validate(tmp)

        # Normalize paths relative to workspace
        model.active_part = (ws_root / model.active_part).resolve()
        model.active_eda = (ws_root / model.active_eda).resolve()
        if model.active_fuzzer is not None:
            model.active_fuzzer = (ws_root / model.active_fuzzer).resolve()
        model.db_path = (ws_root / model.db_path).resolve()
        model.working_directory = ws_root

        return model


class EDASettings(BaseModel):
    """
    Tool configuration loaded from *edas/<tool>/<version>/eda.toml*.

    Required keys:
      [eda]
      plugin         = "quartus_ii90" | "vivado_2024" | …
      tcl_executable = "/path/to/tcl/driver"

    Optional keys:
      use_wine       = true|false
      wine_executable= "/usr/bin/wine"
    """

    plugin: str
    tcl_executable: Path
    use_wine: bool = False
    wine_executable: Path = Path("/usr/bin/wine")

    @classmethod
    def from_file(cls, path: Path) -> "EDASettings":
        """Return :class:`EDASettings` parsed from *edas/.../eda.toml*."""
        path = Path(path).resolve()
        data = _load_toml(path)
        payload = data.get("eda", data)

        if "plugin" not in payload or "tcl_executable" not in payload:
            raise ValueError(
                f"{path} must define [eda].plugin and [eda].tcl_executable"
            )

        model = cls.model_validate(payload)
        model.tcl_executable = Path(model.tcl_executable).resolve()
        if model.wine_executable:
            model.wine_executable = Path(model.wine_executable).resolve()
        return model
