"""
foxtrot_core.bitgen.cli
=======================

Unified, production-ready **Typer** CLI for the BitGen toolkit.

This module provides a thin, dependency-light command surface for running
fuzzers, listing installed EDA plug-ins, inspecting workspaces, and
validating common pitfalls. Heavy or optional dependencies are only
imported **inside** command bodies to keep `--help` fast.

Commands
--------
run
    Execute the active fuzzer script inside a Foxtrot workspace.
plugins
    List discovered EDA plug-ins (entry-point group: ``foxtrot.plugins``).
inspect
    Print a summary of the resolved workspace pointers and files.
doctor
    Validate required files/paths and basic writability.

Examples
--------
Run the active fuzzer with an optional override TOML::

    python -m foxtrot_core bitgen run -w /path/to/ws -o override.toml

List installed EDA backends::

    python -m foxtrot_core bitgen plugins

Inspect a workspace before executing anything::

    python -m foxtrot_core bitgen inspect -w /path/to/ws

Exit Codes
----------
0
    Success (or informational command).
1
    Validation error or missing required artefacts.
130
    Interrupted by user (Ctrl+C).

Notes
-----
* All file-system paths printed by the CLI are fully resolved.
* No secrets or credentials are read from disk; environment variables are
  not required for these commands.
"""
from __future__ import annotations

# std-lib imports
import runpy
from pathlib import Path
from typing import Any, Dict, Optional

# third-party imports
import typer

# local imports
from foxtrot_core.bitgen.fuzz.config import FuzzerConfig
from foxtrot_core.bitgen.logging import get_logger
from foxtrot_core.bitgen.plugin.loader import discover

LOG = get_logger(__name__)
app = typer.Typer(
    help="Foxtrot BitGen CLI — run fuzzers, list plugins, inspect workspaces",
    no_args_is_help=True,
)

# ──────────────────────────────────────────────────────────────────────────────
# Private helpers
# ──────────────────────────────────────────────────────────────────────────────


def _resolve_fuzzer_script(cfg: FuzzerConfig) -> Path:
    """Resolve the active fuzzer script path and ensure it exists.

    Parameters
    ----------
    cfg
        Fully constructed :class:`~foxtrot_core.bitgen.fuzz.config.FuzzerConfig`.

    Returns
    -------
    pathlib.Path
        Absolute path to the fuzzer script.

    Raises
    ------
    FileNotFoundError
        If the configured fuzzer script does not exist or is not a file.
    """
    rel = Path(cfg.project.active_fuzzer)
    script = (cfg.ws / rel).resolve()
    if not script.exists() or not script.is_file():
        raise FileNotFoundError(f"Active fuzzer script not found: {script}")
    return script


def _resolve_workspace_paths(cfg: FuzzerConfig) -> Dict[str, Any]:
    """Compute key workspace paths derived from a :class:`FuzzerConfig`.

    Assumes ``cfg.project.active_part`` and ``cfg.project.active_eda`` are
    **folders** relative to ``cfg.ws``; the pin/fabric JSONs are relative
    to the part folder.

    Parameters
    ----------
    cfg
        A parsed and optionally override-applied configuration.

    Returns
    -------
    dict
        Mapping with keys: ``ws``, ``part_dir``, ``part_toml``, ``pinout``,
        ``fabric``, ``eda_dir``, ``eda_toml``, ``fuzzer_script``, ``db_path``.
    """
    ws = cfg.ws

    part_dir = (ws / cfg.project.active_part).resolve()
    part_toml = part_dir / "part.toml"

    # pin_definitions / fabric_params are relative to part_dir
    pin_rel = getattr(cfg.part, "pin_definitions", "pinout.json")
    fab_rel = getattr(cfg.part, "fabric_params", "fabric.json")
    pinout = (part_dir / pin_rel).resolve()
    fabric = (part_dir / fab_rel).resolve()

    eda_dir = (ws / cfg.project.active_eda).resolve()
    eda_toml = eda_dir / "eda.toml"

    # fuzzer & db path (db can be absolute or relative to ws)
    fuzzer_rel = Path(cfg.project.active_fuzzer)
    fuzzer_script = (ws / fuzzer_rel).resolve()

    db_path = Path(cfg.project.db_path)
    db_resolved = (db_path if db_path.is_absolute() else (ws / db_path)).resolve()

    return {
        "ws": ws,
        "part_dir": part_dir,
        "part_toml": part_toml,
        "pinout": pinout,
        "fabric": fabric,
        "eda_dir": eda_dir,
        "eda_toml": eda_toml,
        "fuzzer_script": fuzzer_script,
        "db_path": db_resolved,
    }


def _run_workspace(workspace: Path, override: Optional[Path]) -> None:
    """Execute the active fuzzer script for the given workspace.

    Parameters
    ----------
    workspace
        Path to the workspace root (must exist).
    override
        Optional path to an override TOML that will be applied on top of the
        workspace configuration.
    """
    cfg = FuzzerConfig(workspace)
    cfg.apply_override(override)
    script = _resolve_fuzzer_script(cfg)
    LOG.info("Running fuzzer: %s", script)
    runpy.run_path(str(script), run_name="__main__", init_globals={"_foxtrot_cfg": cfg})


def _echo_key_value(label: str, value: str) -> None:
    """Pretty-print a left-aligned label with its value."""
    typer.echo(f"{label:<17} : {value}")


def _format_status(path: Path, required: bool = True) -> str:
    """Return a colored status label for a path existence check."""
    if path.exists():
        return typer.style("OK", fg=typer.colors.GREEN)
    return typer.style(
        "MISSING" if required else "—",
        fg=typer.colors.RED if required else typer.colors.YELLOW,
    )


def os_access(p: Path) -> bool:
    """Best-effort writability test for a folder.

    Parameters
    ----------
    p
        Directory to probe.

    Returns
    -------
    bool
        ``True`` if the directory looks writable, else ``False``.
    """
    try:
        test = p / ".foxtrot_write_test"
        test.touch(exist_ok=True)
        test.unlink(missing_ok=True)
        return True
    except Exception:
        return False


# ──────────────────────────────────────────────────────────────────────────────
# Commands
# ──────────────────────────────────────────────────────────────────────────────


@app.command("run", help="Execute the active fuzzer in a workspace")
def run(
    workspace: Path = typer.Option(
        ...,
        "--workspace",
        "-w",
        exists=True,
        file_okay=False,
        readable=True,
        help="Workspace root",
    ),
    override: Optional[Path] = typer.Option(
        None,
        "--override",
        "-o",
        exists=True,
        dir_okay=False,
        readable=True,
        help="Optional override TOML",
    ),
) -> None:
    """Run the current fuzzer against a workspace."""
    _run_workspace(workspace, override)


@app.command("plugins", help="List installed EDA backends (entry-points)")
def plugins() -> None:
    """Discover and print available EDA plug-ins."""
    eps = discover()
    if not eps:
        typer.echo("No EDA plugins discovered (entry-point group: foxtrot.plugins).")
        raise typer.Exit(code=0)
    typer.echo("Discovered EDA plugins:")
    for name, cls in sorted(eps.items()):
        typer.echo(f"  • {name:<20}  {cls.__module__}:{cls.__name__}")


@app.command("inspect", help="Print a quick summary of what would run for a workspace")
def inspect(
    workspace: Path = typer.Option(
        ...,
        "--workspace",
        "-w",
        exists=True,
        file_okay=False,
        readable=True,
        help="Workspace root",
    ),
    override: Optional[Path] = typer.Option(
        None,
        "--override",
        "-o",
        exists=True,
        dir_okay=False,
        readable=True,
        help="Optional override TOML",
    ),
) -> None:
    """Show resolved fuzzer script, part/EDA folders, and related files."""
    cfg = FuzzerConfig(workspace)
    cfg.apply_override(override)

    try:
        script = _resolve_fuzzer_script(cfg)
    except FileNotFoundError as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    paths = _resolve_workspace_paths(cfg)

    _echo_key_value("Workspace", str(paths["ws"]))
    _echo_key_value("Active fuzzer", str(cfg.project.active_fuzzer))
    _echo_key_value("Script path", str(script))

    _echo_key_value("Active part", str(cfg.project.active_part))
    _echo_key_value(
        "part.toml", f"{paths['part_toml']}  [{_format_status(paths['part_toml'])}]"
    )
    _echo_key_value(
        "pinout.json", f"{paths['pinout']}  [{_format_status(paths['pinout'])}]"
    )
    # fabric.json may be present but unused; mark as optional
    _echo_key_value(
        "fabric.json",
        f"{paths['fabric']}  [{_format_status(paths['fabric'], required=False)}]",
    )

    _echo_key_value("Active EDA", str(cfg.project.active_eda))
    _echo_key_value(
        "eda.toml", f"{paths['eda_toml']}  [{_format_status(paths['eda_toml'])}]"
    )
    _echo_key_value("EDA plugin", str(cfg.eda.plugin))
    _echo_key_value("TCL executable", str(cfg.eda.tcl_executable))
    _echo_key_value("use_wine", str(cfg.eda.use_wine))
    _echo_key_value("wine_executable", str(cfg.eda.wine_executable))

    _echo_key_value("DB path", str(paths["db_path"]))
    if override:
        _echo_key_value("Override TOML", str(override))


@app.command(
    "doctor", help="Validate workspace pointers (part/EDA/fuzzer) and required files"
)
def doctor(
    workspace: Path = typer.Option(
        ...,
        "--workspace",
        "-w",
        exists=True,
        file_okay=False,
        readable=True,
        help="Workspace root",
    ),
    override: Optional[Path] = typer.Option(
        None,
        "--override",
        "-o",
        exists=True,
        dir_okay=False,
        readable=True,
        help="Optional override TOML",
    ),
) -> None:
    """Perform workspace validation and exit non-zero on failures.

    Checks performed
    ----------------
    * Active fuzzer script exists
    * Part folder & ``part.toml`` exist
    * ``pinout.json`` exists
    * EDA folder & ``eda.toml`` exist
    * TCL executable path exists (best effort)
    * DB parent directory appears writable
    """
    cfg = FuzzerConfig(workspace)
    cfg.apply_override(override)

    errors = 0

    # Resolve and check paths
    try:
        script = _resolve_fuzzer_script(cfg)
        typer.secho(f"✔ Fuzzer script: {script}", fg=typer.colors.GREEN)
    except FileNotFoundError as exc:
        typer.secho(f"✘ {exc}", fg=typer.colors.RED)
        errors += 1

    paths = _resolve_workspace_paths(cfg)

    def need(p: Path, label: str) -> None:
        nonlocal errors
        if p.exists():
            typer.secho(f"✔ {label}: {p}", fg=typer.colors.GREEN)
        else:
            typer.secho(f"✘ {label} MISSING: {p}", fg=typer.colors.RED)
            errors += 1

    def want(p: Path, label: str) -> None:
        if p.exists():
            typer.secho(f"• {label}: {p}", fg=typer.colors.GREEN)
        else:
            typer.secho(f"• {label} (optional) not found: {p}", fg=typer.colors.YELLOW)

    # Required
    need(paths["part_dir"], "Part folder")
    need(paths["part_toml"], "part.toml")
    need(paths["pinout"], "pinout.json")
    need(paths["eda_dir"], "EDA folder")
    need(paths["eda_toml"], "eda.toml")

    # Optional but useful
    want(paths["fabric"], "fabric.json")

    # TCL exec check (best effort; may be .exe on Linux with WINE)
    tcl = Path(str(cfg.eda.tcl_executable))
    if tcl.exists():
        typer.secho(f"✔ TCL executable: {tcl}", fg=typer.colors.GREEN)
    else:
        typer.secho(
            f"• TCL executable not found on disk: {tcl}", fg=typer.colors.YELLOW
        )

    # DB parent writable?
    db_parent = paths["db_path"].parent
    if db_parent.exists() and db_parent.is_dir() and os_access(db_parent):
        typer.secho(f"✔ DB folder writable: {db_parent}", fg=typer.colors.GREEN)
    else:
        typer.secho(
            f"• DB folder may not be writable: {db_parent}", fg=typer.colors.YELLOW
        )

    if errors:
        raise typer.Exit(code=1)


def main() -> None:
    """Entrypoint used by ``python -m foxtrot_core.bitgen`` console script."""
    app()


if __name__ == "__main__":
    main()
