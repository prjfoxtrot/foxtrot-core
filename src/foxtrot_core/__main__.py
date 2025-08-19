"""
foxtrot_core.__main__
=====================

Umbrella Typer-based CLI entry point for the **Foxtrot Core** package.

This module exposes a lightweight command group that *forwards* subcommands
to the real CLIs implemented inside each subpackage. The design keeps the
top-level package import cost minimal while still providing a convenient
``python -m foxtrot_core ...`` experience.

Usage
-----
From a shell:

- Show umbrella help::

    python -m foxtrot_core --help

- Delegate to a subpackage CLI (help is passed through)::

    python -m foxtrot_core bitgen --help
    python -m foxtrot_core bitlearn --help
    python -m foxtrot_core fabmap --help
    python -m foxtrot_core bitmap --help

Notes
-----
- We intentionally disable the built-in ``--help`` handling on the stub
  subcommands so that unknown options (including ``--help``) are forwarded
  to the underlying Typer/Click applications unchanged.
- Optional extras may be required for some subcommands. If a subcommand is
  unavailable, a friendly hint is printed with the corresponding extras
  selector (e.g., ``pip install 'foxtrot-core[analysis]'``).
"""
from __future__ import annotations

# std-lib imports
import importlib
from typing import Any, List, Optional

# third-party imports
import typer

# -----------------------------------------------------------------------------
# Typer App (public API)
# -----------------------------------------------------------------------------

app = typer.Typer(help="Foxtrot Core — umbrella CLI for subpackage commands")

# Turn OFF Click’s built-in --help for these stubs so we can pass it through.
CONTEXT_SETTINGS = {
    "ignore_unknown_options": True,
    "allow_extra_args": True,
    "help_option_names": [],
}

__all__ = ["app", "main"]


# -----------------------------------------------------------------------------
# Private helpers
# -----------------------------------------------------------------------------
def _forward(import_path: str, extra_hint: Optional[str], args: List[str]) -> int:
    """Import and dispatch to a subpackage Typer/Click app.

    Parameters
    ----------
    import_path
        Dotted import path to a module exposing a top-level ``app`` object
        compatible with Click/Typer.
    extra_hint
        Optional extras selector to suggest if the import fails due to missing
        optional dependencies (e.g., ``analysis``).
    args
        Raw CLI arguments (without the subcommand itself) to forward.

    Returns
    -------
    int
        Process exit code returned by the delegated CLI.
    """
    try:
        mod: Any = importlib.import_module(import_path)
        real_app: Any = getattr(mod, "app")
    except Exception as exc:  # noqa: BLE001 (user-friendly CLI error path)
        hint = (
            f"\n\nTip: install optional deps with:\n"
            f"  pip install 'foxtrot-core[{extra_hint}]'"
            if extra_hint
            else ""
        )
        typer.secho(f"Command unavailable: {exc}{hint}", fg=typer.colors.YELLOW)
        return 1

    # Delegate using the Click/Typer callable interface. Do NOT use .main;
    # some Typer versions do not expose it on the app object.
    try:
        result = real_app(standalone_mode=False, args=args)
        return int(result) if isinstance(result, int) else 0
    except SystemExit as sys_exit:
        return int(getattr(sys_exit, "code", 0) or 0)
    except KeyboardInterrupt:
        typer.secho("Aborted by user.", fg=typer.colors.RED)
        return 130


# -----------------------------------------------------------------------------
# Subcommands (stubs that forward to real CLIs)
# -----------------------------------------------------------------------------
@app.command("bitgen", context_settings=CONTEXT_SETTINGS)
def bitgen_cmd(ctx: typer.Context) -> None:
    """Bitstream generation & EDA integration commands."""
    raise typer.Exit(_forward("foxtrot_core.bitgen.cli", None, list(ctx.args)))


@app.command("bitlearn", context_settings=CONTEXT_SETTINGS)
def bitlearn_cmd(ctx: typer.Context) -> None:
    """Bitstream ML workflows: preprocess, train, evaluate."""
    raise typer.Exit(_forward("foxtrot_core.bitlearn.cli", "analysis", list(ctx.args)))


@app.command("fabmap", context_settings=CONTEXT_SETTINGS)
def fabmap_cmd(ctx: typer.Context) -> None:
    """Fabric mapping utilities and lattice tools."""
    raise typer.Exit(_forward("foxtrot_core.fabmap.cli", "analysis", list(ctx.args)))


@app.command("bitmap", context_settings=CONTEXT_SETTINGS)
def bitmap_cmd(ctx: typer.Context) -> None:
    """Bitmap analytics, clustering, and visualization."""
    raise typer.Exit(_forward("foxtrot_core.bitmap.cli", "analysis", list(ctx.args)))


# -----------------------------------------------------------------------------
# Entrypoint
# -----------------------------------------------------------------------------
def main() -> None:
    """Run the umbrella CLI."""
    app()


if __name__ == "__main__":
    main()
