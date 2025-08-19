"""
foxtrot_core.bitgen.subprocess
==============================

Light‑weight wrapper around :pymod:`subprocess` that executes an external
command, mirrors its *stdout/stderr* **live** to both the terminal and a
rotating on‑disk log‑file, and raises :class:`SubprocessError` on non‑zero exit
codes.

The helper purposefully stays dependency‑free and performs no costly I/O at
*import‑time* so that the public API can be re‑exported from
``foxtrot_core.__init__`` without side‑effects.
"""
from __future__ import annotations

import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Final, Sequence

from .logging import get_logger

# ---------------------------------------------------------------------------
# Public constants & helpers
# ---------------------------------------------------------------------------
log = get_logger(__name__)

#: Hard stop after one hour – vendor EDA tools occasionally hang indefinitely.
_TIMEOUT: Final[int] = 60 * 60  # seconds


class SubprocessError(RuntimeError):
    """Raised when an external command returns a non‑zero exit code."""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run_cmd(
    cmd: Sequence[str],
    *,
    cwd: Path,
    log_file: Path,
    wine: bool = False,
) -> None:
    """Run *cmd* inside *cwd* and mirror output into *log_file*.

    Parameters
    ----------
    cmd
        Command and its arguments as an *iterable* of tokens.  **Do not** pass
        a single string – word‑splitting is intentionally left to the caller.
    cwd
        Working directory for the spawned process.
    log_file
        File that receives a *verbatim* copy of the combined *stdout/stderr*.
    wine
        If *True* **and** ``wine`` is available on the system, prepend it to
        *cmd*.  This is a convenience switch for Windows‑only vendor tools
        called from *nix* hosts.

    Raises
    ------
    SubprocessError
        When the child process finishes with a non‑zero exit status.
    TimeoutError
        When the child process exceeds the global :data:`_TIMEOUT`.
    """

    # -- command preparation --------------------------------------
    full_cmd = [*cmd]
    if wine and shutil.which("wine"):
        full_cmd.insert(0, "wine")

    log.info("exec> %s", " ".join(shlex.quote(p) for p in full_cmd))

    # -- execution ------------------------------------------------
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("w", encoding="utf‑8") as lf:
        with subprocess.Popen(
            full_cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        ) as proc:
            try:
                assert proc.stdout is not None  # placate mypy

                # Real‑time *tee* – line‑buffered for immediate feedback.
                for line in proc.stdout:
                    lf.write(line)
                    print(line, end="", flush=True)

                proc.wait(timeout=_TIMEOUT)
            except Exception:  # noqa: BLE001 – propagate after cleanup
                proc.kill()
                proc.wait()  # ensure the process reaps to avoid zombies
                raise

            if proc.returncode:
                raise SubprocessError(
                    f"{full_cmd[0]} exited with {proc.returncode}; see {log_file}"
                )


# ---------------------------------------------------------------------------
# End of module
# ---------------------------------------------------------------------------
