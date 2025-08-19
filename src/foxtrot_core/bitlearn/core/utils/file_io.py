"""IO helpers for BitLearn – tolerant JSON, pure-stream 7-Zip, NPZ save."""
from __future__ import annotations

import ast
import io
import itertools
import json
import shutil
import subprocess as sp
from pathlib import Path
from typing import Any, Dict, Generator, Iterator

import ijson
import numpy as np
import py7zr

__all__ = [
    "iter_raw_files",
    "iter_7z_entries",
    "load_json",
    "save_npz",
]

# ───────────────────────── directory scan ─────────────────────────────── #
_RAW_DIR = Path("data/raw")


def iter_raw_files() -> Iterator[Path]:
    if _RAW_DIR.exists():
        yield from (p for p in _RAW_DIR.rglob("*") if p.is_file())


# ───────────────────────── strict JSON loader ─────────────────────────── #
def load_json(path: str | Path):
    return json.loads(Path(path).expanduser().read_text(encoding="utf-8"))


# ───────────────────────── 7-Zip JSON streaming ────────────────────────── #
def iter_7z_entries(archive_path: str | Path) -> Generator[Dict[str, Any], None, None]:
    """
    Stream JSON objects from the *first* member of a .7z archive.

    • Works on **all** py7zr versions or via `7z -so`.
    • Accepts array JSON, ND-JSON and huge object-maps.
    • Tolerates single-quoted keys (`ast.literal_eval` fallback).
    """
    archive_path = Path(archive_path).expanduser()

    # helper → open first regular member as **text** stream
    def _open_member(zf: "py7zr.SevenZipFile") -> io.TextIOBase:
        name = next(n for n in zf.getnames() if not n.endswith("/"))

        try:  # ≥ 0.20
            return io.TextIOWrapper(zf.open(name, "r"), encoding="utf-8")  # type: ignore[attr-defined]
        except AttributeError:
            pass
        try:  # 0.16 – 0.19
            data = zf.read([name])[name]  # type: ignore[attr-defined]
            return io.TextIOWrapper(io.BytesIO(data), encoding="utf-8")
        except AttributeError:
            pass
        try:  # 0.15
            data = zf.readall()[name]  # type: ignore[attr-defined]
            return io.TextIOWrapper(io.BytesIO(data), encoding="utf-8")
        except AttributeError:
            pass

        # CLI pipe — binary stdout → wrap once
        exe = (
            shutil.which("7z")
            or shutil.which("7zz")
            or shutil.which("7za")
            or shutil.which("7zr")
        )
        if not exe:
            raise RuntimeError("No 7-Zip executable on PATH")

        proc = sp.Popen(
            [exe, "e", "-so", str(archive_path), name],
            stdout=sp.PIPE,
            stderr=sp.DEVNULL,
            bufsize=2 ** 20,
            text=False,
        )

        class _Pipe(io.TextIOWrapper):
            def close(self):  # noqa: D401
                super().close()
                proc.terminate()
                proc.wait()

        return _Pipe(proc.stdout, encoding="utf-8")  # type: ignore[arg-type]

    with py7zr.SevenZipFile(archive_path, mode="r") as zf:
        fh = _open_member(zf)

        first_line = fh.readline()
        if not first_line:
            return  # empty member

        # build an iterator that re-plays the first line
        stream = itertools.chain([first_line], fh)

        # fast-path: pure array JSON
        if first_line.lstrip().startswith("["):
            yield from ijson.items(stream, "item")
            return

        # line-wise path: ND-JSON *or* object-map
        buffer, depth = [], 0
        for raw in stream:
            line = raw.strip()
            if not line:
                continue

            # drop outer map sugar
            if line in ("{", "}", "},"):
                continue
            if line.endswith(","):
                line = line[:-1]
            if line[0] in "\"'":  # "key": { … }
                colon = line.find(":")
                if colon != -1:
                    line = line[colon + 1 :].lstrip()

            depth += line.count("{") - line.count("}")
            buffer.append(line)

            if depth == 0:  # complete record
                snippet = " ".join(buffer)
                try:
                    yield json.loads(snippet)
                except json.JSONDecodeError:
                    yield ast.literal_eval(snippet)
                buffer.clear()

        # trailing fragment (malformed file but salvageable)
        if buffer:
            snippet = " ".join(buffer)
            try:
                yield json.loads(snippet)
            except json.JSONDecodeError:
                yield ast.literal_eval(snippet)


# ───────────────────────── NPZ saver ───────────────────────────────────── #
def save_npz(out_path: Path, X: np.ndarray, y: dict[str, np.ndarray]):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, X=X, **y)
