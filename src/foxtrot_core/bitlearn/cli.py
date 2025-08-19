"""
foxtrot_core.bitlearn.cli
=========================

Production-ready **Typer** CLI for BitLearn workflows:
preprocessing raw data, training models (single run or parameter sweep),
and evaluating trained artefacts.

Design
------
Heavy dependencies (TensorFlow, Pandas, YAML, etc.) are imported **lazily**
inside commands so that `--help` remains responsive and import-time overhead
is minimized.

Commands
--------
preprocess
    Stream a raw dataset and write ``preprocessed_<tag>.npz``.
train
    Train a single episode on one dataset NPZ.
sweep
    Grid-sweep over learning rates × epochs (optionally multiple NPZs).
test
    Evaluate a label/run/sweep against a test NPZ.

Examples
--------
Preprocess a dataset::

    python -m foxtrot_core bitlearn preprocess data/raw/train.json --tag train

Train one run::

    python -m foxtrot_core bitlearn train data/preprocessed/preprocessed_train.npz --epochs 50 --batch-size 64

Evaluate all labels in a run::

    python -m foxtrot_core bitlearn test experiments/run_* data/preprocessed/preprocessed_test.npz
"""
from __future__ import annotations

# std-lib imports
import datetime as _dt
import re
from pathlib import Path
from typing import List, Optional

# third-party imports
import typer

app = typer.Typer(
    help="BitLearn CLI — preprocess · train · sweep · test",
    no_args_is_help=True,
)

# ───────────────────────── helpers ───────────────────────── #


def _slug(text: str) -> str:
    """Create a filesystem-safe slug.

    Parameters
    ----------
    text
        Human-readable string (e.g. experiment title).

    Returns
    -------
    str
        Sanitized slug with spaces turned to underscores and non-portable
        characters replaced by ``_``.
    """
    s = (text or "").strip().replace(" ", "_")
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s) or "experiment"


def _is_run_dir(p: Path) -> bool:
    """Return ``True`` if *p* looks like a training run directory."""
    return p.is_dir() and any(
        (d / "model.keras").exists() for d in p.iterdir() if d.is_dir()
    )


def _label_dirs(run_dir: Path) -> List[Path]:
    """List label subdirectories inside a run directory (those with ``model.keras``)."""
    return sorted(
        [d for d in run_dir.iterdir() if d.is_dir() and (d / "model.keras").exists()],
        key=lambda x: x.name,
    )


def _discover_runs_in_sweep(sweep_dir: Path) -> List[Path]:
    """Return run directories inside a sweep folder."""
    return [d for d in sorted(sweep_dir.iterdir()) if _is_run_dir(d)]


def _parse_list(arg: str, typ=float):
    """Parse a comma-list or set-literal (``{...}``) into typed values.

    Parameters
    ----------
    arg
        String like ``"1e-3,1e-4"`` or ``"{1e-3,1e-4}"``.
    typ
        Callable for casting each token (e.g., :class:`float`, :class:`int`).

    Returns
    -------
    list
        Parsed values (empty if input is empty/whitespace).
    """
    s = arg.strip()
    if s.startswith("{") and s.endswith("}"):
        s = s[1:-1]
    s = s.replace(" ", "")
    if not s:
        return []
    return [typ(x) for x in s.split(",")]


# ───────────────────────── commands ───────────────────────── #


@app.command(help="Stream a raw dataset → data/preprocessed/preprocessed_<tag>.npz")
def preprocess(
    raw_file: Path = typer.Argument(
        ..., help="Path to raw file (.json, .csv, .npz, .7z)"
    ),
    tag: str = typer.Option(
        "train", "--tag", "-t", help="Output tag (preprocessed_<tag>.npz)"
    ),
    sample_n: Optional[int] = typer.Option(
        None, "--sample-n", "-n", help="Cap on rows (None=all, 0=all)"
    ),
) -> None:
    """Convert raw data into the preprocessed NPZ consumed by training."""
    # Lazy import so simply asking for --help doesn't import heavy deps.
    from foxtrot_core.bitlearn.core.preprocess import preprocess_file  # lazy

    dst = preprocess_file(raw_file, tag, sample_n if sample_n not in (0,) else None)
    typer.secho(f"✅ wrote {dst}", fg=typer.colors.GREEN)


@app.command(help="Train one episode (all labels in a single dataset NPZ).")
def train(
    dataset: Path = typer.Argument(..., help="data/preprocessed/*.npz to train on"),
    lr: float = typer.Option(1e-3, "--lr", help="Learning rate"),
    epochs: int = typer.Option(50, "--epochs", help="Epochs"),
    batch_size: int = typer.Option(
        64, "--batch-size", "--batch", "-b", help="Batch size"
    ),
    sample_n: Optional[int] = typer.Option(
        None, "--sample-n", "-n", help="Optional sample cap"
    ),
    cfg: Path = typer.Option(
        Path("config.yaml"), "--cfg", help="Config YAML (used for experiment title)"
    ),
    run_name: Optional[str] = typer.Option(
        None, "--name", "-N", help="Override run folder name (else auto)"
    ),
    out_root: Path = typer.Option(
        Path("experiments"), "--out", "-o", help="Experiments root"
    ),
) -> None:
    """Train a single run and save artefacts under ``experiments/``."""
    # Lazy imports to avoid importing TensorFlow at CLI import time.
    from foxtrot_core.bitlearn.core.config import TrainingConfig  # lazy
    from foxtrot_core.bitlearn.core.train import train_episode  # lazy

    # Experiment title from YAML (if present) — YAML import is lazy
    exp_title = "experiment"
    try:
        import yaml  # lazy

        y = yaml.safe_load(cfg.read_text()) if cfg.exists() else {}
        exp_title = (y or {}).get("dataset", {}).get("name", exp_title)
    except Exception:
        pass

    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    exp_slug = _slug(exp_title)

    auto_name = f"run_{exp_slug}_{stamp}_lr{lr}_bs{batch_size}_ep{epochs}"
    if sample_n:
        auto_name += f"_ns{sample_n}"
    run_dir = out_root / (run_name if run_name else auto_name)
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg_obj = TrainingConfig(
        dataset_npz=dataset,
        output_dir=run_dir,
        learning_rate=lr,
        epochs=epochs,
        batch_size=batch_size,
        sample_n=sample_n,
    )

    typer.echo(f"🛠 training → {run_dir}")
    results = train_episode(cfg_obj)
    for r in results:
        typer.echo(f"  • {r.label_name} → {r.output_dir}")
    typer.secho("✅ done", fg=typer.colors.GREEN)


@app.command(help="Grid sweep across LR × epochs (and optionally multiple NPZs).")
def sweep(
    lrs: str = typer.Option(
        "{1e-3,5e-4,1e-4}",
        "--lrs",
        "-L",
        help='Learning rates list, e.g. "1e-3,1e-4" or "{1e-3,1e-4}"',
    ),
    epochs_list: str = typer.Option(
        "{20,50,100}",
        "--epochs",
        "-E",
        help='Epoch counts list, e.g. "20,50" or "{20,50}"',
    ),
    npz: List[Path] = typer.Option(
        [], "--npz", help="Repeatable: one or more data/preprocessed/*.npz"
    ),
    batch_size: int = typer.Option(
        64, "--batch-size", "--batch", "-b", help="Batch size"
    ),
    sample_n: Optional[int] = typer.Option(
        None, "--sample-n", "-n", help="Optional sample cap"
    ),
    out_root: Path = typer.Option(
        Path("experiments"), "--out", "-o", help="Experiments root (sweep_* lives here)"
    ),
) -> None:
    """Run a parameter sweep and persist results under ``experiments/sweep_*``."""
    # Lazy imports to keep CLI light
    from foxtrot_core.bitlearn.core.config import TrainingConfig  # lazy
    from foxtrot_core.bitlearn.core.train import train_sweep  # lazy

    lr_vals = _parse_list(lrs, float)
    ep_vals = _parse_list(epochs_list, int)
    if not lr_vals or not ep_vals:
        raise typer.BadParameter(
            "Provide at least one learning rate and one epoch value."
        )

    base_npz = npz[0] if npz else None
    if base_npz is None:
        raise typer.BadParameter("Provide at least one --npz path.")

    base_cfg = TrainingConfig(
        dataset_npz=base_npz,
        output_dir=out_root,  # train_sweep will create sweep_*/episode_* under experiments/
        learning_rate=lr_vals[0],
        epochs=ep_vals[0],
        batch_size=batch_size,
        sample_n=sample_n,
    )

    typer.echo(f"🧪 sweep → lrs={lr_vals} × epochs={ep_vals} × npz={len(npz) or 1}")
    _ = train_sweep(base_cfg, lrs=lr_vals, epochs_list=ep_vals, npz_paths=npz or None)
    typer.secho("✅ sweep done", fg=typer.colors.GREEN)


@app.command(
    help="Evaluate a label, a run (all labels), or a sweep (all runs × labels)."
)
def test(
    target: Path = typer.Argument(..., help="Label dir, Run dir, or Sweep dir"),
    test_npz: Path = typer.Argument(..., help="data/preprocessed/*.npz to evaluate on"),
    threshold: float = typer.Option(
        0.5, "--threshold", "--thr", help="Decision threshold"
    ),
) -> None:
    """Evaluate trained artefacts and print summary metrics per label."""
    # Lazy import
    from foxtrot_core.bitlearn.core.evaluate import evaluate_episode  # lazy

    ok = 0
    fail = 0

    def _eval_label_dir(lbl_dir: Path) -> None:
        nonlocal ok, fail
        try:
            res = evaluate_episode(lbl_dir, test_npz, threshold=threshold)
            m = res.metrics
            typer.echo(
                f"✅ {lbl_dir}  "
                f"acc={m['accuracy']:.3f}  f1={m['f1']:.3f}  "
                f"errors={m['label_errors']}/{m['samples']} ({m['label_error_rate']:.3%})"
            )
            ok += 1
        except Exception as exc:
            typer.secho(f"❌ {lbl_dir}: {exc}", fg=typer.colors.RED)
            fail += 1

    if (target / "model.keras").exists():
        _eval_label_dir(target)
    elif _is_run_dir(target):
        for d in _label_dirs(target):
            _eval_label_dir(d)
    elif target.is_dir() and target.name.startswith("sweep_"):
        for run in _discover_runs_in_sweep(target):
            for d in _label_dirs(run):
                _eval_label_dir(d)
    else:
        raise typer.BadParameter(
            "target must be a label dir, a run dir, or a sweep dir"
        )

    typer.secho(
        f"— done — ok={ok}, failed={fail}",
        fg=typer.colors.GREEN if fail == 0 else typer.colors.YELLOW,
    )


def main() -> None:
    """Entrypoint used by ``python -m foxtrot_core.bitlearn`` console script."""
    app()


if __name__ == "__main__":
    main()
