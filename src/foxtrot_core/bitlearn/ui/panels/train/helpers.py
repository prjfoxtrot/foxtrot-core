"""
foxtrot_core.bitlearn.ui.panels.train.helpers
=============================================

Train panel helpers: parsing, config I/O, discovery, and lightweight Keras
plumbing. This module is **UI-free** and used by the composition layer
(`panel.py`) and the widget layer (`components.py`).

This module provides:
- ``parse_floats`` — parse comma-separated floats.
- ``parse_ints`` — parse comma-separated ints.
- ``parse_arch`` — parse hidden-layer layouts (incl. sweep syntax).
- ``npz_options`` — list available preprocessed NPZ datasets.
- ``load_cfg`` — load YAML and ensure required blocks.
- ``resolve_labels_for_npz`` — determine labels to train for a dataset.
- ``callbacks_factory`` — thunk returning standard Keras callbacks.
- ``model_builder_factory`` — thunk returning a small MLP builder.
- ``snapshot_run_cfg`` — write per-run `config.yaml` snapshot.
- ``write_back_global_training`` — persist training/UI values to YAML.
- ``sweep_combos`` — cartesian iterator of hyper-parameter combos.
- ``progress_total`` — estimate total epoch steps for progress bars.
- ``TrainProgress`` — Keras callback to advance a shared progress UI.

Notes
-----
- Uses ``np.load(..., allow_pickle=False)`` for safety.
- Keeps imports light; heavy libs are only those required here.
"""
from __future__ import annotations

# stdlib
import copy
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Tuple

# third-party
import numpy as np
import yaml
from tensorflow import keras
from tensorflow.keras import callbacks as cb
from tensorflow.keras.callbacks import Callback

# ───────────────────────── constants ───────────────────────── #
BASE_DIR = Path(".")
PRE_DIR = BASE_DIR / "data" / "preprocessed"
EXP_DIR = BASE_DIR / "experiments"
EXP_DIR.mkdir(parents=True, exist_ok=True)

CFG_DEFAULT = BASE_DIR / "config.yaml"

__all__ = [
    "BASE_DIR",
    "PRE_DIR",
    "EXP_DIR",
    "CFG_DEFAULT",
    "parse_floats",
    "parse_ints",
    "parse_arch",
    "npz_options",
    "load_cfg",
    "resolve_labels_for_npz",
    "callbacks_factory",
    "model_builder_factory",
    "snapshot_run_cfg",
    "write_back_global_training",
    "Combo",
    "sweep_combos",
    "progress_total",
    "TrainProgress",
]


# ───────────────────────── parsing ─────────────────────────── #
def parse_floats(s: str) -> List[float]:
    """
    Parse a comma-separated list of floats, ignoring spaces.

    Examples
    --------
    >>> parse_floats("1e-3, 5e-4,0.1")
    [0.001, 0.0005, 0.1]
    """
    return [float(x) for x in s.replace(" ", "").split(",") if x]


def parse_ints(s: str) -> List[int]:
    """
    Parse a comma-separated list of ints, ignoring spaces.

    Examples
    --------
    >>> parse_ints("128, 64,32")
    [128, 64, 32]
    """
    return [int(x) for x in s.replace(" ", "").split(",") if x]


def parse_arch(txt: str) -> List[List[int]]:
    """
    Parse hidden-layer layouts.

    Accepted forms
    --------------
    ""                    → [[512, 256]] (default)
    "128,64,32"          → [[128, 64, 32]]
    "{512,256}{256,128}" → [[512, 256], [256, 128]]  (sweep)
    """
    txt = txt.strip()
    if not txt:
        return [[512, 256]]
    if "{" in txt:
        return [
            [int(x) for x in grp.split(",") if x]
            for grp in re.findall(r"\{([^{}]+)\}", txt)
        ]
    return [[int(x) for x in txt.split(",") if x]]


# ───────────────────────── discovery ───────────────────────── #
def npz_options() -> List[str]:
    """Return preprocessed dataset options (`data/preprocessed/*.npz`)."""
    return sorted(str(p) for p in PRE_DIR.glob("*.npz"))


def load_cfg(path: Path) -> Dict:
    """Load YAML config or return an empty structure with required blocks."""
    cfg = yaml.safe_load(path.read_text()) if path.exists() else {}
    cfg.setdefault("dataset", {})
    cfg.setdefault("training", {})
    cfg.setdefault("model", {})
    return cfg


def resolve_labels_for_npz(npz_path: Path, cfg: Dict) -> List[str]:
    """
    Determine labels to train for a given dataset.

    Honors the ``dataset.labels`` list/dict in YAML if present; otherwise
    trains all labels found in the NPZ (all keys except ``"X"``).

    Parameters
    ----------
    npz_path
        Path to a preprocessed dataset NPZ.
    cfg
        Parsed YAML config (dict-like).

    Returns
    -------
    list of str
        Labels to train.
    """
    lbl_cfg = cfg["dataset"].get("labels", {})
    user_lbls = (
        list(lbl_cfg.keys()) if isinstance(lbl_cfg, dict) else list(lbl_cfg or [])
    )

    npz = np.load(npz_path, allow_pickle=False)
    all_labels = [k for k in npz.files if k != "X"]
    return [lbl for lbl in all_labels if lbl in user_lbls] if user_lbls else all_labels


# ───────────────────────── training factories ──────────────────────── #
def callbacks_factory(
    *,
    use_es: bool,
    es_patience: int,
    use_rlr: bool,
    rlr_factor: float,
    rlr_patience: int,
) -> Callable[[], List[cb.Callback]]:
    """
    Return a thunk that creates standard callbacks with the given settings.

    Returns
    -------
    Callable[[], list of tf.keras.callbacks.Callback]
        A no-arg function that builds EarlyStopping / ReduceLROnPlateau
        according to the provided flags.
    """

    def _make() -> List[cb.Callback]:
        out: List[cb.Callback] = []
        if use_es:
            out.append(
                cb.EarlyStopping(
                    "val_loss", patience=es_patience, restore_best_weights=True
                )
            )
        if use_rlr:
            out.append(
                cb.ReduceLROnPlateau(
                    "val_loss", factor=rlr_factor, patience=rlr_patience, min_lr=1e-6
                )
            )
        return out

    return _make


def model_builder_factory(
    layers: List[int],
) -> Callable[[int, int, float], keras.Model]:
    """
    Return a tiny MLP builder parametrized by hidden layers.

    Parameters
    ----------
    layers
        Hidden-layer units for a single architecture variant.

    Returns
    -------
    Callable
        Function taking ``(in_dim, out_bits, lr)`` and returning a compiled model.
    """

    def _build(in_d: int, out_bits: int, lr: float) -> keras.Model:
        m = keras.Sequential(
            [keras.layers.Input(shape=(in_d,))]
            + [keras.layers.Dense(u, activation="relu") for u in layers]
            + [keras.layers.Dense(out_bits, activation="sigmoid")]
        )
        m.compile(
            optimizer=keras.optimizers.Adam(learning_rate=lr),
            loss="binary_crossentropy",
            metrics=[keras.metrics.BinaryAccuracy(name="accuracy")],
        )
        return m

    return _build


def snapshot_run_cfg(
    base_cfg: Dict,
    run_dir: Path,
    *,
    lr: float,
    epochs: int,
    batch: int,
    sample_n: Optional[int],
    layers: List[int],
    ds_path: Path,
    labels: List[str],
    use_es: bool,
    es_pat: int,
    use_rlr: bool,
    rlr_pat: int,
    rlr_fac: float,
) -> None:
    """Write a per-run `config.yaml` snapshot (non-destructive merge on top of existing cfg)."""
    run_cfg = copy.deepcopy(base_cfg)
    run_cfg.setdefault("training", {})
    run_cfg.setdefault("model", {})
    run_cfg.setdefault("dataset", {})
    run_cfg["training"].update(
        {
            "learning_rate": lr,
            "epochs": epochs,
            "batch_size": batch,
            "sample_n": sample_n,
            "use_es": use_es,
            "es_patience": es_pat,
            "use_rlr": use_rlr,
            "rlr_patience": rlr_pat,
            "rlr_factor": rlr_fac,
        }
    )
    run_cfg["model"]["hidden_layers"] = ",".join(map(str, layers))
    run_cfg["dataset"].update(
        {
            "npz": str(ds_path),
            "labels_resolved": labels,
        }
    )
    (run_dir / "config.yaml").write_text(yaml.safe_dump(run_cfg, sort_keys=False))


def write_back_global_training(
    cfg_path: Path,
    cfg: Dict,
    *,
    lr_txt: str,
    ep_txt: str,
    bs_txt: str,
    samp_txt: str,
    es_pat_txt: str,
    rlr_pat_txt: str,
    rlr_fac_txt: str,
    use_es: bool,
    use_rlr: bool,
    arch_txt: str,
) -> None:
    """
    Persist widget values to the *global* YAML (training/model blocks only).

    Notes
    -----
    Values are saved as **strings** to preserve sweep inputs (e.g., ``"1e-3,5e-4"``).
    """
    cfg.setdefault("training", {})
    cfg.setdefault("model", {})
    cfg["training"].update(
        {
            "learning_rate": lr_txt,
            "epochs": ep_txt,
            "batch_size": bs_txt,
            "sample_n": samp_txt,
            "es_patience": es_pat_txt,
            "rlr_patience": rlr_pat_txt,
            "rlr_factor": rlr_fac_txt,
            "use_es": use_es,
            "use_rlr": use_rlr,
        }
    )
    cfg["model"]["hidden_layers"] = arch_txt
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))


# ───────────────────────── sweeps & progress ───────────────────────── #
@dataclass(frozen=True)
class Combo:
    """Immutable hyper-parameter combination used in UI sweeps."""

    lr: float
    batch: int
    epochs: int
    sample_n: Optional[int]
    layers: Tuple[int, ...]


def sweep_combos(
    lrs: Iterable[float],
    batches: Iterable[int],
    epochs: Iterable[int],
    samples: Iterable[int] | None,
    archs: Iterable[List[int]],
) -> Iterator[Combo]:
    """Cartesian sweep over provided hyper-parameter lists."""
    from itertools import product

    sample_list = list(samples) if samples else [None]
    for arch in archs:
        for lr, bs, ep, samp in product(lrs, batches, epochs, sample_list):
            yield Combo(lr=lr, batch=bs, epochs=ep, sample_n=samp, layers=tuple(arch))


def progress_total(labels: Iterable[str], combos: Iterable[Combo]) -> int:
    """
    Compute total epoch steps across all labels and combos.

    Accurate for mixed epoch lengths; used to size progress bars.
    """
    labels_count = len(list(labels))
    total = 0
    for c in combos:
        total += c.epochs * labels_count
    return total


# ───────────────────────── Keras progress callback ─────────────────── #
class TrainProgress(Callback):
    """
    Keras callback that advances a shared progress bar and status label.

    Parameters
    ----------
    bar
        Widget with a numeric ``value`` trait (advanced by 1 each epoch).
    status
        Widget with a ``value`` trait for the status text.
    tag
        Short run identifier displayed in the status.
    ep_tot
        Total number of epochs across all runs/labels.
    """

    def __init__(self, bar, status, tag: str, ep_tot: int):
        super().__init__()
        self.bar = bar
        self.status = status
        self.tag = tag
        self.ep_tot = ep_tot

    def on_epoch_end(self, epoch, logs=None):
        self.bar.value += 1
        if logs:
            self.status.value = (
                f"{self.tag}: {epoch + 1}/{self.ep_tot}  "
                f"val_acc={(logs.get('val_accuracy') or logs.get('val_acc', 0)):.3f}  "
                f"val_loss={logs.get('val_loss', 0):.3f}  "
                f"acc={(logs.get('accuracy') or logs.get('acc', 0)):.3f}  "
                f"loss={logs.get('loss', 0):.3f}"
            )
