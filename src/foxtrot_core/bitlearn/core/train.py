"""
foxtrot_core.bitlearn.core.train
================================

Training engine for BitLearn models.

This module provides:

- ``train_episode`` — Train all labels (or a single label) from a dataset NPZ.
- ``train_sweep``   — Grid-search helper that writes a timestamped folder tree.

Notes
-----
- Models are simple MLPs compiled for bit-wise BCE with an accuracy metric.
- Heavy dependencies (TensorFlow/Matplotlib) are imported at runtime by callers.
- Artefacts per-label are written under ``<output_dir>/<label_name>/``.

Examples
--------
>>> from pathlib import Path
>>> from bitlearn.core.config import TrainingConfig
>>> cfg = TrainingConfig(dataset_npz=Path("data/preprocessed/preprocessed_train.npz"),
...                      output_dir=Path("experiments/run_001"),
...                      learning_rate=1e-3, epochs=50, batch_size=64)
>>> _ = train_episode(cfg)  # doctest: +SKIP
"""
from __future__ import annotations

# std-lib imports
import datetime
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

# third-party imports
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import callbacks as cb

# local imports
from bitlearn.core.config import TrainingConfig

LOG = logging.getLogger(__name__)

__all__ = ["EpisodeResult", "train_episode", "train_sweep"]


# ───────────────────────────── dataclass ────────────────────────────── #
@dataclass
class EpisodeResult:
    """
    Result bundle for a single trained label.

    Parameters
    ----------
    output_dir
        Directory where artefacts are written for this label.
    label_name
        Name of the label (subdirectory name).
    metrics
        Scalar metrics from the **last** epoch (e.g., loss, accuracy).
    history
        Raw Keras history: mapping of metric name → list over epochs.
    """

    output_dir: Path
    label_name: str
    metrics: Dict[str, float]
    history: Dict[str, List[float]]

    def save(self) -> None:
        """Persist history (``.npy``), last-epoch metrics (``.json``), and a loss/accuracy plot (``.png``)."""
        # 1) Raw history
        np.save(self.output_dir / "history.npy", self.history)

        # 2) Last-epoch scalars
        last = {k: float(v[-1]) for k, v in self.history.items()}
        (self.output_dir / "metrics.json").write_text(json.dumps(last, indent=2))

        # 3) Plot (loss on left axis; accuracy on right axis)
        fig, ax1 = plt.subplots()
        ax2 = ax1.twinx()
        ax1.plot(self.history["loss"], label="train loss")
        ax1.plot(self.history["val_loss"], label="val loss")
        ax2.plot(self.history["accuracy"], label="train acc", linestyle="--")
        ax2.plot(self.history["val_accuracy"], label="val acc", linestyle="--")
        ax1.set_xlabel("epoch")
        ax1.set_ylabel("loss")
        ax2.set_ylabel("accuracy")
        lines: List[plt.Line2D] = []
        labels: List[str] = []
        for ax in (ax1, ax2):
            lns, lbs = ax.get_legend_handles_labels()
            lines += lns
            labels += lbs
        ax1.legend(lines, labels, loc="upper right")
        fig.tight_layout()
        fig.savefig(self.output_dir / "history.png")
        plt.close(fig)


# ───────────────────────────── helpers ─────────────────────────────── #
def _std_callbacks() -> List[cb.Callback]:
    """Default EarlyStopping + ReduceLROnPlateau (can be monkey-patched by UI)."""
    return [
        cb.EarlyStopping(monitor="val_loss", patience=100, restore_best_weights=True),
        cb.ReduceLROnPlateau(monitor="val_loss", factor=0.8, patience=50, min_lr=1e-6),
    ]


def _build_model(in_dim: int, out_bits: int, *, lr: float = 1e-3) -> keras.Model:
    """
    Build and compile a 2-hidden-layer MLP for bit-wise prediction.

    Parameters
    ----------
    in_dim
        Input feature width.
    out_bits
        Number of output bits for the label.
    lr
        Learning rate for Adam.

    Returns
    -------
    keras.Model
        Compiled model with BCE loss and binary accuracy metric.
    """
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(in_dim,)),
            keras.layers.Dense(512, activation="relu"),
            keras.layers.Dense(256, activation="relu"),
            keras.layers.Dense(out_bits, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=[keras.metrics.BinaryAccuracy(name="accuracy")],
    )
    return model


def _train_single(
    X: np.ndarray,
    y: np.ndarray,
    cfg: TrainingConfig,
    label_name: str,
    extra_cb: tf.keras.callbacks.Callback | None = None,
) -> EpisodeResult:
    """
    Train one network for a single label.

    Parameters
    ----------
    X
        Feature matrix of shape (n_samples, in_dim).
    y
        Label tensor of shape (n_samples, bits) or (n_samples,).
    cfg
        Training configuration.
    label_name
        Name of the label to use for outputs.
    extra_cb
        Optional callback appended to the default callback list.

    Returns
    -------
    EpisodeResult
        Paths and metrics for the trained label.
    """
    out_dir = cfg.output_dir / label_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Optional subsample (apply aligned slice)
    if cfg.sample_n is not None:
        X_sub = X[: cfg.sample_n]
        y_sub = y[: cfg.sample_n]
    else:
        X_sub, y_sub = X, y

    model = _build_model(
        X_sub.shape[1],
        y_sub.shape[-1] if y_sub.ndim == 2 else 1,
        lr=cfg.learning_rate,
    )

    callbacks = _std_callbacks()
    if extra_cb:
        callbacks.append(extra_cb)

    hist = model.fit(
        X_sub,
        y_sub,
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        validation_split=0.20,
        verbose=0,
        callbacks=callbacks,
    )

    model.save(out_dir / "model.keras")
    result = EpisodeResult(
        output_dir=out_dir,
        label_name=label_name,
        metrics={k: v[-1] for k, v in hist.history.items()},
        history=hist.history,
    )
    result.save()
    return result


# ───────────────────────────── public API ───────────────────────────── #
def train_episode(
    cfg: TrainingConfig,
    *,
    single_label: str | None = None,
    extra_cb: tf.keras.callbacks.Callback | None = None,
) -> Sequence[EpisodeResult]:
    """
    Train an episode: all labels by default, or a specific label.

    Parameters
    ----------
    cfg
        Training configuration (dataset path, hyperparameters, output directory).
    single_label
        If provided, only this label is trained.
    extra_cb
        Optional callback appended to the default callback list.

    Returns
    -------
    Sequence[EpisodeResult]
        Result bundle per trained label.
    """
    npz = np.load(cfg.dataset_npz)
    X = npz["X"]

    # Apply sample_n before splitting by label
    if cfg.sample_n is not None:
        X = X[: cfg.sample_n]

    label_names = [single_label] if single_label else [k for k in npz.files if k != "X"]

    results: List[EpisodeResult] = []
    for name in label_names:
        y = npz[name]
        if y.ndim == 1:
            y = y[:, None]
        res = _train_single(X, y, cfg, name, extra_cb=extra_cb)
        results.append(res)
    return results


def train_sweep(
    base_cfg: TrainingConfig,
    *,
    lrs: Iterable[float] = (1e-3,),
    epochs_list: Iterable[int] = (20,),
    npz_paths: Iterable[Path] | None = None,
) -> Dict[str, List[EpisodeResult]]:
    """
    Exhaustively run ``lrs × epochs_list × npz_paths`` episodes.

    Parameters
    ----------
    base_cfg
        Prototype configuration used as a template for each episode.
    lrs
        Learning rate values to sweep.
    epochs_list
        Epoch counts to sweep.
    npz_paths
        Optional iterable of dataset NPZ paths. If omitted, uses ``base_cfg.dataset_npz``.

    Returns
    -------
    dict
        Mapping of episode directory (str) → list of ``EpisodeResult``.
    """
    npz_paths = list(npz_paths) if npz_paths else [base_cfg.dataset_npz]
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    sweep_root = Path("experiments") / f"sweep_{stamp}"
    sweep_root.mkdir(parents=True, exist_ok=True)

    all_res: Dict[str, List[EpisodeResult]] = {}
    for npz_path in npz_paths:
        for lr in lrs:
            for ep in epochs_list:
                ep_dir = sweep_root / f"episode_{npz_path.stem}_{lr}_{ep}"
                cfg = base_cfg.model_copy(
                    update={
                        "dataset_npz": npz_path,
                        "output_dir": ep_dir,
                        "learning_rate": lr,
                        "epochs": ep,
                    }
                )
                all_res[str(ep_dir)] = list(train_episode(cfg))
    return all_res
