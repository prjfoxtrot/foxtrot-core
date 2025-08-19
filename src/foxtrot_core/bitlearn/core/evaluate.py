"""
foxtrot_core.bitlearn.core.evaluate
===================================

Evaluate a trained label model on a held-out test set.

This routine computes bitwise confusion counts (TP, TN, FP, FN) aggregated
over **all bits** of the label, plus standard rates (precision, recall, F1,
accuracy). It also reports **label-level** errors where a sample counts as
incorrect if *any* bit in the label is wrong.

Outputs
-------
Under ``<label_dir>/test/`` the following artefacts are written:

- ``metrics.json`` — metrics dictionary (see ``EvalResult.metrics``)
- ``errors.csv``  — one row per mispredicted sample with GT vs prediction

Thresholding
------------
Predictions are thresholded at ``threshold`` (default ``0.5``) to form binary
decisions.

Public API
----------
- evaluate_episode(target_dir, test_npz, threshold=0.5) -> EvalResult

Examples
--------
>>> # doctest: +SKIP
>>> from pathlib import Path
>>> res = evaluate_episode(Path("experiments/run_X/label_FOO"), Path("data/preprocessed/preprocessed_test.npz"))
>>> res.metrics["accuracy"]
0.987
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import csv
import json
import numpy as np

__all__ = ["EvalResult", "evaluate_episode"]


@dataclass
class EvalResult:
    """
    Result bundle for evaluating a single label model.

    Parameters
    ----------
    episode_dir
        Parent directory containing the label directory.
    label_dir
        Directory for the evaluated label (contains ``model.keras``).
    metrics
        Summary metrics written to ``test/metrics.json``.
    errors_csv
        Path to ``test/errors.csv`` (always created; may contain only the header).
    n_errors
        Number of label-level mispredicted samples.
    n_samples
        Total number of samples in the evaluation set.
    """

    episode_dir: Path
    label_dir: Path
    metrics: dict[str, float]
    errors_csv: Path
    n_errors: int
    n_samples: int


# ───────────────────────── helpers ───────────────────────── #
def _resolve_label_dir(path: Path) -> Tuple[Path, Path]:
    """
    Return ``(episode_root, label_dir)`` for either a label or episode folder.

    A *label directory* is identified by the presence of ``model.keras``.
    If an *episode directory* is provided, the first child directory that
    contains ``model.keras`` is selected.

    Raises
    ------
    FileNotFoundError
        If no ``model.keras`` is found under the given path.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Path does not exist: {path}")

    # Passed a label directory?
    if (path / "model.keras").exists():
        return path.parent, path

    # Otherwise, search immediate children (episode directory case)
    for sub in path.iterdir():
        if sub.is_dir() and (sub / "model.keras").exists():
            return path, sub

    raise FileNotFoundError(
        f"No model found under {path!s} (expected a 'model.keras')."
    )


def _as_bitstring(arr: np.ndarray) -> str:
    """Convert a 1D 0/1 array into a compact bitstring like ``'01011'``."""
    return "".join("1" if int(v) else "0" for v in arr.astype(np.uint8))


# ───────────────────────── main entry point ───────────────────────── #
def evaluate_episode(
    target_dir: Path,
    test_npz: Path,
    *,
    threshold: float = 0.5,
) -> EvalResult:
    """
    Evaluate a label model and persist artefacts under ``<label_dir>/test/``.

    Parameters
    ----------
    target_dir
        Either a **label directory** (contains ``model.keras``) or an
        **episode directory** (a parent folder of one or more label dirs).
    test_npz
        Preprocessed NPZ containing ``"X"`` and label arrays.
    threshold
        Probability threshold for positive class (``0.0–1.0``, default ``0.5``).

    Returns
    -------
    EvalResult
        Paths and scalar metrics for downstream consumption.

    Raises
    ------
    KeyError
        If the label name is not present in the test NPZ.
    FileNotFoundError
        If ``model.keras`` cannot be located under ``target_dir``.
    """
    # Lazily import heavy deps to keep import-time fast.
    from tensorflow import keras  # type: ignore

    episode_root, label_dir = _resolve_label_dir(target_dir)
    label_name = label_dir.name

    # Load test set
    npz = np.load(test_npz)
    if "X" not in npz.files:
        raise KeyError(f'"X" not found in {test_npz}')

    if label_name not in npz.files:
        raise KeyError(
            f'Label "{label_name}" not found in {test_npz}. '
            f"Available labels: {[k for k in npz.files if k != 'X']}"
        )

    X = npz["X"]
    y_true = npz[label_name]
    if y_true.ndim == 1:
        y_true = y_true[:, None]

    # Predict
    model = keras.models.load_model(label_dir / "model.keras", compile=False)
    y_prob = model.predict(X, verbose=0)
    y_pred = (y_prob >= float(threshold)).astype(np.int32)

    # Ground truth as ints (0/1)
    y_true_bin = (y_true > 0.5).astype(np.int32)

    # Confusion counts across ALL bits (flattened)
    yt = y_true_bin.reshape(-1)
    yp = y_pred.reshape(-1)

    tp = int(np.sum((yt == 1) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    total_bits = int(yt.size)

    # Rates
    accuracy = (tp + tn) / total_bits if total_bits else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    )

    # Label-level errors: 1 error if ANY bit differs for a sample
    bit_mismatch = np.any(y_true_bin != y_pred, axis=1)
    n_errors = int(bit_mismatch.sum())
    n_samples = int(y_true_bin.shape[0])
    error_rate = (n_errors / n_samples) if n_samples else 0.0

    # Write outputs
    test_dir = label_dir / "test"
    test_dir.mkdir(parents=True, exist_ok=True)

    metrics: dict[str, float] = {
        "label": label_name,
        "threshold": float(threshold),
        "samples": n_samples,
        "bits_per_label": int(y_true_bin.shape[1]),
        "total_bits": total_bits,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(accuracy),
        "label_errors": n_errors,
        "label_error_rate": float(error_rate),
    }
    (test_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Errors CSV (only mispredicted samples). Always create the file.
    errors_csv = test_dir / "errors.csv"
    with errors_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "gt_bits", "pred_bits", "pred_probs", "hamming"])
        if n_errors:
            idxs = np.where(bit_mismatch)[0].tolist()
            for i in idxs:
                gt_bits_str = _as_bitstring(y_true_bin[i])
                pred_bits_str = _as_bitstring(y_pred[i])
                # Compact probability list with 3 decimals
                probs_str = ",".join(f"{p:.3f}" for p in np.asarray(y_prob[i]).tolist())
                hamming = int(np.sum(y_true_bin[i] != y_pred[i]))
                writer.writerow([i, gt_bits_str, pred_bits_str, probs_str, hamming])

    return EvalResult(
        episode_dir=episode_root,
        label_dir=label_dir,
        metrics=metrics,
        errors_csv=errors_csv,
        n_errors=n_errors,
        n_samples=n_samples,
    )
