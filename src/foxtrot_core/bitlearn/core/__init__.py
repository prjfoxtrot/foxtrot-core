"""
foxtrot_core.bitlearn.core
==========================

Lightweight namespace for BitLearn core APIs.

Design
------
To keep import-time fast and avoid pulling in heavy ML/DS stacks
(TensorFlow, NumPy, Pandas) unnecessarily, this module exposes a set of
**lazy re-exports** resolved on first attribute access.

Public Re-exports
-----------------
Config
    DatasetConfig, ModelConfig, TrainingConfig, ConfigBundle
Preprocess
    DatasetPreprocessor, preprocess_file
Training
    EpisodeResult, train_episode, train_sweep
Evaluation
    EvalResult, evaluate_episode
"""
from __future__ import annotations

from typing import Dict, Tuple

# name → (module, attribute)
_LAZY_ATTRS: Dict[str, Tuple[str, str]] = {
    # Config
    "DatasetConfig": ("foxtrot_core.bitlearn.core.config", "DatasetConfig"),
    "ModelConfig": ("foxtrot_core.bitlearn.core.config", "ModelConfig"),
    "TrainingConfig": ("foxtrot_core.bitlearn.core.config", "TrainingConfig"),
    "ConfigBundle": ("foxtrot_core.bitlearn.core.config", "ConfigBundle"),
    # Preprocess
    "DatasetPreprocessor": (
        "foxtrot_core.bitlearn.core.preprocess",
        "DatasetPreprocessor",
    ),
    "preprocess_file": ("foxtrot_core.bitlearn.core.preprocess", "preprocess_file"),
    # Training
    "EpisodeResult": ("foxtrot_core.bitlearn.core.train", "EpisodeResult"),
    "train_episode": ("foxtrot_core.bitlearn.core.train", "train_episode"),
    "train_sweep": ("foxtrot_core.bitlearn.core.train", "train_sweep"),
    # Evaluation
    "EvalResult": ("foxtrot_core.bitlearn.core.evaluate", "EvalResult"),
    "evaluate_episode": ("foxtrot_core.bitlearn.core.evaluate", "evaluate_episode"),
}


def __getattr__(name: str):
    """PEP 562 — resolve lazy attributes on first access."""
    mod_attr = _LAZY_ATTRS.get(name)
    if mod_attr is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod, attr = mod_attr
    module = __import__(mod, fromlist=[attr])
    return getattr(module, attr)


def __dir__():
    """Include lazy re-exports in tab-completion."""
    return sorted(set(list(globals().keys()) + list(_LAZY_ATTRS.keys())))


__all__ = list(_LAZY_ATTRS.keys())
