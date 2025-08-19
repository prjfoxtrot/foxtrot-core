"""
foxtrot_core.bitlearn.core.config
=================================

Typed, Pydantic-based configuration models for **BitLearn**.

This module provides:
- ``DatasetConfig`` — dataset metadata used by the UI and pipelines.
- ``ModelConfig`` — lightweight model hyperparameters (kept flexible).
- ``TrainingConfig`` — runtime knobs for a single training episode.
- ``ConfigBundle`` — convenience wrapper grouping the three blocks.

Notes
-----
- Built for **Pydantic v2** (uses ``model_copy`` elsewhere in the codebase).
- Config objects are **immutable** (``frozen=True``) and **extra fields are
  rejected** to catch typos early.
- ``TrainingConfig.sample_n`` normalizes ``0``/``<=0`` to ``None`` so
  callers may use "0 = all samples" ergonomically.

Public API
----------
- DatasetConfig
- ModelConfig
- TrainingConfig
- ConfigBundle

Examples
--------
>>> from pathlib import Path
>>> tc = TrainingConfig(dataset_npz=Path("data/preprocessed/train.npz"))
>>> tc.epochs, tc.batch_size
(100, 64)
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

__all__ = ["DatasetConfig", "ModelConfig", "TrainingConfig", "ConfigBundle"]


class DatasetConfig(BaseModel):
    """
    Dataset metadata consumed by the UI and preprocessing.

    Parameters
    ----------
    name
        Human-friendly experiment title (used in folder names).
    raw_path
        Optional path to a raw-data source directory.
    feature_dim
        Input feature width (number of columns per sample). Must be > 0.
    labels
        Mapping ``label_name → bit_width``. Empty dict is allowed.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(..., description="Experiment title")
    raw_path: Optional[Path] = Field(
        None, description="Path to raw-data folder (optional)"
    )
    feature_dim: int = Field(..., gt=0, description="Input feature width")
    labels: dict[str, int] = Field(default_factory=dict, description="Label bit-widths")


class ModelConfig(BaseModel):
    """
    Lightweight model hyperparameters.

    Parameters
    ----------
    hidden_layers
        Free-form layout string so sweeps/lists can be expressed
        (e.g., ``\"{512,256}\"`` or ``\"128,64,32\"``). Interpretation is
        left to the training code.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    hidden_layers: str = Field("{512,256}", description="Hidden-layer layout string")


class TrainingConfig(BaseModel):
    """
    Runtime controls for a single training episode.

    Parameters
    ----------
    dataset_npz
        Path to the input dataset NPZ (must contain ``X`` and label arrays).
    output_dir
        Directory where artefacts (per-label subdirs) are written.
    learning_rate
        Optimizer learning rate (> 0).
    epochs
        Number of training epochs (> 0).
    batch_size
        Mini-batch size (> 0).
    sample_n
        Optional cap on number of samples to use.
        ``None`` or ``0`` (and any ``<= 0``) means **all** samples.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, validate_assignment=True)

    dataset_npz: Path
    output_dir: Path = Field(default=Path("output"))
    learning_rate: float = Field(default=1e-3, gt=0)
    epochs: int = Field(default=100, gt=0)
    batch_size: int = Field(default=64, gt=0)
    sample_n: Optional[int] = Field(
        default=None,
        description="Number of samples to use (None/0 = all)",
    )

    @field_validator("sample_n", mode="before")
    @classmethod
    def _normalize_sample_n(cls, v: object) -> Optional[int]:
        """Treat 0 and all non-positive values as None (use all samples)."""
        if v is None:
            return None
        try:
            n = int(v)  # support strings, numpy ints, etc.
        except Exception:
            return None
        return None if n <= 0 else n


class ConfigBundle(BaseModel):
    """
    Convenience wrapper grouping the three config blocks.

    Parameters
    ----------
    dataset
        :class:`DatasetConfig` instance.
    model
        :class:`ModelConfig` instance.
    training
        :class:`TrainingConfig` instance.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset: DatasetConfig
    model: ModelConfig
    training: TrainingConfig
