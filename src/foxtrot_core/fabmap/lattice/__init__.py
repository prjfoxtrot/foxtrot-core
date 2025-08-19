"""
foxtrot_core.fabmap.lattice
===========================

Aggregates *lattice-level* helpers:

* **Pattern generators** – :pyfunc:`gen_pattern`, :pyfunc:`gray_code`
* **I/O utilities**      – :pyfunc:`merge_json_files`, :class:`MergedLabels`
* **Geometry helpers**   – :pyfunc:`bbox`
* **Plotting aids**      – :class:`Lattice`, :pyfunc:`plot_layout`

Heavy plotting symbols are resolved lazily to avoid importing Matplotlib
at package import time.
"""
from __future__ import annotations

# std-lib imports
from importlib import import_module
from typing import TYPE_CHECKING, Any

# lightweight eager re-exports
from .geom import bbox  # noqa: F401
from .io import MergedLabels, merge_json_files  # noqa: F401
from .patterns import gen_pattern, gray_code  # noqa: F401

__all__: list[str] = [
    # light helpers
    "gen_pattern",
    "gray_code",
    "merge_json_files",
    "MergedLabels",
    "bbox",
    # lazy plotting API
    "Lattice",
    "plot_layout",
]

# Lazy name → (module, attribute)
_lazy_map: dict[str, tuple[str, str]] = {
    "Lattice": ("foxtrot_core.fabmap.lattice.plot", "Lattice"),
    "plot_layout": ("foxtrot_core.fabmap.lattice.plot", "plot_layout"),
}


def __getattr__(name: str) -> Any:
    """Resolve plotting helpers lazily when first accessed."""
    mod_attr = _lazy_map.get(name)
    if mod_attr is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod, attr = mod_attr
    return getattr(import_module(mod), attr)


def __dir__() -> list[str]:
    """Augment ``dir()`` with lazily exported names."""
    return sorted(list(globals().keys()) + list(_lazy_map.keys()))


if TYPE_CHECKING:
    # For type checkers only (no runtime import cost).
    from .plot import Lattice as Lattice  # noqa: F401
    from .plot import plot_layout as plot_layout  # noqa: F401
