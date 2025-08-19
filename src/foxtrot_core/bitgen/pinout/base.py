"""
foxtrot_core.bitgen.pinout.base
===============================

Helpers for selecting and allocating package‑pin names from a pin‑
definition JSON file.

A *pin definition* JSON has the simplified structure:

{
  "locations": [
    {"name": "IOB_16", "X": 5, "Y": 12, "behavior": "io"},
    ...
  ]
}

Only standard‑library modules are used so import‑time remains cheap.

Public API
----------
* :class:`PinoutBase` – work‑horse that supports three selection modes
  (`direct`, `closest`, `random`) and keeps track of pins already
  allocated during the lifetime of the instance.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, Set

# ──────────────────────────────────────────────────────────────────────────
# helpers
# ──────────────────────────────────────────────────────────────────────────


def _load_json(path: Path) -> Dict[str, Any]:
    """Return *path* parsed as JSON or raise *RuntimeError* on failure."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 – propagate with context
        raise RuntimeError(f"Invalid pin‑definition JSON: {path}") from exc


# ──────────────────────────────────────────────────────────────────────────
# public API
# ──────────────────────────────────────────────────────────────────────────


class PinoutBase:
    """Utility wrapper operating on a **single** pin‑definition file.

    Parameters
    ----------
    json_path
        Absolute or relative path to a pin‑definition JSON file.

    Notes
    -----
    * Instances remember every pin once returned so subsequent calls will
      never return the same pin twice.
    * All methods are intentionally **thin** and side‑effect free except
      for mutating :pyattr:`used`.
    """

    # ------------------------------------------------------------------ #
    # construction
    # ------------------------------------------------------------------ #
    def __init__(self, json_path: str | Path) -> None:
        data = _load_json(Path(json_path).expanduser())
        self._pins: list[dict[str, Any]] = data["locations"]
        self.used: Set[str] = set()

    # ------------------------------------------------------------------ #
    # public helpers
    # ------------------------------------------------------------------ #
    def select(
        self,
        *,
        sel: str,
        pin_type: str | None = None,
        x: int | None = None,
        y: int | None = None,
    ) -> str:
        """Return a pin‑name according to the *sel* strategy.

        Supported strategies
        --------------------
        * ``direct``  – exact *x* & *y* coordinates
        * ``closest`` – Manhattan distance to (*x*, *y*) ignoring
                        pins in :pyattr:`used`
        * ``random``  – uniform random from the remaining pool

        Raises
        ------
        ValueError
            When required arguments for a strategy are missing.
        RuntimeError
            When no suitable pin is available.
        """
        strategy = sel.lower()
        if strategy == "direct":
            return self._find_xy(x, y, pin_type)
        if strategy == "closest":
            if x is None or y is None:
                raise ValueError("'closest' selection requires *x* and *y*")
            return self._closest(x, y, pin_type)
        if strategy == "random":
            return self._random(pin_type)

        raise ValueError(f"Unknown selection strategy: {sel!r}")

    def generate_pinouts(self, mapping: Dict[str, Any]) -> Dict[str, str]:
        """Resolve a *signal → spec* mapping to *pin → signal*."""
        resolved: Dict[str, str] = {}
        for signal, spec in mapping.items():
            resolved[self.select(**spec)] = signal
        return resolved

    # ------------------------------------------------------------------ #
    # internal helpers
    # ------------------------------------------------------------------ #
    def _find_xy(
        self,
        x: int | None,
        y: int | None,
        pin_type: str | None,
    ) -> str:
        for pin in self._pins:
            if (
                pin["X"] == x
                and pin["Y"] == y
                and (pin_type is None or pin["behavior"] == pin_type)
            ):
                return pin["name"]
        raise RuntimeError("No pin at the specified coordinates")

    def _closest(
        self,
        x: int,
        y: int,
        pin_type: str | None,
    ) -> str:
        candidate: str | None = None
        best_distance = float("inf")

        for pin in self._pins:
            if pin["name"] in self.used:
                continue
            if pin_type and pin["behavior"] != pin_type:
                continue

            distance = abs(pin["X"] - x) + abs(pin["Y"] - y)
            if distance < best_distance:
                candidate, best_distance = pin["name"], distance

        if candidate is None:
            raise RuntimeError("No available pin matching the criteria")

        self.used.add(candidate)
        return candidate

    def _random(self, pin_type: str | None) -> str:
        pool = [
            pin["name"]
            for pin in self._pins
            if pin["name"] not in self.used
            and (pin_type is None or pin["behavior"] == pin_type)
        ]
        if not pool:
            raise RuntimeError("No pins left to allocate")

        chosen = random.choice(pool)
        self.used.add(chosen)
        return chosen


# --------------------------------------------------------------------- #
# End of module
# --------------------------------------------------------------------- #
