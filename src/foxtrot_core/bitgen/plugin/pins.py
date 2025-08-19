"""
foxtrot_core.bitgen.plugin.pins
===============================

Vendor-agnostic helper that converts Foxtrot’s *fuzzer pin-spec*
structure into the plain

    **package-pin  →  port-name**

dictionary required by most EDA tools.

Typical usage
-------------
>>> from foxtrot_core.bitgen.plugin.pins import PinResolverMixin
>>>
>>> class MyBackend(PinResolverMixin, PluginBase):  # mix-in first!
...     def add_constraints(self, *, pins, locs):
...         pin_map = self.resolve_pins(pins)
...         ...

The mix-in needs read-only access to the workspace configuration that
every plugin already receives via ``self.config``:

    self.config.project   → [project] table in TOML
    self.config.part      → [part]    table in TOML

"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from ..logging import get_logger
from ..pinout.base import PinoutBase

log = get_logger(__name__)


class PinResolverMixin:
    """
    Mix-in that equips a concrete backend with :py:meth:`resolve_pins`.

    The class is **stateless** between runs – loaded pin-definition JSON
    files live in a shared LRU cache.
    """

    #: One :class:`PinoutBase` per JSON file shared across all plugins.
    _pinout_cache: Dict[Path, PinoutBase] = {}

    # ------------------------------------------------------------------ #
    # public helpers
    # ------------------------------------------------------------------ #
    def resolve_pins(self, mapping: Dict[str, Any]) -> Dict[str, str]:
        """
        Convert a *fuzzer pin-spec* ``{port: spec, …}`` into the plain
        ``{package_pin: port, …}`` mapping expected by
        ``pin_mappings=…`` in TCL templates.

        Parameters
        ----------
        mapping
            A dictionary where *spec* is either
            • **str**  – already a package-pin name, or
            • **dict** – selection routed through
              :py:meth:`foxtrot_core.pinout.base.PinoutBase.select`.

        Returns
        -------
        Dict[str, str]
            Resolved ``package_pin → port`` mapping.

        Notes
        -----
        Entries that raise during resolution (e.g. no free pins left) are
        logged and silently skipped so a single failure does not abort
        the entire run.
        """
        pinout = self._pinout()

        resolved: Dict[str, str] = {}
        for port, spec in mapping.items():
            try:
                pin_name = (
                    spec
                    if isinstance(spec, str)  # already a pin
                    else pinout.select(
                        sel=spec.get("selection_type", "direct"),
                        pin_type=spec.get("pin_type"),
                        x=spec.get("x"),
                        y=spec.get("y"),
                    )
                )
            except Exception as exc:  # pragma: no cover
                log.warning("pin %s skipped (%s)", port, exc)
                continue

            resolved[pin_name] = port  # package_pin → port
        return resolved

    # ------------------------------------------------------------------ #
    # private helpers
    # ------------------------------------------------------------------ #
    def _pinout(self) -> PinoutBase:
        """Return the cached :class:`PinoutBase` for the active part."""
        json_path = getattr(self.config.project, "pin_definitions", None) or getattr(
            self.config.part, "pin_definitions", None
        )
        if not json_path:
            raise RuntimeError(
                "pin_definitions missing in project_settings.toml / "
                "part_settings.toml – cannot resolve 'closest' / 'random' "
                "pin specs"
            )

        path = Path(json_path).expanduser().resolve()

        if path not in self._pinout_cache:
            self._pinout_cache[path] = PinoutBase(path)
            log.debug("loaded pin-definition %s", path)

        return self._pinout_cache[path]
