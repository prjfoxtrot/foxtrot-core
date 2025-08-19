"""
foxtrot_core.bitgen.plugin.tcl
================================

Vendor‑agnostic *mix‑in* for TCL‑driven EDA tools
-------------------------------------------------
* Locates ``*.tcl`` / ``*.tcl.jinja`` templates placed next to the concrete
  plug‑in under ``plugins/<Vendor>/<Version>/scripts/tcl``.
* Renders Jinja templates *once* using the supplied substitutions and caches the
  result in ``self.out_dir`` so every fuzzing run is fully self‑contained.
* Copies plain ``*.tcl`` files verbatim.

**Execution is *not* handled here** – each plug‑in assembles its own command
line and calls :pymeth:`PluginBase.sh`.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from jinja2 import Template

__all__ = ["TclMixin"]


class TclMixin:  # NOT a PluginBase subclass
    """A mix‑in that provides a single public helper :pymeth:`tcl`."""

    #: Template directory relative to the concrete plug‑in package root.
    TCL_DIR: Path = Path("scripts") / "tcl"

    # ---------------------------------------------------------------------
    # private helpers
    # ---------------------------------------------------------------------
    def _resolve_template_path(self, name: str) -> Path:
        """Return the absolute path to ``<name>.tcl`` or ``<name>.tcl.jinja``.

        The lookup is performed relative to the concrete plug‑in package that
        *mixed in* :class:`TclMixin` so that vendor versions remain isolated.
        """
        plug_pkg = sys.modules[self.__class__.__module__]
        plug_dir = Path(plug_pkg.__file__).parent  # type: ignore[attr-defined]

        plain_path = plug_dir / self.TCL_DIR / f"{name}.tcl"
        jinja_path = plain_path.with_suffix(".tcl.jinja")

        return jinja_path if jinja_path.exists() else plain_path

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def tcl(self, name: str, **subs: Any) -> Path:  # noqa: D401 – imperative
        """Resolve *name*, render/copy it into ``self.out_dir`` and return it.

        Parameters
        ----------
        name
            Base file‑name *without* extension.
        **subs
            Keyword substitutions passed to :pyclass:`jinja2.Template.render`.

        Returns
        -------
        pathlib.Path
            Absolute path to the cached script inside ``self.out_dir``.
        """
        src_path = self._resolve_template_path(name)
        dst_path = self.out_dir / src_path.name.replace(".jinja", "")  # type: ignore[attr-defined]

        # Idempotent – bail out early when the file has already been cached.
        if dst_path.exists():
            return dst_path

        if src_path.suffix == ".jinja":
            rendered = Template(src_path.read_text(encoding="utf-8")).render(**subs)
            dst_path.write_text(rendered, encoding="utf-8")
        else:
            dst_path.write_bytes(src_path.read_bytes())

        return dst_path
