"""
foxtrot_core
============

Core package for the Foxtrot VS Code extension.

Subpackages
-----------
- bitgen: Bitstream generation and EDA tool integration
- bitmap: Bitmap manipulation utilities  
- fabmap: Fabric mapping functionality
- bitlearn: Bitstream learning functionality

The main package only re-exports lightweight, dependency-free symbols.
Subpackages should be imported explicitly by user code.
"""
from importlib.metadata import version as _ver

__version__: str = _ver("foxtrot_core")

from .bitgen.logging import get_logger

__all__ = [
    "__version__",
    "get_logger",
]
