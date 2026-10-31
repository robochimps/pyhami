"""Potential energy surfaces for NH₃."""
from .polyansky import Polyansky
from .polyansky_ffi import PolyanskyFortran

__all__ = ["Polyansky", "PolyanskyFortran"]
