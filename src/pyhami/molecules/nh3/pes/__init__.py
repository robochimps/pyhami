"""Potential energy surfaces for NH₃."""
from .polyansky import Polyansky
from .polyansky_ffi import PolyanskiFortran 

__all__ = ["Polyansky", "PolyanskiFortran"]
