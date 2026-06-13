"""Potential energy surfaces for methyl fluoride (CH₃F)."""
from .owens import OwensPCCP21
from .owens_ffi import OwensPCCP21Fortran

__all__ = ["OwensPCCP21", "OwensPCCP21Fortran"]
