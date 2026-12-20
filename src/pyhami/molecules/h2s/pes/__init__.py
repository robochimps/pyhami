"""Potential energy surfaces for H₂S."""
from .azzam import Azzam
from .azzam_ffi import AzzamFortran

__all__ = ["Azzam", "AzzamFortran"]
