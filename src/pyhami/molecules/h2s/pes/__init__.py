"""Potential energy surfaces for H₂S."""
from .tyuterev import Tyuterev
from .tyuterev_ffi import TyuterevFortran

__all__ = ["Tyuterev", "TyuterevFortran"]
