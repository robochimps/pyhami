"""Potential energy surfaces for HCN."""
from .van_mourik import VanMourik
from .van_mourik_ffi import VanMourikFortran

__all__ = ["VanMourik", "VanMourikFortran"]
