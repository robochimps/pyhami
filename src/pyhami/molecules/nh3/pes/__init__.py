"""Potential energy surfaces for NH₃."""
from .polyansky import Polyansky
from .polyansky_ffi import PolyanskyFortran

from pyhami.core._deprecation import deprecated_aliases

__all__ = ["Polyansky", "PolyanskyFortran"]

__getattr__ = deprecated_aliases(
    __name__, {"PolyanskiFortran": PolyanskyFortran}, public_module=__name__,
)
