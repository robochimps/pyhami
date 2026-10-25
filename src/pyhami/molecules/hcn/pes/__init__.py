"""Potential energy surfaces for HCN."""
from .van_mourik import VanMourik
from .van_mourik_ffi import VanMourikFortran

from pyhami.core._deprecation import deprecated_aliases

__all__ = ["VanMourik", "VanMourikFortran"]

# Renamed 2026-10: surfaces are named after the first author of the cited paper.
__getattr__ = deprecated_aliases(
    __name__, {"Harris": VanMourik, "HarrisFortran": VanMourikFortran},
    public_module=__name__,
)
