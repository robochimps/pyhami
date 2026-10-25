"""Potential energy surfaces for H₂S."""
from .azzam import Azzam
from .azzam_ffi import AzzamFortran

from pyhami.core._deprecation import deprecated_aliases

__all__ = ["Azzam", "AzzamFortran"]

# Renamed 2026-10: surfaces are named after the first author of the cited paper.
__getattr__ = deprecated_aliases(
    __name__, {"Tyuterev": Azzam, "TyuterevFortran": AzzamFortran},
    public_module=__name__,
)
