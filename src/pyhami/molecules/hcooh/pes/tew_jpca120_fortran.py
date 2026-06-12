import platform
from pathlib import Path

from pyhami.core.pes import FortranPES
from pyhami.molecules.formic_acid.coords import Cartesian

_DOF = 15
_LIBEXT = "dylib" if platform.system() == "Darwin" else "so"
_LIBPATH = Path(__file__).parents[3] / "build" / f"libpes_ffi_<mol>.{_LIBEXT}"


class TewJPCA120Fortran(FortranPES):
    _coord_system_type = Cartesian

    def __init__(self, coord_system):
        super().__init__(coord_system, lib_path=_LIBPATH, dof=_DOF)
