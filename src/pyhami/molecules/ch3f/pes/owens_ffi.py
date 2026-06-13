import platform
from pathlib import Path
from pyhami.core.pes import FortranPES
from pyhami.molecules.ch3f.coords import RAlphaSymTau

_DOF = 9
_LIBEXT = "dylib" if platform.system() == "Darwin" else "so"
_LIBPATH = Path(__file__).parents[3] / "build" / f"libpes_ffi_<mol>.{_LIBEXT}"

class OwensPCCP21Fortran(FortranPES):
    _coord_system_type = RAlphaSymTau

    def __init__(self, coord_system):
        super().__init__(coord_system, lib_path=_LIBPATH, dof=_DOF)