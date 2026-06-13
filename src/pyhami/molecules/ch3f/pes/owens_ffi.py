import platform
from pathlib import Path
from pyhami.core.pes import FortranPES
from pyhami.molecules.ch3f.coords import RAlphaSymTau

_DOF = 9
_LIBEXT = "dylib" if platform.system() == "Darwin" else "so"
_LIBPATH = Path(__file__).parents[3] / "build" / f"libpes_ffi_ch3f_owens.{_LIBEXT}"

class OwensPCCP21Fortran(FortranPES):
    """CH3F (methyl fluoride) Owens et al. (2019) PES — Fortran/Enzyme/FFI backend.

    Valence-coordinate surface dispatched through Enzyme-differentiated Fortran
    via the XLA FFI.

    Reference:
        A. Owens, et al.,
        Phys. Chem. Chem. Phys. 21, 3496 (2019).
        https://doi.org/10.1039/C8CP01721B

    Input: local — (9,) valence (r/alpha/sym-tau) coordinates [Å, rad].
    Output: energy [cm⁻¹].
    """
    _coord_system_type = RAlphaSymTau

    def __init__(self, coord_system):
        super().__init__(coord_system, lib_path=_LIBPATH, dof=_DOF)
