import platform
from pathlib import Path

from pyhami.core.pes import FortranPES
from pyhami.molecules.hcooh.coords import Cartesian

_DOF = 15
_LIBEXT = "dylib" if platform.system() == "Darwin" else "so"
_LIBPATH = Path(__file__).parents[3] / "build" / f"libpes_ffi_hcooh_tew.{_LIBEXT}"


class TewFortran(FortranPES):
    """HCOOH (formic acid) Tew/Mizukami (2016) PES — Fortran/Enzyme/FFI backend.

    Cartesian-coordinate surface fit to RHF-CCSD(T)(F12*)/cc-pVTZ-F12 energies,
    dispatched through Enzyme-differentiated Fortran via the XLA FFI.

    Reference:
        D. Tew, W. Mizukami,
        J. Phys. Chem. A 120, 9815 (2016).
        https://doi.org/10.1021/acs.jpca.6b09952

    Input: x — (15,) Cartesian coordinates [Å] for atoms C, H1, O1, O2, H2.
    Output: energy [cm⁻¹].
    """
    _coord_system_type = Cartesian

    def __init__(self, coord_system):
        super().__init__(coord_system, lib_path=_LIBPATH, dof=_DOF)
