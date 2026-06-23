"""H₂S Tyuterev (2013) PES — Fortran/FFI backend.

Provides :class:`TyuterevFortran`, which has the identical public interface
to the pure-JAX :class:`~pyhami.molecules.h2s.pes.Tyuterev` class but
dispatches through Enzyme-differentiated Fortran via the XLA FFI::

    coords = XYZCoords(molecular_masses([Atom.S, Atom.H, Atom.H]))
    pes = TyuterevFortran(coords)
    energy   = pes(q)                          # q: (3,) [Å, rad] → scalar [cm⁻¹]
    gradient = jax.grad(pes)(q)                # (3,)
    hessian  = jax.hessian(pes)(q)             # (3, 3)
    batch_e  = jax.jit(jax.vmap(pes))(coords)  # (N, 3) → (N,), one dispatch

The Fortran ``poten`` subroutine already uses Å and radians and returns cm⁻¹,
so no unit conversion is needed in :meth:`__call__`.

Under :func:`jax.vmap` the handler uses ``vmap_method="broadcast_all"``:
JAX prepends the batch dimension and routes the full ``(N, 3)`` array to
the C batch loop in a single XLA dispatch — no scan, no per-point overhead.

Requires ``pyhami/build/libpes_ffi_h2s_tyuterev.{dylib,so}`` built by ``build_all.sh``.
"""

from __future__ import annotations

import platform
from pathlib import Path

from pyhami.core.pes import FortranPES
from pyhami.molecules.h2s.coords import XYZCoords

# Degrees of freedom for H₂S: r1, r2, alpha
_DOF = 3

# libpes_ffi_h2s_tyuterev sits in pyhami/build/ — three levels up from this file
_LIBEXT = "dylib" if platform.system() == "Darwin" else "so"
_LIBPATH = Path(__file__).parents[3] / "build" / f"libpes_ffi_h2s_tyuterev.{_LIBEXT}"


class TyuterevFortran(FortranPES):
    """H₂S Tyuterev (2013) PES — Fortran/Enzyme/FFI backend.

    Drop-in replacement for :class:`~pyhami.molecules.h2s.pes.Tyuterev`.
    Accepts the canonical Å/rad coordinates and returns cm⁻¹::

        coords = XYZCoords(molecular_masses([Atom.S, Atom.H, Atom.H]))
        pes = TyuterevFortran(coords)
        energy   = pes(q)                        # q: (3,) [Å, rad] → scalar [cm⁻¹]
        gradient = jax.grad(pes)(q)              # (3,)
        batch_e  = jax.jit(jax.vmap(pes))(coords)

    Parameters
    ----------
    coord_system : XYZCoords
        XYZ coordinate system for the H₂S molecule.  Must be an
        :class:`~pyhami.molecules.h2s.coords.XYZCoords` instance.

    The Fortran source (``tyuterev.f90``) is differentiated at compile
    time by Enzyme.  The XLA FFI bridge (``ffi_bridge.cpp``) passes
    device-resident pointers directly to the C batch wrappers — no Python
    callback per evaluation.

    Raises
    ------
    ImportError
        If ``libpes_ffi_h2s_tyuterev.{dylib,so}`` is not found in ``pyhami/build/``.
        Run ``cd pyhami && bash build_all.sh`` to build it.
    """

    _coord_system_type = XYZCoords

    def __init__(self, coord_system: XYZCoords) -> None:
        if not _LIBPATH.exists():
            raise ImportError(
                f"libpes_ffi_h2s_tyuterev.{_LIBEXT} not found at {_LIBPATH}.\n"
                "Run:  cd pyhami && bash build_all.sh"
            )
        super().__init__(coord_system, lib_path=_LIBPATH, dof=_DOF)
        # Note: __call__ is inherited from FortranPES without modification.
        # The Fortran poten already uses Å/rad and returns cm⁻¹, so no
        # unit conversion is needed here.
