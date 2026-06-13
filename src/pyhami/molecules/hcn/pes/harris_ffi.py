"""HCN Harris (2002) VQZANO+ PES — Fortran/Enzyme/FFI backend.

Provides :class:`HarrisFortran`, which has the identical public interface
to the pure-JAX :class:`~pyhami.molecules.hcn.pes.Harris` class but
dispatches through Enzyme-differentiated Fortran via the XLA FFI::

    coords = JacobiCoords(molecular_masses([Atom.H, Atom.C, Atom.N]))
    pes = HarrisFortran(coords)
    energy   = pes(q)                          # q: (3,) [Å, rad] → scalar [cm⁻¹]
    gradient = jax.grad(pes)(q)                # (3,) [cm⁻¹/Å, cm⁻¹/Å, cm⁻¹/rad]
    hessian  = jax.hessian(pes)(q)             # (3, 3)
    batch_e  = jax.jit(jax.vmap(pes))(coords)  # (N, 3) → (N,)

Public coordinate convention (canonical Å/rad — same as :class:`Harris`)::

    q[0] = r     — CN bond length          [Å]
    q[1] = R     — H-to-CN-COM distance    [Å]
    q[2] = gamma — bending angle           [rad]  (0 = HCN, π = CNH)

The Å→Bohr, gamma→cos(gamma) and Hartree→cm⁻¹ conversions are performed
inside the Fortran unified-ABI entry point ``poten(x, f)``
(``harris.f``), so this wrapper passes canonical Å/rad coordinates
straight through and Enzyme differentiates through the conversions —
gradients arrive in cm⁻¹/Å and cm⁻¹/rad, matching the pure-JAX backend.

Under :func:`jax.vmap` the handler uses ``vmap_method="broadcast_all"``:
JAX prepends the batch dimension and routes the full ``(N, 3)`` array to the
C batch loop in a single XLA dispatch.

Requires ``pyhami/build/libpes_ffi_hcn_harris.{dylib,so}`` built by
``build_all.sh``.
"""

from __future__ import annotations

import platform
from pathlib import Path

from pyhami.core.pes import FortranPES
from pyhami.molecules.hcn.coords import JacobiCoords

# Degrees of freedom for HCN Jacobi coords: r, R, gamma
_DOF = 3

# libpes_ffi_hcn_harris sits in pyhami/build/ — three directory levels up from here
#   harris_ffi.py → pes/ → hcn/ → molecules/ → pyhami/ → (repo root)/build/
_LIBEXT  = "dylib" if platform.system() == "Darwin" else "so"
_LIBPATH = Path(__file__).parents[3] / "build" / f"libpes_ffi_hcn_harris.{_LIBEXT}"


class HarrisFortran(FortranPES):
    """HCN Harris (2002) VQZANO+ PES — Fortran/Enzyme/FFI backend.

    Drop-in replacement for :class:`~pyhami.molecules.hcn.pes.Harris`.
    Accepts the same canonical Å/rad coordinates and returns cm⁻¹::

        coords = JacobiCoords(molecular_masses([Atom.H, Atom.C, Atom.N]))
        pes = HarrisFortran(coords)
        energy   = pes(q)                        # q: (3,) [Å, rad] → scalar [cm⁻¹]
        gradient = jax.grad(pes)(q)              # (3,) [cm⁻¹/Å, cm⁻¹/Å, cm⁻¹/rad]
        batch_e  = jax.jit(jax.vmap(pes))(coords)

    Parameters
    ----------
    coord_system : JacobiCoords
        Jacobi coordinate system for the HCN molecule.  Must be a
        :class:`~pyhami.molecules.hcn.coords.JacobiCoords` instance.

    The Fortran source (``VQZANO+.f90``) is differentiated at compile
    time by Enzyme.  The XLA FFI bridge (``ffi_bridge_hcn.cpp``) passes
    device-resident pointers to the C batch wrappers — no Python callback
    per evaluation.

    Raises
    ------
    ImportError
        If ``libpes_ffi_hcn_harris.{dylib,so}`` is not found in ``pyhami/build/``.
        Run ``cd pyhami && bash build_all.sh`` to build it.
    """

    _coord_system_type = JacobiCoords

    def __init__(self, coord_system: JacobiCoords) -> None:
        if not _LIBPATH.exists():
            raise ImportError(
                f"libpes_ffi_hcn_harris.{_LIBEXT} not found at {_LIBPATH}.\n"
                "Run:  cd pyhami && bash build_all.sh"
            )
        super().__init__(coord_system, lib_path=_LIBPATH, dof=_DOF)

    # No __call__ override needed: the unified-ABI Fortran entry point
    # poten(x, f) takes canonical (r [Å], R [Å], gamma [rad]) and returns
    # cm⁻¹, so FortranPES.__call__ dispatches q straight through.
