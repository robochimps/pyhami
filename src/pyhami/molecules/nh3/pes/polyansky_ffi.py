"""NH₃ Polyansky (2016) PES — Fortran/Enzyme/FFI backend.

Provides :class:`PolyanskyFortran`, which has the identical public interface
to the pure-JAX :class:`~pyhami.molecules.nh3.pes.Polyansky` class but
dispatches through Enzyme-differentiated Fortran via the XLA FFI::

    from pyhami.masses import molecular_masses, Atom
    from pyhami.coords import ValenceXY3Umbrella
    from pyhami.molecules.nh3.pes import PolyanskyFortran

    masses = molecular_masses([Atom.N, Atom.H, Atom.H, Atom.H])
    coords = ValenceXY3Umbrella(masses)
    pes    = PolyanskyFortran(coords)
    energy   = pes(q)                          # q: (6,) MORBID → scalar [cm⁻¹]
    gradient = jax.grad(pes)(q)                # (6,)
    batch_e  = jax.jit(jax.vmap(pes))(q_batch) # (N, 6) → (N,)

Public coordinate convention (ValenceXY3Umbrella — same as :class:`Polyansky`)::

    q[0] = r1    — N-H1 bond length           [Å]
    q[1] = r2    — N-H2 bond length           [Å]
    q[2] = r3    — N-H3 bond length           [Å]
    q[3] = s4    — MORBID bending coord 1     [rad]
    q[4] = s5    — MORBID bending coord 2     [rad]
    q[5] = tau   — MORBID umbrella coordinate [rad]

Internal convention (Fortran ``poten_nh3_`` subroutine)::

    q[0] = r1        [Å]
    q[1] = r2        [Å]
    q[2] = r3        [Å]
    q[3] = alpha3    (H1-N-H2 angle) [rad]   <- local(4) in TROVE
    q[4] = alpha2    (H1-N-H3 angle) [rad]   <- local(5) in TROVE
    q[5] = alpha1    (H2-N-H3 angle) [rad]   <- local(6) in TROVE

The MORBID->alpha conversion and the TROVE-reversed angle ordering are
applied transparently in :meth:`__call__` before dispatch.  The Fortran
subroutine (``polyansky.f90 / poten_nh3_wrapper.f90``) returns energy
directly in **cm**^-1; no unit conversion is applied here.

Under :func:`jax.vmap` the handler uses ``vmap_method="broadcast_all"``:
JAX prepends the batch dimension and routes the full ``(N, 6)`` array to
the C batch loop in a single XLA dispatch.

Requires ``pyhami/build/libpes_ffi_nh3_polyansky.{dylib,so}`` built by
``build_all.sh``.
"""

from __future__ import annotations

import platform
from pathlib import Path

import jax
import jax.numpy as jnp

from pyhami.core.pes import FortranPES
from pyhami.coords import ValenceXY3Umbrella

# Degrees of freedom for NH3 umbrella valence coords: r1, r2, r3, s4, s5, tau
_DOF = 6

# libpes_ffi_nh3_polyansky sits in pyhami/build/ — three directory levels up from here
#   polyansky_ffi.py -> pes/ -> nh3/ -> molecules/ -> pyhami/ -> (repo root)/build/
_LIBEXT  = "dylib" if platform.system() == "Darwin" else "so"
_LIBPATH = Path(__file__).parents[3] / "build" / f"libpes_ffi_nh3_polyansky.{_LIBEXT}"

# sqrt constants used in MORBID -> angles conversion
_SQRT2 = 2.0 ** 0.5
_SQRT6 = 6.0 ** 0.5


class PolyanskyFortran(FortranPES):
    """NH3 Polyansky (2016) PES -- Fortran/Enzyme/FFI backend.

    Drop-in replacement for :class:`~pyhami.molecules.nh3.pes.Polyansky`.
    Accepts the same umbrella valence coordinates ``(r1, r2, r3, s4, s5, tau)`` and
    returns energy in cm^-1::

        masses = molecular_masses([Atom.N, Atom.H, Atom.H, Atom.H])
        coords = ValenceXY3Umbrella(masses)
        pes    = PolyanskyFortran(coords)
        energy   = pes(q)                        # q: (6,) -> scalar [cm^-1]
        gradient = jax.grad(pes)(q)              # (6,) [cm^-1/A, cm^-1/rad, ...]
        batch_e  = jax.jit(jax.vmap(pes))(batch)

    Parameters
    ----------
    coord_system : ValenceXY3Umbrella
        MORBID coordinate system for the NH3 molecule.  Must be an
        :class:`~pyhami.coords.ValenceXY3Umbrella` instance.

    The Fortran source (``polyansky.f90``) is differentiated at compile time
    by Enzyme.  The XLA FFI bridge (``ffi_bridge_nh3.cpp``) passes
    device-resident pointers to the C batch wrappers -- no Python callback
    per evaluation.

    Raises
    ------
    ImportError
        If ``libpes_ffi_nh3_polyansky.{dylib,so}`` is not found in ``pyhami/build/``.
        Run ``cd pyhami && bash build_all.sh nh3`` to build it.
    """

    _coord_system_type = ValenceXY3Umbrella

    def __init__(self, coord_system: ValenceXY3Umbrella) -> None:
        if not _LIBPATH.exists():
            raise ImportError(
                f"libpes_ffi_nh3_polyansky.{_LIBEXT} not found at {_LIBPATH}.\n"
                "Run:  cd pyhami && bash build_all.sh nh3"
            )
        super().__init__(coord_system, lib_path=_LIBPATH, dof=_DOF)

    def __call__(self, q: jax.Array) -> jax.Array:
        """Return potential energy in cm^-1.

        Parameters
        ----------
        q : jax.Array, shape (6,)
            umbrella valence coordinates ``(r1 [A], r2 [A], r3 [A], s4 [rad],
            s5 [rad], tau [rad])``.

        Returns
        -------
        jax.Array
            Scalar potential energy in cm^-1.
        """
        r1, r2, r3, s4, s5, tau = q

        # -- MORBID -> bond angles -------------------------------------------
        # rho = tau + pi/2  (MORBID umbrella angle)
        # beta2, beta3 = azimuthal offsets for H2, H3
        rho   = tau + jnp.pi / 2.0
        beta2 = -s4 / _SQRT6 + s5 / _SQRT2 + 2.0 * jnp.pi / 3.0
        beta3 = -s4 / _SQRT6 - s5 / _SQRT2 + 2.0 * jnp.pi / 3.0

        cos_rho  = jnp.cos(rho)
        sin_rho  = jnp.sin(rho)
        cos_rho2 = cos_rho * cos_rho
        sin_rho2 = sin_rho * sin_rho

        # Bond angles via dot-product formula:
        #   cos(alpha_ij) = cos^2(rho) + sin^2(rho)*cos(beta_ij)
        cos_alpha1 = cos_rho2 + sin_rho2 * jnp.cos(beta2 + beta3)  # H2-N-H3
        cos_alpha2 = cos_rho2 + sin_rho2 * jnp.cos(beta2)           # H1-N-H3
        cos_alpha3 = cos_rho2 + sin_rho2 * jnp.cos(beta3)           # H1-N-H2

        alpha1 = jnp.arccos(cos_alpha1)   # H2-N-H3
        alpha2 = jnp.arccos(cos_alpha2)   # H1-N-H3
        alpha3 = jnp.arccos(cos_alpha3)   # H1-N-H2

        # -- TROVE local ordering --------------------------------------------
        # poten_nh3_ expects: (r1, r2, r3, alpha3, alpha2, alpha1)
        # i.e. local(4)=alpha3, local(5)=alpha2, local(6)=alpha1  (reversed)
        q_internal = jnp.array([r1, r2, r3, alpha3, alpha2, alpha1],
                                dtype=jnp.float64)

        # FortranPES.__call__ dispatches to Enzyme-differentiated Fortran
        # poten_nh3_ and returns energy in cm^-1 directly.
        return super().__call__(q_internal)
