"""
Abstract base and native-library wrapper for dipole moment surfaces.

Canonical interface contract
----------------------------
All :class:`DipoleSurface` subclasses obey four invariants:

1. **Input units** — Ångström for stretches, radians for angles, matching
   the :class:`~pyhami.core.coords.CoordinateSystem` declared in
   :attr:`_coord_system_type`.  Any internal conversion is the private
   responsibility of each subclass.

2. **Output** — a dipole vector of shape ``(n_components,)`` (3 by
   default) in **Debye**.

3. **Frame** — the dipole is returned in the molecule-fixed (body) frame
   defined by the surface's embedding.  Unlike a scalar energy, a dipole
   vector is frame-dependent, so each concrete surface must document the
   exact axis convention it returns (e.g. the bisector frame built from
   the bond unit vectors).  When intensities are computed, this frame must
   be consistent with the embedding used by the
   :class:`~pyhami.core.coords.CoordinateSystem` / KEO.
   Surfaces that construct their axes from the Cartesian geometry of the
   bound coordinate system (``_accepts_frames = True``) may be bound to a
   :class:`~pyhami.core.frames.Frame`, e.g. ``Eckart(base, q_ref)``, and
   then return the dipole in that frame.  Other surfaces refuse a frame.

4. **Coordinate type safety** — each concrete surface declares
   :attr:`_coord_system_type`; the constructor validates it (inherited
   from :class:`~pyhami.core._surface._CoordSurface`).

**Transparent transformed-coordinate support** — if a
:class:`~pyhami.core.coords.TransformedCoordinateSystem` is passed, the
inverse transform is applied automatically before every ``__call__`` (also
inherited from the shared base), so subclass code is unaware of it::

    transf_coords = TransformedCoordinateSystem(base_coords, transf)
    dms = ALYT2013(transf_coords)   # accepted — base is xy2.Valence ✓
    mu  = dms(q_tilde)              # q_tilde → q_physical → dipole(q) internally

Usage::

    from pyhami.masses import molecular_masses, Atom
    from pyhami.coords import xy2
    from pyhami.molecules.h2s.dms import ALYT2013

    coords = xy2.Valence(molecular_masses([Atom.S, Atom.H, Atom.H]))
    dms = ALYT2013(coords)          # or a FortranDipoleSurface subclass

    mu       = dms(q)               # (3,) [Debye], q shape (n_dof,) [Å, rad]
    jac      = jax.jacobian(dms)(q) # (3, n_dof) — d(mu)/dq
    batch_mu = jax.jit(jax.vmap(dms))(q_batch)   # (N, n_dof) → (N, 3)
"""
from __future__ import annotations

import ctypes
from abc import abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from pyhami.core._surface import _CoordSurface

if TYPE_CHECKING:
    from pyhami.core.coords import CoordinateSystem

jax.config.update("jax_enable_x64", True)


class DipoleSurface(_CoordSurface):
    """Abstract base for dipole moment surfaces.

    **Canonical interface**:

    * Input  — ``q`` in Ångström (stretches) and radians (angles).
    * Output — dipole vector of shape ``(n_components,)`` in **Debye**,
      in the surface's molecule-fixed frame.

    Coordinate type checking and transparent transformed-coordinate
    support are inherited from
    :class:`~pyhami.core._surface._CoordSurface`.  The primary derivative
    of a dipole surface is the Jacobian (not a gradient)::

        mu       = dms(q)               # (n_components,)
        jac      = jax.jacobian(dms)(q) # (n_components, n_dof)
        batch_mu = jax.jit(jax.vmap(dms))(q_batch)

    Parameters
    ----------
    coord_system : CoordinateSystem
        The coordinate system the surface was fitted in (physical units),
        or a :class:`~pyhami.core.coords.TransformedCoordinateSystem`
        whose base is the required type.

    Attributes
    ----------
    n_components : int
        Number of dipole components returned by :meth:`__call__` (3 for the
        full Cartesian dipole vector).
    """

    #: Number of components returned by :meth:`__call__`.
    n_components: int = 3

    #: A dipole is frame-dependent, so binding to a rotated frame
    #: (:class:`~pyhami.core.frames.Frame`) is refused unless a concrete
    #: surface builds its axes from the Cartesian geometry of the bound
    #: coordinate system and sets this to ``True``.
    _accepts_frames: bool = False

    @abstractmethod
    def __call__(self, q: jax.Array) -> jax.Array:
        """Return the dipole moment vector at internal coordinates *q*.

        Parameters
        ----------
        q : jax.Array, shape (n_dof,)
            Internal coordinates in the canonical convention:
            stretches in **Å**, angles in **radians**.

        Returns
        -------
        jax.Array, shape (n_components,)
            Dipole moment vector in **Debye**, in the surface's
            molecule-fixed frame.
        """


class FortranDipoleSurface(DipoleSurface):
    """Dipole surface backed by a Fortran shared library via the XLA FFI.

    The vector analogue of :class:`~pyhami.core.pes.FortranPES`.  Because
    the surface returns a vector rather than a scalar, its derivative is a
    Jacobian ``(n_components, dof)`` rather than a gradient.  The native
    library must therefore expose two FFI handlers:

    * a **value** handler returning the dipole ``(n_components,)``;
    * a **Jacobian** handler returning ``(n_components, dof)`` (produced by
      differentiating the Fortran source with Enzyme, see ``build_all.sh``).

    The reverse-mode rule contracts the incoming cotangent ``g``
    (shape ``(n_components,)``) with the Jacobian: ``Jᵀ g``, shape
    ``(dof,)``.  Under :func:`jax.vmap` the shapes become ``(N, n_components)``
    for the value, ``(N, n_components, dof)`` for the Jacobian, and
    ``(N, dof)`` for the contracted cotangent — all in a single XLA
    dispatch via ``vmap_method="broadcast_all"``.

    Concrete subclasses that need unit conversion (e.g. Å→Bohr before
    dispatch, a.u.→Debye after) override :meth:`__call__` and call
    ``super().__call__(q_internal)`` with the converted coordinates.

    Parameters
    ----------
    coord_system : CoordinateSystem
        Passed to :class:`DipoleSurface` for type validation.
    lib_path : path-like
        Path to the dipole FFI shared library (built by ``build_all.sh``).
    dof : int
        Number of internal degrees of freedom.
    n_components : int, optional
        Number of dipole components (default 3).
    """

    def __init__(
        self,
        coord_system: "CoordinateSystem",
        lib_path: Path,
        dof: int,
        n_components: int = 3,
    ) -> None:
        super().__init__(coord_system)
        self.n_components = n_components
        self._fn = _make_dipole_ffi_fn(Path(lib_path), dof, n_components)

    def __call__(self, q: jax.Array) -> jax.Array:
        return self._fn(jnp.asarray(q, dtype=jnp.float64))


# ---------------------------------------------------------------------------
# Internal factory — builds the custom_vjp function for FortranDipoleSurface
# ---------------------------------------------------------------------------

def _make_dipole_ffi_fn(ffi_lib_path: Path, dof: int, n_components: int = 3):
    """Return a vector-valued ``custom_vjp`` JAX function via XLA FFI.

    The base function signature is ``(dof,) → (n_components,)``.  With
    ``vmap_method="broadcast_all"``, :func:`jax.vmap` prepends the batch
    dimension and the FFI handlers receive ``(N, dof)`` in a single
    dispatch — the C batch loop runs once for all N points.

    Handler layout contract (mirror of the PES bridge, see
    ``ffi_bridge.cpp``):
      * Value handler    — input ``(dof,)`` → output ``(n_components,)``.
      * Jacobian handler — input ``(dof,)`` → output ``(n_components, dof)``.
    Both are row-major contiguous, so scalar (n=1) and batched (n=N) calls
    share the same C code without branching.
    """
    _lib = ctypes.CDLL(str(ffi_lib_path))
    _lib.DmsValueHandler.restype = ctypes.c_void_p
    _lib.DmsJacHandler.restype   = ctypes.c_void_p

    # Unique names so multiple instances coexist in one process.
    _tag  = f"_fdms{id(_lib)}"
    _vtgt = f"dms_value{_tag}"
    _jtgt = f"dms_jac{_tag}"

    jax.ffi.register_ffi_target(
        _vtgt, jax.ffi.pycapsule(_lib.DmsValueHandler),
        platform="cpu", api_version=1,
    )
    jax.ffi.register_ffi_target(
        _jtgt, jax.ffi.pycapsule(_lib.DmsJacHandler),
        platform="cpu", api_version=1,
    )

    @jax.custom_vjp
    def fn(q: jax.Array) -> jax.Array:
        """Dipole vector: q (dof,) → (n_components,).

        Under jax.vmap with broadcast_all, the FFI handler receives
        (N, dof) and returns (N, n_components) in one dispatch.
        """
        call = jax.ffi.ffi_call(
            _vtgt,
            jax.ShapeDtypeStruct((n_components,), jnp.float64),
            vmap_method="broadcast_all",
        )
        return call(q)

    def fn_fwd(q):
        return fn(q), q   # residual = input coords

    def fn_bwd(q, g):
        """Reverse rule: cotangent g (n_components,) → (dof,).

        Computes Jᵀ g, where J is the (n_components, dof) Jacobian from the
        Fortran handler.  Under jax.vmap: q (N, dof), g (N, n_components),
        J (N, n_components, dof) → (N, dof) in one dispatch.
        """
        call = jax.ffi.ffi_call(
            _jtgt,
            jax.ShapeDtypeStruct((n_components, dof), jnp.float64),
            vmap_method="broadcast_all",
        )
        jac = call(q)                         # (n_components, dof)
        return (jnp.tensordot(g, jac, axes=(-1, -2)),)

    fn.defvjp(fn_fwd, fn_bwd)
    return fn
