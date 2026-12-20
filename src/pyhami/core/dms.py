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

3. **Frame** — the raw ``__call__`` returns the dipole in the default
   body-fixed frame of the declared coordinate system class, i.e. in the
   axes of the Cartesian geometry ``base_coord_system(q)`` (for
   ``xy2.Valence``: x along the bisector, molecule in the xz plane).  A fit
   that labels its axes differently must reorder its components to these
   axes inside ``__call__``.  If the surface needs the Cartesian geometry,
   it evaluates :attr:`base_coord_system`, never the bound
   ``coord_system``.

4. **Coordinate type safety** — each concrete surface **must** declare
   :attr:`_coord_system_type`, since it defines the default frame.  The
   constructor raises :class:`TypeError` if it is missing or if the bound
   coordinate system is of another class.

**Transparent transformed-coordinate support** — if a
:class:`~pyhami.core.coords.TransformedCoordinateSystem` is passed, the
inverse transform is applied automatically before every ``__call__`` (also
inherited from the shared base), so subclass code is unaware of it::

    transf_coords = TransformedCoordinateSystem(base_coords, transf)
    dms = Azzam(transf_coords)      # accepted — base is xy2.Valence ✓
    mu  = dms(q_tilde)              # q_tilde → q_physical → dipole(q) internally

**Transparent frame support** — if the coordinate system uses an
alternative body-fixed frame (:class:`~pyhami.core.frames.Frame`, e.g.
``Eckart(base_coords, q_ref)``), the dipole returned by the raw
``__call__`` is rotated into that frame automatically, so subclass code is
unaware of it as well::

    dms = Azzam(Eckart(base_coords, q_ref))
    mu  = dms(q)                    # R(q) @ mu_default(q)

Usage::

    from pyhami.masses import molecular_masses, Atom
    from pyhami.coords import xy2
    from pyhami.molecules.h2s.dms import Azzam

    coords = xy2.Valence(molecular_masses([Atom.S, Atom.H, Atom.H]))
    dms = Azzam(coords)             # or a FortranDipoleSurface subclass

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
      in the body-fixed frame of the bound coordinate system.

    Subclasses declare :attr:`_coord_system_type` (required) and implement
    ``__call__`` returning the dipole in the default frame of that class.
    Coordinate type checking, transparent transformed-coordinate support
    and the rotation into an alternative frame are applied around
    ``__call__`` automatically (see
    :class:`~pyhami.core._surface._CoordSurface` and
    :meth:`_postprocess`).  The primary derivative of a dipole surface is
    the Jacobian (not a gradient)::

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

    def _bind(self, coord_system: "CoordinateSystem") -> None:
        if self._coord_system_type is None:
            raise TypeError(
                f"{type(self).__name__} must declare _coord_system_type: a "
                "dipole surface returns its components in the default frame "
                "of that coordinate system class."
            )
        super()._bind(coord_system)
        if self._frames and self.n_components != 3:
            raise TypeError(
                f"{type(self).__name__} returns {self.n_components} components; "
                "only a full 3-component dipole can be rotated into a "
                "different body-fixed frame."
            )

    def _postprocess(self, q: jax.Array, mu: jax.Array) -> jax.Array:
        """Rotate the dipole from the default frame into the bound frame.

        With the Cartesian geometry ``r0 = base_coord_system(q)`` in the
        default frame, each frame layer ``F`` (innermost first) supplies a
        rotation ``R = F.rotation_matrix(r)`` that takes the geometry ``r``
        of its base into ``F``; the geometry and the dipole are rotated
        together: ``r <- r @ R.T``, ``mu <- R @ mu``.  Without a frame the
        dipole is returned unchanged.
        """
        if not self._frames:
            return mu
        cart = self.base_coord_system(q)
        for frame in self._frames:
            rot = frame.rotation_matrix(cart)
            cart = cart @ rot.T
            mu = rot @ mu
        return mu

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
            Dipole moment vector in **Debye**, in the default body-fixed
            frame of :attr:`_coord_system_type`.  The rotation into an
            alternative frame is applied by the caller.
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

    Concrete subclasses must declare :attr:`_coord_system_type`, and the
    native routine must return the dipole in the default frame of that
    class (reorder or convert components in the overriding ``__call__`` if
    the fit uses other axes).  The rotation into an alternative frame such
    as ``Eckart(base, q_ref)`` is then applied in JAX around the FFI call,
    exactly as for a JAX-native surface.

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
        self.n_components = n_components     # before binding: checked there
        super().__init__(coord_system)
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
