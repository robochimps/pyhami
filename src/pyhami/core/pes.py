"""
Abstract base and native-library wrapper for potential energy surfaces.

Canonical interface contract
----------------------------
All :class:`PES` subclasses obey three invariants:

1. **Input units** — Ångström for stretches, radians for angles.
   The coordinate array ``q`` must match the convention declared by the
   :class:`~pyhami.core.coords.CoordinateSystem` type recorded in
   :attr:`PES._coord_system_type`.  Any internal conversion (e.g. Å→Bohr,
   gamma→cos(gamma)) is the private responsibility of each subclass.

2. **Output unit** — **cm⁻¹**.  All subclasses return energy in inverse
   centimetres.  Subclasses whose underlying math returns Hartree must
   multiply by 219 474.624 in :meth:`__call__`.

3. **Coordinate type safety** — each concrete PES declares
   :attr:`_coord_system_type`.  The constructor validates that the
   :class:`~pyhami.core.coords.CoordinateSystem` instance passed at
   construction time is the correct type (or a
   :class:`~pyhami.core.coords.TransformedCoordinateSystem` wrapping the
   correct type), raising :class:`TypeError` immediately on a mismatch.

**Transparent transformed-coordinate support** — if a
:class:`~pyhami.core.coords.TransformedCoordinateSystem` is passed, the
PES stores the inverse transform and automatically applies it before
every ``__call__``.  No changes to subclass code are needed::

    transf_coords = TransformedCoordinateSystem(base_coords, transf)
    pes = Azzam(transf_coords)   # accepted — base is ValenceXY2 ✓
    energy = pes(q_tilde)           # q_tilde → q_physical → poten(q) internally

Usage::

    from pyhami.masses import molecular_masses, Atom
    from pyhami.coords import JacobiXYZ
    from pyhami.molecules.hcn.pes import VanMourik, VanMourikFortran

    coords = JacobiXYZ(molecular_masses([Atom.H, Atom.C, Atom.N]))
    pes = VanMourik(coords)           # or VanMourikFortran(coords)

    energy   = pes(q)               # scalar [cm⁻¹], q shape (n_dof,) [Å, rad]
    gradient = jax.grad(pes)(q)     # shape (n_dof,)
    hessian  = jax.hessian(pes)(q)  # shape (n_dof, n_dof) — JAX-native backend only
    batch_e  = jax.jit(jax.vmap(pes))(q_batch)   # same for both backends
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


class PES(_CoordSurface):
    """Abstract base for potential energy surfaces.

    **Canonical interface**:

    * Input  — ``q`` in Ångström (stretches) and radians (angles).
    * Output — scalar energy in **cm⁻¹**.

    Each concrete subclass declares :attr:`_coord_system_type` to
    announce which :class:`~pyhami.core.coords.CoordinateSystem` it
    expects.  The constructor enforces the type at Python level (before
    any JAX tracing), so wrong-coordinate errors surface immediately
    rather than silently producing nonsense energies.

    **Transformed coordinates** — passing a
    :class:`~pyhami.core.coords.TransformedCoordinateSystem` is accepted
    when its ``base`` is the required type.  The inverse transform is
    stored and applied transparently before every evaluation, so the
    PES subclass code is completely unaware of the transformation::

        transf_coords = TransformedCoordinateSystem(base_coords, transf)
        pes = Azzam(transf_coords)
        energy = pes(q_tilde)   # dimensionless → physical → polynomial

    All JAX transforms work identically in both cases::

        energy   = pes(q)
        gradient = jax.grad(pes)(q)
        hessian  = jax.hessian(pes)(q)
        batch_e  = jax.jit(jax.vmap(pes))(q_batch)

    Parameters
    ----------
    coord_system : CoordinateSystem
        The coordinate system the PES was fitted in (physical units), or
        a :class:`~pyhami.core.coords.TransformedCoordinateSystem` whose
        base is the required type.

    Notes
    -----
    Coordinate type checking and transparent transformed-coordinate
    support are inherited from
    :class:`~pyhami.core._surface._CoordSurface`; concrete subclasses only
    declare :attr:`_coord_system_type` and implement :meth:`__call__`.
    """

    @abstractmethod
    def __call__(self, q: jax.Array) -> jax.Array:
        """Return scalar potential energy at internal coordinates *q*.

        Parameters
        ----------
        q : jax.Array, shape (n_dof,)
            Internal coordinates in the canonical convention:
            stretches in **Å**, angles in **radians**.

        Returns
        -------
        jax.Array
            Scalar potential energy in **cm⁻¹**.
        """


class FortranPES(PES):
    """PES backed by a Fortran shared library via the XLA FFI.

    Enzyme AD differentiates the Fortran source at compile time (see
    ``build_all.sh``).  Energy and gradient are dispatched through
    :func:`jax.ffi.ffi_call` with ``vmap_method="broadcast_all"``, so
    :func:`jax.vmap` routes to the native C batch loop in a single XLA
    dispatch — identical behaviour to the pure-JAX path.

    **Consistent user interface** — both backends work identically::

        pes = VanMourikFortran(coords)
        energy   = pes(q)                          # q: (n_dof,) [Å, rad] → scalar [cm⁻¹]
        gradient = jax.grad(pes)(q)                # (n_dof,)
        batch_e  = jax.jit(jax.vmap(pes))(coords)  # (N, n_dof) → (N,)

    The :meth:`__call__` implementation here forwards *q* directly to the
    Fortran FFI and returns the raw Fortran output.  Concrete subclasses
    that need unit conversion (e.g. Å→Bohr before dispatch, Hartree→cm⁻¹
    after) must override :meth:`__call__` and call
    ``super().__call__(q_internal)`` with the converted coordinates.

    **GPU portability** — register additional ``platform="cuda"`` FFI
    targets backed by OpenACC ``deviceptr`` wrappers; :meth:`__call__`
    needs no changes.

    Parameters
    ----------
    coord_system : CoordinateSystem
        Passed to :class:`PES` for type validation.
    lib_path : path-like
        Path to ``libpes_ffi_<mol>_<surface>.{dylib,so}`` (built by ``build_all.sh``).
    dof : int
        Number of internal degrees of freedom.
    """

    def __init__(self, coord_system: "CoordinateSystem", lib_path: Path, dof: int) -> None:
        super().__init__(coord_system)
        self._fn = _make_ffi_fn(Path(lib_path), dof)

    def __call__(self, q: jax.Array) -> jax.Array:
        return self._fn(jnp.asarray(q, dtype=jnp.float64))


# ---------------------------------------------------------------------------
# Internal factory — builds the custom_vjp function for FortranPES
# ---------------------------------------------------------------------------

def _make_ffi_fn(ffi_lib_path: Path, dof: int):
    """Return a scalar ``custom_vjp``-decorated JAX function via XLA FFI.

    The base function signature is ``(dof,) → ()``.  With
    ``vmap_method="broadcast_all"``, :func:`jax.vmap` prepends the batch
    dimension and passes ``(N, dof)`` to the FFI handler in a single
    dispatch — the C batch loop runs once for all N points.

    The handler layout contract (see ``ffi_bridge.cpp``):
      * Scalar call  — input ``(dof,)``:   treated as n=1 in ``poten_batch``
      * Batched call — input ``(N, dof)``: n=N in ``poten_batch``
    Both are memory-compatible (row-major contiguous), so the same C
    function handles both paths without branching on computation.
    """
    _lib = ctypes.CDLL(str(ffi_lib_path))
    _lib.PesEnergyHandler.restype = ctypes.c_void_p
    _lib.PesGradHandler.restype   = ctypes.c_void_p

    # Unique names so multiple FortranPES instances coexist in one process.
    _tag  = f"_fpes{id(_lib)}"
    _etgt = f"pes_energy{_tag}"
    _gtgt = f"pes_grad{_tag}"

    jax.ffi.register_ffi_target(
        _etgt, jax.ffi.pycapsule(_lib.PesEnergyHandler),
        platform="cpu", api_version=1,
    )
    jax.ffi.register_ffi_target(
        _gtgt, jax.ffi.pycapsule(_lib.PesGradHandler),
        platform="cpu", api_version=1,
    )

    @jax.custom_vjp
    def fn(q: jax.Array) -> jax.Array:
        """Scalar energy: q (dof,) → scalar.

        Under jax.vmap with broadcast_all, the FFI handler receives
        (N, dof) and returns (N,) in one dispatch.
        """
        call = jax.ffi.ffi_call(
            _etgt,
            jax.ShapeDtypeStruct((), jnp.float64),
            vmap_method="broadcast_all",
        )
        return call(q)

    def fn_fwd(q):
        return fn(q), q   # residual = input coords

    def fn_bwd(q, g):
        """Gradient: q (dof,) → (dof,).

        Under jax.vmap: q (N, dof), g (N,) → (N, dof) in one dispatch.
        """
        call = jax.ffi.ffi_call(
            _gtgt,
            jax.ShapeDtypeStruct((dof,), jnp.float64),
            vmap_method="broadcast_all",
        )
        return (g * call(q),)

    fn.defvjp(fn_fwd, fn_bwd)
    return fn
