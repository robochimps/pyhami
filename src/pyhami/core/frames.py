"""Molecular frames: rotations of the Cartesian coordinates.

A :class:`~pyhami.core.coords.CoordinateSystem` maps internal coordinates
to centre-of-mass Cartesians in whatever orientation its geometric
construction produces.  A *frame* wraps such a coordinate system and
rotates its output into a chosen body-fixed frame::

    q --(base CoordinateSystem)--> cart_CoM --(Frame: rotation R)--> cart_CoM @ R.T

Frames are themselves :class:`CoordinateSystem` objects, so they plug into
:class:`~pyhami.core.keo.KEO` and compose with
:class:`~pyhami.core.coords.TransformedCoordinateSystem`::

    base   = xy2.Valence(masses)
    coords = Eckart(base, q_ref=q_eq)          # or PAS(base, q_ref=q_eq)
    keo    = KEO(coords)

    # optimised coordinates on top of an Eckart-frame base
    coords = TransformedCoordinateSystem(Eckart(base, q_eq), transf)

Physics note: a rotation leaves the internal coordinates unchanged, so the
vibrational block of the G-matrix, det(g), the pseudo-potential and hence
all J = 0 results are frame-independent.  The frame determines the
rotational and Coriolis (vibration-rotation) blocks of the G-matrix.

Available frames
----------------
:class:`Eckart`  — Eckart conditions w.r.t. a reference geometry; three
                   solvers (see :class:`EckartMethod`).
:class:`PAS`     — principal axis system of the instantaneous inertia
                   tensor; asymmetric tops only.

The Eckart implementation is ported from vibrojet
(https://github.com/robochimps/vibrojet, commit dc91d82, A. Yachmenev);
see :mod:`pyhami.core._jet_prim`.
"""
from __future__ import annotations

from abc import abstractmethod
from enum import Enum

import jax
import jax.numpy as jnp
import numpy as np

from pyhami.core import _jet_prim as jp
from pyhami.core.coords import CoordinateSystem

jax.config.update("jax_enable_x64", True)

__all__ = ["Frame", "Eckart", "EckartMethod", "PAS", "inertia_tensor"]


def inertia_tensor(cart: jax.Array, masses: jax.Array) -> jax.Array:
    """Inertia tensor (amu Å^2) of CoM-frame Cartesians *cart* (natoms, 3)."""
    r2 = jnp.sum(cart**2, axis=1)
    return jnp.einsum("i,ab->ab", masses * r2, jnp.eye(3)) - jnp.einsum(
        "i,ia,ib->ab", masses, cart, cart
    )


def _has_trainable(cs) -> bool:
    """True if *cs* (or anything it wraps) carries trainable parameters."""
    while cs is not None:
        transform = getattr(cs, "transform", None)
        if transform is not None and getattr(transform, "trainable", False):
            return True
        cs = getattr(cs, "base", None)
    return False


class Frame(CoordinateSystem):
    """Base class: a :class:`CoordinateSystem` that rotates another one.

    Subclasses implement :meth:`rotation_matrix`.  The internal
    coordinates, masses, units and :meth:`inverse` are those of *base*.

    Parameters
    ----------
    base : CoordinateSystem
        Coordinate system whose (CoM-frame) Cartesians are rotated.
    q_ref : array-like, shape (n_dof,)
        Reference geometry, in the internal coordinates of *base*.  The
        reference Cartesians ``base(q_ref)`` are computed once, here.
    """

    def __init__(self, base: CoordinateSystem, q_ref) -> None:
        if not isinstance(base, CoordinateSystem):
            raise TypeError(
                f"{type(self).__name__} wraps a CoordinateSystem, got {type(base).__name__}"
            )
        if _has_trainable(base):
            raise ValueError(
                f"{type(self).__name__} cannot wrap a coordinate system with a "
                "trainable transformation: its reference geometry is computed "
                "once and would not follow parameter updates.  Wrap the "
                "physical coordinates instead, e.g. "
                f"TransformedCoordinateSystem({type(self).__name__}(base, q_ref), transf)."
            )
        self.base = base
        self.masses = base.masses
        self.units = base.units
        self.coordinate_names = base.coordinate_names
        self.atom_order = base.atom_order
        self.q_ref = jnp.asarray(q_ref, dtype=jnp.float64)
        self.cart_ref = base(self.q_ref)

    @abstractmethod
    def rotation_matrix(self, cart: jax.Array) -> jax.Array:
        """Rotation R (3, 3) such that ``xyz @ R.T`` is in this frame.

        *cart* are CoM-frame Cartesians from ``self.base``.
        """

    def to_cartesian(self, q: jax.Array) -> jax.Array:
        cart = self.base(q)
        return cart @ self.rotation_matrix(cart).T

    def __call__(self, q: jax.Array) -> jax.Array:
        # A rotation keeps the centre of mass at the origin; no second shift.
        return self.to_cartesian(q)

    def inverse(self, cart: jax.Array) -> jax.Array:
        """Internal coordinates of *cart* via ``base.inverse``.

        Valid when the base internal coordinates are rotation-invariant
        (bond lengths, angles, dihedrals, Jacobi coordinates, ...).
        """
        return self.base.inverse(cart)


# ---------------------------------------------------------------------------
# Eckart frame
# ---------------------------------------------------------------------------

class EckartMethod(str, Enum):
    """Solvers for the Eckart rotation."""

    #: exp(-kappa) method, Yachmenev & Yurchenko, J. Chem. Phys. 143, 014105
    #: (2015), https://doi.org/10.1063/1.4923039; derivatives by dedicated
    #: JVP/Taylor rules (implicit differentiation).  Default.
    EXP_KAPPA = "exp_kappa"
    #: Same iteration, but derivatives obtained by differentiating through
    #: the iterations.
    EXP_KAPPA_DIRECT = "exp_kappa_direct"
    #: Quaternion method, Krasnoshchekov, Isayeva & Stepanov,
    #: J. Chem. Phys. 140, 154104 (2014), https://doi.org/10.1063/1.4870936;
    #: closed form via a 4x4 symmetric eigenproblem.
    QUATERNION = "quaternion"


def _eckart_quaternion(cart, cart_ref, masses):
    cart_ma = cart_ref - cart
    cart_pa = cart_ref + cart
    x_ma, y_ma, z_ma = cart_ma.T
    x_pa, y_pa, z_pa = cart_pa.T

    c11 = jnp.sum(masses * (x_ma**2 + y_ma**2 + z_ma**2))
    c12 = jnp.sum(masses * (y_pa * z_ma - y_ma * z_pa))
    c13 = jnp.sum(masses * (x_ma * z_pa - x_pa * z_ma))
    c14 = jnp.sum(masses * (x_pa * y_ma - x_ma * y_pa))
    c22 = jnp.sum(masses * (x_ma**2 + y_pa**2 + z_pa**2))
    c23 = jnp.sum(masses * (x_ma * y_ma - x_pa * y_pa))
    c24 = jnp.sum(masses * (x_ma * z_ma - x_pa * z_pa))
    c33 = jnp.sum(masses * (x_pa**2 + y_ma**2 + z_pa**2))
    c34 = jnp.sum(masses * (y_ma * z_ma - y_pa * z_pa))
    c44 = jnp.sum(masses * (x_pa**2 + y_pa**2 + z_ma**2))
    c = jnp.array(
        [
            [c11, c12, c13, c14],
            [c12, c22, c23, c24],
            [c13, c23, c33, c34],
            [c14, c24, c34, c44],
        ]
    )
    _, v = jp.eigh(c)
    q0, q1, q2, q3 = v[:, 0]
    return jnp.array(
        [
            [q0**2 + q1**2 - q2**2 - q3**2, 2 * (q1 * q2 + q0 * q3), 2 * (q1 * q3 - q0 * q2)],
            [2 * (q1 * q2 - q0 * q3), q0**2 - q1**2 + q2**2 - q3**2, 2 * (q2 * q3 + q0 * q1)],
            [2 * (q1 * q3 + q0 * q2), 2 * (q2 * q3 - q0 * q1), q0**2 - q1**2 - q2**2 + q3**2],
        ]
    )


class Eckart(Frame):
    """Eckart frame with respect to the reference geometry ``base(q_ref)``.

    The rotated Cartesians r_i satisfy the Eckart rotational conditions
    sum_i m_i r_ref,i x r_i = 0.

    Parameters
    ----------
    base : CoordinateSystem
    q_ref : array-like
        Reference (usually equilibrium) geometry in *base* coordinates.
    method : EckartMethod or str, default ``"exp_kappa"``
    no_iters, taylor_order, taylor_squaring : int
        Settings of the exp(-kappa) solvers (vibrojet defaults 10, 10, 4).
    cond_max : float, default 1e8
        Construction fails if the Eckart linear system at the reference
        geometry has a larger condition number, which happens for a linear
        reference geometry (rotation about the molecular axis undefined).

    Raises
    ------
    ValueError
        Linear (or near-linear) reference geometry.
    """

    frame = "eckart"

    def __init__(
        self,
        base: CoordinateSystem,
        q_ref,
        method: EckartMethod | str = EckartMethod.EXP_KAPPA,
        *,
        no_iters: int = jp.ECKART_DEFAULTS["no_iters"],
        taylor_order: int = jp.ECKART_DEFAULTS["taylor_order"],
        taylor_squaring: int = jp.ECKART_DEFAULTS["taylor_squaring"],
        cond_max: float = 1e8,
    ) -> None:
        super().__init__(base, q_ref)
        self.method = EckartMethod(method)
        self.no_iters = int(no_iters)
        self.taylor_order = int(taylor_order)
        self.taylor_squaring = int(taylor_squaring)

        _, umat = jp._u_and_umat(self.cart_ref, self.cart_ref, self.masses)
        cond = float(np.linalg.cond(np.asarray(umat)))
        if not np.isfinite(cond) or cond > cond_max:
            raise ValueError(
                "Eckart frame undefined: the reference geometry is (near-)linear "
                f"(condition number {cond:.3g} > cond_max={cond_max:.3g}).  Choose a "
                "non-linear reference geometry."
            )

    def rotation_matrix(self, cart: jax.Array) -> jax.Array:
        if self.method is EckartMethod.QUATERNION:
            return _eckart_quaternion(cart, self.cart_ref, self.masses)
        if self.method is EckartMethod.EXP_KAPPA_DIRECT:
            return jp.solve_eckart(cart, self.cart_ref, self.masses, self.no_iters)[0]
        return jp.eckart_kappa(
            cart, self.cart_ref, self.masses,
            no_iters=self.no_iters,
            taylor_order=self.taylor_order,
            taylor_squaring=self.taylor_squaring,
        )

    def eckart_residual(self, q: jax.Array) -> jax.Array:
        """sum_i m_i r_ref,i x r_i at *q* (zero vector when converged)."""
        cart = self(q)
        return jnp.einsum("i,ia->a", self.masses, jnp.cross(self.cart_ref, cart))

    def check(self, q_batch) -> dict:
        """Diagnostics over a batch of geometries (outside ``jit``).

        Returns the largest Eckart-condition residual and the largest
        condition number of the Eckart linear system.  A large condition
        number means the geometry is close to one where the Eckart frame is
        ill-defined.
        """
        q_batch = jnp.atleast_2d(jnp.asarray(q_batch, dtype=jnp.float64))
        res = jax.vmap(self.eckart_residual)(q_batch)

        def cond(q):
            _, umat = jp._u_and_umat(self.base(q), self.cart_ref, self.masses)
            return jnp.linalg.cond(umat)

        return {
            "max_residual": float(jnp.max(jnp.abs(res))),
            "max_cond": float(jnp.max(jax.vmap(cond)(q_batch))),
        }


# ---------------------------------------------------------------------------
# Principal axis system
# ---------------------------------------------------------------------------

#: Axis conventions: which principal axes (a, b, c = ascending moments)
#: become body x, y, z.  All three are right-handed.
PAS_REPRESENTATIONS = {"Ir": (1, 2, 0), "IIr": (2, 0, 1), "IIIr": (0, 1, 2)}


def _relative_gap(moments) -> float:
    m = np.sort(np.asarray(moments))
    return float(min(m[1] - m[0], m[2] - m[1]) / m[2])


class PAS(Frame):
    """Principal axis system of the instantaneous inertia tensor.

    The body axes are the eigenvectors of the inertia tensor at each
    geometry, labelled a, b, c in order of increasing moment and mapped to
    x, y, z by *representation* (``"Ir"``: x=b, y=c, z=a; ``"IIr"``:
    x=c, y=a, z=b; ``"IIIr"``: x=a, y=b, z=c).

    Eigenvector signs are fixed by continuity with the reference geometry
    (each axis points into the same half-space as at ``q_ref``) and the
    third axis is the cross product of the first two, so the frame is a
    proper rotation that varies smoothly with q.

    The PAS is undefined, and its derivatives diverge, where two principal
    moments coincide.  It is therefore restricted to asymmetric tops:
    construction fails for (near-)symmetric tops such as NH3 and CH3F and
    for linear molecules.  Use :class:`Eckart` for those.

    .. warning::
       Passing the construction check is **not** sufficient.  The check
       only looks at the reference geometry, but the frame is evaluated at
       every point of your quadrature grid.  If two principal moments cross
       anywhere on the grid, the principal axes switch there, the frame
       jumps, and G-matrix elements (and energies) are silently wrong.
       This happens even for genuinely asymmetric tops: for H₂S on a
       typical Hermite grid the bond angle spans ~13°–175° and the two
       smaller moments cross, so the PAS gives J > 0 energies that are off
       by hundreds of cm⁻¹ while the Eckart and bisector frames agree.
       **Always test the frame on the grid you use**::

           pas = PAS(base, q_eq)
           print(pas.check(q_grid))   # {'min_gap': ...}

       ``q_grid`` are the grid points in the internal coordinates of
       *base* (for transformed coordinates: ``transf.inverse`` of the grid).
       A ``min_gap`` that is orders of magnitude smaller than at the
       reference geometry means axis switching; use :class:`Eckart`.

    Parameters
    ----------
    base : CoordinateSystem
    q_ref : array-like
        Reference geometry (fixes eigenvector signs; checked for
        degeneracy).
    representation : {"Ir", "IIr", "IIIr"}, default "Ir"
    gap_tol : float, default 1e-3
        Minimum relative gap min(I_b - I_a, I_c - I_b) / I_c required at
        the reference geometry (see the warning above: also run
        :meth:`check` on your grid).

    Raises
    ------
    ValueError
        Degenerate principal moments at the reference geometry.
    """

    frame = "pas"

    def __init__(
        self,
        base: CoordinateSystem,
        q_ref,
        representation: str = "Ir",
        *,
        gap_tol: float = 1e-3,
    ) -> None:
        super().__init__(base, q_ref)
        if representation not in PAS_REPRESENTATIONS:
            raise ValueError(
                f"representation must be one of {sorted(PAS_REPRESENTATIONS)}, "
                f"got {representation!r}"
            )
        self.representation = representation
        self._perm = PAS_REPRESENTATIONS[representation]
        self.gap_tol = float(gap_tol)

        moments, vecs = np.linalg.eigh(np.asarray(inertia_tensor(self.cart_ref, self.masses)))
        gap = _relative_gap(moments)
        if gap < self.gap_tol:
            raise ValueError(
                "PAS frame undefined: the principal moments of inertia at the "
                f"reference geometry, {np.round(moments, 6).tolist()} amu Å², are "
                f"(near-)degenerate (relative gap {gap:.2e} < gap_tol={self.gap_tol:.1e}). "
                "The molecule is a symmetric top or linear; use the Eckart frame instead."
            )
        # Deterministic signs for the reference axes: largest component positive.
        idx = np.argmax(np.abs(vecs), axis=0)
        vecs = vecs * np.sign(vecs[idx, np.arange(3)])
        vecs[:, 2] = np.cross(vecs[:, 0], vecs[:, 1])
        self._axes_ref = jnp.asarray(vecs)

    def principal_axes(self, cart: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Moments (ascending) and sign-fixed principal axes (columns a, b, c)."""
        moments, v = jp.eigh(inertia_tensor(cart, self.masses))
        dots = jnp.sum(v * self._axes_ref, axis=0)
        v = v * jnp.where(dots >= 0.0, 1.0, -1.0)[None, :]
        a, b = v[:, 0], v[:, 1]
        return moments, jnp.stack([a, b, jnp.cross(a, b)], axis=1)

    def rotation_matrix(self, cart: jax.Array) -> jax.Array:
        _, axes = self.principal_axes(cart)
        return axes[:, self._perm].T

    def check(self, q_batch) -> dict:
        """Smallest relative gap between principal moments over a batch.

        Values approaching zero mean the PAS (and its derivatives) is
        ill-conditioned somewhere on the batch, e.g. along a large-amplitude
        coordinate.
        """
        q_batch = jnp.atleast_2d(jnp.asarray(q_batch, dtype=jnp.float64))
        moments = jax.vmap(
            lambda q: jnp.linalg.eigvalsh(inertia_tensor(self.base(q), self.masses))
        )(q_batch)
        gaps = jnp.minimum(moments[:, 1] - moments[:, 0], moments[:, 2] - moments[:, 1]) / moments[:, 2]
        return {"min_gap": float(jnp.min(gaps))}
