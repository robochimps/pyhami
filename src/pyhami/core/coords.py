"""Abstract base classes for molecular coordinate systems and transformations.

The four classes here form the coordinate half of the pyhami core:

* :class:`CoordinateSystem`            — maps internal coords q → Cartesian
* :class:`CoordinateTransformation`    — parameterised bijection q_old ↔ q_new
* :class:`TransformedCoordinateSystem` — composes the two
* :class:`LinearTransformation`        — diagonal linear bijection

A :class:`~pyhami.core.keo.KEO` built on any of these automatically
produces the correct G-matrix and pseudo-potential via JAX autodiff.

To work with a PES in transformed coordinates, wrap it with
:class:`~pyhami.core.pes.TransformedPES`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


class CoordinateSystem(ABC):
    """Maps internal coordinates q to CoM-frame Cartesian coordinates.

    Subclass this for each molecular topology (XYZ, XYZT, X2YZ, X3Y, …).
    Masses are stored at construction time — no global state.

    **Canonical unit convention** (enforced across the entire framework):

    * Stretches (bond lengths, intermolecular distances): **Ångström**
    * Angles: **radians**

    This convention is recorded in the class attribute :attr:`units` as a
    tuple of strings — one entry per degree of freedom.  The
    :class:`~pyhami.core.pes.PES` base class reads ``units`` to document
    which coordinate system a surface was fitted in.  Any
    :class:`~pyhami.core.pes.PES` subclass that receives coordinates in a
    different convention must convert internally before evaluation.

    Parameters
    ----------
    masses : array-like, shape (natoms,)
        Atomic masses in amu.

    Class Attributes
    ----------------
    units : tuple[str, ...] or None
        One label per degree of freedom, e.g.
        ``("angstrom", "angstrom", "radian")``.  ``None`` means
        unspecified (legacy or multi-purpose systems).

    Examples
    --------
    Implement :meth:`__call__` as a pure JAX function; all transforms
    (``jit``, ``grad``, ``vmap``, ``jacfwd``) will work through it::

        class XYZCoords(CoordinateSystem):
            units = ("angstrom", "angstrom", "radian")

            def __call__(self, q):
                r1, r2, a = q
                xyz = jnp.array([...])
                com = jnp.dot(self.masses, xyz) / jnp.sum(self.masses)
                return xyz - com[None, :]
    """

    #: Unit label for each degree of freedom.  Subclasses must set this.
    units: tuple[str, ...] | None = None

    def __init__(self, masses) -> None:
        self.masses = jnp.asarray(masses, dtype=jnp.float64)

    @abstractmethod
    def to_cartesian(self, q: jax.Array) -> jax.Array:
        """Map internal coordinates to CoM-frame Cartesian coordinates.

        This is the one method every :class:`CoordinateSystem` subclass
        **must** implement.  It is the link between internal coordinates
        and molecular geometry, and is the foundation on which the KEO,
        the G-matrix, and the pseudo-potential are all built via JAX
        autodiff.

        Parameters
        ----------
        q : jax.Array, shape (n_dof,)
            Internal coordinates in the canonical convention
            (Å for stretches, radians for angles).

        Returns
        -------
        jax.Array, shape (natoms, 3)
            Cartesian coordinates in the centre-of-mass frame [Å].
        """

    def __call__(self, q: jax.Array) -> jax.Array:
        """Alias for :meth:`to_cartesian` — makes the object callable.

        Delegating here (rather than making ``__call__`` abstract) keeps
        the contract visible under a descriptive name while still
        allowing :class:`~pyhami.core.keo.KEO` and
        :class:`TransformedCoordinateSystem` to call ``coords(q)``
        naturally.
        """
        return self.to_cartesian(q)

    def inverse(self, xyz: jax.Array) -> jax.Array:
        """Return internal coordinates from Cartesian coordinates.

        Optional — not required by :class:`~pyhami.core.keo.KEO`.

        Parameters
        ----------
        xyz : jax.Array, shape (natoms, 3)

        Returns
        -------
        jax.Array, shape (n_dof,)
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement inverse()."
        )


class CoordinateTransformation(ABC):
    """Parameterised bijection between two internal coordinate sets.

    Subclass this for each named set of optimised or trained coordinates.
    Parameters (e.g. neural-network weights) are loaded at construction
    time so no arguments are needed at call time — exactly like a
    :class:`~pyhami.core.pes.PES` subclass.

    Convention: *forward* maps base (physical) coords to optimised coords;
    *inverse* maps back, and is what :class:`~pyhami.core.keo.KEO` uses
    at runtime when composed via :class:`TransformedCoordinateSystem`.
    Both must be JAX-differentiable and support ``jax.vmap``.
    """

    @abstractmethod
    def forward(self, q_old: jax.Array) -> jax.Array:
        """Base internal coords → optimised coords.

        Parameters
        ----------
        q_old : jax.Array, shape (n_dof,)

        Returns
        -------
        jax.Array, shape (n_dof,)
        """

    @abstractmethod
    def inverse(self, q_new: jax.Array) -> jax.Array:
        """Optimised coords → base internal coords.

        Parameters
        ----------
        q_new : jax.Array, shape (n_dof,)

        Returns
        -------
        jax.Array, shape (n_dof,)
        """


class TransformedCoordinateSystem(CoordinateSystem):
    """CoordinateSystem expressed in transformed (optimised) coordinates.

    Composes a base :class:`CoordinateSystem` with a
    :class:`CoordinateTransformation` so that::

        self(q_new) = base(transform.inverse(q_new))

    JAX traces through the full composition, so a
    :class:`~pyhami.core.keo.KEO` built on this object automatically
    produces the G-matrix in *q_new* — no explicit Jacobian
    manipulation required.

    To evaluate a PES in transformed coordinates, wrap it with
    :class:`~pyhami.core.pes.TransformedPES` using the same transform::

        keo = KEO(transf_coords)
        pes = TransformedPES(Tyuterev(base_coords), transf)
        # both keo and pes now accept q_new

    Parameters
    ----------
    base : CoordinateSystem
        The underlying geometric coordinate system.
    transform : CoordinateTransformation
        The named parameterised bijection q_old ↔ q_new.
    """

    def __init__(
        self,
        base: CoordinateSystem,
        transform: CoordinateTransformation,
    ) -> None:
        super().__init__(base.masses)
        self.base = base
        self.transform = transform

    def to_cartesian(self, q_new: jax.Array) -> jax.Array:
        return self.base(self.transform.inverse(q_new))

    def inverse(self, xyz: jax.Array) -> jax.Array:
        q_old = self.base.inverse(xyz)
        return self.transform.forward(q_old)


class LinearTransformation(CoordinateTransformation):
    """Diagonal linear bijection.

    Maps physical internal coordinates to dimensionless (shifted, scaled)
    coordinates centred at a reference geometry::

        forward(q)  =  (q − b) / a      # physical → dimensionless
        inverse(q̃)  =  b + a * q̃        # dimensionless → physical

    A physically motivated choice is::

        b  = equilibrium geometry  (centre)
        a  = Hermite oscillator width  a_i = (μ_i / ω_i)^(1/4)

    but any positive *a* is valid.

    Parameters
    ----------
    a : array-like, shape (n_dof,)
        Scale factors (must be positive).
    b : array-like, shape (n_dof,)
        Shift (reference geometry in the original coordinate units).

    Examples
    --------
    ::

        a      = jnp.array([0.09456401, 0.09456401, 0.15006231])
        xref   = jnp.array([1.3358387,  1.3358387,  92.2705139 * jnp.pi / 180])
        transf = LinearTransformation(a, xref)

        q_phys = jnp.array([1.34, 1.34, 1.60])
        q_dim  = transf.forward(q_phys)   # dimensionless
        q_back = transf.inverse(q_dim)    # should equal q_phys
    """

    def __init__(self, a, b) -> None:
        self._a = jnp.asarray(a, dtype=jnp.float64)
        self._b = jnp.asarray(b, dtype=jnp.float64)

    def forward(self, q_old: jax.Array) -> jax.Array:
        """Physical coords → dimensionless coords: (q − b) / a."""
        return (q_old - self._b) / self._a

    def inverse(self, q_new: jax.Array) -> jax.Array:
        """Dimensionless coords → physical coords: b + a * q̃."""
        return self._b + self._a * q_new
