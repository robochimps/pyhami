"""Triatomic molecules with three distinct atoms (topology XYZ: OCS, HCN, …).

The topology fixes only the number of atoms (3) and that no two of them are
equivalent.  Which atom each letter denotes, and therefore the order of
``masses``, is set by each coordinate family through ``atom_order``:

* :class:`Valence` — X is the central atom, bonded to Y and Z
  (OCS: ``[C, O, S]``).
* :class:`Jacobi` — X is the atom outside the YZ diatomic
  (HCN: ``[H, C, N]``).

The case with two equivalent ligands is :mod:`pyhami.coords.xy2`.

The centre-of-mass shift is applied by
:meth:`~pyhami.core.coords.CoordinateSystem.__call__`, so each
``to_cartesian`` below only fixes the body-fixed frame.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from pyhami.core.coords import CoordinateSystem

jax.config.update("jax_enable_x64", True)

__all__ = ["XYZ", "Valence", "Jacobi"]


class XYZ(CoordinateSystem):
    """Topology base for XYZ: three atoms, no two equivalent.

    Molecules in pyhami using this topology:

    * OCS — :class:`Valence` (:mod:`pyhami.molecules.ocs`)
    * HCN — :class:`Jacobi` (:mod:`pyhami.molecules.hcn`)

    The XY2 molecules (:mod:`pyhami.coords.xy2`) are XYZ molecules too.

    Fixes only ``natoms``; each family subclasses it and sets the
    coordinates, ``atom_order`` and ``frame``.  Not instantiable on its own.
    """

    natoms = 3


class Valence(XYZ):
    """Valence coordinates of a triatomic X(Y)(Z) with central atom X.

    * ``q[0]`` = r1    — X–Y bond length   **[Å]**
    * ``q[1]`` = r2    — X–Z bond length   **[Å]**
    * ``q[2]`` = alpha — Y–X–Z bond angle  **[rad]** (π = linear)

    Frame: bisector.  X at the origin, the molecule in the xz plane and the
    x axis along the bisector of the Y–X–Z angle.

    Parameters
    ----------
    masses : array-like, shape (3,)
        Atomic masses in amu, ordered [X, Y, Z].
        For OCS: ``molecular_masses([Atom.C, Atom.O, Atom.S])``.

    Examples
    --------
    ::

        from pyhami.coords import xyz
        from pyhami.masses import molecular_masses, Atom

        coords = xyz.Valence(molecular_masses([Atom.C, Atom.O, Atom.S]))
        cart   = coords(jnp.array([1.156, 1.562, jnp.pi]))   # linear OCS
    """

    units = ("angstrom", "angstrom", "radian")
    coordinate_names = ("r1", "r2", "alpha")
    atom_order = ("X", "Y", "Z")
    frame = "bisector"

    def to_cartesian(self, q: jax.Array) -> jax.Array:
        """q = (r1, r2, alpha) → Cartesian (3, 3)."""
        r1, r2, a = q
        cart = jnp.array(
            [
                [0.0, 0.0, 0.0],
                [r1 * jnp.cos(a / 2), 0.0,  r1 * jnp.sin(a / 2)],
                [r2 * jnp.cos(a / 2), 0.0, -r2 * jnp.sin(a / 2)],
            ],
            dtype=jnp.float64,
        )
        return cart

    def inverse(self, cart: jax.Array) -> jax.Array:
        """Cartesian (3, 3) → q = (r1, r2, alpha)."""
        xA, xB, xC = cart
        v1 = xA - xB
        v2 = xA - xC
        r1 = jnp.linalg.norm(v1)
        r2 = jnp.linalg.norm(v2)
        a  = jnp.arccos(jnp.dot(v1, v2) / (r1 * r2))
        return jnp.array([r1, r2, a])


class Jacobi(XYZ):
    """Jacobi coordinates of a triatomic X + YZ (HCN, …).

    * ``q[0]`` = r     — Y–Z bond length (diatomic sub-unit)     **[Å]**
    * ``q[1]`` = R     — distance from the YZ centre of mass to X **[Å]**
    * ``q[2]`` = gamma — angle between the r and R vectors        **[rad]**
      (γ = 0 → linear XYZ, γ = π → linear ZYX)

    Frame: Z at the origin, Y on the +z axis (z along r), the molecule in
    the xz plane.

    Parameters
    ----------
    masses : array-like, shape (3,)
        Atomic masses in amu, ordered [X, Y, Z].
        For HCN: ``molecular_masses([Atom.H, Atom.C, Atom.N])``.

    Examples
    --------
    ::

        from pyhami.coords import xyz
        from pyhami.masses import molecular_masses, Atom
        from pyhami.core.keo import KEO

        keo = KEO(xyz.Jacobi(molecular_masses([Atom.H, Atom.C, Atom.N])))
        q = jnp.array([1.065, 2.014, 0.0])   # r, R, gamma (Å, Å, rad)
        G = jax.jit(keo.Gmat)(q)              # (9, 9) in cm⁻¹
    """

    units = ("angstrom", "angstrom", "radian")
    coordinate_names = ("r", "R", "gamma")
    atom_order = ("X", "Y", "Z")
    frame = "jacobi"

    def to_cartesian(self, q: jax.Array) -> jax.Array:
        """q = (r, R, gamma) → Cartesian (3, 3), rows [X, Y, Z]."""
        r, R, gamma = q
        m_X, m_Y, m_Z = self.masses

        # YZ centre-of-mass z-coordinate (Z at origin, Y at z=r)
        z_com_YZ = m_Y * r / (m_Y + m_Z)

        cart = jnp.array(
            [
                # X: at distance R from the YZ CoM, at angle gamma from the z axis
                [R * jnp.sin(gamma), 0.0, z_com_YZ + R * jnp.cos(gamma)],
                # Y: along the z axis at z = r
                [0.0, 0.0, r],
                # Z: at origin
                [0.0, 0.0, 0.0],
            ],
            dtype=jnp.float64,
        )
        return cart

    def inverse(self, cart: jax.Array) -> jax.Array:
        """Cartesian (3, 3), rows [X, Y, Z] → q = (r, R, gamma)."""
        xX, xY, xZ = cart
        m_X, m_Y, m_Z = self.masses

        com_YZ = (m_Y * xY + m_Z * xZ) / (m_Y + m_Z)
        v_r    = xY - xZ          # YZ bond vector
        v_R    = xX - com_YZ      # X-to-CoM(YZ) vector

        r     = jnp.linalg.norm(v_r)
        R     = jnp.linalg.norm(v_R)
        gamma = jnp.arccos(jnp.dot(v_r, v_R) / (r * R))

        return jnp.array([r, R, gamma])
