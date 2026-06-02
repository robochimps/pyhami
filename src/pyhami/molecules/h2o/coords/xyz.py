"""XYZ triatomic coordinate system for H₂O (and other XYZ molecules).

Internal coordinates: q = (r1, r2, alpha)
  - r1, r2  : bond lengths O–H1 and O–H2 in Å
  - alpha   : H1–O–H2 bond angle in radians

The central atom O sits at the origin of the bisector frame; the
centre-of-mass correction is applied inside :meth:`XYZCoords.to_cartesian`
using the instance masses.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from pyhami.core.coords import CoordinateSystem

jax.config.update("jax_enable_x64", True)


class XYZCoords(CoordinateSystem):
    """Internal ↔ Cartesian for an XYZ triatomic molecule.

    This topology is shared by H₂O, H₂S, OCS, … — only the
    masses passed at construction differ.

    Canonical unit convention (Å, Å, rad):

    * ``q[0]`` = r₁  — bond length O–H₁  **[Å]**
    * ``q[1]`` = r₂  — bond length O–H₂  **[Å]**
    * ``q[2]`` = α   — H₁–O–H₂ bond angle **[rad]**

    Parameters
    ----------
    masses : array-like, shape (3,)
        Atomic masses in amu, ordered [central, terminal1, terminal2].
        For H₂O: ``molecular_masses([Atom.O, Atom.H, Atom.H])``.

    Examples
    --------
    ::

        from pyhami.molecules.h2o.coords import XYZCoords
        from pyhami.masses import molecular_masses, Atom

        masses = molecular_masses([Atom.O, Atom.H, Atom.H])
        coords = XYZCoords(masses)

        q   = jnp.array([0.9572, 0.9572, 1.8239])  # r1, r2, alpha (Å, Å, rad)
        xyz = coords(q)                              # (3, 3) CoM-frame Cartesian
    """

    units = ("angstrom", "angstrom", "radian")

    def to_cartesian(self, q: jax.Array) -> jax.Array:
        """q = (r1, r2, alpha) → Cartesian (3, 3) in CoM frame."""
        r1, r2, a = q
        xyz = jnp.array(
            [
                [0.0, 0.0, 0.0],
                [r1 * jnp.cos(a / 2), 0.0,  r1 * jnp.sin(a / 2)],
                [r2 * jnp.cos(a / 2), 0.0, -r2 * jnp.sin(a / 2)],
            ],
            dtype=jnp.float64,
        )
        com = jnp.dot(self.masses, xyz) / jnp.sum(self.masses)
        return xyz - com[None, :]

    def inverse(self, xyz: jax.Array) -> jax.Array:
        """Cartesian (3, 3) → q = (r1, r2, alpha)."""
        xA, xB, xC = xyz
        v1 = xA - xB
        v2 = xA - xC
        r1 = jnp.linalg.norm(v1)
        r2 = jnp.linalg.norm(v2)
        a  = jnp.arccos(jnp.dot(v1, v2) / (r1 * r2))
        return jnp.array([r1, r2, a])
