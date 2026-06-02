"""XYZ triatomic coordinate system for OCS (and other XYZ molecules).

Internal coordinates: q = (r1, r2, alpha)
  - r1    : C–O bond length in Å
  - r2    : C–S bond length in Å
  - alpha : O–C–S bond angle in radians (π at linear equilibrium)

The central atom C sits at the origin of the bisector frame; the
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

    This topology is shared by OCS, H₂S, H₂O, … — only the
    masses passed at construction differ.

    Canonical unit convention (Å, Å, rad):

    * ``q[0]`` = r₁  — bond length C–O  **[Å]**
    * ``q[1]`` = r₂  — bond length C–S  **[Å]**
    * ``q[2]`` = α   — O–C–S bond angle **[rad]** (π = linear)

    Parameters
    ----------
    masses : array-like, shape (3,)
        Atomic masses in amu, ordered [central (C), terminal1 (O),
        terminal2 (S)].
        For OCS: ``molecular_masses([Atom.C, Atom.O, Atom.S])``.

    Examples
    --------
    ::

        from pyhami.molecules.ocs.coords import XYZCoords
        from pyhami.masses import molecular_masses, Atom
        import jax.numpy as jnp

        masses = molecular_masses([Atom.C, Atom.O, Atom.S])
        coords = XYZCoords(masses)

        # OCS equilibrium (r_CO = 1.156 Å, r_CS = 1.562 Å, linear)
        q   = jnp.array([1.156, 1.562, jnp.pi])
        xyz = coords(q)   # (3, 3) CoM-frame Cartesian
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
