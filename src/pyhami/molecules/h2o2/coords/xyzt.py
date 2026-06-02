"""XYZT tetraatomic coordinate system for H₂O₂ (and other XYZT molecules).

Internal coordinates: q = (rOO, rOH1, rOH2, aHOO1, aHOO2, tau)
  - rOO          : O–O bond length in Å
  - rOH1, rOH2   : O–H bond lengths in Å
  - aHOO1, aHOO2 : H–O–O angles in radians
  - tau          : dihedral (torsional) angle in radians

The O₁ atom is placed at the origin; the centre-of-mass correction is
applied inside :meth:`XYZTCoords.to_cartesian` using the instance masses.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from pyhami.core.coords import CoordinateSystem

jax.config.update("jax_enable_x64", True)


class XYZTCoords(CoordinateSystem):
    """Internal ↔ Cartesian for an XYZT tetraatomic molecule (e.g. H₂O₂).

    Canonical unit convention (Å, Å, Å, rad, rad, rad):

    * ``q[0]`` = rOO   — O₁–O₂ bond length    **[Å]**
    * ``q[1]`` = rOH1  — O₁–H₁ bond length    **[Å]**
    * ``q[2]`` = rOH2  — O₂–H₂ bond length    **[Å]**
    * ``q[3]`` = aHOO1 — H₁–O₁–O₂ angle      **[rad]**
    * ``q[4]`` = aHOO2 — H₂–O₂–O₁ angle      **[rad]**
    * ``q[5]`` = tau   — dihedral angle        **[rad]**

    Parameters
    ----------
    masses : array-like, shape (4,)
        Atomic masses in amu, ordered [O1, O2, H1, H2].
        For H₂O₂: ``molecular_masses([Atom.O, Atom.O, Atom.H, Atom.H])``.

    Examples
    --------
    ::

        from pyhami.molecules.h2o2.coords import XYZTCoords
        from pyhami.masses import molecular_masses, Atom

        masses = molecular_masses([Atom.O, Atom.O, Atom.H, Atom.H])
        coords = XYZTCoords(masses)

        # H₂O₂ equilibrium geometry (Å, rad)
        q = jnp.array([1.45578, 0.96253, 0.96253,
                        101.082 * jnp.pi / 180,
                        101.082 * jnp.pi / 180,
                        120.0   * jnp.pi / 180])
        xyz = coords(q)   # (4, 3) CoM-frame Cartesian
    """

    units = ("angstrom", "angstrom", "angstrom", "radian", "radian", "radian")

    def to_cartesian(self, q: jax.Array) -> jax.Array:
        """q = (rOO, rOH1, rOH2, aHOO1, aHOO2, tau) → Cartesian (4, 3) in CoM frame.

        Layout: row 0 = O₁, row 1 = O₂, row 2 = H₁, row 3 = H₂.
        """
        rOO, rOH1, rOH2, aHOO1, aHOO2, tau = q

        xyz = jnp.array(
            [
                # O1 at origin
                [0.0, 0.0, 0.0],
                # O2 along z-axis
                [0.0, 0.0, rOO],
                # H1 attached to O1
                [
                    rOH1 * jnp.sin(aHOO1) * jnp.cos(tau * 0.5),
                    rOH1 * jnp.sin(tau * 0.5) * jnp.sin(aHOO1),
                    rOH1 * jnp.cos(aHOO1),
                ],
                # H2 attached to O2
                [
                    rOH2 * jnp.sin(aHOO2) * jnp.cos(tau * 0.5),
                    rOH2 * jnp.sin(-tau * 0.5) * jnp.sin(aHOO2),
                    rOO - rOH2 * jnp.cos(aHOO2),
                ],
            ],
            dtype=jnp.float64,
        )
        com = jnp.dot(self.masses, xyz) / jnp.sum(self.masses)
        return xyz - com[None, :]
