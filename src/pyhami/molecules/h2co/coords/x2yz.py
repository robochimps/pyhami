"""X2YZ tetraatomic coordinate system for H₂CO.

Internal coordinates: q = (rCO, rCH1, rCH2, aOCH1, aOCH2, tau)
  - rCO          : C=O bond length in Å
  - rCH1, rCH2   : C–H bond lengths in Å
  - aOCH1, aOCH2 : O–C–H bond angles in radians
  - tau          : H–C–H dihedral (out-of-plane) angle in radians

The carbon atom C is placed at the origin; the centre-of-mass
correction is applied inside :meth:`X2YZCoords.__call__` using the
instance masses.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from pyhami.core.coords import CoordinateSystem

jax.config.update("jax_enable_x64", True)


class X2YZCoords(CoordinateSystem):
    """Internal → Cartesian for an X2YZ tetraatomic molecule.

    This topology covers molecules of the form H₂CO, H₂CS, … where two
    equivalent atoms (X2) are bonded to a central atom (Y) which is in
    turn bonded to a terminal atom (Z).

    Parameters
    ----------
    masses : array-like, shape (4,)
        Atomic masses in amu, ordered [Y(central), Z(terminal), X1, X2],
        i.e. [C, O, H1, H2] for H₂CO.

    Examples
    --------
    ::

        from pyhami.molecules.h2co.coords import X2YZCoords
        from pyhami.masses import molecular_masses, Atom
        from pyhami.core.keo import KEO
        import jax

        masses = molecular_masses([Atom.C, Atom.O, Atom.H, Atom.H])
        keo    = KEO(X2YZCoords(masses))

        q = jnp.array([1.208, 1.116, 1.116, 2.094, 2.094, 0.0])
        G = jax.jit(keo.Gmat)(q)   # (10, 10) in cm⁻¹
    """

    def to_cartesian(self, q: jax.Array) -> jax.Array:
        """q = (rCO, rCH1, rCH2, aOCH1, aOCH2, tau) → Cartesian (4, 3) in CoM frame."""
        rCO, rCH1, rCH2, aOCH1, aOCH2, tau = q
        xyz = jnp.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, rCO],
                [
                     rCH1 * jnp.sin(aOCH1) * jnp.cos(tau * 0.5),
                    -rCH1 * jnp.sin(aOCH1) * jnp.sin(tau * 0.5),
                     rCH1 * jnp.cos(aOCH1),
                ],
                [
                    rCH2 * jnp.sin(aOCH2) * jnp.cos(tau * 0.5),
                    rCH2 * jnp.sin(aOCH2) * jnp.sin(tau * 0.5),
                    rCH2 * jnp.cos(aOCH2),
                ],
            ],
            dtype=jnp.float64,
        )
        com = jnp.dot(self.masses, xyz) / jnp.sum(self.masses)
        return xyz - com[None, :]
