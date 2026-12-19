"""Tetratomic molecules with two equivalent atoms and two distinct ones (topology ZXY2: H₂CO, …).

The centre-of-mass shift is applied by
:meth:`~pyhami.core.coords.CoordinateSystem.__call__`, so each
``to_cartesian`` below only fixes the body-fixed frame.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from pyhami.core.coords import CoordinateSystem

jax.config.update("jax_enable_x64", True)

__all__ = ["ZXY2", "Valence"]


class ZXY2(CoordinateSystem):
    """Topology base for ZXY2: four atoms, the two Y equivalent, X and Z distinct.

    Molecules in pyhami using this topology:

    * H₂CO — :class:`Valence` (:mod:`pyhami.molecules.h2co`)

    Fixes only ``natoms``; each family subclasses it and sets the
    coordinates, ``atom_order`` and ``frame``.  Not instantiable on its own.
    """

    natoms = 4


class Valence(ZXY2):
    """Valence coordinates of a planar-type ZXY2 molecule (H₂CO, H₂CS, …).

    Two equivalent ligands Y and a distinct ligand Z are bonded to the
    central atom X.

    * ``q[0]`` = r0     — X–Z bond length                     **[Å]**
    * ``q[1]`` = r1     — X–Y₁ bond length                    **[Å]**
    * ``q[2]`` = r2     — X–Y₂ bond length                    **[Å]**
    * ``q[3]`` = alpha1 — Z–X–Y₁ angle                        **[rad]**
    * ``q[4]`` = alpha2 — Z–X–Y₂ angle                        **[rad]**
    * ``q[5]`` = tau    — Y₁–X–Y₂ dihedral about the X–Z bond **[rad]**

    Frame: X at the origin, Z on the +z axis, the xz plane bisecting the
    dihedral.

    Parameters
    ----------
    masses : array-like, shape (4,)
        Atomic masses in amu, ordered [X, Z, Y1, Y2].
        For H₂CO: ``molecular_masses([Atom.C, Atom.O, Atom.H, Atom.H])``.

    Examples
    --------
    ::

        from pyhami.coords import zxy2
        from pyhami.masses import molecular_masses, Atom
        from pyhami.core.keo import KEO

        keo = KEO(zxy2.Valence(molecular_masses([Atom.C, Atom.O, Atom.H, Atom.H])))
        q = jnp.array([1.208, 1.116, 1.116, 2.094, 2.094, 0.0])
        G = jax.jit(keo.Gmat)(q)   # (12, 12) in cm⁻¹
    """

    units = ("angstrom", "angstrom", "angstrom", "radian", "radian", "radian")
    coordinate_names = ("r0", "r1", "r2", "alpha1", "alpha2", "tau")
    atom_order = ("X", "Z", "Y1", "Y2")
    frame = "xz-bond"

    def to_cartesian(self, q: jax.Array) -> jax.Array:
        """q = (r0, r1, r2, alpha1, alpha2, tau) → Cartesian (4, 3)."""
        rCO, rCH1, rCH2, aOCH1, aOCH2, tau = q
        cart = jnp.array(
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
        return cart
