"""Tetratomic molecules with two pairs of equivalent atoms (topology X2Y2: H₂O₂, …).

The centre-of-mass shift is applied by
:meth:`~pyhami.core.coords.CoordinateSystem.__call__`, so each
``to_cartesian`` below only fixes the body-fixed frame.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from pyhami.core.coords import CoordinateSystem

jax.config.update("jax_enable_x64", True)

__all__ = ["X2Y2", "Valence"]


class X2Y2(CoordinateSystem):
    """Topology base for X2Y2: four atoms, the two X equivalent and the two Y equivalent.

    Molecules in pyhami using this topology:

    * H₂O₂ — :class:`Valence` (:mod:`pyhami.molecules.h2o2`)

    Fixes only ``natoms``; each family subclasses it and sets the
    coordinates, ``atom_order`` and ``frame``.  Not instantiable on its own.
    """

    natoms = 4


class Valence(X2Y2):
    """Valence coordinates of a chain Y–X–X–Y (H₂O₂, …).

    * ``q[0]`` = r0     — X₁–X₂ bond length        **[Å]**
    * ``q[1]`` = r1     — X₁–Y₁ bond length        **[Å]**
    * ``q[2]`` = r2     — X₂–Y₂ bond length        **[Å]**
    * ``q[3]`` = alpha1 — Y₁–X₁–X₂ angle           **[rad]**
    * ``q[4]`` = alpha2 — Y₂–X₂–X₁ angle           **[rad]**
    * ``q[5]`` = tau    — Y₁–X₁–X₂–Y₂ dihedral     **[rad]**

    Frame: X₁ at the origin, X₂ on the +z axis, the xz plane bisecting the
    dihedral.

    Parameters
    ----------
    masses : array-like, shape (4,)
        Atomic masses in amu, ordered [X1, X2, Y1, Y2].
        For H₂O₂: ``molecular_masses([Atom.O, Atom.O, Atom.H, Atom.H])``.

    Examples
    --------
    ::

        from pyhami.coords import x2y2
        from pyhami.masses import molecular_masses, Atom

        coords = x2y2.Valence(molecular_masses([Atom.O, Atom.O, Atom.H, Atom.H]))
        q = jnp.array([1.45578, 0.96253, 0.96253,
                       101.082 * jnp.pi / 180,
                       101.082 * jnp.pi / 180,
                       120.0   * jnp.pi / 180])
        cart = coords(q)   # (4, 3) CoM frame
    """

    units = ("angstrom", "angstrom", "angstrom", "radian", "radian", "radian")
    coordinate_names = ("r0", "r1", "r2", "alpha1", "alpha2", "tau")
    atom_order = ("X1", "X2", "Y1", "Y2")
    frame = "xx-bond"

    def to_cartesian(self, q: jax.Array) -> jax.Array:
        """q = (r0, r1, r2, alpha1, alpha2, tau) → Cartesian (4, 3)."""
        rOO, rOH1, rOH2, aHOO1, aHOO2, tau = q

        cart = jnp.array(
            [
                # X1 at origin
                [0.0, 0.0, 0.0],
                # X2 along z-axis
                [0.0, 0.0, rOO],
                # Y1 attached to X1
                [
                    rOH1 * jnp.sin(aHOO1) * jnp.cos(tau * 0.5),
                    rOH1 * jnp.sin(tau * 0.5) * jnp.sin(aHOO1),
                    rOH1 * jnp.cos(aHOO1),
                ],
                # Y2 attached to X2
                [
                    rOH2 * jnp.sin(aHOO2) * jnp.cos(tau * 0.5),
                    rOH2 * jnp.sin(-tau * 0.5) * jnp.sin(aHOO2),
                    rOO - rOH2 * jnp.cos(aHOO2),
                ],
            ],
            dtype=jnp.float64,
        )
        return cart
