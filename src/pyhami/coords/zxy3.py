"""Pentatomic molecules with three equivalent atoms and two distinct ones (topology ZXY3: CH₃F, …).

The centre-of-mass shift is applied by
:meth:`~pyhami.core.coords.CoordinateSystem.__call__`, so each
``to_cartesian`` below only fixes the body-fixed frame.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from pyhami.core.coords import CoordinateSystem

jax.config.update("jax_enable_x64", True)

__all__ = ["ZXY3", "ValenceSymTau"]


class ZXY3(CoordinateSystem):
    """Topology base for ZXY3: five atoms, the three Y equivalent, X and Z distinct.

    Molecules in pyhami using this topology:

    * CH₃F — :class:`ValenceSymTau` (:mod:`pyhami.molecules.ch3f`)

    Fixes only ``natoms``; each family subclasses it and sets the
    coordinates, ``atom_order`` and ``frame``.  Not instantiable on its own.
    """

    natoms = 5


class ValenceSymTau(ZXY3):
    """Valence coordinates of a ZXY3 molecule (CH₃F, …) with symmetrized dihedrals.

    * ``q[0]``–``q[3]`` = r0, r1, r2, r3 — X–Z and X–Y₁, X–Y₂, X–Y₃ bond lengths **[Å]**
    * ``q[4]``–``q[6]`` = alpha1, alpha2, alpha3 — Y_i–X–Z angles              **[rad]**
    * ``q[7]`` = stau1 = (2 τ₁ − τ₂ − τ₃)/√6                                  **[rad]**
    * ``q[8]`` = stau2 = (τ₂ − τ₃)/√2                                          **[rad]**

    where τ₁, τ₂, τ₃ are the Y₂XY₃, Y₁XY₃ and Y₁XY₂ angles projected on the
    plane perpendicular to the X–Z bond (see
    ``pyhami/molecules/ch3f/coords/etc/r_alpha_symtau_coo.png``).

    Frame: X at the origin, Z on the +z axis, Y₁ in the xz plane.

    Parameters
    ----------
    masses : array-like, shape (5,)
        Atomic masses in amu, ordered [X, Z, Y1, Y2, Y3].
        For CH₃F: ``molecular_masses([Atom.C, Atom.F, Atom.H, Atom.H, Atom.H])``.
    """

    units = (
        "angstrom",
        "angstrom",
        "angstrom",
        "angstrom",
        "radian",
        "radian",
        "radian",
        "radian",
        "radian",
    )
    coordinate_names = (
        "r0", "r1", "r2", "r3", "alpha1", "alpha2", "alpha3", "stau1", "stau2",
    )
    atom_order = ("X", "Z", "Y1", "Y2", "Y3")
    frame = "xz-bond"

    def to_cartesian(self, q):
        """q = (r0, …, stau2) → Cartesian (5, 3) [Å]."""
        r0, r1, r2, r3, beta1, beta2, beta3, stau1, stau2 = q
        dbeta1 = jnp.pi - beta1
        dbeta2 = jnp.pi - beta2
        dbeta3 = jnp.pi - beta3
        tau1 = jnp.sqrt(6) / 3 * stau1 + 2 * jnp.pi / 3
        tau2 = -1 / jnp.sqrt(6) * stau1 + 1 / jnp.sqrt(2) * stau2 + 2 * jnp.pi / 3
        tau3 = -1 / jnp.sqrt(6) * stau1 - 1 / jnp.sqrt(2) * stau2 + 2 * jnp.pi / 3
        cart = jnp.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, r0],
                [r1 * jnp.sin(dbeta1), 0.0, -r1 * jnp.cos(dbeta1)],
                [
                    r2 * jnp.sin(dbeta2) * jnp.cos(tau3),
                    r2 * jnp.sin(dbeta2) * jnp.sin(tau3),
                    -r2 * jnp.cos(dbeta2),
                ],
                [
                    r3 * jnp.sin(dbeta3) * jnp.cos(tau2),
                    -r3 * jnp.sin(dbeta3) * jnp.sin(tau2),
                    -r3 * jnp.cos(dbeta3),
                ],
            ]
        )

        return cart
