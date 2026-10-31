"""Cartesian coordinate system for surfaces defined directly in Cartesians."""
from __future__ import annotations

import jax
import jax.numpy as jnp

from pyhami.core.coords import CoordinateSystem

jax.config.update("jax_enable_x64", True)

__all__ = ["Cartesian"]


class Cartesian(CoordinateSystem):
    """Cartesian coordinates of N atoms (HCOOH, …).

    ``q`` holds the 3N Cartesian coordinates, atom by atom,
    ``(x1, y1, z1, x2, …)`` in Å.  An (N, 3) array is accepted as well.

    Frame: that of the input coordinates.

    Parameters
    ----------
    masses : array-like, shape (N,)
        Atomic masses in amu, in the order of the atoms in ``q``.
        For HCOOH: ``molecular_masses([Atom.C, Atom.H, Atom.O, Atom.O, Atom.H])``.
    """

    frame = "input"

    def __init__(self, masses) -> None:
        super().__init__(masses)
        natoms = self.masses.shape[0]
        self.units = ("angstrom",) * (3 * natoms)
        self.coordinate_names = tuple(
            f"{c}{i}" for i in range(1, natoms + 1) for c in "xyz"
        )

    def to_cartesian(self, q: jax.Array) -> jax.Array:
        """q (3N,) or (N, 3) → Cartesian (N, 3)."""
        return jnp.reshape(q, (-1, 3))

    def inverse(self, xyz: jax.Array) -> jax.Array:
        """Cartesian (N, 3) → q (3N,)."""
        return jnp.reshape(xyz, (-1,))
