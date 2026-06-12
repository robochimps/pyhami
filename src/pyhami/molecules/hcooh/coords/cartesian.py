import jax.numpy as jnp

from pyhami.core.coords import CoordinateSystem


class Cartesian(CoordinateSystem):
    """Cartesian coordinates for formic acid (HCOOH) molecule"""

    units = ("angstrom",) * 15

    def to_cartesian(self, q):
        xyz = q
        com = jnp.dot(self.masses, xyz) / jnp.sum(self.masses)
        return xyz - com[None, :]
