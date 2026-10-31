"""Jacobi coordinate systems."""
from __future__ import annotations

import jax
import jax.numpy as jnp

from pyhami.core.coords import CoordinateSystem

jax.config.update("jax_enable_x64", True)

__all__ = ["JacobiXYZ"]


class JacobiXYZ(CoordinateSystem):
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

        from pyhami.coords import JacobiXYZ
        from pyhami.masses import molecular_masses, Atom
        from pyhami.core.keo import KEO

        keo = KEO(JacobiXYZ(molecular_masses([Atom.H, Atom.C, Atom.N])))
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

        xyz = jnp.array(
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
        return xyz

    def inverse(self, xyz: jax.Array) -> jax.Array:
        """Cartesian (3, 3), rows [X, Y, Z] → q = (r, R, gamma)."""
        xX, xY, xZ = xyz
        m_X, m_Y, m_Z = self.masses

        com_YZ = (m_Y * xY + m_Z * xZ) / (m_Y + m_Z)
        v_r    = xY - xZ          # YZ bond vector
        v_R    = xX - com_YZ      # X-to-CoM(YZ) vector

        r     = jnp.linalg.norm(v_r)
        R     = jnp.linalg.norm(v_R)
        gamma = jnp.arccos(jnp.dot(v_r, v_R) / (r * R))

        return jnp.array([r, R, gamma])
