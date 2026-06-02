"""Jacobi coordinate system for HCN (and other linear/bent XYZ triatomics).

Internal coordinates: q = (r, R, gamma)
  - r     : C–N bond length (diatomic sub-unit) in Å
  - R     : distance from the C–N centre-of-mass to H in Å
  - gamma : angle between the CN bond vector and the H–CoM(CN) vector
            in radians (0 = linear HCN, pi = linear NCH)

Atom ordering assumed throughout: [H, C, N], i.e. masses[0]=H,
masses[1]=C, masses[2]=N.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from pyhami.core.coords import CoordinateSystem

jax.config.update("jax_enable_x64", True)


class JacobiCoords(CoordinateSystem):
    """Jacobi internal ↔ Cartesian for an XYZ triatomic molecule.

    The diatomic sub-unit (YZ, here CN) is placed along the z-axis with
    Z at the origin; X (here H) is positioned relative to the YZ
    centre-of-mass.  The CoM correction is applied using ``self.masses``.

    Canonical unit convention (Å, Å, rad):

    * ``q[0]`` = r   — YZ bond length                 **[Å]**
    * ``q[1]`` = R   — X-to-YZ-CoM distance           **[Å]**
    * ``q[2]`` = γ   — angle between r and R vectors  **[rad]**
      (γ = 0 → linear XYZ, γ = π → linear ZYX)

    Parameters
    ----------
    masses : array-like, shape (3,)
        Atomic masses in amu, ordered [X, Y, Z] = [H, C, N].

    Examples
    --------
    ::

        from pyhami.molecules.hcn.coords import JacobiCoords
        from pyhami.masses import molecular_masses, Atom
        from pyhami.core.keo import KEO
        import jax, jax.numpy as jnp

        masses = molecular_masses([Atom.H, Atom.C, Atom.N])
        keo    = KEO(JacobiCoords(masses))

        q = jnp.array([1.065, 2.014, 0.0])   # r, R, gamma (Å, Å, rad)
        G = jax.jit(keo.Gmat)(q)              # (9, 9) in cm⁻¹
    """

    units = ("angstrom", "angstrom", "radian")

    def to_cartesian(self, q: jax.Array) -> jax.Array:
        """q = (r, R, gamma) → Cartesian (3, 3) in CoM frame.

        Layout: row 0 = H, row 1 = C, row 2 = N.
        """
        r, R, gamma = q
        m_H, m_C, m_N = self.masses

        # CN centre-of-mass z-coordinate (N at origin, C at z=r)
        z_com_CN = m_C * r / (m_C + m_N)

        xyz = jnp.array(
            [
                # H: at distance R from CN CoM, at angle gamma from z-axis
                [R * jnp.sin(gamma), 0.0, z_com_CN + R * jnp.cos(gamma)],
                # C: along z-axis at z = r
                [0.0, 0.0, r],
                # N: at origin
                [0.0, 0.0, 0.0],
            ],
            dtype=jnp.float64,
        )
        com = jnp.dot(self.masses, xyz) / jnp.sum(self.masses)
        return xyz - com[None, :]

    def inverse(self, xyz: jax.Array) -> jax.Array:
        """Cartesian (3, 3) → q = (r, R, gamma).

        Parameters
        ----------
        xyz : jax.Array, shape (3, 3)
            Rows ordered [H, C, N].
        """
        xH, xC, xN = xyz
        m_H, m_C, m_N = self.masses

        com_CN = (m_C * xC + m_N * xN) / (m_C + m_N)
        v_r    = xC - xN          # CN bond vector
        v_R    = xH - com_CN      # H-to-CoM(CN) vector

        r     = jnp.linalg.norm(v_r)
        R     = jnp.linalg.norm(v_R)
        gamma = jnp.arccos(jnp.dot(v_r, v_R) / (r * R))

        return jnp.array([r, R, gamma])
