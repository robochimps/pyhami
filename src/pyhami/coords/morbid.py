"""MORBID-style coordinate systems."""
from __future__ import annotations

import jax
import jax.numpy as jnp

from pyhami.core.coords import CoordinateSystem

jax.config.update("jax_enable_x64", True)

__all__ = ["MorbidXY3"]


class MorbidXY3(CoordinateSystem):
    """MORBID-style coordinates of a pyramidal XY3 molecule (NH₃, …).

    * ``q[0]`` = r1  — X–Y₁ bond length                   **[Å]**
    * ``q[1]`` = r2  — X–Y₂ bond length                   **[Å]**
    * ``q[2]`` = r3  — X–Y₃ bond length                   **[Å]**
    * ``q[3]`` = s4  — symmetry-adapted bend (component a) **[rad]**
    * ``q[4]`` = s5  — symmetry-adapted bend (component b) **[rad]**
    * ``q[5]`` = tau — umbrella coordinate                **[rad]** (0 → planar)

    The Y atoms are placed with the umbrella angle rho = tau + π/2 between
    each X–Y bond and the z axis, and the bending displacements s4, s5.

    Frame: X at the origin, z along the C₃ axis, Y₁ in the xz plane.

    Parameters
    ----------
    masses : array-like, shape (4,)
        Atomic masses in amu, ordered [X, Y1, Y2, Y3].
        For NH₃: ``molecular_masses([Atom.N, Atom.H, Atom.H, Atom.H])``.

    Examples
    --------
    ::

        from pyhami.coords import MorbidXY3
        from pyhami.masses import molecular_masses, Atom
        from pyhami.core.keo import KEO

        keo = KEO(MorbidXY3(molecular_masses([Atom.N, Atom.H, Atom.H, Atom.H])))
        q = jnp.array([1.012, 1.012, 1.012, 0.0, 0.0, 0.0])
        G = jax.jit(keo.Gmat)(q)   # (12, 12) in cm⁻¹
    """

    units = ("angstrom", "angstrom", "angstrom", "radian", "radian", "radian")
    coordinate_names = ("r1", "r2", "r3", "s4", "s5", "tau")
    atom_order = ("X", "Y1", "Y2", "Y3")
    frame = "c3-axis"

    def to_cartesian(self, q: jax.Array) -> jax.Array:
        """q = (r1, r2, r3, s4, s5, tau) → Cartesian (4, 3), rows [X, Y1, Y2, Y3]."""
        r1, r2, r3, s4, s5, tau = q
        rho = tau + jnp.pi / 2

        beta2 = -1.0 / jnp.sqrt(6) * s4 + 1.0 / jnp.sqrt(2) * s5 + 2.0 * jnp.pi / 3
        beta3 = -1.0 / jnp.sqrt(6) * s4 - 1.0 / jnp.sqrt(2) * s5 + 2.0 * jnp.pi / 3

        sin_rho = jnp.sin(rho)
        cos_rho = jnp.cos(rho)

        xyz = jnp.array(
            [
                [0.0,                            0.0,                             0.0        ],  # X
                [r1 * sin_rho,                   0.0,                             r1 * cos_rho],  # Y1
                [r2 * sin_rho * jnp.cos(beta3),  r2 * sin_rho * jnp.sin(beta3),  r2 * cos_rho],  # Y2
                [r3 * sin_rho * jnp.cos(beta2), -r3 * sin_rho * jnp.sin(beta2),  r3 * cos_rho],  # Y3
            ],
            dtype=jnp.float64,
        )
        return xyz
