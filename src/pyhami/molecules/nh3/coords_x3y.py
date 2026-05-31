"""Deprecated — use ``pyhami.molecules.nh3.coords`` instead.

This module is kept for backward compatibility only.  Import from the
canonical location::

    from pyhami.molecules.nh3.coords import X3YCoords
"""
import warnings

warnings.warn(
    "pyhami.molecules.nh3.coords_x3y is deprecated. "
    "Use 'from pyhami.molecules.nh3.coords import X3YCoords' instead.",
    DeprecationWarning,
    stacklevel=2,
)

# Re-export for backward compatibility
from pyhami.molecules.nh3.coords import X3YCoords  # noqa: F401, E402


class X3YCoords(CoordinateSystem):
    """MORBID-style internal coordinates for X₃Y molecules (e.g. NH₃).

    The central Y atom is placed at the origin before centre-of-mass
    subtraction.  The three X atoms are positioned using the umbrella
    coordinate rho = tau + π/2 and the symmetry-adapted bending
    displacements s4, s5.

    Canonical unit convention:

    * ``q[0]`` = r1  — X₁–Y bond length      **[Å]**
    * ``q[1]`` = r2  — X₂–Y bond length      **[Å]**
    * ``q[2]`` = r3  — X₃–Y bond length      **[Å]**
    * ``q[3]`` = s4  — symmetric bend        **[rad]**
    * ``q[4]`` = s5  — asymmetric bend       **[rad]**
    * ``q[5]`` = tau — umbrella coordinate   **[rad]** (0 → planar)

    Parameters
    ----------
    masses : array-like, shape (4,)
        Atomic masses in amu, ordered [Y, X₁, X₂, X₃].
        For NH₃: ``molecular_masses([Atom.N, Atom.H, Atom.H, Atom.H])``.

    Examples
    --------
    ::

        from pyhami.molecules.nh3.coords_x3y import X3YCoords
        from pyhami.masses import molecular_masses, Atom
        from pyhami.core.keo import KEO
        import jax, jax.numpy as jnp

        masses = molecular_masses([Atom.N, Atom.H, Atom.H, Atom.H])
        keo    = KEO(X3YCoords(masses))

        q = jnp.array([1.012, 1.012, 1.012, 0.0, 0.0, 0.0])
        G = jax.jit(keo.Gmat)(q)   # (12, 12) G-matrix in cm⁻¹
    """

    units = ("angstrom", "angstrom", "angstrom", "radian", "radian", "radian")

    def to_cartesian(self, q: jax.Array) -> jax.Array:
        """q = (r1, r2, r3, s4, s5, tau) → Cartesian (4, 3) in CoM frame.

        Layout: row 0 = Y (central atom), rows 1–3 = X₁, X₂, X₃.
        """
        r1, r2, r3, s4, s5, tau = q
        rho = tau + jnp.pi / 2

        beta2 = -1.0 / jnp.sqrt(6) * s4 + 1.0 / jnp.sqrt(2) * s5 + 2.0 * jnp.pi / 3
        beta3 = -1.0 / jnp.sqrt(6) * s4 - 1.0 / jnp.sqrt(2) * s5 + 2.0 * jnp.pi / 3

        sin_rho = jnp.sin(rho)
        cos_rho = jnp.cos(rho)

        xyz = jnp.array(
            [
                [0.0,                            0.0,                             0.0        ],  # Y (e.g. N)
                [r1 * sin_rho,                   0.0,                             r1 * cos_rho],  # X1
                [r2 * sin_rho * jnp.cos(beta3),  r2 * sin_rho * jnp.sin(beta3),  r2 * cos_rho],  # X2
                [r3 * sin_rho * jnp.cos(beta2), -r3 * sin_rho * jnp.sin(beta2),  r3 * cos_rho],  # X3
            ],
            dtype=jnp.float64,
        )
        com = jnp.dot(self.masses, xyz) / jnp.sum(self.masses)
        return xyz - com[None, :]
