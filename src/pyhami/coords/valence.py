"""Valence (bond-length / bond-angle / dihedral) coordinate systems.

Class names follow ``<Family><Topology>[<Variant>]`` (see
:mod:`pyhami.coords`).  In the topology label X is the central atom (or the
central pair), Y are equivalent ligands and Z is a distinct ligand.

The centre-of-mass shift is applied by
:meth:`~pyhami.core.coords.CoordinateSystem.__call__`, so each
``to_cartesian`` below only fixes the body-fixed frame.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from pyhami.core.coords import CoordinateSystem

jax.config.update("jax_enable_x64", True)

__all__ = [
    "ValenceXYZ",
    "ValenceXY2",
    "ValenceX2Y2",
    "ValenceZXY2",
    "ValenceZXY3SymTau",
    "ValenceXY3Umbrella",
]


# ---------------------------------------------------------------------------
# Triatomics
# ---------------------------------------------------------------------------

class ValenceXYZ(CoordinateSystem):
    """Valence coordinates of a triatomic X(Y)(Z) with central atom X.

    * ``q[0]`` = r1    — X–Y bond length   **[Å]**
    * ``q[1]`` = r2    — X–Z bond length   **[Å]**
    * ``q[2]`` = alpha — Y–X–Z bond angle  **[rad]** (π = linear)

    Frame: bisector.  X at the origin, the molecule in the xz plane and the
    x axis along the bisector of the Y–X–Z angle.

    Parameters
    ----------
    masses : array-like, shape (3,)
        Atomic masses in amu, ordered [X, Y, Z].
        For OCS: ``molecular_masses([Atom.C, Atom.O, Atom.S])``.

    Examples
    --------
    ::

        from pyhami.coords import ValenceXYZ
        from pyhami.masses import molecular_masses, Atom

        coords = ValenceXYZ(molecular_masses([Atom.C, Atom.O, Atom.S]))
        xyz    = coords(jnp.array([1.156, 1.562, jnp.pi]))   # linear OCS
    """

    units = ("angstrom", "angstrom", "radian")
    coordinate_names = ("r1", "r2", "alpha")
    atom_order = ("X", "Y", "Z")
    frame = "bisector"

    def to_cartesian(self, q: jax.Array) -> jax.Array:
        """q = (r1, r2, alpha) → Cartesian (3, 3)."""
        r1, r2, a = q
        xyz = jnp.array(
            [
                [0.0, 0.0, 0.0],
                [r1 * jnp.cos(a / 2), 0.0,  r1 * jnp.sin(a / 2)],
                [r2 * jnp.cos(a / 2), 0.0, -r2 * jnp.sin(a / 2)],
            ],
            dtype=jnp.float64,
        )
        return xyz

    def inverse(self, xyz: jax.Array) -> jax.Array:
        """Cartesian (3, 3) → q = (r1, r2, alpha)."""
        xA, xB, xC = xyz
        v1 = xA - xB
        v2 = xA - xC
        r1 = jnp.linalg.norm(v1)
        r2 = jnp.linalg.norm(v2)
        a  = jnp.arccos(jnp.dot(v1, v2) / (r1 * r2))
        return jnp.array([r1, r2, a])


class ValenceXY2(ValenceXYZ):
    """Valence coordinates of a symmetric triatomic XY2 (H₂O, H₂S, …).

    Same mapping and frame as :class:`ValenceXYZ`, with two equivalent
    ligands:

    * ``q[0]`` = r1    — X–Y₁ bond length   **[Å]**
    * ``q[1]`` = r2    — X–Y₂ bond length   **[Å]**
    * ``q[2]`` = alpha — Y₁–X–Y₂ bond angle **[rad]**

    Frame: bisector.

    Parameters
    ----------
    masses : array-like, shape (3,)
        Atomic masses in amu, ordered [X, Y1, Y2].
        For H₂S: ``molecular_masses([Atom.S, Atom.H, Atom.H])``.

    Examples
    --------
    ::

        from pyhami.coords import ValenceXY2
        from pyhami.masses import molecular_masses, Atom

        coords = ValenceXY2(molecular_masses([Atom.S, Atom.H, Atom.H]))
        xyz    = coords(jnp.array([1.34, 1.34, 1.61]))   # (3, 3) CoM frame
    """

    atom_order = ("X", "Y1", "Y2")


# ---------------------------------------------------------------------------
# Tetratomics
# ---------------------------------------------------------------------------

class ValenceX2Y2(CoordinateSystem):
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

        from pyhami.coords import ValenceX2Y2
        from pyhami.masses import molecular_masses, Atom

        coords = ValenceX2Y2(molecular_masses([Atom.O, Atom.O, Atom.H, Atom.H]))
        q = jnp.array([1.45578, 0.96253, 0.96253,
                       101.082 * jnp.pi / 180,
                       101.082 * jnp.pi / 180,
                       120.0   * jnp.pi / 180])
        xyz = coords(q)   # (4, 3) CoM frame
    """

    units = ("angstrom", "angstrom", "angstrom", "radian", "radian", "radian")
    coordinate_names = ("r0", "r1", "r2", "alpha1", "alpha2", "tau")
    atom_order = ("X1", "X2", "Y1", "Y2")
    frame = "xx-bond"

    def to_cartesian(self, q: jax.Array) -> jax.Array:
        """q = (r0, r1, r2, alpha1, alpha2, tau) → Cartesian (4, 3)."""
        rOO, rOH1, rOH2, aHOO1, aHOO2, tau = q

        xyz = jnp.array(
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
        return xyz


class ValenceZXY2(CoordinateSystem):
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

        from pyhami.coords import ValenceZXY2
        from pyhami.masses import molecular_masses, Atom
        from pyhami.core.keo import KEO

        keo = KEO(ValenceZXY2(molecular_masses([Atom.C, Atom.O, Atom.H, Atom.H])))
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
        return xyz


# ---------------------------------------------------------------------------
# Pentatomics
# ---------------------------------------------------------------------------

class ValenceZXY3SymTau(CoordinateSystem):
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
        xyz = jnp.array(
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

        return xyz


# ---------------------------------------------------------------------------
# Pyramidal XY3
# ---------------------------------------------------------------------------

class ValenceXY3Umbrella(CoordinateSystem):
    """Valence coordinates of a pyramidal XY3 molecule (NH₃, …) with an umbrella coordinate.

    These are the coordinates of the MORBID-type XY3 potentials in TROVE.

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

        from pyhami.coords import ValenceXY3Umbrella
        from pyhami.masses import molecular_masses, Atom
        from pyhami.core.keo import KEO

        keo = KEO(ValenceXY3Umbrella(molecular_masses([Atom.N, Atom.H, Atom.H, Atom.H])))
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
