import jax.numpy as jnp

from pyhami.core.coords import CoordinateSystem


class RAlphaSymTau(CoordinateSystem):
    """Valence internal coordinates for CH3F-type molecule:
    1. r0
    2. r1
    3. r2
    4. r3
    5. alpha1
    6. alpha2
    7. alpha3
    8. stau1 = (2 tau1 - tau2 - tau3) / sqrt(6)
    9. stau2 = (tau2 - tau3) / sqrt(2)

    Here,
    - r0, r1, r2, r3 - CF, CH1, CH2, CH3 bond stretches,
    - alpha1, alpha2, alpha3 - H1CF, H2CF, H3CF angle bends,
    - tau1, tau2, tau3 - H2CH3, H1CH3, H2CH3 angle bends projected on a plane perpendicular to CF.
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

    def to_cartesian(self, q):
        """Internal coords q → Cartesian (natoms, 3) in CoM frame [Å]."""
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

        com = jnp.dot(self.masses, xyz) / jnp.sum(self.masses)
        return xyz - com[None, :]
