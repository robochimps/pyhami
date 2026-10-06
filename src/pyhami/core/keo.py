"""Kinetic energy operator for molecules in internal coordinates.

Usage::

    from pyhami.molecules.h2s.coords import XYZCoords
    from pyhami.masses import molecular_masses, Atom
    from pyhami.core.keo import KEO
    import jax, jax.numpy as jnp

    masses = molecular_masses([Atom.S, Atom.H, Atom.H])
    keo    = KEO(XYZCoords(masses))

    q      = jnp.array([1.34, 1.34, 1.63])   # r1, r2, alpha (Å, rad)
    G      = jax.jit(keo.Gmat)(q)             # (9, 9) in cm⁻¹; vibrational block G[:3, :3]
    U      = jax.jit(keo.pseudo)(q)           # scalar in cm⁻¹

    # Batch over geometries
    G_b    = jax.jit(jax.vmap(keo.Gmat))(Q)  # (N, 9, 9)
"""
from __future__ import annotations

import numpy as np
from scipy import constants

import jax
import jax.numpy as jnp

from pyhami.core.coords import CoordinateSystem

jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------

#: Conversion factor from amu·Å² to cm⁻¹ for G-matrix elements.
G_to_invcm: float = (
    constants.value("Planck constant")
    * constants.value("Avogadro constant")
    * 1e16
    / (4.0 * np.pi**2 * constants.value("speed of light in vacuum"))
    * 1e5
)

#: Levi-Civita tensor, shape (3, 3, 3), dtype float64.
eps: jax.Array = jnp.array(
    [
        [
            [int((i - j) * (j - k) * (k - i) * 0.5) for k in range(3)]
            for j in range(3)
        ]
        for i in range(3)
    ],
    dtype=jnp.float64,
)


# ---------------------------------------------------------------------------
# KEO class
# ---------------------------------------------------------------------------

class KEO:
    """Kinetic energy operator for a molecule in internal coordinates.

    All quantities are derived via JAX autodiff of the coordinate
    mapping — no analytic per-molecule formulas required.  Works
    transparently for both plain :class:`~pyhami.core.coords.CoordinateSystem`
    instances and :class:`~pyhami.core.coords.TransformedCoordinateSystem`
    instances (optimal/trained coordinates).

    Parameters
    ----------
    coords : CoordinateSystem
        Holds the atomic masses and the internal-to-Cartesian mapping.

    Notes
    -----
    All public methods are plain Python callables suitable for wrapping
    with :func:`jax.jit` and :func:`jax.vmap` by the caller::

        G = jax.jit(keo.Gmat)(q)
        G_batch = jax.jit(jax.vmap(keo.Gmat))(Q)

    Do not JIT-compile the private ``_*`` helpers individually — they
    compose under tracing when called from ``pseudo``.
    """

    def __init__(self, coords: CoordinateSystem) -> None:
        self.coords = coords

    # ------------------------------------------------------------------
    # Private helpers — not jit-compiled so they compose under tracing
    # ------------------------------------------------------------------

    def _gmat(self, q: jax.Array) -> jax.Array:
        """Full Wilson g-matrix, shape (nq+6, nq+6)."""
        coords = self.coords
        masses = coords.masses
        nq     = q.shape[0]
        natoms = masses.shape[0]

        xyz   = coords(q)                         # (natoms, 3)
        xyz_g = jax.jacfwd(coords)(q)             # (natoms, 3, nq)

        tvib = xyz_g                              # (natoms, 3, nq)
        trot = jnp.transpose(
            jnp.dot(eps, xyz.T), (2, 0, 1)
        )                                          # (natoms, 3, 3)
        ttra = jnp.broadcast_to(
            jnp.eye(3, dtype=jnp.float64),
            (natoms, 3, 3),
        )                                          # (natoms, 3, 3)

        tvec = jnp.concatenate(
            (tvib, trot, ttra), axis=2
        )                                          # (natoms, 3, nq+6)

        masses_sq = jnp.sqrt(masses)               # (natoms,)
        tvec = tvec * masses_sq[:, None, None]
        tvec = tvec.reshape(natoms * 3, nq + 6)

        return jnp.dot(tvec.T, tvec)              # (nq+6, nq+6)

    def _Detgmat(self, q: jax.Array) -> jax.Array:
        """det(g) restricted to the vib+rot block (scalar)."""
        nq = q.shape[0]
        return jnp.linalg.det(self._gmat(q)[: nq + 3, : nq + 3])

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def gmat(self, q: jax.Array) -> jax.Array:
        """Full Wilson g-matrix, shape (nq+6, nq+6).

        Parameters
        ----------
        q : jax.Array, shape (n_dof,)

        Returns
        -------
        jax.Array, shape (n_dof+6, n_dof+6)
        """
        return self._gmat(q)

    def Gmat(self, q: jax.Array) -> jax.Array:
        """Inverse g-matrix scaled by G_to_invcm, shape (nq+6, nq+6).

        The vibrational block ``Gmat(q)[:nq, :nq]`` gives the G-matrix
        elements that enter the Watson Hamiltonian in cm⁻¹.

        Parameters
        ----------
        q : jax.Array, shape (n_dof,)

        Returns
        -------
        jax.Array, shape (n_dof+6, n_dof+6), units cm⁻¹
        """
        return jnp.linalg.inv(self._gmat(q)) * G_to_invcm

    def Detgmat(self, q: jax.Array) -> jax.Array:
        """Scalar det(g) for the vib+rot block.

        Parameters
        ----------
        q : jax.Array, shape (n_dof,)

        Returns
        -------
        jax.Array, scalar
        """
        return self._Detgmat(q)

    def pseudo(self, q: jax.Array) -> jax.Array:
        """Watson pseudo-potential U(q) in cm⁻¹.

        Parameters
        ----------
        q : jax.Array, shape (n_dof,)

        Returns
        -------
        jax.Array, scalar, units cm⁻¹
        """
        nq = q.shape[0]

        G    = self.Gmat(q)[:nq, :nq]

        dG   = jax.jacfwd(self.Gmat)(q)[:nq, :nq, :]
        dG   = jnp.transpose(dG, (0, 2, 1))

        det  = self._Detgmat(q)
        ddet = jax.grad(self._Detgmat)(q)
        hdet = jax.jacfwd(jax.jacfwd(self._Detgmat))(q)

        pseudo1 = jnp.dot(ddet, jnp.dot(G, ddet)) / (det * det)
        pseudo2 = (
            jnp.sum(jnp.diag(jnp.dot(dG, ddet))) + jnp.sum(G * hdet)
        ) / det

        return (-3.0 * pseudo1 + 4.0 * pseudo2) / 32.0


# ---------------------------------------------------------------------------
# Analytic specialisation for Jacobi coordinates
# ---------------------------------------------------------------------------

class JacobiKEO(KEO):
    """Analytic G-matrix and pseudo-potential for a triatomic in Jacobi coords.

    Overrides :meth:`Gmat` and :meth:`pseudo` with closed-form expressions
    that remain valid at linear geometries (gamma = 0, π), avoiding the
    numerical singularity of the matrix-inversion route in the base class.

    Requires a :class:`~pyhami.core.coords.CoordinateSystem` whose masses
    are ordered **[m0, m1, m2]** where

    * **m0** — the single atom (e.g. H in HCN)
    * **m1, m2** — the diatomic sub-unit (e.g. C, N in HCN)

    and whose internal coordinates are **q = (r, R, gamma)** matching the
    :class:`~pyhami.molecules.hcn.coords.JacobiCoords` convention.

    Examples
    --------
    ::

        from pyhami.molecules.hcn.coords import JacobiCoords
        from pyhami.masses import molecular_masses, Atom
        from pyhami.core.keo import JacobiKEO

        masses = molecular_masses([Atom.H, Atom.C, Atom.N])
        keo    = JacobiKEO(JacobiCoords(masses))

        q = jnp.array([1.065, 2.014, 0.0])   # linear geometry — no NaN
        G = jax.jit(keo.Gmat)(q)
    """

    def _fm(self, q: jax.Array) -> jax.Array:
        """Auxiliary scalar used in all three analytic expressions."""
        m0, m1, m2 = self.coords.masses
        r, R, _ = q
        return (
            -(m1 * m2 * r**2 * (m0 + m1 + m2) + m0 * R**2 * (m1 + m2)**2)
            / (4 * m0 * m1 * m2 * r**2 * R**2 * (m1 + m2))
        )

    def Gmat(self, q: jax.Array) -> jax.Array:
        """Analytic diagonal G-matrix, shape (3, 3), in cm⁻¹.

        Uses standard reduced-mass expressions — independent of γ and
        valid at all geometries including linear (gamma = 0, π) where
        the base-class matrix-inversion route becomes singular.

        Parameters
        ----------
        q : jax.Array, shape (3,)  — (r, R, gamma)

        Returns
        -------
        jax.Array, shape (3, 3), units cm⁻¹
        """
        r, R, _ = q
        m0, m1, m2 = self.coords.masses
        mu_r = m1 * m2 / (m1 + m2)
        mu_R = m0 * (m1 + m2) / (m0 + m1 + m2)
        diag = jnp.array([
            1.0 / mu_r,
            1.0 / mu_R,
            1.0 / (mu_r * r**2) + 1.0 / (mu_R * R**2),
        ])
        return jnp.diag(diag) * G_to_invcm

    def pseudo(self, q: jax.Array) -> jax.Array:
        """Analytic pseudo-potential U(q) in cm⁻¹.

        Derived from the identity  det(g₆ₓ₆) = C(r,R)·sin²γ  for the
        Jacobi triatomic (verified numerically).  The γ-dependent part
        has a closed-form expression; derivatives of C(r,R) are obtained
        by JAX autodiff of ``_Detgmat`` evaluated at γ = π/2 (where
        sin²γ = 1), so no matrix inversion is required.

        Derivation summary
        ------------------
        With diagonal G = diag(G_rr, G_RR, G_γγ) and det = C·sin²γ:

          pseudo1 = [G_rr(∂C/∂r)² + G_RR(∂C/∂R)²]/C²  +  4G_γγ cos²γ/sin²γ
          pseudo2 = [G_rr ∂²C/∂r² + G_RR ∂²C/∂R²]/C   +  2G_γγ cos(2γ)/sin²γ
          (the dG·d(det) cross-term vanishes for this diagonal G)

        The γ parts combine to  −4G_γγ(1+sin²γ)/sin²γ  and the full
        formula is  U = (γ_part + rR_part) / 32.

        Parameters
        ----------
        q : jax.Array, shape (3,)  — (r, R, gamma)

        Returns
        -------
        jax.Array, scalar, units cm⁻¹
        """
        r, R, gamma = q
        m0, m1, m2 = self.coords.masses
        mu_r = m1 * m2 / (m1 + m2)
        mu_R = m0 * (m1 + m2) / (m0 + m1 + m2)

        G_rr = G_to_invcm / mu_r
        G_RR = G_to_invcm / mu_R
        G_gg = G_to_invcm * (1.0 / (mu_r * r**2) + 1.0 / (mu_R * R**2))

        sg2 = jnp.sin(gamma) ** 2

        # --- closed-form γ part  [combining -3·pseudo1_γ + 4·pseudo2_γ] ----
        gamma_part = -4.0 * G_gg * (1.0 + sg2) / sg2

        # --- C(r,R) = det(g₆ₓ₆) at γ=π/2  (sin²(π/2)=1, no division) -----
        def _Cfun(rR: jax.Array) -> jax.Array:
            q_pi2 = jnp.concatenate([rR, jnp.array([jnp.pi / 2.0])])
            return self._Detgmat(q_pi2)

        rR  = jnp.stack([r, R])
        C   = _Cfun(rR)
        dC  = jax.grad(_Cfun)(rR)                  # shape (2,)
        d2C = jax.jacfwd(jax.grad(_Cfun))(rR)      # shape (2, 2)

        rR_part = (
            -3.0 * (G_rr * dC[0] ** 2 + G_RR * dC[1] ** 2) / C**2
            + 4.0 * (G_rr * d2C[0, 0] + G_RR * d2C[1, 1]) / C
        )

        return (gamma_part + rR_part) / 32.0

    def gsmall(self, q: jax.Array) -> jax.Array:
        """Analytic g-vector (first-order term), shape (3,), in cm⁻¹."""
        _, _, gamma = q
        return jnp.array([0.0, 0.0, -self._fm(q) * jnp.cos(gamma)]) * G_to_invcm
