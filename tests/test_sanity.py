"""Sanity checks for pyhami — pure-Python/JAX tests, no compiled Fortran needed.

These run in CI on every push and pull request (see .github/workflows/test.yml).
They cover:

  1. Imports          — all public classes can be imported
  2. H2S PES          — Tyuterev energy is finite, gradient has correct shape
  3. HCN PES          — Harris energy is finite, gradient has correct shape
  4. H2S KEO          — G-matrix is finite, square, and symmetric
  5. HCN KEO          — G-matrix is finite, square, and symmetric
  6. Linear transform — H2SLinearTransformation forward/inverse round-trip
  7. TransformedPES   — Tyuterev(TransformedCoordinateSystem) is consistent
  8. JAX transforms   — jax.vmap and jax.jit work through each PES

Fortran-backed classes (TyuterevFortran, HarrisFortran, Polyansky) are skipped
here because they require compiled shared libraries that are not present in a
plain checkout.  They are validated separately in the wheel build CI.

Run locally from the repo root::

    PYTHONPATH=src pytest tests/test_sanity.py -v
"""
from __future__ import annotations

import pytest
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_finite(x) -> bool:
    return bool(jnp.all(jnp.isfinite(jnp.asarray(x))))


# ---------------------------------------------------------------------------
# 1. Imports
# ---------------------------------------------------------------------------

class TestImports:
    def test_masses(self):
        from pyhami.masses import molecular_masses, Atom
        assert molecular_masses([Atom.H, Atom.C, Atom.N]).shape == (3,)

    def test_h2s_coords(self):
        from pyhami.molecules.h2s.coords import XYZCoords, H2SLinearTransformation

    def test_hcn_coords(self):
        from pyhami.molecules.hcn.coords import JacobiCoords

    def test_h2s_pes(self):
        from pyhami.molecules.h2s.pes import Tyuterev

    def test_hcn_pes(self):
        from pyhami.molecules.hcn.pes import Harris

    def test_core_keo(self):
        from pyhami.core.keo import KEO, JacobiKEO

    def test_core_coords(self):
        from pyhami.core.coords import (
            CoordinateSystem, CoordinateTransformation,
            TransformedCoordinateSystem, LinearTransformation,
        )

    def test_core_pes(self):
        from pyhami.core.pes import PES


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def h2s_setup():
    from pyhami.masses import molecular_masses, Atom
    from pyhami.molecules.h2s.coords import XYZCoords
    from pyhami.molecules.h2s.pes import Tyuterev
    from pyhami.core.keo import KEO

    masses = molecular_masses([Atom.S, Atom.H, Atom.H])
    coords = XYZCoords(masses)
    pes    = Tyuterev(coords)
    keo    = KEO(coords)
    # Equilibrium geometry: r1, r2 in Å; alpha in rad
    q_eq   = jnp.array([1.3358387, 1.3358387, 92.2705139 * np.pi / 180.0])
    return coords, pes, keo, q_eq


@pytest.fixture(scope="module")
def hcn_setup():
    from pyhami.masses import molecular_masses, Atom
    from pyhami.molecules.hcn.coords import JacobiCoords
    from pyhami.molecules.hcn.pes import Harris
    from pyhami.core.keo import JacobiKEO

    masses = molecular_masses([Atom.H, Atom.C, Atom.N])
    coords = JacobiCoords(masses)
    pes    = Harris(coords)
    keo    = JacobiKEO(coords)
    # Equilibrium geometry: r_CN, R in Å; gamma in rad
    q_eq   = jnp.array([1.1528126369336424, 1.685694126670699, np.pi / 2])
    return coords, pes, keo, q_eq


# ---------------------------------------------------------------------------
# 2. H2S PES
# ---------------------------------------------------------------------------

class TestH2SPES:
    def test_energy_finite(self, h2s_setup):
        _, pes, _, q_eq = h2s_setup
        energy = pes(q_eq)
        assert _is_finite(energy), f"Energy is not finite: {energy}"

    def test_energy_near_equilibrium(self, h2s_setup):
        """Energy at equilibrium is close to zero (minimum of the surface)."""
        _, pes, _, q_eq = h2s_setup
        energy = float(pes(q_eq))
        assert abs(energy) < 100.0, f"Energy at equilibrium unexpectedly large: {energy:.2f} cm⁻¹"

    def test_gradient_shape_and_finite(self, h2s_setup):
        _, pes, _, q_eq = h2s_setup
        grad = jax.grad(pes)(q_eq)
        assert grad.shape == (3,), f"Unexpected gradient shape: {grad.shape}"
        assert _is_finite(grad), f"Gradient contains non-finite values: {grad}"

    def test_gradient_near_zero_at_equilibrium(self, h2s_setup):
        """Gradient norm should be small at the PES minimum."""
        _, pes, _, q_eq = h2s_setup
        grad = jax.grad(pes)(q_eq)
        norm = float(jnp.linalg.norm(grad))
        assert norm < 10.0, f"|∇V| at equilibrium too large: {norm:.3e}"

    def test_vmap(self, h2s_setup):
        _, pes, _, q_eq = h2s_setup
        q_batch = jnp.stack([q_eq, q_eq * 1.01, q_eq * 0.99])
        energies = jax.jit(jax.vmap(pes))(q_batch)
        assert energies.shape == (3,)
        assert _is_finite(energies)

    def test_jit(self, h2s_setup):
        _, pes, _, q_eq = h2s_setup
        energy = jax.jit(pes)(q_eq)
        assert _is_finite(energy)


# ---------------------------------------------------------------------------
# 3. HCN PES
# ---------------------------------------------------------------------------

class TestHCNPES:
    def test_energy_finite(self, hcn_setup):
        _, pes, _, q_eq = hcn_setup
        energy = pes(q_eq)
        assert _is_finite(energy), f"Energy is not finite: {energy}"

    def test_energy_near_equilibrium(self, hcn_setup):
        _, pes, _, q_eq = hcn_setup
        energy = float(pes(q_eq))
        assert abs(energy) < 100.0, f"Energy at equilibrium unexpectedly large: {energy:.2f} cm⁻¹"

    def test_gradient_shape_and_finite(self, hcn_setup):
        _, pes, _, q_eq = hcn_setup
        grad = jax.grad(pes)(q_eq)
        assert grad.shape == (3,), f"Unexpected gradient shape: {grad.shape}"
        assert _is_finite(grad), f"Gradient contains non-finite values: {grad}"

    def test_vmap(self, hcn_setup):
        _, pes, _, q_eq = hcn_setup
        q_batch = jnp.stack([q_eq, q_eq * 1.01, q_eq * 0.99])
        energies = jax.jit(jax.vmap(pes))(q_batch)
        assert energies.shape == (3,)
        assert _is_finite(energies)

    def test_jit(self, hcn_setup):
        _, pes, _, q_eq = hcn_setup
        energy = jax.jit(pes)(q_eq)
        assert _is_finite(energy)


# ---------------------------------------------------------------------------
# 4. H2S KEO
# ---------------------------------------------------------------------------

class TestH2SKEO:
    def test_gmat_shape(self, h2s_setup):
        _, _, keo, q_eq = h2s_setup
        G = keo.Gmat(q_eq)
        assert G.shape == (3, 3), f"Unexpected G-matrix shape: {G.shape}"

    def test_gmat_finite(self, h2s_setup):
        _, _, keo, q_eq = h2s_setup
        G = keo.Gmat(q_eq)
        assert _is_finite(G), "G-matrix contains non-finite values"

    def test_gmat_symmetric(self, h2s_setup):
        _, _, keo, q_eq = h2s_setup
        G = keo.Gmat(q_eq)
        assert jnp.allclose(G, G.T, atol=1e-12), "G-matrix is not symmetric"

    def test_pseudo_finite(self, h2s_setup):
        _, _, keo, q_eq = h2s_setup
        U = keo.pseudo(q_eq)
        assert _is_finite(U), f"Pseudo-potential is not finite: {U}"

    def test_vmap(self, h2s_setup):
        _, _, keo, q_eq = h2s_setup
        q_batch = jnp.stack([q_eq, q_eq * 1.01, q_eq * 0.99])
        G_batch = jax.jit(jax.vmap(keo.Gmat))(q_batch)
        assert G_batch.shape == (3, 3, 3)
        assert _is_finite(G_batch)


# ---------------------------------------------------------------------------
# 5. HCN KEO
# ---------------------------------------------------------------------------

class TestHCNKEO:
    def test_gmat_shape(self, hcn_setup):
        _, _, keo, q_eq = hcn_setup
        G = keo.Gmat(q_eq)
        assert G.shape == (3, 3), f"Unexpected G-matrix shape: {G.shape}"

    def test_gmat_finite(self, hcn_setup):
        _, _, keo, q_eq = hcn_setup
        G = keo.Gmat(q_eq)
        assert _is_finite(G), "G-matrix contains non-finite values"

    def test_gmat_symmetric(self, hcn_setup):
        _, _, keo, q_eq = hcn_setup
        G = keo.Gmat(q_eq)
        assert jnp.allclose(G, G.T, atol=1e-12), "G-matrix is not symmetric"

    def test_pseudo_finite(self, hcn_setup):
        _, _, keo, q_eq = hcn_setup
        U = keo.pseudo(q_eq)
        assert _is_finite(U), f"Pseudo-potential is not finite: {U}"


# ---------------------------------------------------------------------------
# 6. H2S linear coordinate transformation
# ---------------------------------------------------------------------------

class TestH2SLinearTransformation:
    def test_roundtrip(self):
        from pyhami.molecules.h2s.coords import H2SLinearTransformation
        transf = H2SLinearTransformation()
        q_phys = jnp.array([1.40, 1.32, 1.58])
        q_back = transf.inverse(transf.forward(q_phys))
        assert jnp.allclose(q_back, q_phys, atol=1e-14), (
            f"Round-trip failed: max |Δq| = {float(jnp.abs(q_back - q_phys).max()):.3e}"
        )

    def test_equilibrium_maps_to_zero(self):
        from pyhami.molecules.h2s.coords import H2SLinearTransformation
        transf = H2SLinearTransformation()
        q_zero = transf.forward(transf._b)
        assert jnp.allclose(q_zero, jnp.zeros(3), atol=1e-14), (
            f"Equilibrium not mapped to zero: {np.array(q_zero)}"
        )

    def test_forward_finite(self):
        from pyhami.molecules.h2s.coords import H2SLinearTransformation
        transf = H2SLinearTransformation()
        q_tilde = transf.forward(jnp.array([1.34, 1.34, 1.61]))
        assert _is_finite(q_tilde)


# ---------------------------------------------------------------------------
# 7. TransformedPES consistency
# ---------------------------------------------------------------------------

class TestTransformedPES:
    def test_construction_accepted(self):
        """Tyuterev accepts a TransformedCoordinateSystem without error."""
        from pyhami.masses import molecular_masses, Atom
        from pyhami.molecules.h2s.coords import XYZCoords, H2SLinearTransformation
        from pyhami.molecules.h2s.pes import Tyuterev
        from pyhami.core.coords import TransformedCoordinateSystem

        masses = molecular_masses([Atom.S, Atom.H, Atom.H])
        base   = XYZCoords(masses)
        transf = H2SLinearTransformation()
        tcoords = TransformedCoordinateSystem(base, transf)
        pes = Tyuterev(tcoords)   # must not raise

    def test_construction_rejects_wrong_base(self):
        """Tyuterev rejects a TransformedCoordinateSystem wrapping the wrong base."""
        from pyhami.masses import molecular_masses, Atom
        from pyhami.molecules.h2s.coords import H2SLinearTransformation
        from pyhami.molecules.h2s.pes import Tyuterev
        from pyhami.molecules.hcn.coords import JacobiCoords
        from pyhami.core.coords import TransformedCoordinateSystem

        wrong_base = JacobiCoords(molecular_masses([Atom.H, Atom.C, Atom.N]))
        transf     = H2SLinearTransformation()
        with pytest.raises(TypeError):
            Tyuterev(TransformedCoordinateSystem(wrong_base, transf))

    def test_energy_consistency(self):
        """pes_transf(q̃) == pes_phys(transf.inverse(q̃)) to machine precision."""
        from pyhami.masses import molecular_masses, Atom
        from pyhami.molecules.h2s.coords import XYZCoords, H2SLinearTransformation
        from pyhami.molecules.h2s.pes import Tyuterev
        from pyhami.core.coords import TransformedCoordinateSystem

        masses      = molecular_masses([Atom.S, Atom.H, Atom.H])
        base        = XYZCoords(masses)
        transf      = H2SLinearTransformation()
        tcoords     = TransformedCoordinateSystem(base, transf)
        pes_phys    = Tyuterev(base)
        pes_transf  = Tyuterev(tcoords)

        # small grid of 5 points around the equilibrium in q̃ space
        q_tilde_batch = jnp.linspace(-0.2, 0.2, 5)[:, None] * jnp.ones((5, 3))
        q_phys_batch  = jax.vmap(transf.inverse)(q_tilde_batch)

        V_transf = jax.jit(jax.vmap(pes_transf))(q_tilde_batch)
        V_phys   = jax.jit(jax.vmap(pes_phys))(q_phys_batch)

        assert jnp.allclose(V_transf, V_phys, atol=1e-10), (
            f"PES mismatch: max |ΔV| = {float(jnp.abs(V_transf - V_phys).max()):.3e} cm⁻¹"
        )


# ---------------------------------------------------------------------------
# 8. JAX compatibility: hessian and higher-order transforms
# ---------------------------------------------------------------------------

class TestJAXCompatibility:
    def test_h2s_hessian_positive_diagonal(self, h2s_setup):
        """Diagonal of the Hessian at the minimum should be positive."""
        _, pes, _, q_eq = h2s_setup
        hess = jax.hessian(pes)(q_eq)
        diag = jnp.diag(hess)
        assert jnp.all(diag > 0), f"Hessian diagonal not positive: {np.array(diag)}"

    def test_hcn_hessian_positive_diagonal(self, hcn_setup):
        _, pes, _, q_eq = hcn_setup
        hess = jax.hessian(pes)(q_eq)
        diag = jnp.diag(hess)
        assert jnp.all(diag > 0), f"Hessian diagonal not positive: {np.array(diag)}"

    def test_h2s_grad_of_grad(self, h2s_setup):
        """Second-order autodiff works through the H2S PES."""
        _, pes, _, q_eq = h2s_setup
        grad_norm = lambda q: jnp.linalg.norm(jax.grad(pes)(q))
        g2 = jax.grad(grad_norm)(q_eq)
        assert _is_finite(g2)
