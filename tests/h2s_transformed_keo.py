"""Tests: H₂S KEO and PES in dimensionless transformed coordinates.

Validates the full Option-A1 workflow where a PES constructed with a
:class:`~pyhami.core.coords.TransformedCoordinateSystem` transparently
applies the inverse transform before every evaluation.

Run from the repo root::

    PYTHONPATH=. python tests/h2s_transformed_keo.py
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial.hermite import hermgauss

from pyhami.masses import molecular_masses, Atom
from pyhami.molecules.h2s.coords import XYZCoords, H2SLinearTransformation
from pyhami.molecules.h2s.pes import Tyuterev
from pyhami.core.keo import KEO
from pyhami.core.coords import TransformedCoordinateSystem

jax.config.update("jax_enable_x64", True)

masses      = molecular_masses([Atom.S, Atom.H, Atom.H])
base_coords = XYZCoords(masses)


def test_linear_transform_roundtrip():
    """H2SLinearTransformation forward/inverse are exact inverses."""
    transf  = H2SLinearTransformation()
    q_phys  = jnp.array([1.40, 1.32, 1.58])
    q_tilde = transf.forward(q_phys)
    q_back  = transf.inverse(q_tilde)
    assert jnp.allclose(q_back, q_phys, atol=1e-14), (
        f"Round-trip failed: max |Δq| = {float(jnp.abs(q_back - q_phys).max()):.3e}"
    )
    # equilibrium maps to zero
    data   = np.load(H2SLinearTransformation.__module__.replace(".", "/").replace(
        "pyhami/molecules/h2s/coords/linear", "pyhami/molecules/h2s/params/linear_transf.npz"
    ), allow_pickle=False) if False else None  # path resolved below
    q_eq   = transf._b
    q_zero = transf.forward(q_eq)
    assert jnp.allclose(q_zero, jnp.zeros(3), atol=1e-14), (
        f"Equilibrium not mapped to zero: {np.array(q_zero)}"
    )
    print("  ✓ H2SLinearTransformation round-trip exact")
    print(f"    q_phys  = {np.array(q_phys)}")
    print(f"    q_tilde = {np.array(q_tilde)}")
    print(f"    q_back  = {np.array(q_back)}")
    print(f"    q_eq maps to {np.array(q_zero)} (should be [0,0,0])")


def test_pes_construction_accepts_transformed():
    """Tyuterev(TransformedCoordinateSystem) is accepted without TypeError."""
    transf        = H2SLinearTransformation()
    transf_coords = TransformedCoordinateSystem(base_coords, transf)
    pes = Tyuterev(transf_coords)   # must not raise
    assert pes._transf is transf, "_transf not stored correctly"
    print("  ✓ Tyuterev(TransformedCoordinateSystem) accepted")


def test_pes_construction_rejects_wrong_base():
    """Tyuterev rejects a TransformedCoordinateSystem wrapping a wrong base type."""
    from pyhami.molecules.hcn.coords import JacobiCoords
    from pyhami.masses import molecular_masses, Atom
    transf     = H2SLinearTransformation()
    wrong_base = JacobiCoords(molecular_masses([Atom.H, Atom.C, Atom.N]))
    try:
        Tyuterev(TransformedCoordinateSystem(wrong_base, transf))
        raise AssertionError("Expected TypeError was not raised")
    except TypeError:
        pass
    print("  ✓ Tyuterev rejects TransformedCoordinateSystem(JacobiCoords, ...)")


def test_pes_construction_unchanged_for_base():
    """Tyuterev(XYZCoords) still works and _transf is None."""
    pes = Tyuterev(base_coords)
    assert pes._transf is None, "_transf should be None for physical coords"
    q_phys = jnp.array([1.3358387, 1.3358387, 1.61042427])
    energy = pes(q_phys)
    assert jnp.isfinite(energy), "Energy is not finite"
    print(f"  ✓ Tyuterev(XYZCoords) unchanged, V(eq) = {float(energy):.6f} cm⁻¹")


def test_pes_consistency():
    """pes_transf(q_tilde) == pes_phys(transf.inverse(q_tilde)) to machine precision."""
    transf        = H2SLinearTransformation()
    transf_coords = TransformedCoordinateSystem(base_coords, transf)
    pes_phys      = Tyuterev(base_coords)
    pes_transf    = Tyuterev(transf_coords)

    # 3³ Gauss-Hermite grid in q̃ space
    xi, _   = hermgauss(3)
    grids   = jnp.meshgrid(*[xi] * 3, indexing="ij")
    q_tilde = jnp.stack(grids, axis=-1).reshape(-1, 3)   # (27, 3)
    q_phys  = jax.vmap(transf.inverse)(q_tilde)           # (27, 3)

    V_transf = jax.jit(jax.vmap(pes_transf))(q_tilde)    # (27,)
    V_phys   = jax.jit(jax.vmap(pes_phys))(q_phys)       # (27,)

    max_err = float(jnp.abs(V_transf - V_phys).max())
    assert jnp.allclose(V_transf, V_phys, atol=1e-10), (
        f"PES mismatch: max |ΔV| = {max_err:.3e} cm⁻¹"
    )
    print(f"  ✓ PES consistency: max |ΔV| = {max_err:.3e} cm⁻¹  (27-point GH grid)")
    print(f"    V range (transformed): [{float(V_transf.min()):+.4f}, {float(V_transf.max()):+.4f}] cm⁻¹")


def test_jax_transforms():
    """jax.grad, jax.hessian, and jax.vmap work through the transformed PES."""
    transf        = H2SLinearTransformation()
    transf_coords = TransformedCoordinateSystem(base_coords, transf)
    pes_transf    = Tyuterev(transf_coords)

    q0 = jnp.zeros(3)   # equilibrium in dimensionless coords

    # grad — gradient at equilibrium should be near zero
    grad_V = jax.grad(pes_transf)(q0)
    grad_norm = float(jnp.linalg.norm(grad_V))
    assert grad_norm < 1.0, f"|∇V| at equilibrium too large: {grad_norm:.3e}"
    print(f"  ✓ jax.grad: |∇V| at eq = {grad_norm:.3e} cm⁻¹  (should be ≈ 0)")

    # hessian — diagonal should be positive (harmonic approximation)
    hess_V = jax.hessian(pes_transf)(q0)
    diag_H = jnp.diag(hess_V)
    assert jnp.all(diag_H > 0), f"Hessian diagonal not positive: {np.array(diag_H)}"
    print(f"  ✓ jax.hessian: diag(H) = {np.array(diag_H)}")

    # vmap — batch of 5 points
    q_batch = jnp.tile(q0, (5, 1)) + jnp.linspace(-0.1, 0.1, 5)[:, None]
    V_batch = jax.jit(jax.vmap(pes_transf))(q_batch)
    assert V_batch.shape == (5,) and jnp.all(jnp.isfinite(V_batch))
    print(f"  ✓ jax.vmap: V over 5 points = {np.array(V_batch)}")


def test_keo_in_transformed_coords():
    """KEO.Gmat and KEO.pseudo work in transformed coordinates."""
    transf        = H2SLinearTransformation()
    transf_coords = TransformedCoordinateSystem(base_coords, transf)
    keo = KEO(transf_coords)

    q0 = jnp.zeros(3)
    G0 = keo.Gmat(q0)
    U0 = keo.pseudo(q0)

    assert G0.shape[0] == G0.shape[1], "G-matrix is not square"
    assert jnp.isfinite(U0), "Pseudo-potential is not finite"
    diag_G = np.array(jnp.diag(G0)[:3])
    print(f"  ✓ KEO.Gmat at eq: diag(G)[:3] = {diag_G}")
    print(f"  ✓ KEO.pseudo at eq: U = {float(U0):.6f} cm⁻¹")

    # vmap over grid
    xi, _   = hermgauss(3)
    grids   = jnp.meshgrid(*[xi] * 3, indexing="ij")
    q_tilde = jnp.stack(grids, axis=-1).reshape(-1, 3)
    G_all   = jax.jit(jax.vmap(keo.Gmat))(q_tilde)
    U_all   = jax.jit(jax.vmap(keo.pseudo))(q_tilde)
    assert G_all.shape[0] == 27
    assert jnp.all(jnp.isfinite(U_all))
    print(f"  ✓ jax.vmap(KEO.Gmat): shape {G_all.shape}, G₃₃ range "
          f"[{float(G_all[:, 2, 2].min()):+.4f}, {float(G_all[:, 2, 2].max()):+.4f}]")


if __name__ == "__main__":
    tests = [
        test_linear_transform_roundtrip,
        test_pes_construction_accepts_transformed,
        test_pes_construction_rejects_wrong_base,
        test_pes_construction_unchanged_for_base,
        test_pes_consistency,
        test_jax_transforms,
        test_keo_in_transformed_coords,
    ]
    for t in tests:
        print(f"\n{t.__name__}")
        t()
    print("\nAll tests passed.")
