"""H₂S KEO and PES in dimensionless transformed coordinates.

Demonstrates the full coordinate-transformation workflow:

1.  Load :class:`~pyhami.molecules.h2s.coords.H2SLinearTransformation`
    (scale *a* and shift *b* from the bundled parameter file).
2.  Compose with :class:`~pyhami.molecules.h2s.coords.XYZCoords` into a
    :class:`~pyhami.core.coords.TransformedCoordinateSystem`.
3.  Build both :class:`~pyhami.core.keo.KEO` and
    :class:`~pyhami.molecules.h2s.pes.Tyuterev` on the transformed system.
    The PES transparently applies the inverse transform before every
    evaluation — no wrapper function needed.
4.  Evaluate G-matrix, pseudo-potential, and PES on a 3³ Gauss-Hermite
    grid in dimensionless coordinates q̃.

Coordinate convention (physical, input to base system)::

    q = (r₁ [Å], r₂ [Å], α [rad])

Transformed (dimensionless) coordinates::

    q̃ = (q − b) / a     →  q̃ ≈ 0 at equilibrium
    q  = b + a * q̃

Scale parameters (Hermite oscillator widths from the Tyuterev PES Hessian
and G-matrix diagonal at the H₂S equilibrium geometry)::

    a  = [0.09456401, 0.09456401, 0.15006231]
    b  = [1.3358387 Å, 1.3358387 Å, 92.2705139° in rad]

Run from the repo root::

    PYTHONPATH=. python examples/h2s_transformed_keo.py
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


if __name__ == "__main__":

    # ── 1. Base coordinate system ─────────────────────────────────────────────
    masses      = molecular_masses([Atom.S, Atom.H, Atom.H])
    base_coords = XYZCoords(masses)

    # ── 2. Load linear transformation (params from bundled .npz) ─────────────
    transf        = H2SLinearTransformation()
    transf_coords = TransformedCoordinateSystem(base_coords, transf)

    # Round-trip sanity check
    q_eq    = transf._b                       # equilibrium in physical coords
    q_zero  = transf.forward(q_eq)            # should be [0, 0, 0]
    q_back  = transf.inverse(q_zero)          # should recover q_eq
    print("LinearTransformation round-trip")
    print(f"  q_eq (physical)   : {np.array(q_eq)}")
    print(f"  q̃  (→ 0 at eq)   : {np.array(q_zero)}")
    print(f"  q_back            : {np.array(q_back)}")
    assert jnp.allclose(q_back, q_eq, atol=1e-14), "Round-trip failed!"
    print("  ✓ Round-trip exact\n")

    # ── 3. KEO and PES on the transformed system ──────────────────────────────
    # KEO: JAX autodiff chains through TransformedCoordinateSystem automatically.
    # PES: the __init_subclass__ mechanism wraps __call__ so that the inverse
    #      transform is applied before the polynomial is evaluated.
    keo = KEO(transf_coords)
    pes = Tyuterev(transf_coords)   # accepts q̃ directly

    # ── 4. Gauss-Hermite grid in q̃ space ─────────────────────────────────────
    xi, _   = hermgauss(3)
    grids   = jnp.meshgrid(*[xi] * 3, indexing="ij")
    q_tilde = jnp.stack(grids, axis=-1).reshape(-1, 3)   # (27, 3)

    batch_Gmat   = jax.jit(jax.vmap(keo.Gmat))
    batch_pseudo = jax.jit(jax.vmap(keo.pseudo))
    batch_pes    = jax.jit(jax.vmap(pes))

    G_all = batch_Gmat(q_tilde)    # (27, 3, 3)
    U_all = batch_pseudo(q_tilde)  # (27,)
    V_all = batch_pes(q_tilde)     # (27,)

    # Physical coords for reporting
    q_phys = jax.vmap(transf.inverse)(q_tilde)

    print(f"Grid in dimensionless coordinates  (3³ = {q_tilde.shape[0]} points)")
    print(f"  q̃ range per dim : [{float(q_tilde.min()):+.4f}, {float(q_tilde.max()):+.4f}]")
    for i, (name, unit) in enumerate([("r₁", "Å"), ("r₂", "Å"), ("α", "rad")]):
        print(f"  {name} ({unit}): [{float(q_phys[:, i].min()):+.4f}, "
              f"{float(q_phys[:, i].max()):+.4f}]")

    print(f"\nG-matrix diagonal (cm⁻¹) at grid points:")
    print(f"  G₁₁ : [{float(G_all[:, 0, 0].min()):+.6f}, {float(G_all[:, 0, 0].max()):+.6f}]")
    print(f"  G₂₂ : [{float(G_all[:, 1, 1].min()):+.6f}, {float(G_all[:, 1, 1].max()):+.6f}]")
    print(f"  G₃₃ : [{float(G_all[:, 2, 2].min()):+.6f}, {float(G_all[:, 2, 2].max()):+.6f}]")

    print(f"\nPseudo-potential U (cm⁻¹):")
    print(f"  range: [{float(U_all.min()):+.6f}, {float(U_all.max()):+.6f}]")

    print(f"\nPES V (cm⁻¹):")
    print(f"  range: [{float(V_all.min()):+.4f}, {float(V_all.max()):+.4f}]")

    # ── 5. PES consistency check ──────────────────────────────────────────────
    pes_phys = Tyuterev(base_coords)
    V_phys   = jax.jit(jax.vmap(pes_phys))(q_phys)
    v_err    = float(jnp.abs(V_all - V_phys).max())
    print(f"\nPES consistency check (transformed vs physical):")
    print(f"  max |ΔV| = {v_err:.3e} cm⁻¹")
    assert jnp.allclose(V_all, V_phys, atol=1e-10), f"PES mismatch! max |ΔV| = {v_err:.3e}"
    print("  ✓ PES values agree to 1e-10 cm⁻¹")

    # ── 6. JAX transforms at equilibrium ─────────────────────────────────────
    q0 = jnp.zeros(3)   # equilibrium in q̃

    V0     = float(pes(q0))
    grad_V = jax.grad(pes)(q0)
    hess_V = jax.hessian(pes)(q0)
    G0     = keo.Gmat(q0)

    print(f"\nAt equilibrium (q̃ = 0):")
    print(f"  V₀          = {V0:+.6f} cm⁻¹")
    print(f"  |∇V|        = {float(jnp.linalg.norm(grad_V)):.3e} cm⁻¹  (should be ≈ 0)")
    print(f"  Hessian diag: {np.array(jnp.diag(hess_V))}")
    print(f"  G diag (q̃)  : {np.array(jnp.diag(G0)[:3])}")

    print("\nAll checks passed.")
