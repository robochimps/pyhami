"""Compare Python/JAX and Fortran/FFI NH₃ PES implementations.

Both backends share the identical calling convention::

    masses = molecular_masses([Atom.N, Atom.H, Atom.H, Atom.H])
    coords = ValenceXY3Umbrella(masses)
    pes = Polyansky(coords)           # or PolyanskyFortran(coords)
    batch_e = jax.jit(jax.vmap(pes))(q_batch)           # (N, 6) → (N,)  [cm⁻¹]
    batch_g = jax.jit(jax.vmap(jax.grad(pes)))(q_batch) # (N, 6) → (N, 6)

Coordinate convention (ValenceXY3Umbrella)::

    q = (r1 [Å], r2 [Å], r3 [Å], s4 [rad], s5 [rad], tau [rad])
    tau = 0  →  planar (D₃h) geometry

Grid construction
-----------------
1. Minimise the JAX PES from ``rref`` (near the known NH₃ equilibrium in
   umbrella valence coords) to find ``r0``.  BFGS with analytic gradients keeps this
   fast.
2. Compute the diagonal G-matrix (reciprocal effective masses ``mu_i``) and
   Hessian diagonal (harmonic curvatures ``freq_i = 2 V''_ii``) at ``r0``.
3. Hermite oscillator widths: ``a_i = (mu_i / freq_i)^(1/4)``.
4. Build a 6-D Gauss-Hermite grid::

       q = r0 + a * xi

   where ``xi`` are the Hermite abscissae.  ``n=4`` per dimension gives
   4^6 = 4096 points — broad enough to test gradients without entering
   unphysical regions.

Checks:
  - Energy values agree to 1e-10 cm⁻¹
  - Analytic gradients (JAX autograd vs Enzyme) agree to 1e-10

Run from the repo root::

    PYTHONPATH=. python tests/nh3_fortran_vs_python.py
"""

import numpy as np
import jax
import jax.numpy as jnp
from numpy.polynomial.hermite import hermgauss
from scipy import optimize

from pyhami.masses import molecular_masses, Atom
from pyhami.coords import ValenceXY3Umbrella
from pyhami.core.keo import KEO
from pyhami.molecules.nh3.pes import Polyansky, PolyanskyFortran

jax.config.update("jax_enable_x64", True)


if __name__ == "__main__":

    # ── Coordinate system, KEO, and PES instances ─────────────────────────────
    masses = molecular_masses([Atom.N, Atom.H, Atom.H, Atom.H])
    coords = ValenceXY3Umbrella(masses)
    keo    = KEO(coords)

    batch_Gmat = jax.jit(jax.vmap(keo.Gmat))

    pes_jax     = Polyansky(coords)
    pes_fortran = PolyanskyFortran(coords)

    batch_energy_jax     = jax.jit(jax.vmap(pes_jax))
    batch_energy_fortran = jax.jit(jax.vmap(pes_fortran))

    batch_grad_jax     = jax.jit(jax.vmap(jax.grad(pes_jax)))
    batch_grad_fortran = jax.jit(jax.vmap(jax.grad(pes_fortran)))

    # ── Equilibrium geometry ───────────────────────────────────────────────────
    # The true NH₃ minimum is the pyramidal C₃v structure, NOT the planar
    # D₃h geometry (tau=0).  tau=0 is the umbrella-inversion transition state.
    #
    # Derive tau_eq analytically from the known equilibrium H-N-H angle
    # alpha_e = 106.719° using the MORBID dot-product formula at C₃v
    # (s4=s5=0, beta2=beta3=2π/3):
    #
    #   cos(alpha_e) = cos²(rho_e) + sin²(rho_e)*cos(2π/3)
    #                = cos²(rho_e) - sin²(rho_e)/2
    #                = (3/2)*cos²(rho_e) - 1/2
    #
    # => cos²(rho_e) = (2*cos(alpha_e) + 1) / 3
    # => rho_e = arccos(sqrt(...))    [take rho_e < π/2 for the upper well]
    # => tau_e = rho_e - π/2          [< 0]
    alpha_e     = 106.719 * np.pi / 180.0
    cos2_rho_e  = (2.0 * np.cos(alpha_e) + 1.0) / 3.0
    rho_e       = np.arccos(np.sqrt(cos2_rho_e))   # ∈ (0, π/2) → upper well
    tau_e       = rho_e - np.pi / 2.0              # ≈ -0.385 rad
    rref = np.array([1.01159999, 1.01159999, 1.01159999, 0.0, 0.0, tau_e])
    print(f"tau_eq (from alpha_e)   : {tau_e:.6f} rad")

    vmin = optimize.minimize(pes_jax, rref, method="BFGS",
                             jac=jax.grad(pes_jax))
    r0 = vmin.x
    v0 = vmin.fun
    print(f"Equilibrium coordinates : {r0}")
    print(f"Equilibrium energy      : {v0:.6f} cm⁻¹")

    # ── Scale factors from diagonal G-matrix and Hessian ──────────────────────
    # freq_i = 2 * V''_ii   (harmonic curvature along coordinate i)
    # mu_i   = G_ii at r0   (reciprocal effective mass in cm⁻¹ units)
    # a_i    = (mu_i / freq_i)^(1/4)  — Hermite oscillator width
    freq = 2.0 * np.diag(np.array(jax.hessian(pes_jax)(r0)))
    mu   = np.diag(np.array(batch_Gmat(np.array([r0]))[0, :6, :6]))
    a    = np.sqrt(np.sqrt(mu / freq))
    b    = r0

    print(f"\nHessian diagonal (freq) : {freq}")
    print(f"G-matrix diagonal (mu)  : {mu}")
    print(f"Hermite widths    (a)   : {a}")

    xref = jnp.array(b)
    a    = jnp.array(a)

    # ── 6-D Gauss-Hermite grid ─────────────────────────────────────────────────
    # n=4 per dimension → 4^6 = 4096 points
    n = 4
    xi, _ = hermgauss(n)

    grids = jnp.meshgrid(*[xi] * 6, indexing="ij")   # 6 × (n,)*6
    xg    = jnp.stack(grids, axis=-1).reshape(-1, 6)  # (n^6, 6)
    r     = xref + a * xg                             # (N, 6)

    coord_names = ["r1[Å]", "r2[Å]", "r3[Å]", "s4[rad]", "s5[rad]", "tau[rad]"]
    print(f"\nGrid points             : {r.shape[0]}")
    print("Coordinate ranges       :")
    for i, name in enumerate(coord_names):
        print(f"  {name:<10} [{float(r[:, i].min()):+.4f}, {float(r[:, i].max()):+.4f}]")

    # ── Energy comparison ──────────────────────────────────────────────────────
    e_jax     = batch_energy_jax(r)
    e_fortran = batch_energy_fortran(r)

    print(f"\nEnergy range (Python/JAX)  : [{float(e_jax.min()):>12.4f}, {float(e_jax.max()):>12.4f}] cm⁻¹")
    print(f"Energy range (Fortran/FFI) : [{float(e_fortran.min()):>12.4f}, {float(e_fortran.max()):>12.4f}] cm⁻¹")

    e_max_err = float(jnp.abs(e_jax - e_fortran).max())
    print(f"Max |ΔE|                   : {e_max_err:.3e} cm⁻¹")
    assert np.allclose(e_jax, e_fortran, atol=1e-10), (
        f"Energy mismatch! Max error = {e_max_err:.3e} cm⁻¹"
    )
    print("✓ Energies agree to 1e-10 cm⁻¹")

    # ── Gradient comparison ────────────────────────────────────────────────────
    g_jax     = batch_grad_jax(r)
    g_fortran = batch_grad_fortran(r)

    print(f"\nGradient range (Python/JAX)  : [{float(g_jax.min()):>12.6f}, {float(g_jax.max()):>12.6f}]")
    print(f"Gradient range (Fortran/FFI) : [{float(g_fortran.min()):>12.6f}, {float(g_fortran.max()):>12.6f}]")

    g_max_err = float(jnp.abs(g_jax - g_fortran).max())
    print(f"Max |Δg|                     : {g_max_err:.3e}")
    assert np.allclose(g_jax, g_fortran, atol=1e-10), (
        f"Gradient mismatch! Max error = {g_max_err:.3e}"
    )
    print("✓ Gradients agree to 1e-10")

    # ── Per-coordinate gradient breakdown ─────────────────────────────────────
    print(f"\n{'coord':<10}  {'max |Δg_i|':>14}")
    print("─" * 28)
    for i, name in enumerate(coord_names):
        err_i = float(jnp.abs(g_jax[:, i] - g_fortran[:, i]).max())
        print(f"{name:<10}  {err_i:>14.3e}")

    # ── Per-point diagnostics (first 5 grid points) ───────────────────────────
    print("\n" + "─" * 66)
    print(f"{'Point':<6}  {'E_JAX':>14}  {'E_FFI':>14}  {'|ΔE|':>10}  {'|Δg|max':>10}")
    print("─" * 66)
    for i in range(min(5, len(r))):
        de = float(jnp.abs(e_jax[i] - e_fortran[i]))
        dg = float(jnp.abs(g_jax[i] - g_fortran[i]).max())
        print(f"{i:<6}  {float(e_jax[i]):>14.6f}  {float(e_fortran[i]):>14.6f}"
              f"  {de:>10.3e}  {dg:>10.3e}")

    print("\nAll checks passed.")
