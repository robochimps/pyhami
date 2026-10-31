"""Compare Python/JAX and Fortran/FFI HCN PES implementations.

Both backends share the identical calling convention::

    coords = JacobiXYZ(molecular_masses([Atom.H, Atom.C, Atom.N]))
    pes = VanMourik(coords)             # or VanMourikFortran(coords)
    batch_e = jax.jit(jax.vmap(pes))(r)            # (N, 3) → (N,)  [cm⁻¹]
    batch_g = jax.jit(jax.vmap(jax.grad(pes)))(r)  # (N, 3) → (N, 3)

Coordinate convention (canonical Å/rad)::

    q = (r [Å], R [Å], gamma [rad])
    gamma = 0  →  linear HCN;   gamma = π  →  linear CNH

Grid construction
-----------------
The equilibrium geometry is expressed in the canonical Å/rad convention.
The grid mimics the linear coordinate transformation used in the training
scripts::

    r = b + a * xg

where:
  b = reference geometry (r_eq [Å], R_eq [Å], π/2)  — grid centre
  a = step widths       (σ_r [Å], σ_R [Å], π/2)     — grid half-width
  xg = quadrature nodes (Gauss-Hermite × Gauss-Hermite × Gauss-Legendre)

This produces:
  r[:, 0]  — r_CN values centred at r_eq [Å]
  r[:, 1]  — R values centred at R_eq [Å]
  r[:, 2]  — gamma values in [0, π] [rad]

All three are in the Å/rad convention expected by VanMourik() and VanMourikFortran().

Checks:
  - Energy values agree to 1e-6 cm⁻¹
  - Analytic gradients (JAX autograd vs Enzyme) agree to 1e-5

Run from the repo root::

    PYTHONPATH=. python tests/hcn_fortran_vs_python.py
"""

import numpy as np
import jax
import jax.numpy as jnp
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss

from pyhami.masses import molecular_masses, Atom
from pyhami.coords import JacobiXYZ
from pyhami.molecules.hcn.pes import VanMourik, VanMourikFortran

jax.config.update("jax_enable_x64", True)


if __name__ == "__main__":

    # Coordinate system and PES instances
    coords      = JacobiXYZ(molecular_masses([Atom.H, Atom.C, Atom.N]))
    pes_jax     = VanMourik(coords)
    pes_fortran = VanMourikFortran(coords)

    # Identical interface
    batch_energy_jax     = jax.jit(jax.vmap(pes_jax))
    batch_energy_fortran = jax.jit(jax.vmap(pes_fortran))
    batch_grad_jax       = jax.jit(jax.vmap(jax.grad(pes_jax)))
    batch_grad_fortran   = jax.jit(jax.vmap(jax.grad(pes_fortran)))

    # Grid — Gauss-Hermite for r and R, Gauss-Legendre for gamma
    xr, _  = hermgauss(10)
    xR, _  = hermgauss(10)
    xg, _  = leggauss(8)
    x1g, x2g, x3g = jnp.meshgrid(xr, xR, xg, indexing="ij")
    xg = jnp.stack([x1g, x2g, x3g], axis=-1).reshape(-1, 3)

    # Reference geometry in canonical Å/rad units
    # (r_eq, R_eq in Å; gamma centred at π/2)
    xref = jnp.array([1.1528126369336424, 1.685694126670699, 0.0])

    # Grid parameters: step widths (Å, Å) and angle half-width (rad)
    a = jnp.array([0.03974101, 0.08623776, np.pi / 2])
    # Grid centres: bond lengths at equilibrium geometry, angle at π/2
    b = jnp.array([xref[0], xref[1], np.pi / 2])

    # Physical coordinates in canonical (Å, Å, rad) convention
    r = b + a * xg   # (N, 3)

    e_jax     = batch_energy_jax(r)
    e_fortran = batch_energy_fortran(r)

    print(f"\nEnergy range (Python/JAX)  : [{float(e_jax.min()):>12.4f}, "
          f"{float(e_jax.max()):>12.4f}] cm⁻¹")
    print(f"Energy range (Fortran/FFI) : [{float(e_fortran.min()):>12.4f}, "
          f"{float(e_fortran.max()):>12.4f}] cm⁻¹")

    e_max_err = float(jnp.abs(e_jax - e_fortran).max())
    print(f"Max |ΔE|                   : {e_max_err:.3e} cm⁻¹")
    assert e_max_err < 1e-6, f"Energy mismatch! Max error = {e_max_err:.3e} cm⁻¹"
    print("✓ Energies agree to 1e-6 cm⁻¹")

    # ── Gradient comparison ────────────────────────────────────────────────
    g_jax     = batch_grad_jax(r)
    g_fortran = batch_grad_fortran(r)

    print(f"\nGradient range (Python/JAX)  : [{float(g_jax.min()):>12.4f}, "
          f"{float(g_jax.max()):>12.4f}]")
    print(f"Gradient range (Fortran/FFI) : [{float(g_fortran.min()):>12.4f}, "
          f"{float(g_fortran.max()):>12.4f}]")

    g_max_err = float(jnp.abs(g_jax - g_fortran).max())
    print(f"Max |Δg|                     : {g_max_err:.3e}")
    assert g_max_err < 1e-5, f"Gradient mismatch! Max error = {g_max_err:.3e}"
    print("✓ Gradients agree to 1e-5")

    # ── Per-point diagnostics (first 5 grid points) ───────────────────────
    print("\n" + "─" * 66)
    print(f"{'Point':<6}  {'E_JAX':>14}  {'E_FFI':>14}  {'|ΔE|':>10}  {'|Δg|max':>10}")
    print("─" * 66)
    for i in range(min(5, len(r))):
        de = float(jnp.abs(e_jax[i] - e_fortran[i]))
        dg = float(jnp.abs(g_jax[i] - g_fortran[i]).max())
        print(f"{i:<6}  {float(e_jax[i]):>14.6f}  {float(e_fortran[i]):>14.6f}"
              f"  {de:>10.3e}  {dg:>10.3e}")

    print("\nAll checks passed.")
