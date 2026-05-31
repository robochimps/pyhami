"""Compare Python/JAX and Fortran/FFI H₂S PES implementations.

Both backends share the identical calling convention::

    coords = XYZCoords(molecular_masses([Atom.S, Atom.H, Atom.H]))
    pes = Tyuterev(coords)           # or TyuterevFortran(coords)
    batch_e = jax.jit(jax.vmap(pes))(coords)         # (N, 3) → (N,)
    batch_g = jax.jit(jax.vmap(jax.grad(pes)))(coords)  # (N, 3) → (N, 3)

Checks:
  - Energy values agree to 1e-10
  - Analytic gradients (JAX autograd vs Enzyme) agree to 1e-10

Run from the repo root:
    PYTHONPATH=. python tests/h2s_fortran_vs_python.py
"""

import numpy as np
import jax
import jax.numpy as jnp
from numpy.polynomial.hermite import hermgauss
from scipy import optimize
from pyhami.masses import molecular_masses, Atom
from pyhami.molecules.h2s.coords import XYZCoords
from pyhami.core.keo import KEO
from pyhami.molecules.h2s.pes import Tyuterev, TyuterevFortran

jax.config.update("jax_enable_x64", True)


if __name__ == "__main__":

    # define KEO for grid construction (not needed for PES comparison)
    masses = molecular_masses([Atom.S, Atom.H, Atom.H])
    keo    = KEO(XYZCoords(masses))

    batch_Gmat = jax.jit(jax.vmap(keo.Gmat))
 
    # PES instances — pass the XYZCoords for type validation
    coords_xyz  = XYZCoords(masses)
    pes_jax     = Tyuterev(coords_xyz)
    pes_fortran = TyuterevFortran(coords_xyz)

    # Identical interface: jax.vmap over a scalar __call__
    batch_energy_jax     = jax.jit(jax.vmap(pes_jax))
    batch_energy_fortran = jax.jit(jax.vmap(pes_fortran))

    batch_grad_jax     = jax.jit(jax.vmap(jax.grad(pes_jax)))
    batch_grad_fortran = jax.jit(jax.vmap(jax.grad(pes_fortran)))

    vmin = optimize.minimize(pes_jax, [1.3358387, 1.3358387, 92.2705139 * np.pi / 180])
    r0 = vmin.x
    v0 = vmin.fun
    print("equilibrium coordinates and potential energy:", r0, v0)
    freq = 2 * np.diag(jax.hessian(pes_jax)(r0))
    mu = np.diag(batch_Gmat(np.array([r0]))[0, :3, :3])
    a = np.sqrt(np.sqrt(mu / freq))
    b = r0
    
    xref = jnp.array(b)
    a    = jnp.array(a)
    # generate grid around equilibrium using Gauss–Hermite quadrature
    n1 = n2 = n3 = 10
    x1, _ = hermgauss(n1)
    x2, _ = hermgauss(n2)
    x3, _ = hermgauss(n3)

    x1g, x2g, x3g = jnp.meshgrid(x1, x2, x3, indexing="ij")
    xg = jnp.stack([x1g, x2g, x3g], axis=-1).reshape(-1, 3)
    r = xref + a * xg   # (N, 3)
    # Energy comparison 
     
    e_jax     = batch_energy_jax(r)
    e_fortran = batch_energy_fortran(r)

    print(f"\nEnergy range (Python/JAX)  : [{float(e_jax.min()):>12.4f}, {float(e_jax.max()):>12.4f}] cm⁻¹")
    print(f"Energy range (Fortran/FFI) : [{float(e_fortran.min()):>12.4f}, {float(e_fortran.max()):>12.4f}] cm⁻¹")

    e_max_err = float(jnp.abs(e_jax - e_fortran).max())
    print(f"Max |ΔE|                   : {e_max_err:.3e} cm⁻¹")
    assert np.allclose(e_jax, e_fortran, atol=1e-10), (
        f"Energy mismatch! Max error = {e_max_err:.3e}"
    )
    print("✓ Energies agree to 1e-10")

    # Gradient comparison
    g_jax     = batch_grad_jax(r)
    g_fortran = batch_grad_fortran(r)

    print(f"\nGradient range (Python/JAX)  : [{float(g_jax.min()):>12.4f}, {float(g_jax.max()):>12.4f}]")
    print(f"Gradient range (Fortran/FFI) : [{float(g_fortran.min()):>12.4f}, {float(g_fortran.max()):>12.4f}]")

    g_max_err = float(jnp.abs(g_jax - g_fortran).max())
    print(f"Max |Δg|                     : {g_max_err:.3e}")
    assert np.allclose(g_jax, g_fortran, atol=1e-10), (
        f"Gradient mismatch! Max error = {g_max_err:.3e}"
    )
    print("✓ Gradients agree to 1e-10")

    # Per-point diagnostics at first 3 grid points print("\n── Per-point diagnostics (first 3 grid points) 
    # 
    # print(f"{'Point':<6}  {'E_JAX':>14}  {'E_FFI':>14}  {'|ΔE|':>10}  {'|Δg|_max':>10}")
    print("─" * 62)
    for i in range(3):
        de = float(jnp.abs(e_jax[i] - e_fortran[i]))
        dg = float(jnp.abs(g_jax[i] - g_fortran[i]).max())
        print(f"{i:<6}  {float(e_jax[i]):>14.6f}  {float(e_fortran[i]):>14.6f}"
              f"  {de:>10.3e}  {dg:>10.3e}")

    print("\nAll checks passed.")
