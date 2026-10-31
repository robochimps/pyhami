"""Compare old (utils/nh3_polyansky.py) and new (pyhami) NH₃ PES implementations.

The old potential takes bond angles directly:
    poten((r1, r2, r3, alpha1, alpha2, alpha3))   [angles in rad, energy in cm⁻¹]

The new class (Polyansky) takes umbrella valence coordinates:
    pes((r1, r2, r3, s4, s5, tau))

The wrapper ``_potential(q)`` converts MORBID → bond angles before calling the
old ``poten`` function, using the same MORBID dot-product formula implemented
internally by the new class.

Grid construction mirrors ``nh3_fortran_vs_python.py``:
  1. Compute tau_eq analytically from the known equilibrium H-N-H angle.
  2. Minimise the new PES from rref = (r_eq, r_eq, r_eq, 0, 0, tau_eq) to find r0.
  3. Build Hermite widths a_i from the diagonal G-matrix and Hessian at r0.
  4. Evaluate a 4-per-dimension Gauss-Hermite grid: q = r0 + a * xi  (4096 points).

Run from the repo root:
    PYTHONPATH=. python tests/nh3_old_vs_new.py
"""

import numpy as np
import jax
import jax.numpy as jnp
from jax.numpy import arccos as acos
from numpy.polynomial.hermite import hermgauss
from scipy import optimize

from pyhami.masses import molecular_masses, Atom
from pyhami.molecules.nh3.coords_x3y import ValenceXY3Umbrella
from pyhami.core.keo import KEO
from pyhami.molecules.nh3.pes import Polyansky
from utils.nh3_polyansky import poten as potv   # old implementation; takes (r1,r2,r3,alpha1,alpha2,alpha3)

jax.config.update("jax_enable_x64", True)


def _potential(q):
    """Wrap the old ``poten`` function to accept umbrella valence coordinates.

    Converts ``(r1, r2, r3, s4, s5, tau)`` to ``(r1, r2, r3, alpha1, alpha2,
    alpha3)`` using the MORBID dot-product formula, then calls ``potv``
    (= old ``poten``).  The angle ordering follows the convention used by the
    old implementation: alpha1 = H2-N-H3, alpha2 = H1-N-H3, alpha3 = H1-N-H2.
    """
    r1, r2, r3, s4, s5, tau = q
    rho    = tau + np.pi / 2
    beta2  = -1 / jnp.sqrt(6) * s4 + 1 / jnp.sqrt(2) * s5 + 2 * np.pi / 3
    beta3  = -1 / jnp.sqrt(6) * s4 - 1 / jnp.sqrt(2) * s5 + 2 * np.pi / 3
    cosrho  = jnp.cos(rho)
    sinrho  = jnp.sin(rho)
    cosrho2 = cosrho * cosrho
    sinrho2 = sinrho * sinrho
    cosalpha2 = cosrho2 + sinrho2 * jnp.cos(beta2)           # H1-N-H3
    cosalpha3 = cosrho2 + sinrho2 * jnp.cos(beta3)           # H1-N-H2
    cosalpha1 = cosrho2 + sinrho2 * jnp.cos(beta2 + beta3)   # H2-N-H3
    alpha1 = acos(cosalpha1)
    alpha2 = acos(cosalpha2)
    alpha3 = acos(cosalpha3)
    v = potv((r1, r2, r3, alpha1, alpha2, alpha3))
    return v


if __name__ == "__main__":

    # ── Coordinate system, KEO, and PES instances ─────────────────────────────
    masses = molecular_masses([Atom.N, Atom.H, Atom.H, Atom.H])
    coords = ValenceXY3Umbrella(masses)
    keo    = KEO(coords)

    batch_Gmat = jax.jit(jax.vmap(keo.Gmat))

    pes_new = Polyansky(coords)
    pes_old = _potential

    batch_energy_new = jax.jit(jax.vmap(pes_new))
    batch_energy_old = jax.jit(jax.vmap(pes_old))

    # ── Equilibrium geometry ───────────────────────────────────────────────────
    # tau_eq derived analytically from alpha_e = 106.719° via the MORBID
    # dot-product formula at C₃v symmetry (s4=s5=0, beta2=beta3=2π/3):
    #   cos(alpha_e) = (3/2)*cos²(rho_e) - 1/2
    #   => rho_e = arccos(sqrt((2*cos(alpha_e)+1)/3))
    #   => tau_e = rho_e - π/2   (< 0, upper pyramidal well)
    alpha_e    = 106.719 * np.pi / 180.0
    cos2_rho_e = (2.0 * np.cos(alpha_e) + 1.0) / 3.0
    rho_e      = np.arccos(np.sqrt(cos2_rho_e))
    tau_e      = rho_e - np.pi / 2.0
    rref = np.array([1.01159999, 1.01159999, 1.01159999, 0.0, 0.0, tau_e])

    vmin = optimize.minimize(pes_new, rref, method="BFGS",
                             jac=jax.grad(pes_new))
    r0 = vmin.x
    v0 = vmin.fun
    print(f"tau_eq (from alpha_e)   : {tau_e:.6f} rad")
    print(f"Equilibrium coordinates : {r0}")
    print(f"Equilibrium energy      : {v0:.6f} cm⁻¹")

    # ── Scale factors ──────────────────────────────────────────────────────────
    freq = 2.0 * np.diag(np.array(jax.hessian(pes_new)(r0)))
    mu   = np.diag(np.array(batch_Gmat(np.array([r0]))[0, :6, :6]))
    a    = np.sqrt(np.sqrt(mu / freq))
    b    = r0

    xref = jnp.array(b)
    a    = jnp.array(a)

    # ── 6-D Gauss-Hermite grid (same as nh3_fortran_vs_python.py) ─────────────
    n = 4
    xi, _ = hermgauss(n)
    grids  = jnp.meshgrid(*[xi] * 6, indexing="ij")
    xg     = jnp.stack(grids, axis=-1).reshape(-1, 6)
    r      = xref + a * xg

    coord_names = ["r1[Å]", "r2[Å]", "r3[Å]", "s4[rad]", "s5[rad]", "tau[rad]"]
    print(f"\nGrid points             : {r.shape[0]}")
    print("Coordinate ranges       :")
    for i, name in enumerate(coord_names):
        print(f"  {name:<10} [{float(r[:, i].min()):+.4f}, {float(r[:, i].max()):+.4f}]")

    # ── Energy comparison ──────────────────────────────────────────────────────
    e_new = batch_energy_new(r)
    e_old = batch_energy_old(r)

    print(f"\nEnergy range (new Polyansky) : [{float(e_new.min()):>12.4f}, {float(e_new.max()):>12.4f}] cm⁻¹")
    print(f"Energy range (old poten)     : [{float(e_old.min()):>12.4f}, {float(e_old.max()):>12.4f}] cm⁻¹")

    e_max_err = float(jnp.abs(e_new - e_old).max())
    print(f"Max |ΔE|                     : {e_max_err:.3e} cm⁻¹")
    assert np.allclose(e_new, e_old, atol=1e-10), (
        f"Energy mismatch! Max error = {e_max_err:.3e} cm⁻¹"
    )
    print("✓ Energies agree to 1e-10 cm⁻¹")

    # ── Per-point diagnostics (first 5 grid points) ───────────────────────────
    print("\n" + "─" * 62)
    print(f"{'Point':<6}  {'E_new':>14}  {'E_old':>14}  {'|ΔE|':>10}")
    print("─" * 62)
    for i in range(min(5, len(r))):
        de = float(jnp.abs(e_new[i] - e_old[i]))
        print(f"{i:<6}  {float(e_new[i]):>14.6f}  {float(e_old[i]):>14.6f}  {de:>10.3e}")

    print("\nAll checks passed.")
