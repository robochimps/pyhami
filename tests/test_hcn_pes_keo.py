"""Equivalence tests: old HCN PES / KEO implementations vs the new API.

Reading the source before writing the assertions
-------------------------------------------------

Old PES  ``pyhami.molecules.hcn.hcn_VQZANO._potv``
  Signature : _potv((r, R, gamma))
  Units in  : r, R in **Ångström** (converted to Bohr internally)
              gamma = angle in **radians**  (cos computed internally)
  Units out : **cm⁻¹**

New PES  ``pyhami.molecules.hcn.pes.Harris``
  Signature : Harris(coord_system)((r, R, gamma))
  Units in  : r, R in **Ångström** (canonical Å/rad convention)
              gamma = angle in **radians**
  Units out : **cm⁻¹**

Equivalence (PES):
  _potv_old(r_Å, R_Å, γ_rad)  ==  Harris(coords)(r_Å, R_Å, γ_rad)

Old KEO  (verbatim from the training scripts)
  Signature : _gmat_old(x)  where  physical = x + XREF
              x[0] = r_CN - XREF[0]  [Å]
              x[1] = R    - XREF[1]  [Å]
              x[2] = gamma            [rad]   (XREF[2] = 0)
  Returns   : (gvib, grot=0, gcor=zeros)
              gvib = sin(gamma) × G_correct × G_to_invcm    [cm⁻¹]
  Note: the sin(gamma) factor is the angular integration measure
        absorbed into the G-matrix for the training Hamiltonian.

New KEO  ``pyhami.core.keo.JacobiKEO``
  Signature : keo.Gmat((r_CN_Å, R_Å, gamma_rad))
  Returns   : G_correct × G_to_invcm   [cm⁻¹]   — no sin factor

Equivalence (KEO):
  gvib_old[i,i]  ==  sin(gamma) × G_new[i,i]

Run:
    python -m pytest tests/test_hcn_pes_keo.py -v
    python tests/test_hcn_pes_keo.py
"""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss
from scipy import constants

from pyhami.masses import molecular_masses, Atom
from pyhami.molecules.hcn.coords import JacobiCoords
from pyhami.core.keo import JacobiKEO
from pyhami.molecules.hcn.pes import Harris as _Harris
from utils.hcn_VQZANO import _potv as _potv_old

jax.config.update("jax_enable_x64", True)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ANG2BOHR = 1.8897261246257702

MASS_H = 1.007825031898
MASS_C = 12.0
MASS_N = 14.003074004251

G_TO_INVCM = (
    constants.value("Planck constant")
    * constants.value("Avogadro constant")
    * 1e16
    / (4.0 * np.pi**2 * constants.value("speed of light in vacuum"))
    * 1e5
)

XREF = np.array([1.1528126369336424, 1.685694126670699, 0.0])
NCOO = 3

# ---------------------------------------------------------------------------
# Old KEO — verbatim from the training scripts
# ---------------------------------------------------------------------------
def _gmat_old(x):
    """Old G-matrix (verbatim from the training scripts).

    Parameters
    ----------
    x : array-like, shape (3,)
        Displaced coordinate: physical (r_Å, R_Å, gamma_rad) = x + XREF.

    Returns
    -------
    gvib : jax.Array shape (3,3) — sin(gamma) × G_correct in cm⁻¹
    grot : 0
    gcor : jax.Array shape (3,)  — zeros
    """
    r_small, r_big, theta = jnp.asarray(x) + jnp.array(XREF)
    sin_theta = jnp.sin(theta)
    fm = -0.25 * (
        (1 / MASS_C + 1 / MASS_N) / r_small**2
        + (1 / MASS_H + 1 / (MASS_C + MASS_N)) / r_big**2
    )
    g11 = sin_theta * (1 / MASS_C + 1 / MASS_N)
    g22 = sin_theta * (MASS_H + MASS_C + MASS_N) / (MASS_H * (MASS_C + MASS_N))
    g33 = -4 * fm * sin_theta
    gvib = jnp.diag(jnp.array([g11, g22, g33])) * G_TO_INVCM
    grot = 0
    gcor = jnp.zeros(NCOO)
    return gvib, grot, gcor


if __name__ == "__main__":

    # ── Coordinate system, KEO, and PES instances ─────────────────────────
    coords  = JacobiCoords(molecular_masses([Atom.H, Atom.C, Atom.N]))
    keo     = JacobiKEO(coords)
    pes_old = _potv_old                # (r_Å, R_Å, gamma_rad) → cm⁻¹
    pes_new = _Harris(coords)          # (r_Å, R_Å, gamma_rad) → cm⁻¹

    batch_pes_old = jax.jit(jax.vmap(pes_old))
    batch_pes_new = jax.jit(jax.vmap(pes_new))

    def _keo_diag_error(q):
        """gvib_old[i,i]/sin(γ) − G_new[i,i] for i = 0, 1, 2."""
        x_disp         = q - jnp.array(XREF)
        gvib_old, _, _ = _gmat_old(x_disp)
        G_new          = keo.Gmat(q)
        sg             = jnp.sin(q[2])
        return jnp.diag(gvib_old) / sg - jnp.diag(G_new)   # shape (3,)

    batch_keo_err = jax.jit(jax.vmap(_keo_diag_error))

    # ── Grid ──────────────────────────────────────────────────────────────
    xr, _  = hermgauss(10)
    xR, _  = hermgauss(10)
    xg, _  = leggauss(8)
    x1g, x2g, x3g = jnp.meshgrid(xr, xR, xg, indexing="ij")
    xg = jnp.stack([x1g, x2g, x3g], axis=-1).reshape(-1, 3)

    xref = jnp.array([1.1528126369336424, 1.685694126670699, 0.0])

    a = jnp.array([0.03974101, 0.08623776, np.pi / 2])
    b = jnp.array([xref[0], xref[1], np.pi / 2])

    r = b + a * xg   # (N, 3) in canonical (Å, Å, rad) convention

    # ── PES: old vs new — batch over grid ─────────────────────────────────
    e_old = batch_pes_old(r)
    e_new = batch_pes_new(r)

    print(f"\nEnergy range (old) : [{float(e_old.min()):>12.4f}, {float(e_old.max()):>12.4f}] cm⁻¹")
    print(f"Energy range (new) : [{float(e_new.min()):>12.4f}, {float(e_new.max()):>12.4f}] cm⁻¹")

    e_max_err = float(jnp.abs(e_old - e_new).max())
    print(f"Max |ΔE|           : {e_max_err:.3e} cm⁻¹")
    assert e_max_err < 1e-8, f"PES mismatch! Max error = {e_max_err:.3e} cm⁻¹"
    print("✓ PES agrees to 1e-8 cm⁻¹")

    # Per-point diagnostics (first 5 grid points)
    print("\n" + "─" * 54)
    print(f"{'Point':<6}  {'E_old':>14}  {'E_new':>14}  {'|ΔE|':>10}")
    print("─" * 54)
    for i in range(min(5, len(r))):
        de = float(jnp.abs(e_old[i] - e_new[i]))
        print(f"{i:<6}  {float(e_old[i]):>14.6f}  {float(e_new[i]):>14.6f}  {de:>10.3e}")

    # ── KEO: old vs new — batch over grid ─────────────────────────────────
    keo_errors = batch_keo_err(r)   # (N, 3)

    keo_max_err = float(jnp.abs(keo_errors).max())
    print(f"\nMax |G_old/sin(γ) − G_new| : {keo_max_err:.3e} cm⁻¹")
    assert keo_max_err < 1e-8, f"KEO mismatch! Max error = {keo_max_err:.3e} cm⁻¹"
    print("✓ KEO agrees to 1e-8 cm⁻¹")

    # Per-element breakdown
    print(f"\n{'coord':>4}  {'max |err|':>14}")
    for i, name in enumerate(["G_rr", "G_RR", "G_gg"]):
        print(f"{name:>4}  {float(jnp.abs(keo_errors[:, i]).max()):>14.3e}")

    print("\nAll checks passed.")
