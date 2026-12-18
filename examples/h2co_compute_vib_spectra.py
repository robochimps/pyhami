"""
Computes vibrational spectra for H2CO using the AlRefaie PES and the Watson
form of the KEO. An iResNet coordinate transformation is loaded from
HuggingFace and used to obtain improved accuracy.

Internal coordinates: q = (rCO, rCH1, rCH2, aOCH1, aOCH2, tau)
  rCO, rCH1, rCH2  — bond lengths in Å
  aOCH1, aOCH2     — O-C-H bond angles in radians
  tau               — H-C-H out-of-plane (dihedral) angle in radians

Basis truncation: weighted total-degree with weights [2, 2, 2, 1, 1, 1],
matching the training setup.  Increase pmax and the quadrature orders
(n_s, n_a) for better convergence; values given here are intentionally
modest for a quick demonstration.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import jax
from numpy.polynomial.hermite import hermgauss

from pyhami.masses import molecular_masses, Atom
from pyhami.coords import zxy2
from pyhami.molecules.h2co.coords import H2COIResNetTransformation, H2COLinearTransformation

from pyhami.molecules.h2co.pes import AlRefaie
from pyhami.core.keo import KEO
from pyhami.core.coords import TransformedCoordinateSystem

from utils import hermite_basis

jax.config.update("jax_enable_x64", True)

if __name__ == "__main__":
    # ── Molecule setup ────────────────────────────────────────────────────────
    masses      = molecular_masses([Atom.C, Atom.O, Atom.H, Atom.H])
    base_coords = zxy2.Valence(masses)
    transf      = H2COIResNetTransformation()
    #transf = H2COLinearTransformation()
    transf_coords = TransformedCoordinateSystem(base_coords, transf)
    pes = AlRefaie(transf_coords)
    keo = KEO(transf_coords)

    batch_Gmat   = jax.jit(jax.vmap(keo.Gmat))
    batch_pseudo = jax.jit(jax.vmap(keo.pseudo))
    batch_pes    = jax.jit(jax.vmap(pes))

    # ── Quadrature grid ───────────────────────────────────────────────────────
    # Basis weights: [2, 2, 2, 1, 1, 1] for (rCO, rCH1, rCH2, a1, a2, tau).
    # Use finer quadrature for the weight-1 angle DOFs.
    # Increase n_s and n_a for better convergence.
    pmax = 6
    n_s  = 10    # quadrature points per stretch DOF (weight 2)
    n_a  = 15  # quadrature points per angle DOF   (weight 1)

    xs, ws = hermgauss(n_s)
    xa, wa = hermgauss(n_a)

    # Full product grid: (rCO, rCH1, rCH2) × (a1, a2, tau)
    grids = np.meshgrid(*([xs] * 3 + [xa] * 3), indexing="ij")
    w = np.prod(
        np.meshgrid(*([ws] * 3 + [wa] * 3), indexing="ij"), axis=0
    ).flatten()

    x = np.stack(grids, axis=-1).reshape(-1, 6)   # (n_pts, 6)

    # ── Basis functions ───────────────────────────────────────────────────────
    psi, dpsi, _ = hermite_basis(x, weights=[2, 2, 2, 1, 1, 1], pmax=pmax)
    # psi  : (n_pts, n_basis)
    # dpsi : (n_pts, n_basis, 6)
    n_basis = psi.shape[1]
    print(f"Basis size: {n_basis}   Grid points: {len(x)}")

    # ── Evaluate operators on grid ────────────────────────────────────────────
    g_at_grid = batch_Gmat(x)     # (n_pts, >=6, >=6)
    U_at_grid = batch_pseudo(x)   # (n_pts,)
    V_at_grid = batch_pes(x)      # (n_pts,)

    # ── Integration weights ───────────────────────────────────────────────────
    # Gauss-Hermite weights integrate against exp(-||x||²);
    # multiply by exp(||x||²) to recover the flat measure.
    exp_factor = np.exp(np.sum(x ** 2, axis=1))   # (n_pts,)
    W = w * exp_factor                             # (n_pts,)

    # ── Hamiltonian matrix elements ───────────────────────────────────────────
    ndof = 6
    V_mat = np.einsum('jk,j,jl->kl', psi, (V_at_grid + U_at_grid) * W, psi)

    G6    = np.array(g_at_grid)[:, :ndof, :ndof]   # (n_pts, 6, 6)
    T_mat = 0.5 * np.einsum('jki,jil,jnl,j->kn', dpsi, G6, dpsi, W)

    H = T_mat + V_mat

    # ── Diagonalize ───────────────────────────────────────────────────────────
    evals, _ = np.linalg.eigh(H)

    print("Vibrational energy levels (cm⁻¹):")
    print(f"  Ground state: {evals[0]:.2f} cm⁻¹")
    for n, E in enumerate(evals[:10]):
        print(f"  Level {n:2d}: {(E - evals[0]):.2f} cm⁻¹")
