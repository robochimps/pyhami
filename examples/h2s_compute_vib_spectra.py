"""
Computes vibrational spectra for H2S using the Tyuterev PES. Optimized shifting
and scaling parameters for a linear transformation are used to construct a grid
around the equilibrium geometry. The shift is the equilibrium geometry itself, while the scaling is the square root of the ratio of the effective mass to the vibrational frequency for each mode.
"""
from pyhami.masses import molecular_masses, Atom
from pyhami.molecules.h2s.coords import XYZCoords
from pyhami.molecules.h2s.coords.iresnet import H2SIResNetTransformation
from pyhami.molecules.h2s.coords.linear import H2SLinearTransformation
from pyhami.molecules.h2s.pes import Tyuterev
from pyhami.core.keo import KEO
from pyhami.core.coords import (
    LinearTransformation,
    TransformedCoordinateSystem,
)
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from numpy.polynomial.hermite import hermgauss
import numpy as np
from utils import hermite_basis
import jax

jax.config.update("jax_enable_x64", True)

if __name__ == "__main__":
    masses = molecular_masses([Atom.S, Atom.H, Atom.H])
    base_coords = XYZCoords(masses)
    pes_base = Tyuterev(base_coords)
    #transf = H2SLinearTransformation()
    transf = H2SIResNetTransformation()
    transf_coords = TransformedCoordinateSystem(base_coords, transf)

    pes = Tyuterev(transf_coords)
    keo = KEO(transf_coords)
    batch_Gmat = jax.jit(jax.vmap(keo.Gmat))

    batch_pseudo = jax.jit(jax.vmap(keo.pseudo))
    batch_pes = jax.jit(jax.vmap(pes))
    # generate grid — need n^3 >> n_basis to avoid rank deficiency
    # pmax=10, weights=[2,2,1] → 91 basis functions; 15^3=3375 >> 91
    xi, w = hermgauss(30)
    xb, wb = hermgauss(60)
    grids = np.meshgrid(*([xi] * 2 + [xb]), indexing="ij")
    w = np.prod(np.meshgrid(*([w] * 2 + [wb]), indexing="ij"), axis=0).flatten()

    x = np.stack(grids, axis=-1).reshape(-1, 3)

    # compute Hermite basis functions 
    psi, dpsi, _ = hermite_basis(x, weights=[2, 2, 1], pmax=20)
    # compute kinetic and potential energy matrices
    g_at_grid = batch_Gmat(x)
    U_at_grid = batch_pseudo(x)
    V_at_grid = batch_pes(x)

    # Gauss-Hermite weights integrate against exp(-||x||²); convert to flat measure
    exp_factor = np.exp(np.sum(x**2, axis=1))   # (n_pts,)
    W = w * exp_factor

    # compute matrix elements
    ndof = 3
    V = np.einsum('jk,j,jl->kl', psi, (V_at_grid + U_at_grid) * W, psi)
    G3 = np.array(g_at_grid)[:, :ndof, :ndof]   # (n_pts, 3, 3)
    T = 0.5 * np.einsum('jki,jil,jnl,j->kn', dpsi, G3, dpsi, W)
    H = T + V
    # diagonalize Hamiltonian
    evals, evecs = np.linalg.eigh(H)
    print("Vibrational energy levels (cm⁻¹):")
    print(f"Ground state: {evals[0]:.2f} cm⁻¹")
    for n, E in enumerate(evals[:10]):
        print(f"  Level {n}: {(E-evals[0]):.2f} cm⁻¹")