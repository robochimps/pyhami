"""
Computes vibrational spectra for H2S using the Tyuterev PES. Optimized shifting
and scaling parameters for a linear transformation are used to construct a grid
around the equilibrium geometry. The shift is the equilibrium geometry itself, while the scaling is the square root of the ratio of the effective mass to the vibrational frequency for each mode.
"""
from pyhami.masses import molecular_masses, Atom
from pyhami.molecules.h2co.pes.AlRefaie import poten
from pyhami.molecules.h2s import params
from pyhami.molecules.h2s.coords import XYZCoords
from pyhami.molecules.h2s.coords.iresnet import H2SIResNetTransformation
from pyhami.molecules.h2s.coords.linear_opt import H2SLinearTransformation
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
import jax
import jax.numpy as jnp
from utils import hermite_basis

jax.config.update("jax_enable_x64", True)

def _jac_x(model, x_batch, **kwargs):
    def jac(x):
        return jax.jacrev(model, argnums=0)(x, **kwargs)
    return jax.vmap(jac, in_axes=0)(x_batch)


def _grad_log_abs_det_jac_x(model, x_batch, **kwargs):
    def det(x):
        return jnp.log(jnp.abs(jnp.linalg.det(jax.jacrev(model, argnums=0)(x, **kwargs))))
    return jax.vmap(jax.grad(det), in_axes=0)(x_batch)

def _abs_det_jac_x(model, x_batch, **kwargs):
    def det(x):
        return jnp.abs(jnp.linalg.det(jax.jacrev(model, argnums=0)(x, **kwargs)))
    return jax.vmap(det, in_axes=0)(x_batch)

def _grad_abs_det_jac_x(model, x_batch, **kwargs):
    def det(x):
        return jnp.abs(jnp.linalg.det(jax.jacrev(model, argnums=0)(x, **kwargs)))
    return jax.vmap(jax.grad(det), in_axes=0)(x_batch)

def _compute_podolsky_keo_from_g(model_x, r, gvib, detg, ddetg,psi, dpsi, W):
    df = _jac_x(model_x, r)

    det = _abs_det_jac_x(model_x, r)
    ddet = _grad_abs_det_jac_x(model_x, r)
    idet = 1.0 / det
    
    A = (0.5 * jnp.einsum('g,ga->ga',idet,ddet) + jnp.einsum('g,ga->ga',-(1/4)*detg**(-1),ddetg))
    gvib1 = jnp.einsum('gka,gab,glb->gkl',df,gvib,df)
    gvib2 = jnp.einsum('gka,gab,gb->gk',df,gvib,A)
    gvib3 = jnp.einsum('ga,gab,gb->g',A,gvib,A)

    keo_vib = (
            jnp.einsum("gik,gkl...,gjl,g->ij...", dpsi, gvib1, dpsi, W)
            + jnp.einsum("gik,gk...,gj,g->ij...", dpsi, gvib2, psi, W)
            + jnp.einsum("gi,gk...,gjk,g->ij...", psi, gvib2, dpsi, W)
            + jnp.einsum("gi,g...,gj,g->ij...", psi, gvib3, psi, W)
        )

    return 0.5 * keo_vib

def _compute_keo_from_g(model_x, r, gvib, psi, dpsi, W):
    df = _jac_x(model_x, r)
    dlog_det = _grad_log_abs_det_jac_x(model_x, r)
    gvib1 = jnp.einsum("gka,gab...,glb->gkl...", df, gvib, df)
    gvib2 = 0.5 * jnp.einsum("gka,gab...,gb->gk...", df, gvib, dlog_det)
    gvib3 = 0.5 * jnp.einsum("ga,gab...,gkb->gk...", dlog_det, gvib, df)
    gvib4 = 0.25 * jnp.einsum("ga,gab...,gb->g...", dlog_det, gvib, dlog_det)
    #gcor = jnp.einsum("gka,ga...->gk...", df, gcor)

    keo_vib = (
        jnp.einsum("gik,gkl...,gjl,g->ij...", dpsi, gvib1, dpsi, W)
        + jnp.einsum("gik,gk...,gj,g->ij...", dpsi, gvib2, psi, W)
        + jnp.einsum("gi,gk...,gjk,g->ij...", psi, gvib3, dpsi, W)
        + jnp.einsum("gi,g...,gj,g->ij...", psi, gvib4, psi, W)
    )
    #keo_cor = jnp.einsum(
     #       "gik,gk...,gj,g->ij...", dpsi, gcor, psi, W
      #  ) - jnp.einsum("gi,gk...,gjk,g->ij...", psi, gcor, dpsi, W)
    #keo_rot = jnp.einsum("gi,gj,g...,g->ij...", psi, psi, grot, W)
    return keo_vib

if __name__ == "__main__":
    masses = molecular_masses([Atom.S, Atom.H, Atom.H])
    base_coords = XYZCoords(masses)
    pes_base = Tyuterev(base_coords)
    #transf = H2SLinearTransformation()
    transf = H2SIResNetTransformation()
    transf_coords = TransformedCoordinateSystem(base_coords, transf)

    # construct KEO, pseudo and potential directly in the transformed coordinates
    keo_transformed = KEO(transf_coords)
    batch_Gmat_transformed = jax.jit(jax.vmap(keo_transformed.Gmat))

    batch_pseudo_transformed = jax.jit(jax.vmap(keo_transformed.pseudo))
    
    pes = Tyuterev(transf_coords)
    batch_pes = jax.jit(jax.vmap(pes))
    # generate grid — need n^3 >> n_basis to avoid rank deficiency
    # pmax=10, weights=[2,2,1] → 91 basis functions; 15^3=3375 >> 91
    xi, w = hermgauss(20)
    xb, wb = hermgauss(40)
    grids = np.meshgrid(*([xi] * 2 + [xb]), indexing="ij")
    w = np.prod(np.meshgrid(*([w] * 2 + [wb]), indexing="ij"), axis=0).flatten()

    x = np.stack(grids, axis=-1).reshape(-1, 3)

    # compute Hermite basis functions 
    psi, dpsi, _ = hermite_basis(x, weights=[2, 2, 1], pmax=20)
    # compute kinetic and potential energy matrices
    g_at_grid = batch_Gmat_transformed(x)
    U_at_grid = batch_pseudo_transformed(x)
    p_at_grid = batch_pes(x)
    # Gauss-Hermite weights integrate against exp(-||x||²); convert to flat measure
    exp_factor = np.exp(np.sum(x**2, axis=1))   # (n_pts,)
    W = w * exp_factor

    # compute matrix elements
    ndof = 3
    G3 = np.array(g_at_grid)[:, :ndof, :ndof]   # (n_pts, 3, 3)
    H = 0.5 * np.einsum('jki,jil,jnl,j->kn', dpsi, G3, dpsi, W) + np.einsum('jk,j,jl,j->kl', psi, U_at_grid+p_at_grid, psi, W)
    # diagonalize 
    evals, evecs = np.linalg.eigh(H)
    print("Transformed Hamiltonian - vibrational energies (cm⁻¹):", evals[:10])
    # Compute keo and pseudo in the original coordinates for comparison
    keo_original = KEO(base_coords)
    batch_Gmat_original = jax.jit(jax.vmap(keo_original.Gmat))
    batch_detGmat_original = jax.jit(jax.vmap(keo_original.Detgmat))
    batch_ddetGmat_original = jax.jit(jax.vmap(jax.grad(keo_original.Detgmat)))

    batch_pseudo_original = jax.jit(jax.vmap(keo_original.pseudo))

    pes_original = Tyuterev(base_coords)
    batch_energy_original = jax.jit(jax.vmap(pes_original))
    
    r = transf.inverse(x)  # Map grid points back to original coordinates
    print("min range in original coords:", r.min(axis=0), "max r range in original coords:", r.max(axis=0))

    model_x = lambda x: transf.forward(x)
    g = batch_Gmat_original(r)
    detg = batch_detGmat_original(r)
    ddetg = batch_ddetGmat_original(r)
    gvib = np.array(g)[:, :ndof, :ndof]
    
    T_original = _compute_podolsky_keo_from_g(model_x, r, gvib, detg, ddetg, psi, dpsi, W)

    pes_original_at_r = batch_energy_original(r)
    H_original = T_original + np.einsum('jk,j,jl,j->kl', psi, pes_original_at_r, psi, W)
    # diagonalize original Hamiltonian
    evals_original, evecs_original = np.linalg.eigh(H_original)
    print("Original Hamiltonian - vibrational energies (cm⁻¹):", evals_original[:10])
    exit(0)
    # compute difference
    assert np.allclose(T, T_original, atol=1e-10), f"KEO mismatch! Max error = {float(np.abs(T - T_original).max()):.3e}"
    print("✓ KEOs agree to 1e-10")