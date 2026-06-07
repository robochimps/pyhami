"""
Computes vibrational spectra for H2S using the Tyuterev PES. Optimized shifting
and scaling parameters for a linear transformation are used to construct a grid
around the equilibrium geometry. The shift is the equilibrium geometry itself, while the scaling is the square root of the ratio of the effective mass to the vibrational frequency for each mode.
"""
from pyhami.core import keo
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
    def _det_gvib(x: jax.Array) -> jax.Array:
        nq = x.shape[0]
        return jnp.linalg.det(keo_transformed._gmat(x)[:nq+3, :nq+3]) # rotations matter

    batch_det_gvib      = jax.jit(jax.vmap(_det_gvib))
    batch_grad_det_gvib = jax.jit(jax.vmap(jax.grad(_det_gvib)))

    xi, w = hermgauss(20)
    xb, wb = hermgauss(40)
    grids = np.meshgrid(*([xi] * 2 + [xb]), indexing="ij")
    w = np.prod(np.meshgrid(*([w] * 2 + [wb]), indexing="ij"), axis=0).flatten()
    x = np.stack(grids, axis=-1).reshape(-1, 3)
    exp_factor = np.exp(np.sum(x**2, axis=1))   # (n_pts,)
    W = w * exp_factor

 

    # compute Hermite basis functions 
    psi, dpsi, _ = hermite_basis(x, weights=[2, 2, 1], pmax=15)
    # compute kinetic and potential energy matrices
    ndof   = 3
    G_full = np.array(batch_Gmat_transformed(x))          # (N, 9, 9) — full Gmat in x̃
    G3     = G_full[:, :ndof, :ndof]          # (N, 3, 3) — vibrational block Ĝ

    detg   = np.array(batch_det_gvib(x))      # (N,)      — det ĝ_vib(x̃)
    ddetg  = np.array(batch_grad_det_gvib(x)) # (N, 3)    — ∇_{x̃} det ĝ_vib

    V_at_x = np.array(batch_pes(x))           # (N,)      — PES in cm⁻¹

    # ── Podolsky A-vector: A(x̃) = ¼ ∇_{x̃} ln det ĝ ──────────────────────────
    A = -0.25 * np.einsum("g,ga->ga", 1.0 / detg, ddetg)   # (N, 3)

    # ── Effective Podolsky G-tensors (all in flow-coordinate space) ───────────
    # gvib1_{kl} = Ĝ_{kl}              (same matrix as Watson; no new AD chain)
    # gvib2_k    = (Ĝ A)_k             cross vector
    # gvib3      = A^T Ĝ A             scalar
    gvib1 = G3                                                    # (N, 3, 3)
    gvib2 = np.einsum("gkl,gl->gk",   G3, A)                     # (N, 3)
    gvib3 = np.einsum("gk,gkl,gl->g", A,  G3, A)                 # (N,)

    # ── Kinetic energy matrix (Podolsky — no Watson pseudo needed) ────────────
    keo_vib_transformed = (
        np.einsum("gik,gkl,gjl,g->ij", dpsi, gvib1, dpsi, W)
        + np.einsum("gik,gk,gj,g->ij",  dpsi, gvib2, psi,  W)
        + np.einsum("gi,gk,gjk,g->ij",  psi,  gvib2, dpsi, W)
        + np.einsum("gi,g,gj,g->ij",    psi,  gvib3, psi,  W)
    )
    T = 0.5 * keo_vib_transformed

    # ── Potential energy matrix ───────────────────────────────────────────────
    V = np.einsum("jk,j,jl->kl", psi, V_at_x * W, psi)

    # ── Diagonalize ───────────────────────────────────────────────────────────
    H = T + V
    evals, evecs = np.linalg.eigh(H)

    # diagonalize 
    evals, evecs = np.linalg.eigh(H)
    print("Ground state: {:.4f} cm⁻¹".format(evals[0]))
    print("Transformed Hamiltonian - vibrational energies (cm⁻¹):", evals[:10]-evals[0])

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
    print("Ground state: {:.4f} cm⁻¹".format(evals_original[0]))
    print("Original Hamiltonian - vibrational energies (cm⁻¹):", evals_original[:10]-evals_original[0])
    exit(0)
