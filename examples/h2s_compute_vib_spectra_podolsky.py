"""Vibrational spectra of H₂S — Podolsky kinetic energy operator.

Mirrors ``h2s_compute_vib_spectra.py`` exactly but replaces the Watson form

    T_Watson = ½ ⟨∂φ_i/∂x̃ | Ĝ(x̃) | ∂φ_j/∂x̃⟩ + ⟨φ_i | U(x̃) | φ_j⟩

with the Podolsky form, expressed directly in flow-coordinate space x̃:

    T_Pod = ½ ⟨∂φ_i/∂x̃ + A·φ_i | Ĝ | ∂φ_j/∂x̃ + A·φ_j⟩

where the Podolsky A-vector is

    A(x̃) = −¼ ∇_{x̃} ln det ĝ(x̃)

and ĝ(x̃) is the vibration + rotation block (6×6) of the metric tensor in flow
coordinates.  The G-matrix Ĝ = ĝ⁻¹
is the same quantity computed in the Watson script, so no extra AD chain is
introduced.  The Watson pseudo-potential U is not needed: the cross terms
involving A replace it exactly.

Usage
-----
    cd /path/to/repo && python examples/h2s_compute_vib_spectra_podolsky.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import jax
import jax.numpy as jnp
from numpy.polynomial.hermite import hermgauss

jax.config.update("jax_enable_x64", True)

from pyhami.masses import molecular_masses, Atom
from pyhami.molecules.h2s.coords import XYZCoords
from pyhami.molecules.h2s.coords.iresnet import H2SIResNetTransformation
from pyhami.molecules.h2s.pes import Tyuterev
from pyhami.core.keo import KEO
from pyhami.core.coords import TransformedCoordinateSystem
from utils import hermite_basis


if __name__ == "__main__":
    # ── Molecular setup ───────────────────────────────────────────────────────
    masses        = molecular_masses([Atom.S, Atom.H, Atom.H])
    base_coords   = XYZCoords(masses)
    transf        = H2SIResNetTransformation()
    transf_coords = TransformedCoordinateSystem(base_coords, transf)

    # KEO and PES in transformed coordinates — same objects as Watson script
    keo = KEO(transf_coords)
    pes = Tyuterev(transf_coords)

    batch_Gmat = jax.jit(jax.vmap(keo.Gmat))
    batch_pes  = jax.jit(jax.vmap(pes))

    # det(g) in flow coordinates — 6×6 vibration + rotation block (the
    # rotational part matters).  Used to build A(x̃) = −¼ ∇_{x̃} ln det ĝ.
    def _det_gvib(x: jax.Array) -> jax.Array:
        nq = x.shape[0]
        return jnp.linalg.det(keo._gmat(x)[:nq + 3, :nq + 3])

    batch_det_gvib      = jax.jit(jax.vmap(_det_gvib))
    batch_grad_det_gvib = jax.jit(jax.vmap(jax.grad(_det_gvib)))

    # ── Grid (identical to h2s_compute_vib_spectra.py) ────────────────────────
    xi, w  = hermgauss(20)
    xb, wb = hermgauss(40)
    grids  = np.meshgrid(*([xi] * 2 + [xb]), indexing="ij")
    w_3d   = np.prod(np.meshgrid(*([w] * 2 + [wb]), indexing="ij"), axis=0).flatten()
    x      = np.stack(grids, axis=-1).reshape(-1, 3)

    # Hermite basis functions in flow-coordinate space
    psi, dpsi, _ = hermite_basis(x, weights=[2, 2, 1], pmax=15)

    # Flat (Lebesgue) measure: GH weights absorb exp(-||x||²), multiply back
    W = w_3d * np.exp(np.sum(x ** 2, axis=1))

    # ── Evaluate all quantities at grid points ────────────────────────────────
    ndof   = 3
    G_full = np.array(batch_Gmat(x))          # (N, 9, 9) — full Gmat in x̃
    G3     = G_full[:, :ndof, :ndof]          # (N, 3, 3) — vibrational block Ĝ

    detg   = np.array(batch_det_gvib(x))      # (N,)      — det ĝ(x̃), 6×6 block
    ddetg  = np.array(batch_grad_det_gvib(x)) # (N, 3)    — ∇_{x̃} det ĝ

    V_at_x = np.array(batch_pes(x))           # (N,)      — PES in cm⁻¹

    # ── Podolsky A-vector: A(x̃) = −¼ ∇_{x̃} ln det ĝ ─────────────────────────
    A = -0.25 * np.einsum("g,ga->ga", 1.0 / detg, ddetg)   # (N, 3)

    # ── Effective Podolsky G-tensors (all in flow-coordinate space) ───────────
    # gvib1_{kl} = Ĝ_{kl}              (same matrix as Watson; no new AD chain)
    # gvib2_k    = (Ĝ A)_k             cross vector
    # gvib3      = A^T Ĝ A             scalar
    gvib1 = G3                                                    # (N, 3, 3)
    gvib2 = np.einsum("gkl,gl->gk",   G3, A)                     # (N, 3)
    gvib3 = np.einsum("gk,gkl,gl->g", A,  G3, A)                 # (N,)

    # ── Kinetic energy matrix (Podolsky — no Watson pseudo needed) ────────────
    keo_vib = (
        np.einsum("gik,gkl,gjl,g->ij", dpsi, gvib1, dpsi, W)
        + np.einsum("gik,gk,gj,g->ij",  dpsi, gvib2, psi,  W)
        + np.einsum("gi,gk,gjk,g->ij",  psi,  gvib2, dpsi, W)
        + np.einsum("gi,g,gj,g->ij",    psi,  gvib3, psi,  W)
    )
    T = 0.5 * keo_vib

    # ── Potential energy matrix ───────────────────────────────────────────────
    V = np.einsum("jk,j,jl->kl", psi, V_at_x * W, psi)

    # ── Diagonalize ───────────────────────────────────────────────────────────
    H = T + V
    evals, evecs = np.linalg.eigh(H)

    print("Vibrational energy levels (cm⁻¹) — Podolsky form:")
    print(f"  Ground state: {evals[0]:.4f} cm⁻¹")
    E0 = evals[0]
    print("Ground state: {:.4f} cm⁻¹".format(E0))
    for n, E in enumerate(evals[:10]):
        print(f"  Level {n:2d}: {E - E0:10.4f} cm⁻¹")
