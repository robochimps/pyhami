"""Rovibrational spectra of H₂S — optimised (IResNet) coordinates, Podolsky form.

Extends ``h2s_compute_vib_spectra_podolsky.py`` from J = 0 to any J.  The
Hamiltonian in flow coordinates x̃ is

    H = T_vib + V
        + ½ Σ_ab  G_ab(x̃) J_a J_b                         (rotation)
        + ½ Σ_λa  (p_λ G_λa(x̃) + G_λa(x̃) p_λ) J_a        (Coriolis)

where T_vib is the Podolsky vibrational KEO of the J = 0 script, J_a are the
molecule-fixed angular-momentum components, and all G-blocks come from the
same full G-matrix ``keo.Gmat`` (vibrational: [:3, :3], Coriolis: [:3, 3:6],
rotational: [3:6, 3:6]).

Basis:  φ_i(x̃) |J,k,τ⟩ — the Hermite product basis of the J = 0 script times
the 2J+1 Wang-symmetrised symmetric-top functions (``utils/symtop.py``).
Every term is (operator in x̃) × (1, J_a or J_a J_b), so each matrix element
factorises into a vibrational integral on the grid times an exact rotational
matrix element:

    ⟨φ_i,r| ½ G_ab J_a J_b |φ_j,s⟩  =  ½ ⟨φ_i|G_ab|φ_j⟩ · ⟨r|J_a J_b|s⟩
    ⟨φ_i,r| Coriolis |φ_j,s⟩         =  ½ C^a_ij · i⟨r|J_a|s⟩,
        C^a_ij = Σ_λ ∫ G_λa (∂_λφ_i φ_j − φ_i ∂_λφ_j) dx̃

The Podolsky A-vector cancels in the antisymmetric Coriolis integral and does
not enter the rotational term, so only T_vib needs it.

Frame: the molecule-fixed axes are set by a frame wrapped around the base
coordinates (``pyhami.core.frames``).  J = 0 energies do not depend on it;
for J > 0 all frames converge to the same energies, but convergence with the
vibrational basis differs.  The Eckart frame (default) minimises the Coriolis
coupling near equilibrium.

Usage
-----
    cd /path/to/repo && python examples/h2s_compute_rovib_spectra.py [J] [frame]

    J      total angular momentum (default 1)
    frame  eckart (default) | pas | bisector
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import jax
import jax.numpy as jnp
from numpy.polynomial.hermite import hermgauss
from scipy import optimize

jax.config.update("jax_enable_x64", True)

from pyhami.masses import molecular_masses, Atom
from pyhami.coords import xy2
from pyhami.molecules.h2s.coords.iresnet import H2SIResNetTransformation
from pyhami.molecules.h2s.pes import Azzam
from pyhami.core.keo import KEO
from pyhami.core.coords import TransformedCoordinateSystem
from pyhami.core.frames import Eckart, PAS
from utils import hermite_basis
from utils.symtop import rotational_matrix_elements


if __name__ == "__main__":
    # --smoke: tiny basis and grid, only to check that the script works
    SMOKE = "--smoke" in sys.argv
    args  = [a for a in sys.argv[1:] if a != "--smoke"]
    J     = int(args[0]) if len(args) > 0 else 1
    FRAME = args[1].lower() if len(args) > 1 else "eckart"
    PMAX   = 4 if SMOKE else 15
    N_QUAD = (8, 10) if SMOKE else (20, 40)   # Gauss-Hermite points: stretches, bend

    # ── Molecular setup ───────────────────────────────────────────────────────
    masses      = molecular_masses([Atom.S, Atom.H, Atom.H])
    base_coords = xy2.Valence(masses)       # (r1, r2, alpha), bisector frame
    transf      = H2SIResNetTransformation()

    # Equilibrium geometry (physical coordinates) — reference for the frame
    pes_phys = Azzam(base_coords)
    q_eq = optimize.minimize(
        lambda q: float(pes_phys(jnp.array(q))),
        x0=[1.34, 1.34, 1.6],
        jac=lambda q: np.array(jax.grad(pes_phys)(jnp.array(q))),
    ).x

    # Molecule-fixed frame: a rotation of the Cartesian coordinates
    if FRAME == "eckart":
        frame_coords = Eckart(base_coords, q_eq)
    elif FRAME == "pas":
        frame_coords = PAS(base_coords, q_eq)
    elif FRAME == "bisector":
        frame_coords = base_coords        # frame built into xy2.Valence
    else:
        raise ValueError(f"unknown frame {FRAME!r}; use eckart, pas or bisector")

    # KEO in flow coordinates, in the chosen frame.  The PES depends only on
    # the internal coordinates, so it does not need the frame.
    keo = KEO(TransformedCoordinateSystem(frame_coords, transf))
    pes = Azzam(TransformedCoordinateSystem(base_coords, transf))

    batch_Gmat = jax.jit(jax.vmap(keo.Gmat))
    batch_pes  = jax.jit(jax.vmap(pes))

    # det(g), 6×6 vibration + rotation block — for the Podolsky A-vector
    def _det_gvib(x: jax.Array) -> jax.Array:
        nq = x.shape[0]
        return jnp.linalg.det(keo._gmat(x)[:nq + 3, :nq + 3])

    batch_det_gvib      = jax.jit(jax.vmap(_det_gvib))
    batch_grad_det_gvib = jax.jit(jax.vmap(jax.grad(_det_gvib)))

    # ── Grid and vibrational basis (identical to the J = 0 script) ────────────
    xi, w  = hermgauss(N_QUAD[0])
    xb, wb = hermgauss(N_QUAD[1])
    grids  = np.meshgrid(*([xi] * 2 + [xb]), indexing="ij")
    w_3d   = np.prod(np.meshgrid(*([w] * 2 + [wb]), indexing="ij"), axis=0).flatten()
    x      = np.stack(grids, axis=-1).reshape(-1, 3)

    psi, dpsi, _ = hermite_basis(x, weights=[2, 2, 1], pmax=PMAX)
    n_vib = psi.shape[1]

    # Flat (Lebesgue) measure: GH weights absorb exp(-||x||²), multiply back
    W = w_3d * np.exp(np.sum(x ** 2, axis=1))

    # ── Rotational basis: exact matrix elements, no grid ──────────────────────
    rot   = rotational_matrix_elements(J)
    n_rot = rot.n_rot

    print(f"J = {J}, frame = {FRAME}, q_eq = {np.round(q_eq, 6)}")
    print(f"basis: {n_vib} vibrational × {n_rot} rotational = {n_vib * n_rot} functions")

    # ── Evaluate all quantities at grid points ────────────────────────────────
    ndof   = 3
    G_full = np.array(batch_Gmat(x))                  # (N, 9, 9) full G-matrix
    G_vib  = G_full[:, :ndof, :ndof]                  # (N, 3, 3) vibrational
    G_cor  = G_full[:, :ndof, ndof:ndof + 3]          # (N, 3, 3) Coriolis  [λ, a]
    G_rot  = G_full[:, ndof:ndof + 3, ndof:ndof + 3]  # (N, 3, 3) rotational [a, b]

    detg   = np.array(batch_det_gvib(x))              # (N,)
    ddetg  = np.array(batch_grad_det_gvib(x))         # (N, 3)
    V_at_x = np.array(batch_pes(x))                   # (N,) PES in cm⁻¹

    # All vibrational matrix elements are grid integrals of the form
    #     ∫ f_i(x̃) w(x̃) g_j(x̃) dx̃  ≈  Σ_g f_gi · (w_g W_g) · g_gj
    # i.e. one matrix product per term.
    def integral(f: np.ndarray, w: np.ndarray, g: np.ndarray) -> np.ndarray:
        return f.T @ ((w * W)[:, None] * g)

    dpsi_k = [dpsi[:, :, k] for k in range(ndof)]    # ∂_k φ_i on the grid, (N, n_vib)

    # ── Vibrational KEO + PES (Podolsky, as in the J = 0 script) ──────────────
    A     = -0.25 * np.einsum("g,ga->ga", 1.0 / detg, ddetg)   # (N, 3)
    gvib2 = np.einsum("gkl,gl->gk",   G_vib, A)
    gvib3 = np.einsum("gk,gkl,gl->g", A, G_vib, A)

    T_vib = sum(integral(dpsi_k[k], G_vib[:, k, l], dpsi_k[l])
                for k in range(ndof) for l in range(ndof))
    cross = sum(integral(dpsi_k[k], gvib2[:, k], psi) for k in range(ndof))
    T_vib = 0.5 * (T_vib + cross + cross.T + integral(psi, gvib3, psi))

    V = integral(psi, V_at_x, psi)

    # ── Rotational and Coriolis integrals over the vibrational basis ──────────
    # Grot_me[a, b] = ⟨φ_i| G_ab |φ_j⟩
    Grot_me = np.array([[integral(psi, G_rot[:, a, b], psi) for b in range(3)]
                        for a in range(3)])

    # C_cor[a] = Σ_λ ∫ G_λa (∂_λφ_i φ_j − φ_i ∂_λφ_j)   (antisymmetric in i, j)
    D     = np.array([sum(integral(dpsi_k[k], G_cor[:, k, a], psi) for k in range(ndof))
                      for a in range(3)])
    C_cor = D - np.transpose(D, (0, 2, 1))

    # ── Assemble H in the product basis, index = i_vib * n_rot + i_rot ────────
    H = np.kron(T_vib + V, rot.overlap)
    for a in range(3):
        for b in range(3):
            H += 0.5 * np.kron(Grot_me[a, b], rot.jj[a, b])
        H += 0.5 * np.kron(C_cor[a], rot.ij[a])

    # ── Diagonalize ───────────────────────────────────────────────────────────
    evals, evecs = np.linalg.eigh(H)

    # Zero-point energy from the J = 0 block in the same vibrational basis
    E0 = np.linalg.eigvalsh(T_vib + V)[0]

    # Dominant rotational function of each state (k ≈ K_a when z is the a axis)
    rot_weight = np.sum(evecs.reshape(n_vib, n_rot, -1) ** 2, axis=0)   # (n_rot, n_states)
    labels     = [rot.ktau[r] for r in np.argmax(rot_weight, axis=0)]

    print(f"Zero-point energy (J = 0): {E0:.4f} cm⁻¹")
    print(f"Lowest J = {J} term values (cm⁻¹, relative to the zero-point energy):")
    print("    n      E - E0      k  tau")
    for n, (E, (k, tau)) in enumerate(zip(evals[:20], labels)):
        print(f"  {n:3d}  {E - E0:10.4f}   {k:3d}  {tau:3d}")

    if not SMOKE:
        np.save(f"h2s_rovib_energies_J{J}_{FRAME}.npy", evals)
