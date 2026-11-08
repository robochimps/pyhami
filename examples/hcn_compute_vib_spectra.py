"""
Computes vibrational spectra for HCN using the VanMourik PES and the Podolsky
form of the KEO. An iResNet coordinate transformation is loaded from
HuggingFace and used to obtain improved accuracy.

The calculation is in iResNet flow-coordinate space q̃ = (q̃₁, q̃₂, q̃₃):
  q̃₁, q̃₂ — flow coordinates for the two stretch DOFs (r_CN, R_H)
  q̃₃       — flow coordinate for the bending angle γ

Basis:
  - Hermite functions for (q̃₁, q̃₂), 2-D with total-degree truncation
  - Legendre polynomials P̃_l(u),  u = q̃₃/xmax₃ ∈ [−1, 1]
    The angle flow coordinate is compressed to scale xmax₃ = 0.5 (from
    the iResNet architecture), so Gauss-Legendre on [−xmax₃, xmax₃]
    provides well-adapted quadrature and a natural bounded basis.

Integration:
  - Gauss-Hermite × Gauss-Hermite for (q̃₁, q̃₂), flat-measure correction
  - Gauss-Legendre for q̃₃ on [−xmax₃, xmax₃], flat measure

KEO: Podolsky form in flow-coordinate space.
  A = ¼ ∇_{q̃} ln det ĝ(q̃),  computed via JAX autodiff of det(g_vib).
  No Watson pseudo-potential is needed.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import jax
import jax.numpy as jnp
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss, legval, legder

jax.config.update("jax_enable_x64", True)

from pyhami.masses import molecular_masses, Atom
from pyhami.coords import xyz
from pyhami.molecules.hcn.coords import HCNIResNetTransformation
from pyhami.molecules.hcn.pes import VanMourik
from pyhami.core.keo import KEO
from pyhami.core.coords import TransformedCoordinateSystem
from utils import hermite_basis, podolsky_T_full


if __name__ == "__main__":
    # ── Molecule setup ────────────────────────────────────────────────────────
    masses      = molecular_masses([Atom.H, Atom.C, Atom.N])
    base_coords = xyz.Jacobi(masses)
    transf      = HCNIResNetTransformation()

    transf_coords = TransformedCoordinateSystem(base_coords, transf)
    pes = VanMourik(transf_coords)
    keo = KEO(transf_coords)

    batch_Gmat = jax.jit(jax.vmap(keo.Gmat))
    batch_pes  = jax.jit(jax.vmap(pes))

    # Podolsky det: 3×3 vibrational block of g in flow-coordinate space.
    def _det_gvib(q_tilde: jax.Array) -> jax.Array:
        nq = q_tilde.shape[0]
        return jnp.linalg.det(keo._gmat(q_tilde)[:nq, :nq])

    batch_det  = jax.jit(jax.vmap(_det_gvib))
    batch_grad = jax.jit(jax.vmap(jax.grad(_det_gvib)))

    # ── Quadrature ────────────────────────────────────────────────────────────
    # Increase pmax, l_max, n_s, n_a for better convergence.
    pmax  = 15    # truncation for 2-D Hermite (q̃₁, q̃₂) basis [weights 2, 2]
    l_max = 30   # max Legendre degree for q̃₃
    n_s   = 30   # Gauss-Hermite points per stretch flow DOF
    n_a   = 30   # Gauss-Legendre points for angle flow DOF

    # The HCN iResNet uses xmax = [10, 10, 0.5]; the angle flow coordinate
    # is compressed to scale xmax₃ = 0.5.  Gauss-Legendre on [−1, 1] is
    # mapped to [−xmax₃, xmax₃] for the quadrature.
    xmax3 = 0.5

    xi, wi = hermgauss(n_s)   # Gauss-Hermite abscissae/weights for q̃₁, q̃₂
    xa, wa = leggauss(n_a)    # Gauss-Legendre abscissae/weights on [−1, 1]

    q3_pts = xmax3 * xa       # quadrature points for q̃₃

    # Product grid in flow coordinates: shape (n_s, n_s, n_a) → (N, 3)
    g1, g2, g3 = np.meshgrid(xi, xi, q3_pts, indexing='ij')
    N = n_s * n_s * n_a
    x = np.stack([g1.ravel(), g2.ravel(), g3.ravel()], axis=-1)  # (N, 3)

    # u ∈ [−1, 1] at each grid point: u_g = q̃₃_g / xmax₃
    u_all = x[:, 2] / xmax3   # (N,)

    # ── Basis ─────────────────────────────────────────────────────────────────
    # 2-D Hermite in (q̃₁, q̃₂) with total-degree truncation (weights [2, 2]).
    t12 = x[:, :2]   # (N, 2) — q̃₁ and q̃₂ ARE the Gauss-Hermite abscissae
    psi12, dpsi12, _ = hermite_basis(t12, weights=[2, 2], pmax=pmax)
    # psi12  : (N, K12)
    # dpsi12 : (N, K12, 2)  — d/dq̃₁ and d/dq̃₂

    K12   = psi12.shape[1]
    n_leg = l_max + 1

    # Orthonormal Legendre: ψ̃_l(u) = √((2l+1)/2) P_l(u),  ⟨ψ̃_l, ψ̃_m⟩_du = δ_lm
    psi_leg  = np.zeros((N, n_leg))
    dpsi_leg = np.zeros((N, n_leg))   # d ψ̃_l / du at each grid point

    for l in range(n_leg):
        c    = np.zeros(n_leg);  c[l] = 1.0
        norm = np.sqrt((2*l + 1) / 2.0)
        psi_leg[:, l]  = norm * legval(u_all, c)
        dpsi_leg[:, l] = norm * legval(u_all, legder(c))

    # Full product basis: Φ_{(n,m),l}(q̃) = ψ_n(q̃₁) ψ_m(q̃₂) ψ̃_l(u)
    psi = (psi12[:, :, None] * psi_leg[:, None, :]).reshape(N, K12 * n_leg)  # (N, K)

    n_basis = psi.shape[1]
    print(f"Basis size: {n_basis}   Grid points: {N}")

    # Derivatives in flow coordinates (q̃₁, q̃₂, q̃₃):
    #   dΦ/dq̃₁ = dψ_n/dq̃₁ × ψ_m × ψ̃_l
    #   dΦ/dq̃₂ = ψ_n × dψ_m/dq̃₂ × ψ̃_l
    #   dΦ/dq̃₃ = ψ_n × ψ_m × (dψ̃_l/du) / xmax₃   [chain rule: du/dq̃₃ = 1/xmax₃]
    dp1 = dpsi12[:, :, 0, None] * psi_leg[:, None, :]              # (N, K12, n_leg)
    dp2 = dpsi12[:, :, 1, None] * psi_leg[:, None, :]
    dp3 = psi12[:, :, None]     * dpsi_leg[:, None, :] / xmax3

    dpsi = np.stack(
        [dp1.reshape(N, -1), dp2.reshape(N, -1), dp3.reshape(N, -1)],
        axis=-1,
    )   # (N, K, 3)

    # ── Integration weights ───────────────────────────────────────────────────
    # Gauss-Hermite: ∫ f exp(−t²) dt ≈ Σ wᵢ f(tᵢ).
    #   Flat measure in q̃₁, q̃₂: multiply by exp(q̃₁² + q̃₂²).
    # Gauss-Legendre on [−1,1]: ∫₋₁¹ f(u) du ≈ Σ wa_g f(xa_g).
    #   Flat measure in q̃₃ = xmax₃ u: multiply by xmax₃ (Jacobian).
    w1, w2, w3 = np.meshgrid(
        wi * np.exp(xi**2),
        wi * np.exp(xi**2),
        wa * xmax3,
        indexing='ij',
    )
    W = (w1 * w2 * w3).ravel()   # (N,)

    # ── Evaluate operators on grid ────────────────────────────────────────────
    G_full = np.array(batch_Gmat(x))        # (N, ≥3, ≥3)
    ndof   = 3
    G3     = G_full[:, :ndof, :ndof]        # (N, 3, 3) — vibrational block in cm⁻¹
    V_grid = np.array(batch_pes(x))         # (N,) in cm⁻¹

    # Podolsky A-vector: A = ¼ ∇_{q̃} ln det ĝ_vib
    detg  = np.array(batch_det(x))          # (N,)
    ddetg = np.array(batch_grad(x))         # (N, 3)
    A     = 0.25 * ddetg / detg[:, None]    # (N, 3)

    # ── Hamiltonian matrix elements ───────────────────────────────────────────
    T = podolsky_T_full(psi, dpsi, G3, A, W)
    V = np.einsum('jk,j,jl->kl', psi, V_grid * W, psi)

    H = T + V

    # ── Diagonalize ───────────────────────────────────────────────────────────
    evals, _ = np.linalg.eigh(H)

    E0 = evals[0]
    print("Vibrational energy levels (cm⁻¹) — Podolsky, iResNet + Hermite×Legendre:")
    print(f"  Ground state: {E0:.4f} cm⁻¹")
    for n, E in enumerate(evals[:10]):
        print(f"  Level {n:2d}: {E - E0:10.4f} cm⁻¹")
