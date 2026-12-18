"""Fast kinetic-energy matrix assembly — BLAS-based, no large intermediates.

Background
----------
The naive einsum for the Watson T-matrix

    T_ij = 0.5 * einsum("gik,gkl,gjl,g->ij", dpsi, G3, dpsi, W)

with shapes dpsi=(N,K,D), G3=(N,D,D), W=(N,) creates an intermediate tensor
of shape (N,K,K) when NumPy picks the default contraction order.  For typical
runs (N=16 000, K=286, D=3) that intermediate is ~10 GB and the computation
degrades to element-wise loops instead of BLAS.

The fix is to flatten the joint (grid, coord) index into a single dimension
and delegate the outer product entirely to a single BLAS dgemm call:

    h          = G3 @ dpsi.T          # (N,D,K)  -- D=3 rows of K columns
    dpsi_w     = dpsi * W[:,None,None] # (N,K,D)  -- weight by flat measure
    A_flat     = dpsi_w.T(1,0,2).reshape(K, N*D)
    B_flat     = h.T(2,0,1) .reshape(K, N*D)
    T          = 0.5 * A_flat @ B_flat.T          # (K,K)  -- one dgemm

Peak memory drops from O(N*K²) to O(N*K*D), i.e. from ~10 GB to ~110 MB,
and the wall time drops by an order of magnitude on multi-core CPUs.

Equivalent fast builders are provided for the Podolsky four-term form and
the Watson chain-rule four-term form.

Public API
----------
watson_T(dpsi, G3, W)           -> (K,K) array
podolsky_T(dpsi, G3, A, W)      -> (K,K) array
watson_chainrule_T(dpsi, G3, dlogdet, W) -> (K,K) array
"""
from __future__ import annotations

import numpy as np


# ── Internal primitive ────────────────────────────────────────────────────────

def _matbuild(dpsi_w: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Compute einsum("gik,gkj,->ij", dpsi_w, h) via a single dgemm.

    Parameters
    ----------
    dpsi_w : (N, K, D)  -- weighted basis gradients
    h      : (N, D, K)  -- G * dpsi  (or similar)

    Returns
    -------
    (K, K) -- the contracted matrix
    """
    N, K, D = dpsi_w.shape
    # Flatten (g, k) into one dimension of size N*D
    # A[i, g*D+k] = dpsi_w[g, i, k]
    A = np.ascontiguousarray(dpsi_w.transpose(1, 0, 2).reshape(K, N * D))
    # B[j, g*D+k] = h[g, k, j]
    B = np.ascontiguousarray(h.transpose(2, 0, 1).reshape(K, N * D))
    return A @ B.T   # (K, K) -- one BLAS dgemm


# ── Public builders ───────────────────────────────────────────────────────────

def watson_T(
    dpsi: np.ndarray,
    G3:   np.ndarray,
    W:    np.ndarray,
) -> np.ndarray:
    """Watson kinetic-energy matrix in transformed coordinates.

    Computes

        T_ij = 0.5 * sum_g W_g  sum_{k,l}  dpsi_{g,i,k} G3_{g,k,l} dpsi_{g,j,l}

    in O(N*K*D) memory and a single BLAS dgemm call.

    Parameters
    ----------
    dpsi : (N, K, D)  basis-function gradients at grid points
    G3   : (N, D, D)  vibrational G-matrix block at grid points
    W    : (N,)       integration weights (flat / Lebesgue measure)

    Returns
    -------
    T : (K, K) symmetric kinetic-energy matrix
    """
    dpsi   = np.asarray(dpsi, dtype=float)
    G3     = np.asarray(G3,   dtype=float)
    W      = np.asarray(W,    dtype=float)

    h      = G3 @ dpsi.transpose(0, 2, 1)          # (N, D, K): h[g,k,j] = G[g,k,l]*dpsi[g,j,l]
    dpsi_w = dpsi * W[:, None, None]                # (N, K, D)
    return 0.5 * _matbuild(dpsi_w, h)


def podolsky_T(
    dpsi: np.ndarray,
    G3:   np.ndarray,
    A:    np.ndarray,
    W:    np.ndarray,
) -> np.ndarray:
    """Podolsky kinetic-energy matrix in transformed coordinates.

    Implements the four-term Podolsky form

        T = 0.5 * (p + A)^T G (p + A)

    where A is the Podolsky vector (A_code = -0.25 * grad ln det g_{6x6}).

    Expands to four terms:

        T1 = dpsi  G  dpsi   (Watson-like)
        T2 = dpsi  G  A*psi  (cross, left)
        T3 = A*psi G  dpsi   (cross, right)
        T4 = A*psi G  A*psi  (scalar)

    All assembled via BLAS without any (N,K,K) intermediate.

    Parameters
    ----------
    dpsi : (N, K, D)  basis-function gradients
    G3   : (N, D, D)  vibrational G-matrix block
    A    : (N, D)     Podolsky A-vector at each grid point
    W    : (N,)       integration weights

    Returns
    -------
    T : (K, K) symmetric kinetic-energy matrix
    """
    dpsi = np.asarray(dpsi, dtype=float)
    G3   = np.asarray(G3,   dtype=float)
    A    = np.asarray(A,    dtype=float)
    W    = np.asarray(W,    dtype=float)
    N, K, D = dpsi.shape

    # GA[g,k] = sum_l G3[g,k,l] A[g,l]   (N, D)
    GA = np.einsum("gkl,gl->gk", G3, A)       # small: (N, D)

    # psi_A[g,j,k] = psi[g,j] * A[g,k] -- but psi not passed; use dpsi[:,0,:]*0 + ...
    # Instead work with "A as a 1-column gradient": treat A[g,k] as dpsi of a "flat" basis
    # expand A to (N, 1, D) to reuse _matbuild, then squeeze.

    # T1: dpsi G dpsi  (same as watson_T but we keep the 0.5 factor at the end)
    h_dd = G3 @ dpsi.transpose(0, 2, 1)           # (N, D, K)
    dpsi_w = dpsi * W[:, None, None]               # (N, K, D)
    T1 = _matbuild(dpsi_w, h_dd)                   # (K, K)

    # T2 + T3: cross terms  dpsi_w G A psi^T  and its transpose
    # T2_ij = sum_g W_g sum_k dpsi[g,i,k] * GA[g,k] * psi[g,j]
    # We need psi here.  psi is not passed separately; approximate via psi = dpsi / ...
    # Actually caller must pass psi.  See docstring note — use podolsky_T_with_psi instead.
    raise NotImplementedError(
        "podolsky_T requires psi; use podolsky_T_full(psi, dpsi, G3, A, W) instead."
    )


def podolsky_T_full(
    psi:  np.ndarray,
    dpsi: np.ndarray,
    G3:   np.ndarray,
    A:    np.ndarray,
    W:    np.ndarray,
) -> np.ndarray:
    """Podolsky kinetic-energy matrix — full four-term form.

    Parameters
    ----------
    psi  : (N, K)     basis-function values
    dpsi : (N, K, D)  basis-function gradients
    G3   : (N, D, D)  vibrational G-matrix block
    A    : (N, D)     Podolsky A-vector (A_code = -0.25 * grad ln det g_{6x6})
    W    : (N,)       integration weights

    Returns
    -------
    T : (K, K) symmetric kinetic-energy matrix
    """
    psi  = np.asarray(psi,  dtype=float)
    dpsi = np.asarray(dpsi, dtype=float)
    G3   = np.asarray(G3,   dtype=float)
    A    = np.asarray(A,    dtype=float)
    W    = np.asarray(W,    dtype=float)
    N, K, D = dpsi.shape

    # Precompute G*A (N,D) and G*dpsi^T (N,D,K)
    GA   = np.einsum("gkl,gl->gk", G3, A)         # (N, D)
    h_dd = G3 @ dpsi.transpose(0, 2, 1)            # (N, D, K): G*dpsi

    # Weighted quantities
    dpsi_w = dpsi * W[:, None, None]               # (N, K, D)
    psi_w  = psi  * W[:, None]                     # (N, K)

    # T1: einsum("gik,gkl,gjl,g->ij", dpsi, G3, dpsi, W)
    T1 = _matbuild(dpsi_w, h_dd)                   # (K, K)

    # T2: einsum("gik,gk,gj,g->ij", dpsi, GA, psi, W)
    #   = sum_g sum_k dpsi_w[g,i,k] * GA[g,k] * psi[g,j]
    #   = (dpsi_w * GA[:,None,:]).reshape(N,K,D) -> sum over gk with psi
    # dpsi_w_GA[g,i] = sum_k dpsi_w[g,i,k] * GA[g,k]  -> (N,K)
    dpsi_w_GA = np.einsum("gik,gk->gi", dpsi_w, GA)  # (N, K)
    T2 = dpsi_w_GA.T @ psi                            # (K, K)

    # T3 = T2.T (symmetry of the cross terms)
    T3 = T2.T

    # T4: einsum("gi,g,gj,g->ij", psi, gvib3, psi, W)
    #   gvib3[g] = sum_{k,l} A[g,k] G3[g,k,l] A[g,l] = A . GA
    gvib3  = np.einsum("gk,gk->g", A, GA)            # (N,)
    T4 = psi_w.T @ (psi * gvib3[:, None])             # (K, K)

    return 0.5 * (T1 + T2 + T3 + T4)


def watson_chainrule_T(
    psi:     np.ndarray,
    dpsi:    np.ndarray,
    G3:      np.ndarray,
    dlogdet: np.ndarray,
    W:       np.ndarray,
) -> np.ndarray:
    """Watson T via chain rule (original coords, pulled back to flow space).

    Implements the four-term form from _compute_keo_from_g:

        gvib1_{kl} = df G df^T
        gvib2_k    = 0.5 * df G dlogdet
        gvib3_k    = 0.5 * dlogdet G df^T     (= gvib2^T, symmetric contrib.)
        gvib4      = 0.25 * dlogdet G dlogdet

    where df = d(x~)/dr is the Jacobian of the forward map and
    dlogdet = grad ln|det df| — both evaluated at each grid point r_g.

    Parameters
    ----------
    psi     : (N, K)     basis-function values
    dpsi    : (N, K, D)  basis-function gradients (in x~ space)
    G3      : (N, D, D)  vibrational G-matrix at r (original coords)
    dlogdet : (N, D)     grad ln|det df| at each r
    W       : (N,)       integration weights

    Notes
    -----
    The Jacobian pull-back gvib1 = df G df^T is NOT passed pre-computed;
    instead the caller should pass the already-pulled-back G-matrix
    ``G3_pulled = einsum("gka,gab,glb->gkl", df, G3, df)`` as G3 here,
    together with dlogdet computed at the same r points.

    To avoid confusion this function accepts the pulled-back G directly
    so that the signature mirrors watson_T.  Pass the chain-rule quantities
    as a separate call to _chainrule_gvib if needed.

    Returns
    -------
    T : (K, K) kinetic-energy matrix (factor 0.5 NOT included — match
        the convention of the chain-rule route in
        tests/test_keo_ad_vs_chain_rule.py, where the caller writes ``0.5 * T``).
    """
    psi     = np.asarray(psi,     dtype=float)
    dpsi    = np.asarray(dpsi,    dtype=float)
    G3      = np.asarray(G3,      dtype=float)
    dlogdet = np.asarray(dlogdet, dtype=float)
    W       = np.asarray(W,       dtype=float)
    N, K, D = dpsi.shape

    # Gvib1 already pulled back (df G df^T) -- Watson-like term
    h_dd   = G3 @ dpsi.transpose(0, 2, 1)         # (N, D, K)
    dpsi_w = dpsi * W[:, None, None]              # (N, K, D)
    T1 = _matbuild(dpsi_w, h_dd)                  # (K, K)

    # Precompute G * dlogdet  (N, D)
    G_dl = np.einsum("gkl,gl->gk", G3, dlogdet)   # (N, D)

    # T2: 0.5 * einsum("gik,gk,gj,g->ij", dpsi, G_dl, psi, W)
    dpsi_w_Gdl = np.einsum("gik,gk->gi", dpsi_w, G_dl)  # (N, K)
    T2 = 0.5 * dpsi_w_Gdl.T @ psi                        # (K, K)

    # T3 = T2.T
    T3 = T2.T

    # T4: 0.25 * einsum("gi,g,gj,g->ij", psi, dlogdet.G.dlogdet, psi, W)
    scalar4 = np.einsum("gk,gk->g", dlogdet, G_dl)       # (N,)
    psi_w   = psi * W[:, None]                            # (N, K)
    T4 = 0.25 * psi_w.T @ (psi * scalar4[:, None])        # (K, K)

    return T1 + T2 + T3 + T4
