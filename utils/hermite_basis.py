"""Minimal truncated Hermite product basis — pure NumPy.

Given evaluation points, per-dimension weights, and a maximum weighted
degree ``pmax``, builds the multi-index set

    K = { (n_1, …, n_D) : sum_d  w_d * n_d  <=  pmax }

and evaluates the orthonormal Hermite product basis

    Phi_k(x) = prod_d  phi_{k_d}(x_d)

where the 1-D basis functions are the physicists' Hermite functions

    phi_n(x) = H_n(x) * exp(-x^2/2) / sqrt(2^n * n! * sqrt(pi))

Their derivative satisfies the recurrence

    phi_n'(x) = sqrt(2n) * phi_{n-1}(x) - x * phi_n(x)

Usage
-----
::

    import numpy as np
    from pyhami.core.hermite_basis import hermite_basis

    x   = np.random.randn(100, 3)         # 100 points in 3D
    psi, dpsi, quanta = hermite_basis(x, weights=[2, 2, 1], pmax=10)
    # psi   : (100, n_basis)
    # dpsi  : (100, n_basis, 3)
    # quanta: (n_basis, 3)
"""
from __future__ import annotations

import itertools
import math

import numpy as np


def hermite_basis(
    x: np.ndarray,
    weights: list[float],
    pmax: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Truncated Hermite product basis and its gradient.

    Parameters
    ----------
    x : ndarray, shape (n_pts, n_dims)
        Evaluation points.
    weights : sequence of float, length n_dims
        Degree weight ``w_d`` for each dimension.
    pmax : float
        Truncation threshold — include multi-indices where
        ``sum(w_d * n_d) <= pmax``.

    Returns
    -------
    psi : ndarray, shape (n_pts, n_basis)
        Basis function values.
    dpsi : ndarray, shape (n_pts, n_basis, n_dims)
        Gradient of basis values.
    quanta : ndarray of int, shape (n_basis, n_dims)
        Retained multi-indices, one row per basis function.
    """
    x       = np.asarray(x, dtype=float)
    weights = np.asarray(weights, dtype=float)
    n_pts, n_dims = x.shape

    # ── 1. Multi-index set ────────────────────────────────────────────────────
    nmax   = [int(pmax / w) for w in weights]
    ranges = [np.arange(n + 1) for n in nmax]
    all_quanta = np.array(list(itertools.product(*ranges)))   # all combinations
    mask   = (all_quanta @ weights) <= pmax
    quanta = all_quanta[mask]                                 # (n_basis, n_dims)

    # ── 2. 1-D basis functions for every dimension ────────────────────────────
    sqsqpi = np.sqrt(np.sqrt(np.pi))    # (pi)^(1/4)

    phi1d  = []   # phi1d[d]  : ndarray shape (N_d, n_pts)
    dphi1d = []   # dphi1d[d] : ndarray shape (N_d, n_pts)

    for d in range(n_dims):
        xd    = x[:, d]                         # (n_pts,)
        gauss = np.exp(-0.5 * xd ** 2)          # (n_pts,)
        N     = int(quanta[:, d].max()) + 1     # orders needed: 0 … N-1

        phi  = np.empty((N, n_pts))
        dphi = np.empty((N, n_pts))

        for n in range(N):
            norm      = 1.0 / (np.sqrt(2.0 ** n * math.factorial(n)) * sqsqpi)
            coeffs    = np.zeros(n + 1)
            coeffs[n] = norm
            phi[n]    = np.polynomial.hermite.hermval(xd, coeffs) * gauss
            # phi_n'(x) = sqrt(2n)*phi_{n-1}(x) - x*phi_n(x)
            dphi[n]   = (np.sqrt(2.0 * n) * phi[n - 1] if n > 0 else 0.0) - xd * phi[n]

        phi1d.append(phi)
        dphi1d.append(dphi)

    # ── 3. Product basis ──────────────────────────────────────────────────────
    # phi_all[d, i, k] = phi_{quanta[k, d]}(x[i, d])
    phi_all = np.stack(
        [phi1d[d][quanta[:, d]].T for d in range(n_dims)],   # each (n_pts, n_basis)
        axis=0,
    )  # (n_dims, n_pts, n_basis)

    psi = np.prod(phi_all, axis=0)   # (n_pts, n_basis)

    # dpsi[:, :, d] = dphi_d * prod_{d'≠d} phi_{d'}
    dpsi = np.empty((n_pts, quanta.shape[0], n_dims))
    for d in range(n_dims):
        factors = np.where(
            np.arange(n_dims)[:, None, None] == d,
            dphi1d[d][quanta[:, d]].T[None, :, :],   # (1, n_pts, n_basis)
            phi_all,                                   # (n_dims, n_pts, n_basis)
        )
        dpsi[:, :, d] = np.prod(factors, axis=0)

    return psi, dpsi, quanta
