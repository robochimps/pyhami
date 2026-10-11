"""Rotational matrix elements in the Wang-symmetrised symmetric-top basis.

For a given total angular momentum J the rotational basis is the complete set
of 2J+1 symmetric-top functions |J,k>, k = -J..J, recombined into real
(Wang) combinations |J,k,tau>:

    k = 0 :  |J,0,tau>  =  i^tau |J,0>,                     tau = J mod 2
    k > 0 :  |J,k,tau>  =  i^tau (-1)^sigma / sqrt(2)
                            * ( |J,k> + (-1)^(J+k+tau) |J,-k> ),  tau = 0, 1

with sigma = (k mod 3) * tau (the TROVE phase convention).  For a linear
molecule only the k = 0 function is kept.  The magnetic quantum number m is
omitted: field-free energies do not depend on it.

The Hamiltonian depends on the Euler angles only through the molecule-fixed
angular-momentum components J_x, J_y, J_z, so all rotational matrix elements
follow from angular-momentum algebra — no grid is needed.  Molecule-fixed
components obey the anomalous commutation relations [J_x, J_y] = -i J_z, so
the ladder operators act "backwards":

    J_+ |J,k> = sqrt(J(J+1) - k(k-1)) |J,k-1>
    J_- |J,k> = sqrt(J(J+1) - k(k+1)) |J,k+1>
    J_x = (J_- + J_+) / 2,   J_y = i (J_- - J_+) / 2,   J_z |J,k> = k |J,k>

Ported from ``flows/symtop_me.py`` (same conventions and phases, rewritten
with explicit matrices).

Usage
-----
::

    from utils.symtop import rotational_matrix_elements

    rot = rotational_matrix_elements(J=1)
    rot.overlap   # (n_rot, n_rot)        <J,k',tau'|J,k,tau>
    rot.jj        # (3, 3, n_rot, n_rot)  <J,k',tau'|J_a J_b|J,k,tau>
    rot.ij        # (3, n_rot, n_rot)     i <J,k',tau'|J_a|J,k,tau>
    rot.ktau      # list of (k, tau) labels, one per basis function
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RotationalMatrixElements:
    """Real-valued rotational matrix elements for one value of J."""

    J: int
    ktau: list[tuple[int, int]]   # (k, tau) label of each Wang function
    overlap: np.ndarray           # (n_rot, n_rot)
    jj: np.ndarray                # (3, 3, n_rot, n_rot)  J_a J_b
    ij: np.ndarray                # (3, n_rot, n_rot)     i J_a

    @property
    def n_rot(self) -> int:
        return len(self.ktau)


def angular_momentum_matrices(J: int) -> np.ndarray:
    """Molecule-fixed J_x, J_y, J_z in the |J,k> basis, k = -J..J.

    Returns an array of shape (3, 2J+1, 2J+1) with element
    ``[a, k1 + J, k2 + J] = <J,k1| J_a |J,k2>``.
    """
    k = np.arange(-J, J + 1)
    n = 2 * J + 1
    j_plus = np.zeros((n, n))    # J_+ |k> -> |k-1>
    j_minus = np.zeros((n, n))   # J_- |k> -> |k+1>
    for i, kk in enumerate(k):
        if kk - 1 >= -J:
            j_plus[i - 1, i] = np.sqrt(J * (J + 1) - kk * (kk - 1))
        if kk + 1 <= J:
            j_minus[i + 1, i] = np.sqrt(J * (J + 1) - kk * (kk + 1))

    jx = 0.5 * (j_minus + j_plus)
    jy = 0.5j * (j_minus - j_plus)
    jz = np.diag(k).astype(complex)
    return np.array([jx, jy, jz])


def wang_coefficients(J: int, linear: bool = False):
    """Wang functions as combinations of |J,k>.

    Returns ``(ktau, W)`` where ``ktau`` lists the (k, tau) labels and
    ``W[k + J, i]`` is the coefficient of |J,k> in Wang function ``i``.
    """
    if linear:
        ktau = [(0, J % 2)]
    else:
        ktau = [(0, J % 2)] + [(k, tau) for k in range(1, J + 1) for tau in (0, 1)]

    W = np.zeros((2 * J + 1, len(ktau)), dtype=complex)
    for i, (k, tau) in enumerate(ktau):
        phase = 1j**tau                     # tau = 1 functions carry a factor i
        if k == 0:
            W[J, i] = phase
            continue
        sigma = (k % 3) * tau
        c_plus = (-1.0) ** sigma / np.sqrt(2.0)
        c_minus = c_plus * (-1.0) ** (J + k + tau)
        W[J + k, i] = phase * c_plus
        W[J - k, i] = phase * c_minus
    return ktau, W


def _real(m: np.ndarray, what: str) -> np.ndarray:
    max_imag = np.max(np.abs(m.imag))
    assert max_imag < 1e-12, f"{what} is not real-valued (max |imag| = {max_imag:.2e})"
    return m.real


def rotational_matrix_elements(J: int, linear: bool = False) -> RotationalMatrixElements:
    """Overlap, J_a J_b and i J_a matrix elements in the Wang basis for one J."""
    ktau, W = wang_coefficients(J, linear)
    Wh = W.conj().T
    j = angular_momentum_matrices(J)                     # (3, 2J+1, 2J+1)

    overlap = Wh @ W
    jj = np.einsum("ki,abkl,lj->abij", W.conj(), j[:, None] @ j[None, :], W)
    ij = 1j * np.einsum("ki,akl,lj->aij", W.conj(), j, W)

    return RotationalMatrixElements(
        J=J,
        ktau=ktau,
        overlap=_real(overlap, "<J,k',tau'|J,k,tau>"),
        jj=_real(jj, "<J,k',tau'|J_a J_b|J,k,tau>"),
        ij=_real(ij, "i<J,k',tau'|J_a|J,k,tau>"),
    )
