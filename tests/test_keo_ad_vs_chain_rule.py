"""H2S vibrational Hamiltonian in flow coordinates: AD route vs chain rule.

Let q = (r1, r2, alpha) be the valence coordinates of H2S, q~ = f(q) the flow
coordinates produced by an iResNet coordinate transformation f, and J = df/dq
its Jacobian.  The vibrational Hamiltonian matrix in a basis {phi_i(q~)} of
Hermite product functions can be built in two independent ways:

* **AD route.**  pyhami composes f with the valence coordinate system
  (:class:`~pyhami.core.coords.TransformedCoordinateSystem`) and JAX
  differentiates through the composition, giving the G-matrix G~(q~), the
  pseudopotential U~(q~) and det g~(q~) directly in flow coordinates.
* **Chain rule.**  The point is mapped back, q = f^{-1}(q~), the G-matrix
  G(q), U(q) and det g(q) are evaluated in valence coordinates, and the
  transformation enters explicitly through J, |det J| and its gradient.

Both routes are checked for the two forms of the kinetic energy operator
(KEO):

* **Podolsky form**, T = 1/2 sum_kl <(d_k + A_k) phi_i | G~_kl | (d_l + A_l) phi_j>,
  with A = -1/4 grad ln det g~.  The two routes are equal point by point, so
  the matrices agree to machine precision.
* **Watson form**, T = 1/2 sum_kl <d_k phi_i | G~_kl | d_l phi_j> + <phi_i | U~ | phi_j>.
  The chain-rule expression differs from the AD integrand by a total
  derivative, so the matrices agree only once the quadrature integrates that
  derivative exactly; the grid below is chosen so that it does.

Finally the Watson and Podolsky matrices describe the same operator, so their
eigenvalues (the vibrational energy levels) must agree.

The flow is randomly initialised from a fixed key rather than downloaded from
HuggingFace: the identities hold for any smooth bijection, and the test then
runs offline.  It replaces the scripts ``h2s_spectra_watson_analytic_vs_ad.py``
and ``h2s_spectra_podolsky_analytic_vs_ad.py``, which printed both spectra for
comparison by eye.

Run from the repo root::

    PYTHONPATH=src pytest tests/test_keo_ad_vs_chain_rule.py -v
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.polynomial.hermite import hermgauss

from pyhami.coords import xy2
from pyhami.core.coords import TransformedCoordinateSystem
from pyhami.core.keo import KEO
from pyhami.masses import Atom, molecular_masses
from pyhami.molecules.h2s.coords.iresnet import H2SIResNetTransformation
from pyhami.molecules.h2s.pes import Azzam
from utils import hermite_basis

jax.config.update("jax_enable_x64", True)

N_DOF = 3
# Gauss-Hermite points per flow coordinate (q~1, q~2, q~3).  With fewer
# points the Watson matrices still differ at the 1e-12 relative level.
N_QUAD = (14, 14, 18)
# Basis: products phi_n1(q~1) phi_n2(q~2) phi_n3(q~3) of Hermite functions
# with polyad number 2 n1 + 2 n2 + n3 <= P_MAX  (30 functions).
POLYAD_WEIGHTS = (2, 2, 1)
P_MAX = 6

# Random flow around the H2S equilibrium.  The input layer maps
# q - xref in [lo, hi] (Å, Å, rad) onto (-1, 1).
FLOW_CONFIG = {
    "model_type": "iresnet", "n_dof": N_DOF, "nblocks": 2,
    "features": [8, 8, N_DOF],
    "xref": [1.3358387, 1.3358387, 1.6104242705],
    "intervals": [[-0.4, 0.8], [-0.4, 0.8], [-0.8, 0.8]],
    "a": [15.0] * N_DOF, "b": [-15.0] * N_DOF, "xmax": [4.0] * N_DOF,
}


def _quadrature():
    """Product Gauss-Hermite grid in q~ and weights for the flat measure dq~."""
    nodes, weights = zip(*(hermgauss(n) for n in N_QUAD))
    x = np.stack(np.meshgrid(*nodes, indexing="ij"), axis=-1).reshape(-1, N_DOF)
    w = np.prod(np.meshgrid(*weights, indexing="ij"), axis=0).ravel()
    return x, w * np.exp(np.sum(x**2, axis=1))


def _vmap(fn, pts):
    return np.asarray(jax.jit(jax.vmap(fn))(pts))


@pytest.fixture(scope="module")
def hamiltonians():
    """Watson and Podolsky Hamiltonian matrices, AD route and chain rule."""
    transf = H2SIResNetTransformation.from_model(FLOW_CONFIG, key=1)
    base = xy2.Valence(molecular_masses([Atom.S, Atom.H, Atom.H]))
    keo_flow = KEO(TransformedCoordinateSystem(base, transf))
    keo_base = KEO(base)

    x, w = _quadrature()                       # flow coordinates q~
    psi, dpsi, _ = hermite_basis(x, weights=list(POLYAD_WEIGHTS), pmax=P_MAX)
    q = _vmap(transf.inverse, x)               # valence coordinates q
    v = _vmap(Azzam(base), q)                  # potential, cm^-1

    def overlap(f):                            # <phi_i | f | phi_j>
        return np.einsum("gi,g,gj->ij", psi, f * w, psi)

    def kinetic(g1, g2, g3):
        # <d phi_i| g1 |d phi_j> + <d phi_i| g2 |phi_j> + <phi_i| g2 |d phi_j> + <phi_i| g3 |phi_j>
        return (np.einsum("gik,gkl,gjl,g->ij", dpsi, g1, dpsi, w)
                + np.einsum("gik,gk,gj,g->ij", dpsi, g2, psi, w)
                + np.einsum("gi,gk,gjk,g->ij", psi, g2, dpsi, w)
                + overlap(g3))

    # AD route: everything evaluated in flow coordinates
    g_flow = _vmap(keo_flow.Gmat, x)[:, :N_DOF, :N_DOF]
    u_flow = _vmap(keo_flow.pseudo, x)

    def det_g_flow(xx):                        # vibrational + rotational block
        return jnp.linalg.det(keo_flow._gmat(xx)[: 2 * N_DOF, : 2 * N_DOF])

    a_flow = -0.25 * _vmap(jax.grad(det_g_flow), x) / _vmap(det_g_flow, x)[:, None]
    zeros_vec, zeros = np.zeros((len(x), N_DOF)), np.zeros(len(x))

    watson_ad = 0.5 * kinetic(g_flow, zeros_vec, zeros) + overlap(u_flow + v)
    podolsky_ad = 0.5 * kinetic(
        g_flow,
        np.einsum("gkl,gl->gk", g_flow, a_flow),
        np.einsum("gk,gkl,gl->g", a_flow, g_flow, a_flow),
    ) + overlap(v)

    # Chain rule: base quantities at q, transformation through J = df/dq
    g = _vmap(keo_base.Gmat, q)[:, :N_DOF, :N_DOF]
    u = _vmap(keo_base.pseudo, q)
    det_g, grad_det_g = _vmap(keo_base.Detgmat, q), _vmap(jax.grad(keo_base.Detgmat), q)
    jac = _vmap(jax.jacrev(transf.forward), q)

    def abs_det_jac(qq):
        return jnp.abs(jnp.linalg.det(jax.jacrev(transf.forward)(qq)))

    grad_ln_det_jac = _vmap(jax.grad(lambda qq: jnp.log(abs_det_jac(qq))), q)
    g_tilde = np.einsum("gka,gab,glb->gkl", jac, g, jac)        # J G J^T

    # Watson: phi / sqrt|det J| picks up 1/2 grad ln|det J|
    b = 0.5 * grad_ln_det_jac
    watson_cr = 0.5 * kinetic(
        g_tilde,
        np.einsum("gka,gab,gb->gk", jac, g, b),
        np.einsum("ga,gab,gb->g", b, g, b),
    ) + overlap(v + u)

    # Podolsky: A = 1/2 grad|det J| / |det J| - 1/4 grad det g / det g
    c = 0.5 * grad_ln_det_jac - 0.25 * grad_det_g / det_g[:, None]
    podolsky_cr = 0.5 * kinetic(
        g_tilde,
        np.einsum("gka,gab,gb->gk", jac, g, c),
        np.einsum("ga,gab,gb->g", c, g, c),
    ) + overlap(v)

    return {"watson": (watson_ad, watson_cr), "podolsky": (podolsky_ad, podolsky_cr)}


def _max_rel_diff(a, b):
    return np.abs(a - b).max() / np.abs(a).max()


def test_podolsky_ad_matches_chain_rule(hamiltonians):
    """Podolsky matrices agree element by element (identical integrands)."""
    ad, cr = hamiltonians["podolsky"]
    assert _max_rel_diff(ad, cr) < 1e-12


def test_watson_ad_matches_chain_rule(hamiltonians):
    """Watson matrices agree once the quadrature integrates the total derivative."""
    ad, cr = hamiltonians["watson"]
    assert _max_rel_diff(ad, cr) < 1e-10


def test_watson_and_podolsky_energy_levels_agree(hamiltonians):
    """Both KEO forms give the same vibrational energy levels (cm^-1)."""
    e_watson = np.linalg.eigvalsh(hamiltonians["watson"][0])
    e_podolsky = np.linalg.eigvalsh(hamiltonians["podolsky"][0])
    np.testing.assert_allclose(e_watson, e_podolsky, rtol=0, atol=1e-6)
