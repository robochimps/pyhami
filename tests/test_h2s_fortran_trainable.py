"""Fortran PES under a trainable coordinate transformation.

H2S is the one molecule with two independent implementations of the same
surface, so the strongest available check is to compute the *same* gradient
with respect to the coordinate parameters through both and compare: pure-JAX
autodiff on one side, Enzyme-differentiated Fortran reached through an XLA FFI
``custom_vjp`` on the other.

Skipped automatically when the shared library has not been built
(``cd pyhami && bash build_all.sh``).
"""
from __future__ import annotations

import numpy as np
import pytest

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from pyhami.core.coords import TransformedCoordinateSystem
from pyhami.core.keo import KEO
from pyhami.masses import Atom, molecular_masses
from pyhami.molecules.h2s.coords import XYZCoords
from pyhami.molecules.h2s.coords.linear_opt import H2SLinearOptTransformation
from pyhami.molecules.h2s.pes import Tyuterev

try:
    from pyhami.molecules.h2s.pes import TyuterevFortran
    _fortran = TyuterevFortran(XYZCoords(molecular_masses([Atom.S, Atom.H, Atom.H])))
except Exception as exc:                      # library missing or unloadable
    _fortran = None
    _why = str(exc)

pytestmark = pytest.mark.skipif(
    _fortran is None, reason="libpes_ffi_h2s_tyuterev not built for this platform")


def _setup():
    base = XYZCoords(molecular_masses([Atom.S, Atom.H, Atom.H]))
    return base, Tyuterev(base), TyuterevFortran(base)


def _grid(n=64, seed=0):
    rng = np.random.default_rng(seed)
    q = np.array([1.3358387, 1.3358387, 1.6104242705]) + rng.normal(size=(n, 3)) * 0.03
    return jnp.asarray(q)


def test_values_agree():
    _, py, fo = _setup()
    Q = _grid()
    a = jax.jit(jax.vmap(py))(Q)
    b = jax.jit(jax.vmap(fo))(Q)
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-10, atol=1e-8)


def test_coordinate_gradients_agree():
    """Enzyme against JAX autodiff, first derivatives w.r.t. q."""
    _, py, fo = _setup()
    Q = _grid()
    ga = jax.jit(jax.vmap(jax.grad(py)))(Q)
    gb = jax.jit(jax.vmap(jax.grad(fo)))(Q)
    np.testing.assert_allclose(np.asarray(ga), np.asarray(gb), rtol=1e-7, atol=1e-6)


def _loss_factory(base, pes0, x, n_levels=8):
    """Lowest-n sum of a small Watson Hamiltonian, as a function of transf."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from utils import hermite_basis

    psi, dpsi, _ = hermite_basis(np.asarray(x), weights=[2, 2, 1], pmax=6)
    psi, dpsi = jnp.asarray(psi), jnp.asarray(dpsi)

    def loss(transf, w):
        tc = TransformedCoordinateSystem(base, transf)
        keo = KEO(tc)
        pes = pes0.rebind(tc)                    # never rebuild inside a trace
        G = jax.vmap(keo.Gmat)(x)[:, :3, :3]
        U = jax.vmap(keo.pseudo)(x)
        V = jax.vmap(pes)(x)
        Vm = psi.T @ (((V + U) * w)[:, None] * psi)
        h = (G * w[:, None, None]) @ jnp.swapaxes(dpsi, 1, 2)
        H = 0.5 * jnp.einsum("nkd,ndl->kl", dpsi, h) + Vm
        return jnp.sum(jnp.linalg.eigvalsh(0.5 * (H + H.T))[:n_levels])

    return loss


def test_parameter_gradients_agree_across_backends():
    """The acceptance gate: d(loss)/d(a, b) through both PES backends."""
    from numpy.polynomial.hermite import hermgauss

    base, py, fo = _setup()
    xs, ws = hermgauss(10)
    xb, wb = hermgauss(12)
    g = np.meshgrid(xs, xs, xb, indexing="ij")
    x = jnp.asarray(np.stack(g, -1).reshape(-1, 3))
    w = np.prod(np.meshgrid(ws, ws, wb, indexing="ij"), axis=0).flatten()
    w = jnp.asarray(w * np.exp(np.sum(np.asarray(x) ** 2, axis=1)))

    transf = H2SLinearOptTransformation(trainable=True)
    ga = jax.grad(_loss_factory(base, py, x))(transf, w)
    gb = jax.grad(_loss_factory(base, fo, x))(transf, w)

    for name in ("a", "b"):
        p, q = np.asarray(getattr(ga, name)), np.asarray(getattr(gb, name))
        assert np.all(np.isfinite(q)), f"non-finite gradient in {name}"
        np.testing.assert_allclose(q, p, rtol=1e-6, atol=1e-4)
