"""Tests for pyhami.core.frames (Eckart and PAS frames).

Pure JAX: no Fortran libraries needed.  Groups:

* frame conditions       — CoM, Eckart conditions, diagonal inertia tensor,
                           proper rotations, internal coordinates unchanged
* restrictions           — PAS refuses symmetric tops / linear molecules,
                           Eckart refuses linear references
* J = 0 invariance       — vibrational G block, det(g), pseudo-potential
* derivatives            — vs finite differences; solvers agree to 3rd order;
                           Taylor-mode (jet) vs nested forward mode
* frame-dependent blocks — Eckart kills the vib-rot g block at q_ref;
                           PAS diagonalises the rot-rot g block everywhere
* plumbing               — jit/vmap, per-frame solver settings, composition
                           with TransformedCoordinateSystem, trainable guard
* vibrojet cross-check   — skipped when vibrojet is not installed
"""
import numpy as np
import pytest
import jax
import jax.numpy as jnp
from jax.experimental import jet

from pyhami.masses import molecular_masses as mm, Atom as A
from pyhami.core.keo import KEO
from pyhami.core.coords import TransformedCoordinateSystem, LinearTransformation
from pyhami.core.frames import Eckart, EckartMethod, PAS, inertia_tensor
from pyhami.molecules.h2s.coords import XYZCoords as H2S
from pyhami.molecules.ocs.coords import XYZCoords as OCS
from pyhami.molecules.hcn.coords import JacobiCoords
from pyhami.molecules.h2o2.coords import XYZTCoords
from pyhami.molecules.h2co.coords import X2YZCoords
from pyhami.molecules.nh3.coords import X3YCoords
from pyhami.molecules.ch3f.coords import RAlphaSymTau

jax.config.update("jax_enable_x64", True)

METHODS = [m.value for m in EckartMethod]

# name: (coordinate system factory, reference geometry, is asymmetric top)
MOLECULES = {
    "h2s":  (lambda: H2S(mm([A.S, A.H, A.H])), [1.336, 1.336, 1.61], True),
    "h2co": (lambda: X2YZCoords(mm([A.C, A.O, A.H, A.H])), [1.205, 1.10, 1.10, 2.12, 2.12, np.pi], True),
    "h2o2": (lambda: XYZTCoords(mm([A.O, A.O, A.H, A.H])), [1.45, 0.96, 0.96, 1.75, 1.75, 1.95], True),
    "hcn":  (lambda: JacobiCoords(mm([A.H, A.C, A.N])), [1.155, 1.65, 0.4], True),
    "nh3":  (lambda: X3YCoords(mm([A.N, A.H, A.H, A.H])), [1.012, 1.012, 1.012, 0.0, 0.0, 0.38], False),
    "ch3f": (lambda: RAlphaSymTau(mm([A.C, A.F, A.H, A.H, A.H])),
             [1.38, 1.09, 1.09, 1.09, 1.89, 1.89, 1.89, 0.0, 0.0], False),
}
ASYMMETRIC = [k for k, v in MOLECULES.items() if v[2]]


def _setup(name):
    factory, q_ref, _ = MOLECULES[name]
    return factory(), jnp.array(q_ref, dtype=jnp.float64)


def _displaced(q_ref, n=4, scale=0.05, seed=0):
    rng = np.random.default_rng(seed)
    return jnp.asarray(np.asarray(q_ref) + scale * rng.standard_normal((n, len(q_ref))))


def _frames(base, q_ref, name):
    out = {f"eckart-{m}": Eckart(base, q_ref, m) for m in METHODS}
    if MOLECULES[name][2]:
        out["pas"] = PAS(base, q_ref)
    return out


def _distances(xyz):
    return jnp.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)


# ---------------------------------------------------------------------------
# Frame conditions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", list(MOLECULES))
def test_frames_are_proper_rotations_of_base(name):
    base, q_ref = _setup(name)
    for label, frame in _frames(base, q_ref, name).items():
        for q in _displaced(q_ref):
            xyz0 = base(q)
            xyz = frame(q)
            R = frame.rotation_matrix(xyz0)
            np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12, err_msg=label)
            np.testing.assert_allclose(jnp.linalg.det(R), 1.0, atol=1e-12, err_msg=label)
            np.testing.assert_allclose(xyz, xyz0 @ R.T, atol=1e-12, err_msg=label)
            np.testing.assert_allclose(frame.masses @ xyz, 0.0, atol=1e-12, err_msg=label)
            np.testing.assert_allclose(_distances(xyz), _distances(xyz0), atol=1e-12, err_msg=label)


@pytest.mark.parametrize("name", list(MOLECULES))
@pytest.mark.parametrize("method", METHODS)
def test_eckart_conditions(name, method):
    base, q_ref = _setup(name)
    frame = Eckart(base, q_ref, method)
    for q in _displaced(q_ref, scale=0.1):
        np.testing.assert_allclose(frame.eckart_residual(q), 0.0, atol=1e-11)
    # at the reference geometry the frame coincides with the reference
    np.testing.assert_allclose(frame(q_ref), frame.xyz_ref, atol=1e-12)


@pytest.mark.parametrize("name", ASYMMETRIC)
@pytest.mark.parametrize("rep", ["Ir", "IIr", "IIIr"])
def test_pas_diagonal_inertia_and_axis_order(name, rep):
    base, q_ref = _setup(name)
    frame = PAS(base, q_ref, rep)
    # body axis (x, y, z) -> index into ascending moments (a, b, c)
    order = {"Ir": (1, 2, 0), "IIr": (2, 0, 1), "IIIr": (0, 1, 2)}[rep]
    for q in _displaced(q_ref):
        I = inertia_tensor(frame(q), frame.masses)
        np.testing.assert_allclose(I - jnp.diag(jnp.diag(I)), 0.0, atol=1e-11)
        moments = jnp.sort(jnp.linalg.eigvalsh(I))
        np.testing.assert_allclose(jnp.diag(I), moments[jnp.array(order)], rtol=1e-12)


def test_pas_continuous_near_reference():
    base, q_ref = _setup("h2s")
    frame = PAS(base, q_ref)
    np.testing.assert_allclose(frame(q_ref + 1e-7), frame(q_ref), atol=1e-6)


@pytest.mark.parametrize("name", ["h2s", "h2co", "h2o2", "hcn"])
def test_inverse_unchanged(name):
    base, q_ref = _setup(name)
    try:
        base.inverse(base(q_ref))
    except NotImplementedError:
        pytest.skip(f"{name} base has no inverse()")
    for label, frame in _frames(base, q_ref, name).items():
        for q in _displaced(q_ref):
            np.testing.assert_allclose(frame.inverse(frame(q)), base.inverse(base(q)),
                                       atol=1e-10, err_msg=label)


# ---------------------------------------------------------------------------
# Restrictions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["nh3", "ch3f"])
def test_pas_rejects_symmetric_tops(name):
    base, q_ref = _setup(name)
    with pytest.raises(ValueError, match="symmetric top"):
        PAS(base, q_ref)
    Eckart(base, q_ref)   # Eckart is fine


def test_linear_reference_rejected():
    base = OCS(mm([A.C, A.O, A.S]))
    q_lin = jnp.array([1.158, 1.566, np.pi])
    with pytest.raises(ValueError, match="linear"):
        Eckart(base, q_lin)
    with pytest.raises(ValueError):
        PAS(base, q_lin)
    Eckart(base, jnp.array([1.158, 1.566, 2.8]))   # bent reference is fine


def test_check_diagnostics():
    base, q_ref = _setup("h2o2")
    q = _displaced(q_ref, n=8, scale=0.1)
    e = Eckart(base, q_ref).check(q)
    assert e["max_residual"] < 1e-11 and np.isfinite(e["max_cond"])
    p = PAS(base, q_ref).check(q)
    assert 0.0 < p["min_gap"] < 1.0


# ---------------------------------------------------------------------------
# J = 0 invariance
# ---------------------------------------------------------------------------

def _vib_quantities(cs, q):
    k = KEO(cs)
    nq = q.shape[0]
    return np.asarray(k.Gmat(q)[:nq, :nq]), float(k.Detgmat(q))


@pytest.mark.parametrize("name", list(MOLECULES))
def test_vibrational_G_and_det_frame_invariant(name):
    base, q_ref = _setup(name)
    for q in _displaced(q_ref, n=2):
        G0, d0 = _vib_quantities(base, q)
        for label, frame in _frames(base, q_ref, name).items():
            G, d = _vib_quantities(frame, q)
            np.testing.assert_allclose(G, G0, rtol=1e-10, atol=1e-10, err_msg=label)
            np.testing.assert_allclose(d, d0, rtol=1e-10, err_msg=label)


@pytest.mark.parametrize("name,labels", [
    ("h2s", None),                                  # all frames incl. exp_kappa
    ("h2co", ["eckart-quaternion", "pas"]),
    ("nh3", ["eckart-quaternion"]),
])
def test_pseudo_potential_frame_invariant(name, labels):
    base, q_ref = _setup(name)
    q = _displaced(q_ref, n=1)[0]
    U0 = float(jax.jit(KEO(base).pseudo)(q))
    for label, frame in _frames(base, q_ref, name).items():
        if labels is not None and label not in labels:
            continue
        U = float(jax.jit(KEO(frame).pseudo)(q))
        np.testing.assert_allclose(U, U0, rtol=1e-9, atol=1e-10, err_msg=label)


# ---------------------------------------------------------------------------
# Derivatives
# ---------------------------------------------------------------------------

def _fd_jacobian(f, q, h=1e-5):
    cols = []
    for i in range(q.shape[0]):
        dq = jnp.zeros_like(q).at[i].set(h)
        cols.append((f(q + dq) - f(q - dq)) / (2 * h))
    return jnp.stack(cols, axis=-1)


@pytest.mark.parametrize("label", ["eckart-exp_kappa", "eckart-exp_kappa_direct",
                                   "eckart-quaternion", "pas"])
def test_first_and_second_derivatives_vs_finite_differences(label):
    base, q_ref = _setup("h2o2")
    frame = _frames(base, q_ref, "h2o2")[label]
    q = _displaced(q_ref, n=1, seed=3)[0]
    J = jax.jacfwd(frame)(q)
    np.testing.assert_allclose(J, _fd_jacobian(frame, q), atol=1e-8)
    H = jax.jacfwd(jax.jacfwd(frame))(q)
    np.testing.assert_allclose(H, _fd_jacobian(jax.jacfwd(frame), q), atol=1e-7)


@pytest.mark.parametrize("label", ["eckart-exp_kappa", "eckart-exp_kappa_direct",
                                   "eckart-quaternion", "pas"])
def test_reverse_mode_matches_forward_mode(label):
    # KEO.pseudo uses jax.grad, i.e. reverse mode through the frame.
    base, q_ref = _setup("h2s")
    frame = _frames(base, q_ref, "h2s")[label]
    q = jnp.array([1.40, 1.30, 1.75])
    f = lambda q: jnp.sum(frame(q) ** 3)
    np.testing.assert_allclose(jax.grad(f)(q), jax.jacfwd(f)(q), atol=1e-12)
    np.testing.assert_allclose(jax.hessian(f)(q), jax.jacfwd(jax.jacfwd(f))(q), atol=1e-10)


def test_eckart_solvers_agree_to_third_order():
    base, q_ref = _setup("h2s")
    q = jnp.array([1.40, 1.30, 1.75])
    d3 = {m: jax.jacfwd(jax.jacfwd(jax.jacfwd(Eckart(base, q_ref, m))))(q) for m in METHODS}
    for m in METHODS:
        np.testing.assert_allclose(d3[m], d3["quaternion"], atol=1e-10, err_msg=m)


def test_taylor_mode_matches_nested_forward_mode():
    base, q_ref = _setup("h2s")
    frame = Eckart(base, q_ref, "exp_kappa")
    q = jnp.array([1.40, 1.30, 1.75])
    v = jnp.array([0.3, -0.2, 0.5])
    _, (c1, c2, c3) = jet.jet(frame, (q,), ((v, jnp.zeros(3), jnp.zeros(3)),))
    f = lambda t: frame(q + t * v)
    d1 = jax.jacfwd(f)(0.0)
    d2 = jax.jacfwd(jax.jacfwd(f))(0.0)
    d3 = jax.jacfwd(jax.jacfwd(jax.jacfwd(f)))(0.0)
    np.testing.assert_allclose(c1, d1, atol=1e-10)
    np.testing.assert_allclose(c2, d2, atol=1e-9)
    np.testing.assert_allclose(c3, d3, atol=1e-8)


# ---------------------------------------------------------------------------
# Frame-dependent blocks of g
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["h2s", "h2co", "h2o2", "nh3"])
def test_eckart_vib_rot_coupling_vanishes_at_reference(name):
    base, q_ref = _setup(name)
    nq = q_ref.shape[0]
    g_e = KEO(Eckart(base, q_ref, "quaternion")).gmat(q_ref)
    np.testing.assert_allclose(g_e[:nq, nq:nq + 3], 0.0, atol=1e-10)


def test_default_frame_has_vib_rot_coupling_at_reference():
    base, q_ref = _setup("h2o2")
    nq = q_ref.shape[0]
    g0 = KEO(base).gmat(q_ref)
    assert float(jnp.max(jnp.abs(g0[:nq, nq:nq + 3]))) > 1e-3


@pytest.mark.parametrize("name", ["h2s", "h2co"])
def test_pas_rot_rot_block_diagonal(name):
    base, q_ref = _setup(name)
    nq = q_ref.shape[0]
    frame = PAS(base, q_ref)
    for q in _displaced(q_ref, n=2):
        grr = KEO(frame).gmat(q)[nq:nq + 3, nq:nq + 3]
        np.testing.assert_allclose(grr - jnp.diag(jnp.diag(grr)), 0.0, atol=1e-10)


# ---------------------------------------------------------------------------
# Plumbing
# ---------------------------------------------------------------------------

def test_jit_and_vmap():
    base, q_ref = _setup("h2s")
    qs = _displaced(q_ref, n=3)
    for label, frame in _frames(base, q_ref, "h2s").items():
        k = KEO(frame)
        G_loop = np.stack([k.Gmat(q) for q in qs])
        np.testing.assert_allclose(jax.jit(jax.vmap(k.Gmat))(qs), G_loop, atol=1e-10, err_msg=label)
        np.testing.assert_allclose(jax.vmap(frame)(qs), np.stack([frame(q) for q in qs]),
                                   atol=1e-13, err_msg=label)


def test_solver_settings_are_per_frame():
    base, q_ref = _setup("h2o2")
    q = _displaced(q_ref, n=1, scale=0.2)[0]
    coarse = Eckart(base, q_ref, no_iters=1)
    fine = Eckart(base, q_ref, no_iters=10)
    r_coarse = float(jnp.max(jnp.abs(jax.jit(coarse.eckart_residual)(q))))
    r_fine = float(jnp.max(jnp.abs(jax.jit(fine.eckart_residual)(q))))
    assert r_fine < 1e-11 < r_coarse
    # and evaluating one does not change the other
    assert float(jnp.max(jnp.abs(jax.jit(coarse.eckart_residual)(q)))) == r_coarse


def test_composition_with_transformed_coordinates():
    base, q_ref = _setup("h2s")
    lin = LinearTransformation(jnp.array([1.1, 0.9, 1.3]), jnp.array([0.01, -0.02, 0.03]))
    outer = TransformedCoordinateSystem(Eckart(base, q_ref), lin)
    inner = Eckart(TransformedCoordinateSystem(base, lin), lin.forward(q_ref))
    for q_new in jax.vmap(lin.forward)(_displaced(q_ref)):
        np.testing.assert_allclose(outer(q_new), inner(q_new), atol=1e-12)
        np.testing.assert_allclose(KEO(outer).Gmat(q_new), KEO(inner).Gmat(q_new), atol=1e-9)


def test_trainable_base_rejected():
    base, q_ref = _setup("h2s")
    lin = LinearTransformation(jnp.array([1.1, 0.9, 1.3]), jnp.zeros(3), trainable=True)
    with pytest.raises(ValueError, match="trainable"):
        Eckart(TransformedCoordinateSystem(base, lin), q_ref)


# ---------------------------------------------------------------------------
# Cross-check against vibrojet
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", METHODS)
def test_matches_vibrojet(method):
    vj = pytest.importorskip("vibrojet.eckart")
    base, q_ref = _setup("h2s")
    masses = np.asarray(base.masses)
    vj_method = vj.EckartMethod[method]
    f = vj.eckart(np.asarray(q_ref), masses, method=vj_method)(lambda q: base.to_cartesian(q))
    frame = Eckart(base, q_ref, method)
    for q in _displaced(q_ref, n=3, scale=0.1):
        np.testing.assert_allclose(frame(q), f(q), atol=1e-12)
        np.testing.assert_allclose(jax.jacfwd(frame)(q), jax.jacfwd(f)(q), atol=1e-11)
