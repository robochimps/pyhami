"""Dipole moment surfaces bound to rotated molecule-fixed frames.

A dipole is a vector, so its components depend on the molecule-fixed axes.
The JAX-native surfaces (H2S Azzam, OCS Owens) build their axes from the
Cartesian geometry of the bound coordinate system, so binding them to a
:class:`~pyhami.core.frames.Frame` must return the dipole in that frame.

Groups:

* regression   — surfaces bound to plain ``Valence`` (and a transformed
                 ``Valence``) reproduce values recorded before frame support
                 was added, to machine precision
* covariance   — in a frame, mu_frame(q) = R(q) mu_base(q), with R the
                 frame's rotation matrix; the magnitude is unchanged and the
                 rotation is non-trivial away from the reference geometry
* composition  — TransformedCoordinateSystem(Frame(Valence), transf),
                 rebind, jit / vmap / jacobian
* guards       — frame-unaware dipole surfaces refuse a frame, a PES accepts
                 one unchanged, wrong layouts still raise TypeError

Pure JAX: no Fortran libraries needed.
"""
import numpy as np
import pytest
import jax
import jax.numpy as jnp

from pyhami.masses import molecular_masses as mm, Atom as A
from pyhami.coords import xy2, xyz
from pyhami.core.coords import TransformedCoordinateSystem
from pyhami.core.dms import DipoleSurface
from pyhami.core.frames import Eckart, EckartMethod, PAS
from pyhami.molecules.h2s.coords.linear_opt import H2SLinearOptTransformation
from pyhami.molecules.h2s.dms import Azzam
from pyhami.molecules.h2s.pes import Azzam as AzzamPES
from pyhami.molecules.ocs.dms import Owens

jax.config.update("jax_enable_x64", True)

ATOL = 1e-12

H2S_REF = jnp.array([1.336, 1.336, 1.61])
OCS_REF = jnp.array([1.16, 1.56, 2.8])     # bent: Eckart needs a non-linear reference

H2S_Q = jnp.array([[1.336, 1.336, 1.61], [1.30, 1.40, 1.55], [1.40, 1.28, 1.70]])
OCS_Q = jnp.array([[1.16, 1.56, 3.0], [1.14, 1.58, 2.8], [1.18, 1.55, 2.95]])
H2S_QT = jnp.array([[0.13, -0.21, 0.37], [0.0, 0.1, -0.2]])

# Recorded with the implementation before frame support (commit 3a5bfa7).
H2S_MU_OLD = np.array([
    [-0.154541785095298, 0.0, 0.0],
    [-0.13494732475114052, 0.0, -0.07761534878167864],
    [-0.14166160327548225, 0.0, 0.08914309433437662],
])
OCS_MU_OLD = np.array([
    [-0.0178118254477851, 0.0, -0.28472147711244145],
    [-0.04801973711958976, 0.0, -0.16023600757394216],
    [-0.02167268034247629, 0.0, -0.36164376911003365],
])
H2S_TRANSF_MU_OLD = np.array([
    [-0.07772204543628197, 0.0, 0.03571172267600466],
    [-0.07064840170268753, 0.0, -0.00417895677787109],
])


def _h2s():
    return xy2.Valence(mm([A.S, A.H, A.H]))


def _ocs():
    return xyz.Valence(mm([A.C, A.O, A.S]))


def _displaced(q_ref, n=4, scale=0.05, seed=0):
    rng = np.random.default_rng(seed)
    return jnp.asarray(np.asarray(q_ref) + scale * rng.standard_normal((n, len(q_ref))))


# name: (DMS class, base factory, reference geometry)
SURFACES = {
    "h2s-azzam": (Azzam, _h2s, H2S_REF),
    "ocs-owens": (Owens, _ocs, OCS_REF),
}


def _frames(name):
    _, factory, q_ref = SURFACES[name]
    base = factory()
    out = {f"eckart-{m.value}": Eckart(base, q_ref, m) for m in EckartMethod}
    if name == "h2s-azzam":          # PAS needs an asymmetric top
        out["pas"] = PAS(base, q_ref)
    return base, out


# ---------------------------------------------------------------------------
# Regression: plain Valence behaves exactly as before
# ---------------------------------------------------------------------------

def test_azzam_valence_unchanged():
    mu = jax.vmap(Azzam(_h2s()))(H2S_Q)
    np.testing.assert_allclose(mu, H2S_MU_OLD, rtol=0, atol=1e-15)


def test_owens_valence_unchanged():
    mu = jax.vmap(Owens(_ocs()))(OCS_Q)
    np.testing.assert_allclose(mu, OCS_MU_OLD, rtol=0, atol=1e-15)


def test_azzam_transformed_valence_unchanged():
    tc = TransformedCoordinateSystem(_h2s(), H2SLinearOptTransformation())
    mu = jax.vmap(Azzam(tc))(H2S_QT)
    np.testing.assert_allclose(mu, H2S_TRANSF_MU_OLD, rtol=0, atol=1e-15)


# ---------------------------------------------------------------------------
# Covariance: the dipole rotates with the frame
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", list(SURFACES))
def test_dipole_follows_frame_rotation(name):
    cls, _, q_ref = SURFACES[name]
    base, frames = _frames(name)
    dms_base = cls(base)
    for label, frame in frames.items():
        dms_frame = cls(frame)
        for q in _displaced(q_ref):
            rot = frame.rotation_matrix(base(q))     # base(q) @ rot.T is in the frame
            mu_base = dms_base(q)
            mu_frame = dms_frame(q)
            np.testing.assert_allclose(mu_frame, rot @ mu_base, rtol=0, atol=ATOL,
                                       err_msg=label)
            np.testing.assert_allclose(jnp.linalg.norm(mu_frame), jnp.linalg.norm(mu_base),
                                       rtol=0, atol=ATOL, err_msg=label)


@pytest.mark.parametrize("name", list(SURFACES))
def test_eckart_rotation_is_nontrivial(name):
    """Guards against a vacuous covariance test (R = identity everywhere)."""
    cls, _, q_ref = SURFACES[name]
    base, frames = _frames(name)
    q = _displaced(q_ref, n=1, scale=0.1, seed=3)[0]
    diff = cls(frames["eckart-exp_kappa"])(q) - cls(base)(q)
    assert float(jnp.max(jnp.abs(diff))) > 1e-6


@pytest.mark.parametrize("name", list(SURFACES))
def test_dipole_in_frame_matches_frame_cartesians(name):
    """Independent check: the dipole axes are those of frame(q), not base(q).

    For a planar triatomic, the in-plane dipole is a combination of the two
    bond vectors.  Expressing mu in the bond-vector basis must give the same
    coefficients in the base and in the frame.
    """
    cls, _, q_ref = SURFACES[name]
    base, frames = _frames(name)
    frame = frames["eckart-exp_kappa"]
    q = _displaced(q_ref, n=1, scale=0.08, seed=5)[0]

    def coeffs(cs, mu):
        x = cs(q)
        b = jnp.stack([x[1] - x[0], x[2] - x[0]], axis=1)   # (3, 2) bond vectors
        c, *_ = jnp.linalg.lstsq(b, mu)
        np.testing.assert_allclose(b @ c, mu, rtol=0, atol=ATOL)   # mu lies in the plane
        return c

    c_base = coeffs(base, cls(base)(q))
    c_frame = coeffs(frame, cls(frame)(q))
    np.testing.assert_allclose(c_frame, c_base, rtol=0, atol=ATOL)


# ---------------------------------------------------------------------------
# Composition with transformations, rebind and JAX transformations
# ---------------------------------------------------------------------------

def test_transformed_eckart():
    base = _h2s()
    frame = Eckart(base, H2S_REF)
    transf = H2SLinearOptTransformation()
    dms = Azzam(TransformedCoordinateSystem(frame, transf))
    dms_frame = Azzam(frame)
    for qt in H2S_QT:
        np.testing.assert_allclose(dms(qt), dms_frame(transf.inverse(qt)),
                                   rtol=0, atol=ATOL)


def test_rebind_to_frame_and_back():
    base = _h2s()
    frame = Eckart(base, H2S_REF)
    dms = Azzam(base)
    q = _displaced(H2S_REF, n=1, scale=0.1, seed=7)[0]
    np.testing.assert_allclose(dms.rebind(frame)(q), Azzam(frame)(q), rtol=0, atol=ATOL)
    np.testing.assert_allclose(dms.rebind(frame).rebind(base)(q), dms(q), rtol=0, atol=0)
    assert dms._physical_system is base            # original left untouched


def test_jit_vmap_jacobian_in_eckart_frame():
    frame = Eckart(_h2s(), H2S_REF)
    dms = Azzam(frame)
    qs = _displaced(H2S_REF, n=5, scale=0.05, seed=11)
    np.testing.assert_allclose(jax.jit(jax.vmap(dms))(qs),
                               jnp.stack([dms(q) for q in qs]), rtol=0, atol=ATOL)

    q = qs[0]
    jac = jax.jacobian(dms)(q)
    h = 1e-5
    fd = jnp.stack([(dms(q + h * e) - dms(q - h * e)) / (2 * h) for e in jnp.eye(3)], axis=1)
    np.testing.assert_allclose(jac, fd, rtol=0, atol=1e-7)


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------

class _FixedFrameDMS(DipoleSurface):
    """A dipole surface that ignores the Cartesian geometry (like an FFI one)."""

    _coord_system_type = xy2.Valence

    def __call__(self, q):
        return jnp.array([q[0], 0.0, 0.0])


def test_frame_unaware_dipole_refuses_frame():
    base = _h2s()
    _FixedFrameDMS(base)                                   # plain base still fine
    with pytest.raises(TypeError, match="fixed frame"):
        _FixedFrameDMS(Eckart(base, H2S_REF))
    with pytest.raises(TypeError, match="fixed frame"):
        _FixedFrameDMS(base).rebind(Eckart(base, H2S_REF))


def test_pes_accepts_frame_unchanged():
    base = _h2s()
    frame = Eckart(base, H2S_REF)
    qs = _displaced(H2S_REF)
    np.testing.assert_allclose(jax.vmap(AzzamPES(frame))(qs), jax.vmap(AzzamPES(base))(qs),
                               rtol=0, atol=0)


def test_wrong_layouts_raise():
    with pytest.raises(TypeError):
        Azzam(_ocs())                                      # wrong molecule
    with pytest.raises(TypeError):
        Azzam(Eckart(_ocs(), OCS_REF))                     # wrong molecule in a frame
    tc = TransformedCoordinateSystem(_h2s(), H2SLinearOptTransformation())
    with pytest.raises(TypeError):
        Azzam(Eckart(tc, H2S_REF))                         # frame around a transform
