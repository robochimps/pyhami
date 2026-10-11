"""Tests for pyhami.core.zmatrix (ZMatrixCoords) and coords.CoordinateChange.

Pure JAX: no Fortran libraries needed.

* input validation, names, units
* placement conventions (origin, z axis, xz plane) and the IUPAC dihedral sign
* geometry: bond lengths / angles / dihedrals reproduce q; inverse round trip
* agreement with the hand-written classes (H2S, H2O2, H2CO): same geometry,
  and the vibrational G-matrix transforms as G_z = J G_old J^T
* derivatives vs finite differences, jit / vmap, use inside a frame
* the collinear-reference check and warning
* CoordinateChange: a PES fitted in other coordinates, used in Z-matrix ones
"""
import warnings

import numpy as np
import pytest
import jax
import jax.numpy as jnp

from pyhami.masses import molecular_masses as mm, Atom as A
from pyhami.core.keo import KEO
from pyhami.core.coords import TransformedCoordinateSystem, CoordinateChange
from pyhami.core.frames import Eckart
from pyhami.core.zmatrix import ZMatrixCoords, bond_angle, dihedral_angle
from pyhami.molecules.h2s.coords import XYZCoords as H2S
from pyhami.molecules.h2o2.coords import XYZTCoords
from pyhami.molecules.h2co.coords import X2YZCoords
from pyhami.molecules.h2s.pes import Tyuterev

jax.config.update("jax_enable_x64", True)

H2O2_MASSES = mm([A.O, A.O, A.H, A.H])
H2O2_ZMAT = [(), (0,), (0, 1), (1, 0, 2)]
H2O2_Q = jnp.array([1.45, 0.97, 1.75, 0.95, 1.80, -1.95])   # r, r, a, r, a, d

# CH3F-like 5-atom Z-matrix [C, F, H, H, H]: two dihedrals
CH3F_MASSES = mm([A.C, A.F, A.H, A.H, A.H])
CH3F_ZMAT = [(), (0,), (0, 1), (0, 1, 2), (0, 1, 2)]
CH3F_Q = jnp.array([1.38, 1.09, 1.89, 1.10, 1.88, 2.10, 1.08, 1.90, -2.05])


def _displaced(q, n=3, scale=0.04, seed=0):
    rng = np.random.default_rng(seed)
    return jnp.asarray(np.asarray(q) + scale * rng.standard_normal((n, len(q))))


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("zmat, match", [
    ([(), (0,)], "rows"),                       # 2 rows for 4 masses
    ([(), (0,), (0,), (1, 0, 2)], "row 2"),     # wrong row length
    ([(), (0,), (0, 2), (1, 0, 2)], "earlier"), # forward reference
    ([(), (0,), (0, 1), (1, 1, 0)], "distinct"),
])
def test_invalid_zmatrix(zmat, match):
    with pytest.raises(ValueError, match=match):
        ZMatrixCoords(H2O2_MASSES, zmat)


def test_names_units_ndof():
    z = ZMatrixCoords(H2O2_MASSES, H2O2_ZMAT)
    assert z.coordinate_names == ("r(1,0)", "r(2,0)", "a(2,0,1)", "r(3,1)", "a(3,1,0)", "d(3,1,0,2)")
    assert z.units == ("angstrom", "angstrom", "radian", "angstrom", "radian", "radian")
    assert z.n_dof == 3 * 4 - 6
    assert ZMatrixCoords(mm([A.H, A.H]), [(), (0,)]).n_dof == 1


# ---------------------------------------------------------------------------
# Conventions and geometry
# ---------------------------------------------------------------------------

def test_placement_conventions():
    z = ZMatrixCoords(H2O2_MASSES, H2O2_ZMAT)
    raw = z.to_cartesian(H2O2_Q)
    np.testing.assert_allclose(raw[0], 0.0, atol=1e-15)                 # atom 0 at origin
    np.testing.assert_allclose(raw[1, :2], 0.0, atol=1e-15)             # atom 1 on z
    assert raw[1, 2] > 0
    np.testing.assert_allclose(raw[2, 1], 0.0, atol=1e-15)              # atom 2 in xz plane
    assert raw[2, 0] > 0
    assert abs(float(raw[3, 1])) > 0.1                                   # only atom 3 leaves it
    np.testing.assert_allclose(z.masses @ z(H2O2_Q), 0.0, atol=1e-13)  # __call__ shifts CoM


def test_dihedral_sign_is_iupac():
    # looking along b→c (+z), a along x and d along y: +90° (IUPAC)
    a, b, c, d = map(jnp.array, ([1.0, 0, 0], [0, 0, 0.0], [0, 0, 1.0], [0, 1.0, 1.0]))
    np.testing.assert_allclose(dihedral_angle(a, b, c, d), np.pi / 2, atol=1e-14)
    np.testing.assert_allclose(dihedral_angle(d, c, b, a), np.pi / 2, atol=1e-14)   # symmetric
    np.testing.assert_allclose(bond_angle(a, b, c), np.pi / 2, atol=1e-14)


@pytest.mark.parametrize("masses, zmat, q0", [
    (H2O2_MASSES, H2O2_ZMAT, H2O2_Q),
    (CH3F_MASSES, CH3F_ZMAT, CH3F_Q),
])
def test_geometry_reproduces_q(masses, zmat, q0):
    z = ZMatrixCoords(masses, zmat)
    for q in _displaced(q0):
        xyz = z(q)
        n = 0
        for i, row in enumerate(z.zmatrix[1:], start=1):
            np.testing.assert_allclose(jnp.linalg.norm(xyz[i] - xyz[row[0]]), q[n], atol=1e-12)
            n += 1
            if i >= 2:
                np.testing.assert_allclose(bond_angle(xyz[i], xyz[row[0]], xyz[row[1]]), q[n], atol=1e-12)
                n += 1
            if i >= 3:
                np.testing.assert_allclose(
                    dihedral_angle(xyz[i], xyz[row[0]], xyz[row[1]], xyz[row[2]]), q[n], atol=1e-12)
                n += 1
        np.testing.assert_allclose(z.inverse(xyz), q, atol=1e-12)


# ---------------------------------------------------------------------------
# Agreement with the hand-written coordinate classes
# ---------------------------------------------------------------------------

# old class, Z-matrix, q_old, map q_old -> q_z (Z-matrix dihedrals are IUPAC,
# the hand-written H2O2 / H2CO torsions have the opposite sign)
HAND_WRITTEN = {
    "h2s": (H2S(mm([A.S, A.H, A.H])), [(), (0,), (0, 1)], [1.40, 1.30, 1.75],
            lambda q: q),
    "h2o2": (XYZTCoords(H2O2_MASSES), H2O2_ZMAT, [1.45, 0.97, 0.95, 1.75, 1.80, 1.95],
             lambda q: jnp.array([q[0], q[1], q[3], q[2], q[4], -q[5]])),
    "h2co": (X2YZCoords(mm([A.C, A.O, A.H, A.H])), [(), (0,), (0, 1), (0, 1, 2)],
             [1.21, 1.10, 1.11, 2.10, 2.14, 3.0],
             lambda q: jnp.array([q[0], q[1], q[3], q[2], q[4], -q[5]])),
}


def _distances(xyz):
    return jnp.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)


@pytest.mark.parametrize("name", list(HAND_WRITTEN))
def test_matches_hand_written_class(name):
    old, zmat, q0, to_z = HAND_WRITTEN[name]
    z = ZMatrixCoords(old.masses, zmat)
    nq = len(q0)
    for q in _displaced(jnp.array(q0), n=2):
        q_z = to_z(q)
        # same coordinates, same geometry (up to a rigid motion)
        np.testing.assert_allclose(z.inverse(old(q)), q_z, atol=1e-12)
        np.testing.assert_allclose(_distances(z(q_z)), _distances(old(q)), atol=1e-12)
        # vibrational G transforms as a contravariant tensor: G_z = J G_old J^T
        J = jax.jacfwd(lambda qq: z.inverse(old(qq)))(q)
        G_old = KEO(old).Gmat(q)[:nq, :nq]
        G_z = KEO(z).Gmat(q_z)[:nq, :nq]
        np.testing.assert_allclose(G_z, J @ G_old @ J.T, rtol=1e-10, atol=1e-10)
        # constant (permutation / sign) Jacobian: det(g) and the pseudo-potential agree
        np.testing.assert_allclose(KEO(z).Detgmat(q_z), KEO(old).Detgmat(q), rtol=1e-10)
        np.testing.assert_allclose(jax.jit(KEO(z).pseudo)(q_z), jax.jit(KEO(old).pseudo)(q),
                                   rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# Derivatives and JAX plumbing
# ---------------------------------------------------------------------------

def test_derivatives_vs_finite_differences():
    z = ZMatrixCoords(CH3F_MASSES, CH3F_ZMAT)
    q = CH3F_Q
    h = 1e-5
    J = jax.jacfwd(z)(q)
    J_fd = jnp.stack([(z(q.at[i].add(h)) - z(q.at[i].add(-h))) / (2 * h)
                      for i in range(q.shape[0])], axis=-1)
    np.testing.assert_allclose(J, J_fd, atol=1e-8)
    H = jax.jacfwd(jax.jacfwd(z))(q)
    H_fd = jnp.stack([(jax.jacfwd(z)(q.at[i].add(h)) - jax.jacfwd(z)(q.at[i].add(-h))) / (2 * h)
                      for i in range(q.shape[0])], axis=-1)
    np.testing.assert_allclose(H, H_fd, atol=1e-7)


def test_jit_vmap_and_frame():
    z = ZMatrixCoords(H2O2_MASSES, H2O2_ZMAT)
    qs = _displaced(H2O2_Q, n=3)
    k = KEO(z)
    G_loop = np.stack([k.Gmat(q) for q in qs])
    np.testing.assert_allclose(jax.jit(jax.vmap(k.Gmat))(qs), G_loop, atol=1e-10)
    # a frame on top of a Z-matrix: vibrational G unchanged, Eckart conditions hold
    e = Eckart(z, H2O2_Q)
    np.testing.assert_allclose(KEO(e).Gmat(qs[0])[:6, :6], G_loop[0][:6, :6], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(e.eckart_residual(qs[0]), 0.0, atol=1e-11)


# ---------------------------------------------------------------------------
# Collinear reference atoms
# ---------------------------------------------------------------------------

def test_check_and_warning_for_collinear_reference():
    z = ZMatrixCoords(H2O2_MASSES, H2O2_ZMAT)
    assert z.check(H2O2_Q)["min_sin_reference_angle"] > 0.5
    q_lin = H2O2_Q.at[2].set(np.pi)            # H1–O1–O2 linear: H2's dihedral undefined
    assert z.check(q_lin)["min_sin_reference_angle"] < 1e-12
    with pytest.warns(UserWarning, match="collinear"):
        ZMatrixCoords(H2O2_MASSES, H2O2_ZMAT, q_ref=q_lin)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ZMatrixCoords(H2O2_MASSES, H2O2_ZMAT, q_ref=H2O2_Q)   # no warning
    # no dihedrals -> nothing to check
    assert ZMatrixCoords(mm([A.S, A.H, A.H]), [(), (0,), (0, 1)]).check(
        jnp.array([1.3, 1.3, 1.6]))["min_sin_reference_angle"] == 1.0


# ---------------------------------------------------------------------------
# CoordinateChange: PES in other coordinates
# ---------------------------------------------------------------------------

def test_coordinate_change_pes_in_new_zmatrix():
    masses = mm([A.S, A.H, A.H])
    old = H2S(masses)
    # different connectivity: H2 bonded to H1  ->  q = (r(S-H1), r(H2-H1), a(H2-H1-S))
    new = ZMatrixCoords(masses, [(), (0,), (1, 0)])
    change = CoordinateChange(old, new)
    coords = TransformedCoordinateSystem(old, change)

    pes_old = Tyuterev(old)
    pes_new = Tyuterev(coords)                 # PES now takes the new coordinates
    for q_old in _displaced(jnp.array([1.336, 1.336, 1.61])):
        q_new = change.forward(q_old)
        np.testing.assert_allclose(change.inverse(q_new), q_old, atol=1e-12)
        np.testing.assert_allclose(pes_new(q_new), pes_old(q_old), rtol=1e-12, atol=1e-9)
        # the composed system and the Z-matrix itself give the same KEO
        np.testing.assert_allclose(KEO(coords).Gmat(q_new)[:3, :3], KEO(new).Gmat(q_new)[:3, :3],
                                   rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(jax.jit(KEO(coords).pseudo)(q_new), jax.jit(KEO(new).pseudo)(q_new),
                                   rtol=1e-9, atol=1e-10)


def test_coordinate_change_rejects_different_atoms():
    with pytest.raises(ValueError, match="same atoms"):
        CoordinateChange(H2S(mm([A.S, A.H, A.H])), ZMatrixCoords(H2O2_MASSES, H2O2_ZMAT))
