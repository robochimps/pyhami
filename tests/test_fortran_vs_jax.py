"""JAX-native vs Fortran/Enzyme potential energy surfaces (PESs).

For every molecule that ships both implementations of the same surface, the
two backends are called through the identical interface::

    pes = Surface(coords)            # or SurfaceFortran(coords)
    E   = jax.jit(jax.vmap(pes))(q)              # (N, n_dof) -> (N,)       cm^-1
    dE  = jax.jit(jax.vmap(jax.grad(pes)))(q)    # (N, n_dof) -> (N, n_dof)

and their energies and gradients compared on the same geometries.  On the
Fortran side the gradient comes from Enzyme through the XLA FFI ``custom_vjp``,
on the JAX side from JAX autodiff, so the gradient check compares two
independent derivatives.

A molecule is skipped when its Fortran shared library
(``src/pyhami/build/libpes_ffi_<mol>_<surface>.{so,dylib}``) has not been built;
build it with ``bash build_all.sh``.  With the environment variable
``PYHAMI_REQUIRE_FORTRAN=1`` (set by the wheel workflows) a missing library is
a failure instead.

Surfaces that exist only in Fortran (``FORTRAN_ONLY``) are checked to load and
return a finite energy and gradient.

Replaces the scripts ``h2s_fortran_vs_python.py``, ``hcn_fortran_vs_python.py``
and ``nh3_fortran_vs_python.py``, and adds CH3F.  To add a molecule, add an
entry to ``CASES``.

Run from the repo root::

    PYTHONPATH=src pytest tests/test_fortran_vs_jax.py -v
"""
from __future__ import annotations

import importlib
import os
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pyhami.masses import Atom, molecular_masses

jax.config.update("jax_enable_x64", True)

N_GEOMETRIES = 256
SEED = 0
REQUIRE_FORTRAN = os.environ.get("PYHAMI_REQUIRE_FORTRAN") == "1"


def _fortran_unavailable(name: str, exc: Exception):
    msg = f"{name} unavailable: {exc}".splitlines()[0]
    if REQUIRE_FORTRAN:
        pytest.fail(msg)
    pytest.skip(msg)


@dataclass(frozen=True)
class Case:
    """One surface available in both backends.

    ``q0`` is the centre of the sampled geometries and ``spread`` the standard
    deviation of the Gaussian displacement per coordinate (Å or rad).
    ``uniform`` replaces the Gaussian by a uniform draw on ``(lo, hi)`` for the
    listed coordinate indices.  Tolerances apply to energies (cm^-1) and to
    gradients (cm^-1 per Å or rad).
    """

    pes_module: str
    jax_class: str
    coords: str                      # "<module>.<class>" under pyhami.coords
    atoms: tuple
    q0: tuple
    spread: tuple
    uniform: dict = field(default_factory=dict)
    e_tol: dict = field(default_factory=lambda: {"rtol": 1e-10, "atol": 1e-8})
    g_tol: dict = field(default_factory=lambda: {"rtol": 1e-7, "atol": 1e-6})


def _nh3_tau_e() -> float:
    """Umbrella coordinate tau at the pyramidal (C3v) NH3 minimum.

    From the equilibrium H-N-H angle alpha_e = 106.719 deg and the MORBID
    relation cos(alpha_e) = 3/2 cos^2(rho_e) - 1/2, with tau = rho - pi/2.
    """
    alpha_e = np.deg2rad(106.719)
    rho_e = np.arccos(np.sqrt((2.0 * np.cos(alpha_e) + 1.0) / 3.0))
    return float(rho_e - np.pi / 2.0)


CASES = {
    "h2s": Case(
        "pyhami.molecules.h2s.pes", "Azzam", "xy2.Valence",
        (Atom.S, Atom.H, Atom.H),
        q0=(1.3358387, 1.3358387, 1.6104242705), spread=(0.05, 0.05, 0.08),
    ),
    # gamma = 0 is linear H-CN; sample the whole bending range as the old
    # script's Gauss-Legendre grid did.  Tolerances as in that script.
    "hcn": Case(
        "pyhami.molecules.hcn.pes", "VanMourik", "xyz.Jacobi",
        (Atom.H, Atom.C, Atom.N),
        q0=(1.1528126, 1.6856941, 0.0), spread=(0.04, 0.09, 0.0),
        uniform={2: (0.02, np.pi - 0.02)},
        e_tol={"rtol": 0.0, "atol": 1e-6}, g_tol={"rtol": 0.0, "atol": 1e-5},
    ),
    "nh3": Case(
        "pyhami.molecules.nh3.pes", "Polyansky", "xy3.ValenceUmbrella",
        (Atom.N, Atom.H, Atom.H, Atom.H),
        q0=(1.0116, 1.0116, 1.0116, 0.0, 0.0, _nh3_tau_e()),
        spread=(0.03, 0.03, 0.03, 0.05, 0.05, 0.05),
    ),
    # Not compared by any previous script; tolerances are the defaults.
    "ch3f": Case(
        "pyhami.molecules.ch3f.pes", "Owens", "zxy3.ValenceSymTau",
        (Atom.C, Atom.F, Atom.H, Atom.H, Atom.H),
        q0=(1.383, 1.087, 1.087, 1.087, 1.897, 1.897, 1.897, 0.0, 0.0),
        spread=(0.03,) * 9,
    ),
}


def _geometries(case: Case) -> jnp.ndarray:
    rng = np.random.default_rng(SEED)
    q0, s = np.asarray(case.q0), np.asarray(case.spread)
    q = q0 + s * rng.standard_normal((N_GEOMETRIES, q0.size))
    for i, (lo, hi) in case.uniform.items():
        q[:, i] = rng.uniform(lo, hi, N_GEOMETRIES)
    return jnp.asarray(q)


def _coordinate_system(case: Case):
    module, cls = case.coords.split(".")
    coords_cls = getattr(importlib.import_module(f"pyhami.coords.{module}"), cls)
    return coords_cls(molecular_masses(list(case.atoms)))


@pytest.fixture(scope="module", params=sorted(CASES))
def backends(request):
    """(case, JAX surface, Fortran surface, geometries); skips if not built."""
    case = CASES[request.param]
    coords = _coordinate_system(case)
    mod = importlib.import_module(case.pes_module)
    pes_jax = getattr(mod, case.jax_class)(coords)
    try:
        pes_fortran = getattr(mod, case.jax_class + "Fortran")(coords)
    except Exception as exc:           # library missing or unloadable
        _fortran_unavailable(f"{case.jax_class}Fortran", exc)
    return case, pes_jax, pes_fortran, _geometries(case)


def test_energies_agree(backends):
    case, pes_jax, pes_fortran, q = backends
    e_jax = jax.jit(jax.vmap(pes_jax))(q)
    e_fortran = jax.jit(jax.vmap(pes_fortran))(q)
    assert np.all(np.isfinite(e_jax))
    np.testing.assert_allclose(np.asarray(e_fortran), np.asarray(e_jax), **case.e_tol)


def test_gradients_agree(backends):
    case, pes_jax, pes_fortran, q = backends
    g_jax = jax.jit(jax.vmap(jax.grad(pes_jax)))(q)
    g_fortran = jax.jit(jax.vmap(jax.grad(pes_fortran)))(q)
    assert np.all(np.isfinite(g_jax))
    np.testing.assert_allclose(np.asarray(g_fortran), np.asarray(g_jax), **case.g_tol)


# Surfaces with no JAX-native counterpart: (PES module, class, coordinate
# module, coordinate class, atoms, geometry).
FORTRAN_ONLY = {
    "hcooh": (
        "pyhami.molecules.hcooh.pes", "TewFortran",
        "pyhami.molecules.hcooh.coords", "Cartesian",
        (Atom.C, Atom.H, Atom.O, Atom.O, Atom.H),
        (0.4135438432, 0.0, 0.0990841188, 1.5052953939, 0.0, 0.0329901771,
         -0.2152558268, 0.0, 1.1196963142, -0.1216759225, 0.0, -1.1319495094,
         -1.0819397210, 0.0, -1.0183007056),
    ),
}


@pytest.mark.parametrize("molecule", sorted(FORTRAN_ONLY))
def test_fortran_only_surface_evaluates(molecule):
    pes_mod, pes_cls, coords_mod, coords_cls, atoms, q = FORTRAN_ONLY[molecule]
    coords = getattr(importlib.import_module(coords_mod), coords_cls)(
        molecular_masses(list(atoms)))
    try:
        pes = getattr(importlib.import_module(pes_mod), pes_cls)(coords)
    except Exception as exc:           # library missing or unloadable
        _fortran_unavailable(pes_cls, exc)
    q = jnp.asarray(q)
    assert np.isfinite(float(pes(q)))
    assert np.all(np.isfinite(np.asarray(jax.grad(pes)(q))))
