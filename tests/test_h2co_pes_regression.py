"""Regression test for the H2CO AlRefaie PES.

The reference energies in ``data/h2co_alrefaie_reference.json`` were computed
with the implementation before the integer-power fix (commit 8f424d3), which
evaluated the monomials with ``jnp.power(y, i)``.  The fix changed only how the
powers are computed, so the energies must agree to rounding error.  The second
test checks the purpose of the fix: finite second derivatives at geometries
where an expansion variable y_k is zero (equilibrium, planar tau = pi).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from pyhami.masses import molecular_masses, Atom
from pyhami.coords import zxy2
from pyhami.molecules.h2co.pes import AlRefaie

REFERENCE = Path(__file__).parent / "data" / "h2co_alrefaie_reference.json"

# q = (rCO [Å], rCH1 [Å], rCH2 [Å], aOCH1 [rad], aOCH2 [rad], tau [rad])
Q_EQ = np.array([1.2, 1.1, 1.1, 2.13, 2.13, np.pi])


def _pes():
    masses = molecular_masses([Atom.C, Atom.O, Atom.H, Atom.H])
    return AlRefaie(zxy2.Valence(masses))


def test_energies_match_reference():
    ref = json.loads(REFERENCE.read_text())
    q = jnp.array(ref["q"])                       # (N, 6)
    v_ref = np.array(ref["V"])                    # (N,) energies [cm⁻¹]
    v_new = np.asarray(jax.jit(jax.vmap(_pes()))(q))
    np.testing.assert_allclose(v_new, v_ref, rtol=1e-12, atol=1e-8)


def test_hessian_finite_where_expansion_variables_vanish():
    pes = _pes()
    planar = np.array([1.25, 1.05, 1.15, 2.0, 2.2, np.pi])   # tau = pi, off equilibrium
    for q in (Q_EQ, planar):
        hess = np.asarray(jax.hessian(pes)(jnp.array(q)))
        assert np.isfinite(hess).all(), f"non-finite Hessian at q = {q}"
