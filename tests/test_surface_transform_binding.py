"""Transform application and rebinding on coordinate-aware surfaces.

Two behaviours that only show up with a transformed coordinate system:

1. Every class in a hierarchy that defines ``__call__`` gets its own wrapper
   from :class:`~pyhami.core._surface._CoordSurface`.  A subclass that
   overrides ``__call__`` for unit conversion and delegates with
   ``super().__call__(...)`` -- the pattern
   :class:`~pyhami.core.pes.FortranPES` documents -- therefore re-enters the
   machinery, and the transform must still be applied exactly once.

2. :meth:`~pyhami.core._surface._CoordSurface.rebind` must give the same
   result as constructing the surface on the transformed system, without
   re-running the constructor.
"""
from __future__ import annotations

import numpy as np
import pytest

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from pyhami.core.coords import TransformedCoordinateSystem
from pyhami.core.pes import PES
from pyhami.masses import Atom, molecular_masses
from pyhami.molecules.h2s.coords import XYZCoords
from pyhami.molecules.h2s.coords.linear_opt import H2SLinearOptTransformation
from pyhami.molecules.h2s.pes import Tyuterev

Q_TILDE = jnp.array([0.13, -0.21, 0.37])


def _systems():
    base = XYZCoords(molecular_masses([Atom.S, Atom.H, Atom.H]))
    transf = H2SLinearOptTransformation()
    return base, transf, TransformedCoordinateSystem(base, transf)


# --------------------------------------------------------------------------
# 1. single application of the transform
# --------------------------------------------------------------------------

class _EchoPES(PES):
    """Returns r1, so the output is exactly the physical coordinate it saw."""

    _coord_system_type = XYZCoords

    def __call__(self, q: jax.Array) -> jax.Array:
        return q[0]


class _ConvertingPES(_EchoPES):
    """Overrides __call__ and delegates, as FortranPES documents."""

    def __call__(self, q: jax.Array) -> jax.Array:
        return super().__call__(q)      # an identity "unit conversion"


def test_transform_applied_once_without_override():
    base, transf, tc = _systems()
    assert float(_EchoPES(tc)(Q_TILDE)) == float(transf.inverse(Q_TILDE)[0])


def test_transform_applied_once_through_super_call():
    """The bug this guards: the inner super() hop applying the transform again."""
    base, transf, tc = _systems()
    once = float(transf.inverse(Q_TILDE)[0])
    twice = float(transf.inverse(transf.inverse(Q_TILDE))[0])
    assert once != pytest.approx(twice)          # the two are distinguishable
    assert float(_ConvertingPES(tc)(Q_TILDE)) == once


def test_no_transform_is_untouched():
    base, _, _ = _systems()
    assert float(_ConvertingPES(base)(Q_TILDE)) == float(Q_TILDE[0])


# --------------------------------------------------------------------------
# 2. rebind
# --------------------------------------------------------------------------

def test_rebind_matches_construction():
    base, _, tc = _systems()
    built = Tyuterev(tc)
    rebound = Tyuterev(base).rebind(tc)
    assert float(rebound(Q_TILDE)) == float(built(Q_TILDE))


def test_rebind_does_not_call_init():
    """rebind must not re-run the constructor -- for FortranPES that would
    re-open the shared library and register new FFI targets."""
    base, _, tc = _systems()
    pes = Tyuterev(base)
    called = []
    orig = Tyuterev.__init__

    def spy(self, *a, **kw):
        called.append(1)
        return orig(self, *a, **kw)

    Tyuterev.__init__ = spy
    try:
        rebound = pes.rebind(tc)
    finally:
        Tyuterev.__init__ = orig

    assert called == []
    assert rebound is not pes
    assert pes._transf is None          # the original is untouched
    assert rebound._transf is tc.transform


def test_rebind_back_to_plain_coords():
    base, _, tc = _systems()
    pes = Tyuterev(base)
    q_phys = jnp.array([1.34, 1.34, 1.61])
    assert float(pes.rebind(tc).rebind(base)(q_phys)) == float(pes(q_phys))
