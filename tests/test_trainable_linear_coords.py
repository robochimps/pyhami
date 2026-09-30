"""Step-1 checks for trainable coordinate transformations.

Covers the three properties the pytree design has to guarantee:

1. The frozen path is bit-for-bit what it was before pytree registration.
2. The frozen and trainable paths agree bit-for-bit (single source of truth
   for the arithmetic).
3. The frozen/trainable distinction really is the pytree leaves/aux-data
   split, and an optax update applied straight to a trainable transformation
   round-trips.

Run with:  pytest tests/test_trainable_linear_coords.py
"""
from __future__ import annotations

import numpy as np
import pytest

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from pyhami.core.coords import (
    LinearTransformation,
    TransformedCoordinateSystem,
)
from pyhami.core.keo import KEO
from pyhami.masses import Atom, molecular_masses
from pyhami.molecules.h2s.coords import XYZCoords
from pyhami.molecules.h2s.coords.linear import H2SLinearTransformation
from pyhami.molecules.h2s.coords.linear_opt import H2SLinearOptTransformation
from pyhami.molecules.h2s.pes import Tyuterev

Q_PHYS = jnp.array([1.40, 1.39, 1.62])
Q_TILDE = jnp.array([0.13, -0.21, 0.37])


def _masses():
    return molecular_masses([Atom.S, Atom.H, Atom.H])


def _stack(transf):
    """Everything downstream of the transformation, at one geometry."""
    tc = TransformedCoordinateSystem(XYZCoords(_masses()), transf)
    keo, pes = KEO(tc), Tyuterev(tc)
    return {
        "fwd": transf.forward(Q_PHYS),
        "inv": transf.inverse(Q_TILDE),
        "Gmat": keo.Gmat(Q_TILDE),
        "pseudo": keo.pseudo(Q_TILDE),
        "pes": pes(Q_TILDE),
    }


# --------------------------------------------------------------------------
# 1. Frozen behaviour is unchanged
# --------------------------------------------------------------------------

# Captured from the pre-change code at Q_PHYS / Q_TILDE above.
FROZEN_REFERENCE = {
    "H2SLinearOptTransformation": {
        "fwd": [
            0.0038315429776381578,
            -0.020789225298385366,
            -0.014755865606456796,
        ],
        "inv": [1.415766039340946, 1.3663264374546151, 1.6904426097343996],
        "Gmat00": 2207.8714393996456,
        "pseudo": -8.981604125453494,
        "pes": 845.3954122725631,
    },
    "H2SLinearTransformation": {
        "fwd": [0.6784959732566318, 0.5727474966427487, 0.06381169220843201],
        "inv": [1.3481320213, 1.3159802579, 1.6659473247621939],
        "Gmat00": 3855.3663203559163,
        "pseudo": -9.763625123403912,
        "pes": 117.21578205718494,
    },
}


@pytest.mark.parametrize(
    "cls", [H2SLinearOptTransformation, H2SLinearTransformation]
)
def test_frozen_path_unchanged(cls):
    """Pytree registration must not perturb a single digit of the frozen path."""
    got = _stack(cls())
    ref = FROZEN_REFERENCE[cls.__name__]
    np.testing.assert_array_equal(np.asarray(got["fwd"]), np.array(ref["fwd"]))
    np.testing.assert_array_equal(np.asarray(got["inv"]), np.array(ref["inv"]))
    assert float(got["Gmat"][0, 0]) == ref["Gmat00"]
    assert float(got["pseudo"]) == ref["pseudo"]
    assert float(got["pes"]) == ref["pes"]


# --------------------------------------------------------------------------
# 2. Frozen and trainable paths agree bit-for-bit
# --------------------------------------------------------------------------

def test_frozen_and_trainable_agree_bitwise():
    """The flax path and the direct path share one implementation, so the
    numbers must be identical — not merely close."""
    frozen = H2SLinearOptTransformation()
    trained = H2SLinearOptTransformation(trainable=True)

    assert frozen.trainable is False
    assert trained.trainable is True

    a, b = _stack(frozen), _stack(trained)
    for key in a:
        np.testing.assert_array_equal(
            np.asarray(a[key]), np.asarray(b[key]), err_msg=f"mismatch in {key}"
        )


def test_roundtrip_both_paths():
    for transf in (
        LinearTransformation(jnp.array([0.1, 0.2, 0.3]), jnp.array([1.4, 1.4, 1.6])),
        LinearTransformation(
            jnp.array([0.1, 0.2, 0.3]), jnp.array([1.4, 1.4, 1.6]), trainable=True
        ),
    ):
        np.testing.assert_allclose(
            transf.inverse(transf.forward(Q_PHYS)), Q_PHYS, rtol=0, atol=1e-14
        )


# --------------------------------------------------------------------------
# 3. The pytree split
# --------------------------------------------------------------------------

def test_frozen_has_no_leaves():
    """A frozen transformation is inert under every JAX transformation."""
    transf = H2SLinearOptTransformation()
    assert jax.tree_util.tree_leaves(transf) == []
    # Round-tripping through the tree machinery returns the very same object.
    leaves, treedef = jax.tree_util.tree_flatten(transf)
    assert jax.tree_util.tree_unflatten(treedef, leaves) is transf


def test_trainable_exposes_parameters_as_leaves():
    transf = H2SLinearOptTransformation(trainable=True)
    leaves = jax.tree_util.tree_leaves(transf)
    assert len(leaves) == 2
    shapes = sorted(tuple(x.shape) for x in leaves)
    assert shapes == [(3,), (3,)]


def test_unflatten_does_not_call_init():
    """tree_unflatten must bypass __init__ — it is called on every grad step
    and may receive tracers."""
    transf = H2SLinearOptTransformation(trainable=True)
    called = []
    orig = LinearTransformation.__init__

    def spy(self, *args, **kwargs):
        called.append(1)
        return orig(self, *args, **kwargs)

    LinearTransformation.__init__ = spy
    try:
        leaves, treedef = jax.tree_util.tree_flatten(transf)
        rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    finally:
        LinearTransformation.__init__ = orig

    assert called == []
    assert isinstance(rebuilt, H2SLinearOptTransformation)
    np.testing.assert_array_equal(np.asarray(rebuilt.a), np.asarray(transf.a))


def test_transformed_coordinate_system_is_a_pytree():
    """Parameters must stay reachable through the composed coordinate system."""
    tc_frozen = TransformedCoordinateSystem(
        XYZCoords(_masses()), H2SLinearOptTransformation()
    )
    tc_train = TransformedCoordinateSystem(
        XYZCoords(_masses()), H2SLinearOptTransformation(trainable=True)
    )
    assert jax.tree_util.tree_leaves(tc_frozen) == []
    assert len(jax.tree_util.tree_leaves(tc_train)) == 2

    leaves, treedef = jax.tree_util.tree_flatten(tc_train)
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    assert rebuilt.base is tc_train.base
    assert rebuilt.masses is tc_train.base.masses


def test_optax_update_roundtrips():
    """An optax update applied straight to the transformation object."""
    optax = pytest.importorskip("optax")

    transf = H2SLinearOptTransformation(trainable=True)
    a_before = np.asarray(transf.a).copy()

    grads = jax.tree_util.tree_map(jnp.ones_like, transf)
    opt = optax.sgd(1e-3)
    state = opt.init(transf)
    updates, _ = opt.update(grads, state)
    new = optax.apply_updates(transf, updates)

    assert isinstance(new, H2SLinearOptTransformation)
    assert new.trainable is True
    np.testing.assert_allclose(np.asarray(new.a), a_before - 1e-3, rtol=0, atol=1e-15)
    # The original is untouched — the update is functional.
    np.testing.assert_array_equal(np.asarray(transf.a), a_before)


def test_trainable_transform_survives_jit_as_an_argument():
    """A trainable transformation can cross a jit boundary as an argument."""
    base = XYZCoords(_masses())

    @jax.jit
    def gmat00(transf):
        tc = TransformedCoordinateSystem(base, transf)
        return KEO(tc).Gmat(Q_TILDE)[0, 0]

    transf = H2SLinearOptTransformation(trainable=True)
    assert float(gmat00(transf)) == pytest.approx(
        FROZEN_REFERENCE["H2SLinearOptTransformation"]["Gmat00"]
    )
