"""Trainable-transformation contract, across every molecule that ships one.

The machinery itself lives in :mod:`pyhami.core` and is molecule-agnostic; what
this checks is that each published transformation actually honours the
contract:

* frozen is the default and is inert under JAX -- zero pytree leaves, and the
  object round-trips through the tree machinery unchanged;
* ``trainable=True`` exposes the parameters as leaves, so ``jax.grad`` returns a
  transformation-shaped gradient and optax can update the object directly;
* frozen and trainable produce bit-identical coordinates;
* ``tree_unflatten`` never calls ``__init__``.
"""
from __future__ import annotations

import numpy as np
import pytest

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from pyhami.core.coords import LinearTransformation
from pyhami.core.iresnet import IResNetTransformation, _load_params, _to_arrays
from pyhami.molecules.h2co.coords.iresnet import H2COIResNetTransformation
from pyhami.molecules.h2co.coords.linear import H2COLinearTransformation
from pyhami.molecules.h2s.coords.iresnet import H2SIResNetTransformation
from pyhami.molecules.h2s.coords.linear import H2SLinearTransformation
from pyhami.molecules.h2s.coords.linear_opt import H2SLinearOptTransformation
from pyhami.molecules.hcn.coords.iresnet import HCNIResNetTransformation

LINEAR = [H2SLinearTransformation, H2SLinearOptTransformation, H2COLinearTransformation]
IRESNET = [H2SIResNetTransformation, H2COIResNetTransformation, HCNIResNetTransformation]


# ==========================================================================
# Linear transformations -- fully exercisable, no network needed
# ==========================================================================

def _q(n):
    return jnp.asarray(np.linspace(0.11, 0.37, n))


@pytest.mark.parametrize("cls", LINEAR, ids=lambda c: c.__name__)
def test_default_is_frozen_and_inert(cls):
    t = cls()
    assert t.trainable is False
    assert jax.tree_util.tree_leaves(t) == []
    leaves, treedef = jax.tree_util.tree_flatten(t)
    assert jax.tree_util.tree_unflatten(treedef, leaves) is t


@pytest.mark.parametrize("cls", LINEAR, ids=lambda c: c.__name__)
def test_trainable_exposes_two_leaves(cls):
    t = cls(trainable=True)
    leaves = jax.tree_util.tree_leaves(t)
    assert len(leaves) == 2
    assert all(x.shape == (t.a.shape[0],) for x in leaves)


@pytest.mark.parametrize("cls", LINEAR, ids=lambda c: c.__name__)
def test_frozen_and_trainable_agree_bitwise(cls):
    frozen, trained = cls(), cls(trainable=True)
    q = _q(frozen.a.shape[0])
    np.testing.assert_array_equal(np.asarray(frozen.forward(q)),
                                  np.asarray(trained.forward(q)))
    np.testing.assert_array_equal(np.asarray(frozen.inverse(q)),
                                  np.asarray(trained.inverse(q)))


@pytest.mark.parametrize("cls", LINEAR, ids=lambda c: c.__name__)
def test_roundtrip(cls):
    t = cls(trainable=True)
    q = _q(t.a.shape[0])
    np.testing.assert_allclose(t.inverse(t.forward(q)), q, rtol=0, atol=1e-13)


@pytest.mark.parametrize("cls", LINEAR, ids=lambda c: c.__name__)
def test_unflatten_does_not_call_init(cls):
    t = cls(trainable=True)
    called = []
    orig = LinearTransformation.__init__

    def spy(self, *a, **kw):
        called.append(1)
        return orig(self, *a, **kw)

    LinearTransformation.__init__ = spy
    try:
        leaves, treedef = jax.tree_util.tree_flatten(t)
        rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    finally:
        LinearTransformation.__init__ = orig

    assert called == []
    assert isinstance(rebuilt, cls)
    np.testing.assert_array_equal(np.asarray(rebuilt.a), np.asarray(t.a))


@pytest.mark.parametrize("cls", LINEAR, ids=lambda c: c.__name__)
def test_optax_update_roundtrips(cls):
    optax = pytest.importorskip("optax")
    t = cls(trainable=True)
    before = np.asarray(t.a).copy()
    grads = jax.tree_util.tree_map(jnp.ones_like, t)
    opt = optax.sgd(1e-3)
    new = optax.apply_updates(t, opt.update(grads, opt.init(t))[0])
    assert isinstance(new, cls) and new.trainable is True
    np.testing.assert_allclose(np.asarray(new.a), before - 1e-3, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(np.asarray(t.a), before)   # original untouched


# ==========================================================================
# iResNet transformations -- configuration and pytree behaviour.
# Instantiating one needs the HuggingFace cache, so these avoid construction.
# ==========================================================================

@pytest.mark.parametrize("cls", IRESNET, ids=lambda c: c.__name__)
def test_iresnet_repository_configuration(cls):
    assert issubclass(cls, IResNetTransformation)
    assert "/" in cls._HF_REPO
    assert cls._HF_REVISION and len(cls._HF_REVISION) >= 8
    assert cls._ARCH_FILE.endswith(".py")
    assert cls._PARAMS_FILE
    assert cls._N_DOF > 0


def _fake(cls, trainable):
    """An instance with stand-in parameters, bypassing the download."""
    obj = object.__new__(cls)
    obj.trainable = trainable
    obj._params = {"params": {"linear__0": {"linear_a": jnp.ones(cls._N_DOF),
                                            "linear_b": jnp.zeros(cls._N_DOF)}}}
    obj._fwd_fn = lambda v, q: q
    obj._inv_fn = lambda v, q: q
    return obj


@pytest.mark.parametrize("cls", IRESNET, ids=lambda c: c.__name__)
def test_iresnet_frozen_has_no_leaves(cls):
    t = _fake(cls, trainable=False)
    assert jax.tree_util.tree_leaves(t) == []
    leaves, treedef = jax.tree_util.tree_flatten(t)
    assert jax.tree_util.tree_unflatten(treedef, leaves) is t


@pytest.mark.parametrize("cls", IRESNET, ids=lambda c: c.__name__)
def test_iresnet_trainable_exposes_parameters(cls):
    t = _fake(cls, trainable=True)
    leaves, treedef = jax.tree_util.tree_flatten(t)
    assert len(leaves) == 2
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    assert isinstance(rebuilt, cls) and rebuilt.trainable is True
    assert rebuilt._fwd_fn is t._fwd_fn        # callables ride as aux data


@pytest.mark.parametrize("cls", IRESNET, ids=lambda c: c.__name__)
def test_iresnet_gradient_shape(cls):
    t = _fake(cls, trainable=True)
    g = jax.grad(lambda tr: jnp.sum(tr._params["params"]["linear__0"]["linear_a"] ** 2))(t)
    assert isinstance(g, cls)
    np.testing.assert_allclose(
        np.asarray(g._params["params"]["linear__0"]["linear_a"]), 2.0)


# ==========================================================================
# Parameter loading: the published repositories are not consistent about
# whether the checkpoint is JSON or a joblib pickle, or about the suffix.
# ==========================================================================

def test_load_params_json(tmp_path):
    import json
    p = tmp_path / "params.json"
    p.write_text(json.dumps({"params": {"blk": {"w": [[1.0, 2.0], [3.0, 4.0]]}}}))
    out = _load_params(p)
    assert out["params"]["blk"]["w"].dtype == jnp.float64
    np.testing.assert_array_equal(np.asarray(out["params"]["blk"]["w"]),
                                  [[1.0, 2.0], [3.0, 4.0]])


def test_load_params_pickle_with_json_suffix(tmp_path):
    """A joblib pickle that merely carries a .json name must still load."""
    joblib = pytest.importorskip("joblib")
    p = tmp_path / "params.json"
    joblib.dump({"params": {"blk": {"w": jnp.ones((2, 2))}}}, p)
    out = _load_params(p)
    np.testing.assert_array_equal(np.asarray(out["params"]["blk"]["w"]), np.ones((2, 2)))


def test_load_params_joblib(tmp_path):
    joblib = pytest.importorskip("joblib")
    p = tmp_path / "params.joblib"
    joblib.dump({"params": {"blk": {"w": jnp.arange(4.0)}}}, p)
    out = _load_params(p)
    np.testing.assert_array_equal(np.asarray(out["params"]["blk"]["w"]), np.arange(4.0))


def test_to_arrays_is_recursive():
    out = _to_arrays({"a": {"b": [1, 2, 3]}, "c": 4})
    assert out["a"]["b"].shape == (3,)
    assert out["c"].shape == ()
