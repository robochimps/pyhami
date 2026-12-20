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

import re

import numpy as np
import pytest

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from pyhami.core.coords import LinearTransformation
from pyhami.core.flax_iresnet import CONFIG_NAME, WEIGHTS_NAME
from pyhami.core.iresnet import IResNetTransformation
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
# iResNet transformations.  The architecture is pyhami's own flax module, so
# everything except the download is exercised offline via from_model with a
# small config; the pretrained checkpoints are checked at the end when they
# are available (HuggingFace cache or network).
# ==========================================================================

def _cfg(n_dof, nblocks=2):
    return {
        "model_type": "iresnet", "n_dof": n_dof, "nblocks": nblocks,
        "features": [4, n_dof], "xref": [1.0] * n_dof,
        "intervals": [[-0.5, 0.5]] * n_dof, "a": [15.0] * n_dof,
        "b": [-15.0] * n_dof, "xmax": [2.0] * n_dof,
    }


def _qi(n):
    return jnp.asarray(1.0 + np.linspace(-0.2, 0.2, n))


@pytest.mark.parametrize("cls", IRESNET, ids=lambda c: c.__name__)
def test_iresnet_repository_configuration(cls):
    assert issubclass(cls, IResNetTransformation)
    assert "/" in cls._HF_REPO
    # pinned to a full commit hash: immutable, unlike a branch or a tag
    assert re.fullmatch(r"[0-9a-f]{40}", cls._HF_REVISION)


@pytest.mark.parametrize("cls", IRESNET, ids=lambda c: c.__name__)
def test_iresnet_frozen_has_no_leaves(cls):
    t = cls.from_model(_cfg(3))
    assert jax.tree_util.tree_leaves(t) == []
    leaves, treedef = jax.tree_util.tree_flatten(t)
    assert jax.tree_util.tree_unflatten(treedef, leaves) is t


@pytest.mark.parametrize("cls", IRESNET, ids=lambda c: c.__name__)
def test_iresnet_trainable_exposes_parameters(cls):
    t = cls.from_model(_cfg(3), trainable=True)
    leaves, treedef = jax.tree_util.tree_flatten(t)
    assert len(leaves) == 2 * 2 + 2 * 4          # per block: a, b + 2 layers x (w, b)
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    assert isinstance(rebuilt, cls) and rebuilt.trainable is True
    assert rebuilt.model is t.model              # static data rides as aux data


@pytest.mark.parametrize("n_dof", [3, 6])
def test_iresnet_frozen_and_trainable_agree_bitwise(n_dof):
    cfg = _cfg(n_dof)
    frozen = IResNetTransformation.from_model(cfg, key=3)
    trained = IResNetTransformation.from_model(cfg, frozen.params, trainable=True)
    q = _qi(n_dof)
    np.testing.assert_array_equal(np.asarray(frozen.forward(q)), np.asarray(trained.forward(q)))
    qt = frozen.forward(q)
    np.testing.assert_array_equal(np.asarray(frozen.inverse(qt)), np.asarray(trained.inverse(qt)))
    np.testing.assert_allclose(np.asarray(frozen.inverse(qt)), np.asarray(q), rtol=0, atol=1e-12)


def test_iresnet_inverse_derivatives_match_finite_differences():
    """The IFT custom JVP gives the right d(inverse)/dq and d(inverse)/dtheta."""
    t = IResNetTransformation.from_model(_cfg(3), key=5, trainable=True)
    qt = t.forward(_qi(3))
    J = jax.jacfwd(t.inverse)(qt)
    np.testing.assert_allclose(np.asarray(J), np.linalg.inv(np.asarray(jax.jacfwd(t.forward)(t.inverse(qt)))),
                               rtol=1e-9, atol=1e-11)
    loss = lambda tr: jnp.sum(tr.inverse(qt) ** 2)
    g = jax.grad(loss)(t).params["params"]["resnet_1"]["dense_block"]["b_0"]
    eps, fd = 1e-6, []
    for k in range(4):
        def shifted(sign):
            p = jax.tree_util.tree_map(lambda x: x, t.params)
            b = p["params"]["resnet_1"]["dense_block"]["b_0"]
            p["params"]["resnet_1"]["dense_block"]["b_0"] = b.at[k].add(sign * eps)
            return loss(IResNetTransformation.from_model(t.config, p, trainable=True))
        fd.append((shifted(1) - shifted(-1)) / (2 * eps))
    np.testing.assert_allclose(np.asarray(g), np.asarray(fd), rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize("cls", IRESNET, ids=lambda c: c.__name__)
def test_iresnet_gradient_shape(cls):
    t = cls.from_model(_cfg(3), trainable=True)
    g = jax.grad(lambda tr: jnp.sum(tr.params["params"]["linear__0"]["linear_a"] ** 2))(t)
    assert isinstance(g, cls)
    np.testing.assert_allclose(np.asarray(g.params["params"]["linear__0"]["linear_a"]), 2.0)


def test_iresnet_optax_update_roundtrips():
    optax = pytest.importorskip("optax")
    t = IResNetTransformation.from_model(_cfg(3), trainable=True)
    before = np.asarray(t.params["params"]["linear__0"]["linear_b"]).copy()
    grads = jax.tree_util.tree_map(jnp.ones_like, t)
    opt = optax.sgd(1e-3)
    new = optax.apply_updates(t, opt.update(grads, opt.init(t))[0])
    assert isinstance(new, IResNetTransformation) and new.trainable
    np.testing.assert_allclose(np.asarray(new.params["params"]["linear__0"]["linear_b"]),
                               before - 1e-3, rtol=0, atol=1e-15)


# ==========================================================================
# Checkpoint format: config.json + flax_model.msgpack, nothing else.
# ==========================================================================

def test_save_and_load_pretrained_roundtrip(tmp_path):
    t = IResNetTransformation.from_model(_cfg(3), key=7, trainable=True)
    t.save_pretrained(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == [CONFIG_NAME, WEIGHTS_NAME]
    back = IResNetTransformation.from_pretrained(tmp_path)
    assert back.trainable is False and back.config == t.config
    q = _qi(3)
    np.testing.assert_array_equal(np.asarray(back.forward(q)), np.asarray(t.forward(q)))


def test_scalar_xmax_is_broadcast():
    cfg = _cfg(3)
    cfg["xmax"] = 2.0
    assert IResNetTransformation.from_model(cfg).model.xmax == (2.0, 2.0, 2.0)


def test_mismatched_weights_are_rejected():
    small = IResNetTransformation.from_model(_cfg(3, nblocks=2))
    with pytest.raises(ValueError, match="do not match"):
        IResNetTransformation.from_model(_cfg(3, nblocks=3), small.params)


def test_wrong_model_type_is_rejected():
    cfg = _cfg(3)
    cfg["model_type"] = "something-else"
    with pytest.raises(ValueError, match="model_type"):
        IResNetTransformation.from_model(cfg)


def test_missing_files_in_local_dir(tmp_path):
    (tmp_path / CONFIG_NAME).write_text("{}")
    with pytest.raises(FileNotFoundError, match=WEIGHTS_NAME):
        IResNetTransformation.from_pretrained(tmp_path)


# ==========================================================================
# Published checkpoints -- need the HuggingFace cache or network.
# ==========================================================================

def _pretrained_or_skip(cls, **kw):
    try:
        return cls(**kw)
    except Exception as exc:          # offline, or repository not yet published
        pytest.skip(f"{cls.__name__} not available: {type(exc).__name__}: {exc}")


@pytest.mark.parametrize("cls", IRESNET, ids=lambda c: c.__name__)
def test_pretrained_frozen_and_trainable_agree(cls):
    frozen = _pretrained_or_skip(cls)
    trained = cls(trainable=True)
    n = frozen.n_dof
    assert len(jax.tree_util.tree_leaves(trained)) == 80
    q = jnp.asarray(frozen.config["xref"]) + jnp.asarray(frozen.config["intervals"]).mean(axis=1)
    qt = frozen.forward(q)
    np.testing.assert_array_equal(np.asarray(qt), np.asarray(trained.forward(q)))
    np.testing.assert_allclose(np.asarray(frozen.inverse(qt)), np.asarray(q), rtol=0, atol=1e-12)
    assert qt.shape == (n,)
