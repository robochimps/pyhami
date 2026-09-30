"""The iResNet normalising flow as a flax-linen module, plus its checkpoint format.

This is the **single** definition of the iResNet architecture in pyhami.  Every
published coordinate transformation (H2S, H2CO, HCN, ...) is an instance of
:class:`IResNetFlow`; the molecules differ only in their hyperparameters
(``config.json``) and trained weights (``flax_model.msgpack``).  The HuggingFace
repositories hold exactly those two files and no code -- the same split as
``transformers``/``timm``: the library owns the architecture, the Hub owns
config and weights.

The flow is::

    q -> q - xref -> LinearOnInterval -> atanh
      -> nblocks x (diagonal Linear, iResNet block x + f(x))
      -> * xmax  =  q_tilde

and back.  Invertibility is enforced at evaluation time by clipping the singular
values of every dense kernel at ``lipschitz``, so the raw kernels can be
optimised freely.

Parameter names and nesting (identical to the original checkpoints)::

    params/linear__{i}/linear_a          (n_dof,)
    params/linear__{i}/linear_b          (n_dof,)
    params/resnet_{i}/dense_block/w_{j}  (in, out)
    params/resnet_{i}/dense_block/b_{j}  (out,)

Checkpoint format
-----------------
``config.json``          hyperparameters, see :func:`from_config`
``flax_model.msgpack``   ``{"params": ...}`` serialised with
                         :func:`flax.serialization.msgpack_serialize`

msgpack is plain data: unlike a pickle, loading it cannot execute code.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

import flax.linen as nn
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

#: Model type tag written to / required in ``config.json``.
MODEL_TYPE = "iresnet"
#: Hyperparameter file inside a model directory / HuggingFace repository.
CONFIG_NAME = "config.json"
#: Weight file inside a model directory / HuggingFace repository.
WEIGHTS_NAME = "flax_model.msgpack"


def _lipswish(x: jax.Array) -> jax.Array:
    return x / 1.1 * jax.nn.sigmoid(x)


# ---------------------------------------------------------------------------
# LinearOnInterval effective parameters
#
# The input layer maps each coordinate's interval onto (-1, 1).  Its raw scale
# and shift are fixed hyperparameters (not trained), so they are resolved once
# here, in numpy, and enter the module as constants.
# ---------------------------------------------------------------------------

def linear_on_interval(a_raw, b_raw, intervals):
    """Effective ``(a, b)`` of the LinearOnInterval layer."""
    a_raw = np.asarray(a_raw, dtype=float)
    b_raw = np.asarray(b_raw, dtype=float)
    iv = np.asarray(intervals, dtype=float)
    sig = lambda z: 1.0 / (1.0 + np.exp(-z))

    a = np.empty_like(a_raw)
    b = np.empty_like(b_raw)
    for d in range(a_raw.size):
        lo, hi = iv[d]
        if lo == -np.inf and hi == np.inf:          # (-inf, inf)
            b[d], a[d] = b_raw[d], a_raw[d]
        elif hi == np.inf:                           # [lo, inf)
            b[d], a[d] = b_raw[d] ** 2 + lo, a_raw[d] ** 2
        else:                                        # [lo, hi]
            b[d] = lo + sig(b_raw[d]) * (hi - lo)
            a[d] = sig(a_raw[d]) / 2.0 * (hi - b[d])
    return tuple(float(x) for x in a), tuple(float(x) for x in b)


# ---------------------------------------------------------------------------
# Modules
# ---------------------------------------------------------------------------

class _LipschitzDense(nn.Module):
    """Dense stack whose kernels are spectrally clipped at every evaluation."""

    features: Sequence[int]
    lipschitz: float

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        for i, feat in enumerate(self.features):
            w = self.param(f"w_{i}", nn.initializers.lecun_normal(),
                           (x.shape[-1], feat), jnp.float64)
            b = self.param(f"b_{i}", nn.initializers.zeros_init(),
                           (feat,), jnp.float64)
            L, S, R = jnp.linalg.svd(w, full_matrices=False)
            w = jnp.dot(L * jnp.minimum(S, self.lipschitz), R)
            x = _lipswish(jnp.dot(x, w) + b)
        return x


class _ResBlock(nn.Module):
    """``x + f(x)`` with a fixed-point inverse.

    The inverse iteration runs in :func:`jax.lax.fori_loop` rather than being
    unrolled.  It is a primal-only computation -- :func:`make_flow_fns` attaches
    an inverse-function-theorem JVP that never differentiates it -- so rolling
    it up cannot change any derivative, only the size of the traced graph.
    """

    features: Sequence[int]
    lipschitz: float
    n_iter: int = 30

    @nn.compact
    def __call__(self, x: jax.Array, invert: bool = False) -> jax.Array:
        dense = _LipschitzDense(self.features, self.lipschitz, name="dense_block")
        if not invert:
            return dense(x) + x
        x0 = x
        return jax.lax.fori_loop(0, self.n_iter, lambda _i, xk: x0 - dense(xk), x0)


class _Linear(nn.Module):
    """Per-block diagonal affine map."""

    n_dof: int

    @nn.compact
    def __call__(self, x: jax.Array, invert: bool = False) -> jax.Array:
        a = self.param("linear_a", nn.initializers.ones_init(),
                       (self.n_dof,), jnp.float64)
        b = self.param("linear_b", nn.initializers.zeros_init(),
                       (self.n_dof,), jnp.float64)
        return x * a + b if invert else (x - b) / a


class IResNetFlow(nn.Module):
    """iResNet bijection between physical and flow coordinates.

    ``apply(variables, q)`` maps physical -> flow;
    ``apply(variables, q_tilde, invert=True)`` maps back.  Use
    :func:`make_flow_fns` to get the pair of functions with the
    inverse-function-theorem derivative rule attached, and :func:`from_config`
    to build the module from a ``config.json`` dict.

    All tuple-valued attributes have length ``n_dof``.  ``xmax`` is per
    coordinate (a scalar in the config is broadcast by :func:`from_config`).
    """

    nblocks: int
    features: Sequence[int]
    xref: Sequence[float]
    a_eff: Sequence[float]
    b_eff: Sequence[float]
    xmax: Sequence[float]
    lipschitz: float = 0.9
    n_iter: int = 30

    @property
    def n_dof(self) -> int:
        return len(self.xref)

    @nn.compact
    def __call__(self, q: jax.Array, invert: bool = False) -> jax.Array:
        xref = jnp.asarray(self.xref, dtype=jnp.float64)
        a = jnp.asarray(self.a_eff, dtype=jnp.float64)
        b = jnp.asarray(self.b_eff, dtype=jnp.float64)
        xmax = jnp.asarray(self.xmax, dtype=jnp.float64)

        lin = [_Linear(self.n_dof, name=f"linear__{i}") for i in range(self.nblocks)]
        res = [_ResBlock(self.features, self.lipschitz, self.n_iter,
                         name=f"resnet_{i}") for i in range(self.nblocks)]

        if not invert:
            x = q - xref
            x = (x - b) / a - 1.0                       # -> (-1, 1)
            x = jnp.arctanh(jnp.clip(x, -1.0 + 1e-6, 1.0 - 1e-6))
            for i in range(self.nblocks):
                x = res[i](lin[i](x))
            return x * xmax

        x = q / xmax
        for i in range(self.nblocks - 1, -1, -1):
            x = lin[i](res[i](x, invert=True), invert=True)
        x = jnp.tanh(x)
        return a * (x + 1.0) + b + xref


# ---------------------------------------------------------------------------
# Inverse function theorem
# ---------------------------------------------------------------------------

def ift_inverse(forward: Callable, inverse_primal: Callable) -> Callable:
    """Attach the inverse-function-theorem JVP to an inverse map.

    Both arguments take ``(variables, q)``.  Differentiating the returned
    function costs one pass through ``forward`` and one n_dof x n_dof solve,

        dr = J_q(r)^-1 (dq_tilde - (df/dtheta)|_r dtheta),

    instead of unrolling whatever iteration ``inverse_primal`` uses.  That
    keeps the graph O(1) in the iteration count, which is what makes G-matrix
    and pseudo-potential evaluations affordable.
    """

    @jax.custom_jvp
    def inverse(variables: Any, q_tilde: jax.Array) -> jax.Array:
        return inverse_primal(variables, q_tilde)

    @inverse.defjvp
    def _jvp(primals, tangents):
        variables, q_tilde = primals
        dvariables, v = tangents
        r = inverse(variables, q_tilde)
        _, df_dtheta_v = jax.jvp(
            lambda theta: forward(theta, r), (variables,), (dvariables,))
        Jf = jax.jacrev(forward, argnums=1)(variables, r)
        return r, jnp.linalg.solve(Jf, v - df_dtheta_v)

    return inverse


def make_flow_fns(model: IResNetFlow):
    """Return ``(forward, inverse)`` functions of ``(variables, q)``."""

    def forward(variables, q):
        return model.apply(variables, q)

    def inverse_primal(variables, q_tilde):
        return model.apply(variables, q_tilde, invert=True)

    return forward, ift_inverse(forward, inverse_primal)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def from_config(cfg: Mapping[str, Any]) -> IResNetFlow:
    """Build the flow from a ``config.json`` dict.

    Required keys: ``nblocks``, ``features``, ``xref``, ``intervals``, ``a``,
    ``b``, ``xmax``.  Optional: ``lipschitz`` (0.9), ``n_iter`` (30),
    ``n_dof`` (checked against ``xref``), ``model_type`` (must be
    ``"iresnet"`` if present).  Other keys (descriptions, coordinate labels,
    units) are ignored.
    """
    model_type = cfg.get("model_type", MODEL_TYPE)
    if model_type != MODEL_TYPE:
        raise ValueError(f"config model_type is {model_type!r}, expected {MODEL_TYPE!r}")

    xref = tuple(float(x) for x in cfg["xref"])
    n_dof = len(xref)
    if "n_dof" in cfg and int(cfg["n_dof"]) != n_dof:
        raise ValueError(f"config n_dof={cfg['n_dof']} but xref has {n_dof} entries")
    features = tuple(int(f) for f in cfg["features"])
    if features[-1] != n_dof:
        raise ValueError(
            f"last entry of features must equal n_dof={n_dof}, got {features}")
    xmax = np.broadcast_to(np.asarray(cfg["xmax"], dtype=float), (n_dof,))
    a_eff, b_eff = linear_on_interval(cfg["a"], cfg["b"], cfg["intervals"])

    return IResNetFlow(
        nblocks=int(cfg["nblocks"]),
        features=features,
        xref=xref,
        a_eff=a_eff,
        b_eff=b_eff,
        xmax=tuple(float(x) for x in xmax),
        lipschitz=float(cfg.get("lipschitz", 0.9)),
        n_iter=int(cfg.get("n_iter", 30)),
    )


def load_config(path: str | Path) -> dict:
    with open(path) as fh:
        return json.load(fh)


def save_config(path: str | Path, cfg: Mapping[str, Any]) -> None:
    """Write ``cfg`` as JSON with one key per line and each value on one line."""
    body = ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in cfg.items())
    Path(path).write_text("{\n" + body + "\n}\n")


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------

def save_variables(path: str | Path, variables: Any) -> None:
    """Write ``{"params": ...}`` to ``path`` as flax msgpack (float64)."""
    from flax import serialization

    state = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float64), variables)
    Path(path).write_bytes(serialization.msgpack_serialize(state))


def load_variables(path: str | Path) -> dict:
    """Read a flax msgpack weight file into a dict of float64 jax arrays."""
    from flax import serialization

    state = serialization.msgpack_restore(Path(path).read_bytes())
    return jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float64), state)


def init_variables(model: IResNetFlow, key: jax.Array | int = 0) -> dict:
    """Fresh randomly initialised variables for ``model`` (training from scratch)."""
    if isinstance(key, int):
        key = jax.random.PRNGKey(key)
    return model.init(key, jnp.zeros(model.n_dof, dtype=jnp.float64))


def check_variables(model: IResNetFlow, variables: Any) -> None:
    """Raise ``ValueError`` unless ``variables`` has exactly the tree ``model`` expects."""
    expected = jax.eval_shape(lambda k: init_variables(model, k), jax.random.PRNGKey(0))
    exp = {jax.tree_util.keystr(p): tuple(x.shape)
           for p, x in jax.tree_util.tree_leaves_with_path(expected)}
    got = {jax.tree_util.keystr(p): tuple(np.shape(x))
           for p, x in jax.tree_util.tree_leaves_with_path(variables)}
    if exp != got:
        missing = sorted(set(exp) - set(got))
        extra = sorted(set(got) - set(exp))
        wrong = sorted(k for k in set(exp) & set(got) if exp[k] != got[k])
        raise ValueError(
            "weights do not match the architecture in config.json:\n"
            f"  missing: {missing[:5]}{' ...' if len(missing) > 5 else ''}\n"
            f"  unexpected: {extra[:5]}{' ...' if len(extra) > 5 else ''}\n"
            f"  wrong shape: {[(k, got[k], exp[k]) for k in wrong[:5]]}"
        )
