"""H₂S iResNet coordinate transformation — standalone compiled module.

Pure-JAX inference implementation.  No Flax dependency required.
Compiled to a platform binary with MyPyC::

    cd pyhami && bash ../build_all.sh iresnet_h2s

The source can be deleted once the binary is verified.

Architecture hyperparameters are loaded at import time from::

    pyhami/molecules/h2s/params/iresnet_transf/config.json

Trained parameters (Flax pytree saved with joblib) are passed in at call
time via ``forward`` / ``inverse`` — this module is parameter-agnostic.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

# ═══════════════════════════════════════════════════════════════════════════════
#  Load architecture config
# ═══════════════════════════════════════════════════════════════════════════════

_CONFIG_PATH = (
    Path(__file__).resolve().parent.parent
    / "params" / "iresnet_transf" / "config.json"
)
with open(_CONFIG_PATH) as _f:
    _cfg = json.load(_f)

# Equilibrium reference geometry (Å, Å, rad)
_xref: jax.Array = jnp.array(_cfg["xref"],      dtype=jnp.float64)
# Physical-space intervals per DOF
_intervals: jax.Array = jnp.array(_cfg["intervals"], dtype=jnp.float64)
# LinearOnInterval fixed parameters (opt_a=False, opt_b=False → not in params dict)
_a_lo_raw: jax.Array = jnp.array(_cfg["a"], dtype=jnp.float64)
_b_lo_raw: jax.Array = jnp.array(_cfg["b"], dtype=jnp.float64)
# Scalar architecture constants
_xmax: float    = float(_cfg["xmax"])
_nblocks: int   = int(_cfg["nblocks"])
_nlayers: int   = len(_cfg["features"])   # layers per dense block (=3 for [8,8,3])
_lc: float      = 0.9                     # Lipschitz constant


# ═══════════════════════════════════════════════════════════════════════════════
#  LinearOnInterval helpers
#  Maps between raw (unconstrained) parameters and effective (a, b) values.
# ═══════════════════════════════════════════════════════════════════════════════

def _cond_b_infinite(b: jax.Array, iv: jax.Array) -> jax.Array:   return b
def _cond_b_open_right(b: jax.Array, iv: jax.Array) -> jax.Array: return b ** 2 + iv[0]
def _cond_b_finite(b: jax.Array, iv: jax.Array) -> jax.Array:
    return iv[0] + jax.nn.sigmoid(b) * (iv[1] - iv[0])

def _cond_a_infinite(a: jax.Array, b: jax.Array, iv: jax.Array) -> jax.Array:   return a
def _cond_a_open_right(a: jax.Array, b: jax.Array, iv: jax.Array) -> jax.Array: return a ** 2
def _cond_a_finite(a: jax.Array, b: jax.Array, iv: jax.Array) -> jax.Array:
    return jax.nn.sigmoid(a) / 2.0 * (iv[1] - b)

def _apply_b(idx: jax.Array, b: jax.Array, iv: jax.Array) -> jax.Array:
    return jax.lax.switch(
        idx, [_cond_b_infinite, _cond_b_open_right, _cond_b_finite], b, iv)

def _apply_a(idx: jax.Array, a: jax.Array, b: jax.Array, iv: jax.Array) -> jax.Array:
    return jax.lax.switch(
        idx, [_cond_a_infinite, _cond_a_open_right, _cond_a_finite], a, b, iv)

# Interval type index: 0 = (−∞, ∞), 1 = [l, ∞), 2 = [l, r] finite
_loi_index: jax.Array = jnp.where(
    (_intervals[:, 0] == -jnp.inf) & (_intervals[:, 1] == jnp.inf), 0,
    jnp.where((_intervals[:, 0] != -jnp.inf) & (_intervals[:, 1] == jnp.inf), 1, 2),
)

def _loi_eff_b(b_raw: jax.Array) -> jax.Array:
    return jax.vmap(_apply_b, (0, 0, 0))(_loi_index, b_raw, _intervals)

def _loi_eff_a(a_raw: jax.Array, b: jax.Array) -> jax.Array:
    return jax.vmap(_apply_a, (0, 0, 0, 0))(_loi_index, a_raw, b, _intervals)

# Precompute effective (a, b) for linear_output — these are fixed constants
# because opt_a=False, opt_b=False, so they never appear in the params dict.
_b_lo_eff: jax.Array = _loi_eff_b(_b_lo_raw)
_a_lo_eff: jax.Array = _loi_eff_a(_a_lo_raw, _b_lo_eff)


# ═══════════════════════════════════════════════════════════════════════════════
#  Activation
# ═══════════════════════════════════════════════════════════════════════════════

def _lipswish(x: jax.Array) -> jax.Array:
    return x / 1.1 * jax.nn.sigmoid(x)


# ═══════════════════════════════════════════════════════════════════════════════
#  Lipschitz-constrained dense block
# ═══════════════════════════════════════════════════════════════════════════════

def _dense_fwd(dp: Any, x: jax.Array) -> jax.Array:
    """Forward pass of _InvertibleDenseBlock with SVD Lipschitz constraint."""
    for i in range(_nlayers):
        W: jax.Array = dp[f"w_{i}"]
        b: jax.Array = dp[f"b_{i}"]
        L, S, R = jnp.linalg.svd(W, full_matrices=False)
        W = jnp.dot(L * jnp.minimum(S, _lc), R)
        x = _lipswish(jnp.dot(x, W) + b)
    return x


# ═══════════════════════════════════════════════════════════════════════════════
#  iResNet block  f(x) + x  and its fixed-point inverse
# ═══════════════════════════════════════════════════════════════════════════════

def _resblock_fwd(rp: Any, x: jax.Array) -> jax.Array:
    return _dense_fwd(rp["dense_block"], x) + x

def _resblock_inv(rp: Any, x: jax.Array, n_iter: int = 30) -> jax.Array:
    """Fixed-point inversion: x_{k+1} = x_0 − f(x_k)."""
    x0 = x
    for _ in range(n_iter):
        x = x0 - _dense_fwd(rp["dense_block"], x)
    return x


# ═══════════════════════════════════════════════════════════════════════════════
#  Public interface
#
#  Parameter dict layout (Flax naming, top-level key "params"):
#
#    variables["params"]["linear__0"] … ["linear__N-1"]
#        linear_a : (3,)   per-block diagonal scale
#        linear_b : (3,)   per-block shift
#
#    variables["params"]["resnet_0"] … ["resnet_N-1"]
#        dense_block:
#            w_0 : (3, 8)   kernel layer 0
#            b_0 : (8,)     bias   layer 0
#            w_1 : (8, 8)   kernel layer 1
#            b_1 : (8,)     bias   layer 1
#            w_2 : (8, 3)   kernel layer 2
#            b_2 : (3,)     bias   layer 2
#
#  wrapper_linear, linear_output, wrapper have no trainable params.
# ═══════════════════════════════════════════════════════════════════════════════

def forward(variables: Any, q: jax.Array) -> jax.Array:
    """Physical coords → iResNet flow coords.

    Parameters
    ----------
    variables :
        Flax variables dict (``{"params": {...}}``), loaded by
        ``H2SIResNetTransformation`` via joblib.
    q : jax.Array, shape (3,)
        Physical internal coordinates (r₁ [Å], r₂ [Å], α [rad]).

    Returns
    -------
    jax.Array, shape (3,)
        Dimensionless flow coordinates q̃.

    Notes
    -----
    Fully JAX-traceable: ``jax.jit``, ``jax.grad``, ``jax.hessian``,
    and ``jax.vmap`` all work through this function.
    """
    p: Any = variables["params"]
    x: jax.Array = q - _xref

    # linear_output forward: physical displacement → (−1, 1)
    x = (x - _b_lo_eff) / _a_lo_eff - 1.0

    # Tanh2 inverse: atanh maps (−1, 1) → ℝ
    x = jnp.arctanh(jnp.clip(x, -1.0 + 1e-6, 1.0 - 1e-6))

    # iResNet blocks
    for i in range(_nblocks):
        lp: Any = p[f"linear__{i}"]
        rp: Any = p[f"resnet_{i}"]
        x = (x - lp["linear_b"]) / lp["linear_a"]   # Linear forward
        x = _resblock_fwd(rp, x)

    # wrapper_linear inverse: × xmax
    x = x * _xmax
    return x


def inverse(variables: Any, q_tilde: jax.Array) -> jax.Array:
    """iResNet flow coords → physical coords.

    Parameters
    ----------
    variables :
        Flax variables dict (``{"params": {...}}``), loaded by
        ``H2SIResNetTransformation`` via joblib.
    q_tilde : jax.Array, shape (3,)
        Dimensionless flow coordinates q̃.

    Returns
    -------
    jax.Array, shape (3,)
        Physical internal coordinates (r₁ [Å], r₂ [Å], α [rad]).

    Notes
    -----
    Inversion uses 30-iteration fixed-point: x_{k+1} = x_0 − f(x_k).
    Fully JAX-traceable.
    """
    p: Any = variables["params"]
    x: jax.Array = q_tilde

    # wrapper_linear forward: ÷ xmax
    x = x / _xmax

    # iResNet blocks (reversed)
    for i in range(_nblocks - 1, -1, -1):
        lp: Any = p[f"linear__{i}"]
        rp: Any = p[f"resnet_{i}"]
        x = _resblock_inv(rp, x)
        x = x * lp["linear_a"] + lp["linear_b"]     # Linear inverse

    # Tanh2 forward: tanh maps ℝ → (−1, 1)
    x = jnp.tanh(x)

    # linear_output inverse: (−1, 1) → physical displacement
    x = _a_lo_eff * (x + 1.0) + _b_lo_eff
    return x + _xref
