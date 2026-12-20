"""JAX primitives with forward-mode and Taylor-mode (``jax.experimental.jet``) rules.

Ported from vibrojet (https://github.com/robochimps/vibrojet, commit
``dc91d8227539990795d12e17acf8975d0f7672cd``, ``vibrojet/jet_prim.py``,
author A. Yachmenev) for use by :mod:`pyhami.core.frames`.

Only the primitives the frame transformations need are included:

* :func:`inv`           — 3x3 / small matrix inverse
* :func:`eigh`          — symmetric eigen-decomposition (PAS, quaternion Eckart)
* :func:`eckart_kappa`  — Eckart rotation matrix by the exp(-kappa) method of
  A. Yachmenev, S. N. Yurchenko, J. Chem. Phys. 143, 014105 (2015),
  https://doi.org/10.1063/1.4923039

Changes relative to vibrojet (the arithmetic per iteration is unchanged):

* The iteration and Taylor-expansion settings (``no_iters``,
  ``taylor_order``, ``taylor_squaring``) are static primitive parameters
  instead of a mutable global ``PARAMS`` dict.  In vibrojet the jitted
  solver read the globals only when first traced, so two Eckart frames with
  different settings silently shared the first one's.
* The Eckart iteration is a :func:`jax.lax.fori_loop` instead of an
  unrolled Python loop, and the JVP rule solves its (linear) fixed-point
  equation for the tangent exactly instead of iterating it.  Both keep
  compile times of high-order derivatives manageable; the exact solve also
  makes the rule transposable, so reverse mode works.
* Batching rules accept any batch axis (and a batched reference geometry),
  and call ``Primitive.bind`` rather than the non-callable primitive.
* Primitives are registered under pyhami-specific names so they cannot clash
  with vibrojet's if both packages are imported.

These are internal helpers; the public interface is :mod:`pyhami.core.frames`.
"""
from __future__ import annotations

import inspect
import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import jet
from jax.extend.core import Primitive
from jax.interpreters import ad, batching, mlir

try:  # jax >= 0.4.36 moved ShapedArray; keep both spellings working
    from jax.core import ShapedArray
except ImportError:  # pragma: no cover
    from jax._src.core import ShapedArray

jax.config.update("jax_enable_x64", True)

# ---------------------------------------------------------------------------
# Series convention of jet rules
#
# The Taylor rules below are written, as in vibrojet, for series of
# derivatives: term k of an input or output series is the k-th derivative
# f^(k) along the expansion direction.  Newer JAX versions (those whose
# ``jet`` accepts ``factorial_scaled``) instead pass and expect Taylor
# coefficients f^(k) / k!.  ``_derivative_rule`` converts at the boundary, so
# the rules work with both.
# ---------------------------------------------------------------------------

_RULES_USE_TAYLOR_COEFFICIENTS = "factorial_scaled" in inspect.signature(jet.jet).parameters


def _scale_terms(terms, power):
    """Multiply term k (k = 1, 2, ...) of one series by (k!)**power."""
    if terms is jet.zero_series:
        return terms
    return [t if t is jet.zero_term else t * float(math.factorial(k)) ** power
            for k, t in enumerate(terms, start=1)]


def _derivative_rule(rule, multiple_results=False):
    """Adapt a rule written for derivatives to the series convention of this JAX."""
    if not _RULES_USE_TAYLOR_COEFFICIENTS:
        return rule

    def wrapped(primals_in, series_in, **params):
        series_in = [_scale_terms(s, 1) for s in series_in]
        primal_out, series_out = rule(primals_in, series_in, **params)
        if multiple_results:
            series_out = type(series_out)(_scale_terms(s, -1) for s in series_out)
        else:
            series_out = _scale_terms(series_out, -1)
        return primal_out, series_out

    return wrapped


#: Default settings of the exp(-kappa) Eckart solver (vibrojet defaults).
ECKART_DEFAULTS = {"no_iters": 10, "taylor_order": 10, "taylor_squaring": 4}


def _fact(n):
    return lax.exp(lax.lgamma(n + 1.0))


def _scale(k, j):
    return 1.0 / (_fact(k - j) * _fact(j))


def _batch_to_front(x, d, size):
    """Move batch axis *d* of *x* to 0, broadcasting unbatched inputs."""
    if d is None:
        return jnp.broadcast_to(x, (size,) + x.shape)
    return jnp.moveaxis(x, d, 0)


# ---------------------------------------------------------------------------
# Matrix inverse
# ---------------------------------------------------------------------------

inv_p = Primitive("pyhami_inv")


def inv(a):
    return inv_p.bind(a)


inv_p.def_impl(lambda a: jnp.linalg.inv(a))


def _inv_jvp(primals, tangents):
    (a,), (da,) = primals, tangents
    a_inv = inv(a)
    return a_inv, -a_inv @ da @ a_inv


ad.primitive_jvps[inv_p] = _inv_jvp


def _inv_abstract_eval(a):
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("Input to 'inv' must be a square matrix")
    return ShapedArray(a.shape, a.dtype)


inv_p.def_abstract_eval(_inv_abstract_eval)
mlir.register_lowering(
    inv_p, mlir.lower_fun(jnp.linalg.inv, multiple_results=False)
)


def _inv_batch_rule(args, dims):
    (a,), (d,) = args, dims
    return jax.vmap(jnp.linalg.inv, in_axes=d)(a), 0


batching.primitive_batchers[inv_p] = _inv_batch_rule


def _inv_taylor_rule(primals_in, series_in):
    (x,), (x_terms,) = primals_in, series_in
    u = [x] + list(x_terms)
    v = [None] * len(u)
    v[0] = inv(x)
    for k in range(1, len(v)):
        v[k] = -_fact(k) * v[0] @ sum(
            _scale(k, j) * u[j] @ v[k - j] for j in range(1, k + 1)
        )
    primal_out, *series_out = v
    return primal_out, series_out


jet.jet_rules[inv_p] = _derivative_rule(_inv_taylor_rule)


# ---------------------------------------------------------------------------
# Symmetric eigen-decomposition
# ---------------------------------------------------------------------------

eigh_p = Primitive("pyhami_eigh")
eigh_p.multiple_results = True


def eigh(a):
    """Eigenvalues (ascending) and eigenvectors (columns) of symmetric *a*.

    The derivative rules assume non-degenerate eigenvalues.
    """
    e, v = eigh_p.bind(a)
    return e, v


eigh_p.def_impl(lambda a: tuple(jnp.linalg.eigh(a)))


def _eigh_jvp(primals, tangents):
    (a,), (da,) = primals, tangents
    e, v = eigh(a)
    eye_ = jnp.eye(len(e), dtype=a.dtype)
    de = jnp.einsum("ji,jk,ki->i", v, da, v)
    inv_de = 1.0 / (e[:, None] - e[None, :] + eye_) - eye_
    c = (v.T @ da @ v) * inv_de
    dv = -v @ c
    return (e, v), (de, dv)


ad.primitive_jvps[eigh_p] = _eigh_jvp


def _eigh_abstract_eval(a):
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("Input to 'eigh' must be a square matrix")
    n = a.shape[0]
    return ShapedArray((n,), a.dtype), ShapedArray((n, n), a.dtype)


eigh_p.def_abstract_eval(_eigh_abstract_eval)
mlir.register_lowering(
    eigh_p, mlir.lower_fun(lambda a: tuple(jnp.linalg.eigh(a)), multiple_results=True)
)


def _eigh_batch_rule(args, dims):
    (a,), (d,) = args, dims
    e, v = jax.vmap(jnp.linalg.eigh, in_axes=d)(a)
    return (e, v), (0, 0)


batching.primitive_batchers[eigh_p] = _eigh_batch_rule


def _eigh_taylor_rule(primals_in, series_in):
    (x,), (x_terms,) = primals_in, series_in
    a = [x] + list(x_terms)
    e = [None] * len(a)
    v = [None] * len(a)
    e[0], v[0] = eigh(a[0])
    nprim, nvec = v[0].shape
    eye_ = jnp.eye(nprim)

    mi = [None] * nvec
    for i in range(nvec):
        m1 = jnp.concatenate((jnp.array([[0.0]]), v[0][:, i : i + 1].T), axis=-1)
        m2 = jnp.concatenate((v[0][:, i : i + 1], eye_ * e[0][i] - a[0]), axis=-1)
        mi[i] = inv(jnp.concatenate((m1, m2), axis=0))

    for k in range(1, len(a)):
        if k == 1:
            b1 = jnp.zeros((nvec, nvec), dtype=jnp.float64)
            b2 = a[k] @ v[0]
        else:
            b1 = -0.5 * _fact(k) * sum(
                _scale(k, m) * v[k - m].T @ v[m] for m in range(1, k)
            )
            b2 = _fact(k) * (
                sum(_scale(k, m) * a[k - m] @ v[m] for m in range(k))
                - sum(_scale(k, m) * v[k - m] @ (eye_ * e[m]) for m in range(1, k))
            )
        e_, *v_ = jnp.array(
            [
                mi[i] @ jnp.concatenate((b1[i : i + 1, i], b2[:, i]), axis=0)
                for i in range(nvec)
            ]
        ).T
        e[k] = jnp.array(e_)
        v[k] = jnp.array(v_)

    e_primal_out, *e_series_out = e
    v_primal_out, *v_series_out = v
    return (e_primal_out, v_primal_out), (e_series_out, v_series_out)


jet.jet_rules[eigh_p] = _derivative_rule(_eigh_taylor_rule, multiple_results=True)


# ---------------------------------------------------------------------------
# Matrix exponential helpers
# ---------------------------------------------------------------------------

def expm_pade(a):
    """3x3 matrix exponential, (13,13) Pade approximant (no scaling)."""
    b = jnp.array(
        [
            64764752532480000.0, 32382376266240000.0, 7771770303897600.0,
            1187353796428800.0, 129060195264000.0, 10559470521600.0,
            670442572800.0, 33522128640.0, 1323241920.0, 40840800.0,
            960960.0, 16380.0, 182.0, 1.0,
        ],
        dtype=jnp.float64,
    )
    eye = jnp.eye(3)
    a2 = a @ a
    a4 = a2 @ a2
    a6 = a2 @ a4
    u = a @ (
        b[13] * a6 @ a6 + b[11] * a6 @ a4 + b[9] * a6 @ a2
        + b[7] * a6 + b[5] * a4 + b[3] * a2 + b[1] * eye
    )
    v = (
        b[12] * a6 @ a6 + b[10] * a6 @ a4 + b[8] * a6 @ a2
        + b[6] * a6 + b[4] * a4 + b[2] * a2 + b[0] * eye
    )
    return inv(v - u) @ (v + u)


def _matprod_taylor(a, b):
    """Taylor coefficients (derivative convention) of the product a(t) b(t)."""
    return [
        _fact(k) * sum(_scale(k, m) * a[m] @ b[k - m] for m in range(k + 1))
        for k in range(len(a))
    ]


def expm_taylor_squaring(a, taylor_order, taylor_squaring):
    """Derivatives of exp(a(t)) given the derivatives ``a = [a0, a1, ...]``.

    Truncated Taylor series of order *taylor_order* combined with
    *taylor_squaring* rounds of scaling and squaring.
    """
    sq = 1.0 / 2**taylor_squaring
    a_sq = [elem * sq for elem in a]
    at = [elem for elem in a_sq]
    at[0] = at[0] + jnp.eye(len(a[0]))
    ap = _matprod_taylor(a_sq, a_sq)
    fac = 0.5
    at = [el1 + el2 * fac for el1, el2 in zip(at, ap)]
    for i in range(3, taylor_order):
        ap = _matprod_taylor(ap, a_sq)
        fac = fac / i
        at = [el1 + el2 * fac for el1, el2 in zip(at, ap)]
    for _ in range(taylor_squaring):
        at = _matprod_taylor(at, at)
    return at


# ---------------------------------------------------------------------------
# Eckart rotation, exp(-kappa) method
# ---------------------------------------------------------------------------

def _u_and_umat(cart, cart_ref, masses):
    u = jnp.sum(masses[:, None, None] * cart_ref[:, :, None] * cart[:, None, :], axis=0)
    umat = jnp.array(
        [
            [u[0, 0] + u[1, 1], u[1, 2], -u[0, 2]],
            [u[2, 1], u[0, 0] + u[2, 2], u[0, 1]],
            [-u[2, 0], u[1, 0], u[1, 1] + u[2, 2]],
        ]
    )
    return u, umat


def _skew(kxy, kxz, kyz):
    return jnp.array(
        [
            [0.0, kxy, kxz],
            [-kxy, 0.0, kyz],
            [-kxz, -kyz, 0.0],
        ]
    )


def solve_eckart(cart, cart_ref, masses, no_iters=10):
    """Iterative exp(-kappa) solution; returns ``(exp(-kappa), kappa)``.

    Plain JAX — differentiating this function differentiates *through*
    the iterations (vibrojet's ``exp_kappa_direct`` method).  The iteration
    is a :func:`jax.lax.fori_loop`, so it is traced once rather than
    unrolled ``no_iters`` times at every derivative order.
    """
    u, umat = _u_and_umat(cart, cart_ref, masses)
    inv_umat = inv(umat)

    def step(_, carry):
        exp_kappa, kappa, l = carry
        rhs = jnp.sum(
            jnp.array(
                [
                    l[0] * u[1] - l[1] * u[0],
                    l[0] * u[2] - l[2] * u[0],
                    l[1] * u[2] - l[2] * u[1],
                ]
            ),
            axis=-1,
        )
        kappa = _skew(*(inv_umat @ rhs))
        exp_kappa = expm_pade(-kappa)
        return exp_kappa, kappa, exp_kappa + kappa

    eye = jnp.eye(3, dtype=cart.dtype)
    exp_kappa, kappa, _ = lax.fori_loop(
        0, no_iters, step, (eye, jnp.zeros_like(eye), eye)
    )
    return exp_kappa, kappa


eckart_kappa_p = Primitive("pyhami_eckart_kappa")


def eckart_kappa(cart, cart_ref, masses, *, no_iters=10, taylor_order=10, taylor_squaring=4):
    """Eckart rotation matrix R with ``xyz @ R.T`` satisfying the Eckart conditions.

    Derivatives come from dedicated JVP / Taylor rules (implicit
    differentiation of the Eckart conditions), not from differentiating
    the iterations.  ``cart_ref`` and ``masses`` are treated as constants.
    """
    return eckart_kappa_p.bind(
        cart, cart_ref, masses,
        no_iters=no_iters, taylor_order=taylor_order, taylor_squaring=taylor_squaring,
    )


def _eckart_impl(cart, cart_ref, masses, *, no_iters, taylor_order, taylor_squaring):
    return solve_eckart(cart, cart_ref, masses, no_iters)[0]


eckart_kappa_p.def_impl(_eckart_impl)


def _vec_upper(m):
    """Upper off-diagonal elements (xy, xz, yz) of a 3x3 matrix."""
    return jnp.array([m[0, 1], m[0, 2], m[1, 2]])


def _eckart_jvp(primals, tangents, *, no_iters, taylor_order, taylor_squaring):
    """Tangent of the Eckart rotation by implicit differentiation.

    Differentiating the Eckart conditions gives a fixed-point equation for
    the tangent of kappa, x = (dkxy, dkxz, dkyz):

        x = U^-1 vec(rhs) + U^-1 vec(dl u^T - u dl^T),   dl = d exp(-kappa) + dkappa

    vibrojet solves it by ``no_iters`` fixed-point iterations.  The equation
    is *linear* in x with a matrix that depends only on the primal values,
    so here it is solved exactly with one 3x3 linear solve.  This gives the
    converged fixed point, involves no loop (fast to compile at every
    derivative order) and is linear in the tangent, so reverse mode
    (``jax.grad``) can transpose it.
    """
    cart, cart_ref, masses = primals
    dcart = tangents[0]
    if type(dcart) is ad.Zero:
        dcart = jnp.zeros_like(cart)
    exp_kappa, kappa = solve_eckart(cart, cart_ref, masses, no_iters)
    u, umat = _u_and_umat(cart, cart_ref, masses)
    du = jnp.sum(masses[:, None, None] * cart_ref[:, :, None] * dcart[:, None, :], axis=0)
    inv_umat = inv(umat)

    # d exp(-kappa) is linear in dkappa = skew(x): evaluate it once for each
    # basis direction, dexp_basis[i] = d exp(-kappa)[skew(e_i)].
    eye3 = jnp.eye(3, dtype=cart.dtype)
    skew_basis = [_skew(*e) for e in eye3]
    dexp_basis = [
        expm_taylor_squaring([-kappa, -sk], taylor_order, taylor_squaring)[1]
        for sk in skew_basis
    ]

    # Matrix of the linear fixed-point map, column i = map applied to e_i
    def g(dexp_i, skew_i):
        dl = dexp_i + skew_i
        return inv_umat @ _vec_upper(dl @ u.T - u @ dl.T)

    m = jnp.stack([g(d, sk) for d, sk in zip(dexp_basis, skew_basis)], axis=1)
    b = inv_umat @ _vec_upper(exp_kappa @ du.T - du @ exp_kappa.T)   # linear in dcart
    x = jnp.linalg.solve(eye3 - m, b)
    return exp_kappa, x[0] * dexp_basis[0] + x[1] * dexp_basis[1] + x[2] * dexp_basis[2]


ad.primitive_jvps[eckart_kappa_p] = _eckart_jvp


def _eckart_abstract_eval(cart, cart_ref, masses, **params):
    return ShapedArray((3, 3), cart.dtype)


eckart_kappa_p.def_abstract_eval(_eckart_abstract_eval)


def _eckart_lowering(ctx, *args, **params):
    return mlir.lower_fun(
        lambda *a: _eckart_impl(*a, **params), multiple_results=False
    )(ctx, *args)


mlir.register_lowering(eckart_kappa_p, _eckart_lowering)


def _eckart_batch_rule(args, dims, **params):
    size = next(a.shape[d] for a, d in zip(args, dims) if d is not None)
    args = [_batch_to_front(a, d, size) for a, d in zip(args, dims)]
    # lax.map evaluates the *unbatched* primitive per item, so the custom
    # JVP / Taylor rules still apply under later differentiation (vmapping
    # the primitive itself would recurse into this rule).
    out = jax.lax.map(lambda a: eckart_kappa(*a, **params), tuple(args))
    return out, 0


batching.primitive_batchers[eckart_kappa_p] = _eckart_batch_rule


def _eckart_taylor_rule(primals_in, series_in, *, no_iters, taylor_order, taylor_squaring):
    cart, cart_ref, masses = primals_in
    dcart = series_in[0]
    exp_kappa, kappa = solve_eckart(cart, cart_ref, masses, no_iters)
    u, umat = _u_and_umat(cart, cart_ref, masses)
    du = [u] + [
        jnp.sum(masses[:, None, None] * cart_ref[:, :, None] * elem[:, None, :], axis=0)
        for elem in dcart
    ]
    inv_umat = inv(umat)

    dkappa = [kappa] + [None] * len(dcart)
    dexp_kappa = [exp_kappa] + [None] * len(dcart)
    for k in range(1, len(du)):
        rhs = dexp_kappa[0] @ du[k].T - du[k] @ dexp_kappa[0].T
        if k > 1:
            rhs2 = _fact(k) * sum(
                _scale(k, m) * dexp_kappa[m] @ du[k - m].T for m in range(1, k)
            )
            rhs = rhs + rhs2 - rhs2.T
        lower = [-elem for elem in dkappa[:k]]   # orders 0 .. k-1, already known

        def step(_, carry, rhs=rhs, lower=lower, k=k):
            dl, _, _ = carry
            rhs_ = rhs + (dl @ du[0].T - du[0] @ dl.T)
            dk = _skew(*(inv_umat @ jnp.array([rhs_[0, 1], rhs_[0, 2], rhs_[1, 2]])))
            dexp = expm_taylor_squaring(lower + [-dk], taylor_order, taylor_squaring)[k]
            return dexp + dk, dk, dexp

        zero = jnp.zeros_like(exp_kappa)
        _, dkappa[k], dexp_kappa[k] = lax.fori_loop(0, no_iters, step, (zero, zero, zero))

    primal_out, *series_out = dexp_kappa
    return primal_out, series_out


jet.jet_rules[eckart_kappa_p] = _derivative_rule(_eckart_taylor_rule)
