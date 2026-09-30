"""Flax-linen module backing the trainable diagonal linear transformation.

This module is imported **lazily**, only when a transformation is constructed
with ``trainable=True``, so that ``flax`` stays an optional dependency
(``pip install 'pyhami[train]'``).  The frozen path never touches it.

The arithmetic is *not* duplicated here.  Both methods delegate to
:func:`pyhami.core.coords._linear_forward` and
:func:`pyhami.core.coords._linear_inverse`, which the frozen path also calls,
so the two paths cannot drift apart.

What linen contributes is the parameter *convention*: a variables dict of the
form ``{"params": {"a": ..., "b": ...}}``, created by :meth:`~flax.linen.Module.init`
or supplied directly, and validated by :meth:`~flax.linen.Module.apply`.  That
is the same contract a user-supplied linen flow will satisfy, so the
trainable machinery generalises without a second convention.
"""
from __future__ import annotations

import flax.linen as nn
import jax
import jax.numpy as jnp

from pyhami.core.coords import _linear_forward, _linear_inverse

jax.config.update("jax_enable_x64", True)


class LinearFlow(nn.Module):
    """Diagonal linear bijection as a flax-linen module.

    Parameters
    ----------
    n_dof : int
        Number of degrees of freedom.

    Notes
    -----
    ``setup`` (rather than ``@nn.compact``) is used because linen permits at
    most one ``@nn.compact`` method per module and this one exposes two:
    :meth:`__call__` (forward) and :meth:`inverse`.

    The initialisers below only fire when a parameter is absent from the
    variables dict passed to ``apply``.  In normal pyhami use the dict is
    supplied by :class:`~pyhami.core.coords.LinearTransformation`, so they act
    as an identity-map fallback for ``init``.
    """

    n_dof: int

    def setup(self) -> None:
        self.a = self.param(
            "a", lambda key, shape: jnp.ones(shape, jnp.float64), (self.n_dof,)
        )
        self.b = self.param(
            "b", lambda key, shape: jnp.zeros(shape, jnp.float64), (self.n_dof,)
        )

    def __call__(self, q_old: jax.Array) -> jax.Array:
        """Physical coords -> dimensionless coords:  (q - b) / a."""
        return _linear_forward({"a": self.a, "b": self.b}, q_old)

    def inverse(self, q_new: jax.Array) -> jax.Array:
        """Dimensionless coords -> physical coords:  b + a * q_tilde."""
        return _linear_inverse({"a": self.a, "b": self.b}, q_new)
