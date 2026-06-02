"""H₂S iResNet coordinate transformation.

:class:`H2SIResNetTransformation` subclasses
:class:`~pyhami.core.coords.CoordinateTransformation` and wraps the
compiled iResNet inference module
:mod:`~pyhami.molecules.h2s.coords._iresnet_h2s`.

The trained Flax parameter pytree is loaded from::

    pyhami/molecules/h2s/params/iresnet_transf/params.json

(despite the ``.json`` extension this file is a ``joblib``-serialised
binary produced by the training script).

Architecture hyperparameters are read by ``_iresnet_h2s`` at import time
from ``params/iresnet_transf/config.json``.

Usage
-----
::

    from pyhami.masses import molecular_masses, Atom
    from pyhami.molecules.h2s.coords import XYZCoords
    from pyhami.molecules.h2s.coords.iresnet import H2SIResNetTransformation
    from pyhami.core.coords import TransformedCoordinateSystem
    from pyhami.molecules.h2s.pes import Tyuterev
    from pyhami.core.keo import KEO

    masses      = molecular_masses([Atom.S, Atom.H, Atom.H])
    base_coords = XYZCoords(masses)
    transf      = H2SIResNetTransformation()

    transf_coords = TransformedCoordinateSystem(base_coords, transf)
    keo = KEO(transf_coords)
    pes = Tyuterev(transf_coords)   # accepts q̃ directly

    # both now accept iResNet flow coordinates q̃
    energy = pes(q_tilde)
    G      = keo.Gmat(q_tilde)
"""
from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp

from pyhami.core.coords import CoordinateTransformation

try:
    from pyhami.molecules.h2s.coords._iresnet_h2s import (   # type: ignore[import]
        forward as _forward,
        inverse as _inverse,
    )
    _IRESNET_AVAILABLE = True
except (ImportError, OSError):
    _forward = _inverse = None  # type: ignore[assignment]
    _IRESNET_AVAILABLE = False


# ---------------------------------------------------------------------------
# IFT-wrapped inverse — custom JVP via the inverse function theorem
# ---------------------------------------------------------------------------

@jax.custom_jvp
def _inverse_ift(params: object, q_tilde: jax.Array) -> jax.Array:
    """iResNet inverse with a custom JVP based on the inverse function theorem.

    The JVP of g = f⁻¹ at x̃ in direction v is

        dg/dx̃ · v = J_f(r)⁻¹ · v = solve(J_f(r), v)

    where r = g(x̃).  This avoids differentiating through the 30-step
    fixed-point iteration: the Jacobian is obtained from a *single forward
    pass* through f followed by a cheap 3×3 linear solve.
    """
    return _inverse(params, q_tilde)


@_inverse_ift.defjvp
def _inverse_ift_jvp(
    primals: tuple, tangents: tuple
) -> tuple[jax.Array, jax.Array]:
    params, q_tilde = primals
    _dparams, v    = tangents          # dparams unused — params are constants

    # Primal: run the fixed-point inverse once (as normal)
    r = _inverse_ift(params, q_tilde)

    # Tangent via IFT: solve J_f(r) · δr = v
    #   J_f = ∂(forward)/∂r  shape (3, 3)
    Jf = jax.jacrev(_forward, argnums=1)(params, r)
    dr = jnp.linalg.solve(Jf, v)

    return r, dr

_PARAMS_PATH = (
    Path(__file__).resolve().parent.parent
    / "params" / "iresnet_transf" / "params.json"
)


def _load_params_compat(joblib: object, path: Path) -> object:
    """Load joblib-serialised Flax params, tolerating JAX version skew.

    Params saved with JAX < 0.4.27 embed ``named_shape`` in every
    ``ShapedArray`` aval.  Newer JAX removed that field, so unpickling
    raises ``TypeError: ShapedArray.__new__() got an unexpected keyword
    argument 'named_shape'``.

    Fix: temporarily patch ``ShapedArray.update`` to silently drop the
    stale field before passing kwargs to the constructor.
    """
    import jax._src.core as _jax_core

    _orig_update = _jax_core.ShapedArray.update

    def _compat_update(self: object, **kwargs: object) -> object:
        kwargs.pop("named_shape", None)
        return _orig_update(self, **kwargs)  # type: ignore[arg-type]

    _jax_core.ShapedArray.update = _compat_update  # type: ignore[method-assign]
    try:
        return joblib.load(path)  # type: ignore[union-attr]
    finally:
        _jax_core.ShapedArray.update = _orig_update  # type: ignore[method-assign]


class H2SIResNetTransformation(CoordinateTransformation):
    """iResNet coordinate transformation for H₂S, with bundled parameters.

    Loads the trained Flax parameter pytree from the local
    ``params/iresnet_transf/params.json`` file (joblib format) and
    delegates to the compiled ``_iresnet_h2s`` inference module for
    all evaluations.

    No constructor arguments are required — identical calling convention
    to :class:`~pyhami.molecules.h2s.coords.linear.H2SLinearTransformation`.

    Parameters
    ----------
    params_path : path-like, optional
        Override the bundled parameter file.  Useful for testing or for
        loading an alternative checkpoint.

    Examples
    --------
    ::

        transf  = H2SIResNetTransformation()
        q_tilde = transf.forward(q_phys)    # physical → flow coords
        q_back  = transf.inverse(q_tilde)   # flow → physical coords
    """

    def __init__(self, params_path: str | Path | None = None) -> None:
        if not _IRESNET_AVAILABLE:
            raise ImportError(
                "The compiled iResNet extension (_iresnet_h2s) is not available.\n"
                "Build it with:  bash build_all.sh iresnet_h2s\n"
                "(requires:  pip install mypy)"
            )
        try:
            import joblib
        except ImportError as exc:
            raise ImportError(
                "joblib is required to load iResNet parameters.  "
                "Install with:  pip install joblib"
            ) from exc

        path = Path(params_path) if params_path is not None else _PARAMS_PATH
        if not path.exists():
            raise FileNotFoundError(
                f"iResNet parameter file not found: {path}\n"
                "Copy your trained params.json to "
                "pyhami/molecules/h2s/params/iresnet_transf/ "
                "or pass params_path= explicitly."
            )
        self._params = _load_params_compat(joblib, path)

    # ── CoordinateTransformation interface ───────────────────────────────────

    def forward(self, q: jax.Array) -> jax.Array:
        """Physical coords → iResNet flow coords.

        Parameters
        ----------
        q : jax.Array, shape (3,)
            Physical internal coordinates (r₁ [Å], r₂ [Å], α [rad]).

        Returns
        -------
        jax.Array, shape (3,)
            Dimensionless flow coordinates q̃.

        Notes
        -----
        Fully JAX-traceable: ``jax.jit``, ``jax.grad``, ``jax.hessian``,
        and ``jax.vmap`` all work through this method.
        """
        return _forward(self._params, q)

    def inverse(self, q_tilde: jax.Array) -> jax.Array:
        """iResNet flow coords → physical coords.

        Parameters
        ----------
        q_tilde : jax.Array, shape (3,)
            Dimensionless flow coordinates q̃.

        Returns
        -------
        jax.Array, shape (3,)
            Physical internal coordinates (r₁ [Å], r₂ [Å], α [rad]).

        Notes
        -----
        The primal evaluation uses the 30-step fixed-point iteration.
        Derivatives are computed via the inverse function theorem —
        ``jax.jacfwd`` and ``jax.jacrev`` both differentiate through a
        single forward pass and a 3×3 linear solve instead of unrolling the
        fixed-point, making ``keo.Gmat(q̃)`` substantially cheaper.
        """
        return _inverse_ift(self._params, q_tilde)

    @classmethod
    def from_pretrained(
        cls, repo_id: str = "pyhami/h2s-iresnet-transf"
    ) -> "H2SIResNetTransformation":
        """Load parameters from a HuggingFace Hub repository.

        .. note::
            Not yet implemented — placeholder for future HuggingFace support.

        Parameters
        ----------
        repo_id : str
            HuggingFace repository in the form ``"owner/repo"``.
        """
        raise NotImplementedError(
            "from_pretrained() is not yet implemented.  "
            "Pass params_path= to load a local file directly."
        )
