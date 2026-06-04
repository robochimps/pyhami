"""HCN iResNet coordinate transformation.

:class:`HCNIResNetTransformation` subclasses
:class:`~pyhami.core.coords.CoordinateTransformation` and loads the trained
iResNet bijection from a pinned HuggingFace repository on first use.
Subsequent calls are served from the local cache with zero network traffic.

Usage
-----
::

    from pyhami.masses import molecular_masses, Atom
    from pyhami.molecules.hcn.coords import JacobiCoords, HCNIResNetTransformation
    from pyhami.core.coords import TransformedCoordinateSystem
    from pyhami.molecules.hcn.pes import Harris
    from pyhami.core.keo import KEO

    masses        = molecular_masses([Atom.H, Atom.C, Atom.N])
    base_coords   = JacobiCoords(masses)
    transf        = HCNIResNetTransformation()

    transf_coords = TransformedCoordinateSystem(base_coords, transf)
    keo = KEO(transf_coords)
    pes = Harris(transf_coords)

    energy = pes(q_tilde)
    G      = keo.Gmat(q_tilde)
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Callable

import jax
import jax.numpy as jnp

from pyhami.core.coords import CoordinateTransformation

# ---------------------------------------------------------------------------
# HuggingFace defaults — pinned to a specific commit so snapshot_download
# serves from cache after the first use with zero network calls.
# Update _DEFAULT_HF_REVISION when publishing a new model checkpoint, and
# bump the pyhami version at the same time so the pairing is traceable.
# ---------------------------------------------------------------------------

_DEFAULT_HF_REPO     = "Robochimps/hcn-iresnet-jacobi"
_DEFAULT_HF_REVISION =  "a64b6599aa802510d99e6f6d5442d280da40d68a"  # pin to commit hash once params are pushed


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


# ---------------------------------------------------------------------------
# Public class
# ---------------------------------------------------------------------------

class HCNIResNetTransformation(CoordinateTransformation):
    """iResNet coordinate transformation for HCN.

    Calling ``HCNIResNetTransformation()`` with no arguments is the
    recommended usage.  On first call it downloads the pinned model from
    HuggingFace into the local cache; all subsequent calls are served
    from the cache with zero network traffic.

    Parameters
    ----------
    params_path : path-like, optional
        Override the parameter file path.  Only meaningful when used
        together with the internal ``_fwd_fn`` / ``_inv_fn`` kwargs
        (i.e., when called from :meth:`from_pretrained`).

    Examples
    --------
    Default (recommended)::

        transf  = HCNIResNetTransformation()
        q_tilde = transf.forward(q_phys)
        q_back  = transf.inverse(q_tilde)

    Custom repo / revision::

        transf = HCNIResNetTransformation.from_pretrained(
            "owner/repo", revision="abc123", trust_remote_code=True)
    """

    def __init__(
        self,
        params_path: str | Path | None = None,
        *,
        _fwd_fn: Callable | None = None,
        _inv_fn: Callable | None = None,
    ) -> None:
        try:
            import joblib as _joblib
        except ImportError as exc:
            raise ImportError(
                "joblib is required to load iResNet parameters.  "
                "Install with:  pip install joblib"
            ) from exc

        if _fwd_fn is not None:
            # ── HF path (called internally by from_pretrained) ──────────────
            self._fwd_fn = _fwd_fn
            self._inv_fn = _inv_fn
            if params_path is None:
                raise ValueError(
                    "params_path must be provided when _fwd_fn is set.  "
                    "Use from_pretrained() instead of calling __init__ directly."
                )
            path = Path(params_path)
            if not path.exists():
                raise FileNotFoundError(
                    f"iResNet parameter file not found: {path}"
                )
            self._params = _load_params_compat(_joblib, path)
        else:
            # ── Default: auto-load from the pinned HuggingFace repo ─────────
            # pyhami vouches for _DEFAULT_HF_REPO at _DEFAULT_HF_REVISION,
            # so trust_remote_code is safe to set internally here.
            _inst = type(self).from_pretrained(
                _DEFAULT_HF_REPO,
                revision=_DEFAULT_HF_REVISION,
                trust_remote_code=True,
            )
            self.__dict__.update(_inst.__dict__)

    # ── CoordinateTransformation interface ───────────────────────────────────

    def forward(self, q: jax.Array) -> jax.Array:
        """Physical coords → iResNet flow coords.

        Parameters
        ----------
        q : jax.Array, shape (3,)
            Physical Jacobi internal coordinates
            (r [Å], R [Å], γ [rad]).

        Returns
        -------
        jax.Array, shape (3,)
            Dimensionless flow coordinates q̃.

        Notes
        -----
        Fully JAX-traceable: ``jax.jit``, ``jax.grad``, ``jax.hessian``,
        and ``jax.vmap`` all work through this method.
        """
        return self._fwd_fn(self._params, q)

    def inverse(self, q_tilde: jax.Array) -> jax.Array:
        """iResNet flow coords → physical coords.

        Parameters
        ----------
        q_tilde : jax.Array, shape (3,)
            Dimensionless flow coordinates q̃.

        Returns
        -------
        jax.Array, shape (3,)
            Physical Jacobi internal coordinates (r [Å], R [Å], γ [rad]).

        Notes
        -----
        Inversion uses a 30-step fixed-point iteration.
        Derivatives are computed via the inverse function theorem —
        a single forward pass followed by a 3×3 linear solve — rather
        than unrolling the fixed-point.  This keeps ``keo.Gmat(q̃)``
        memory-efficient.
        """
        return self._inv_fn(self._params, q_tilde)

    # ── HuggingFace loading ───────────────────────────────────────────────────

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = _DEFAULT_HF_REPO,
        *,
        revision: str | None = _DEFAULT_HF_REVISION,
        trust_remote_code: bool = False,
        token: str | None = None,
    ) -> "HCNIResNetTransformation":
        """Load architecture and parameters from a HuggingFace Hub repository.

        Downloads ``_iresnet_hcn.py``, ``config.json``, and ``params.json``
        to the local HuggingFace cache (``~/.cache/huggingface/hub/``) and
        imports the architecture at runtime.  Subsequent calls with the same
        ``repo_id`` and ``revision`` use the cache and do not re-download.

        Parameters
        ----------
        repo_id : str
            HuggingFace repository in ``"owner/repo"`` form.
            Default: ``"Robochimps/hcn-iresnet-valence"``.
        revision : str, optional
            Git commit hash or tag to pin.  Defaults to the latest commit
            on the default branch.  Pin this in production code.
        trust_remote_code : bool
            Must be ``True`` to proceed.
        token : str, optional
            HuggingFace API token for private repositories.

        Returns
        -------
        HCNIResNetTransformation
        """
        if not trust_remote_code:
            raise ValueError(
                "from_pretrained() downloads and executes Python code from a remote "
                "repository.  Set trust_remote_code=True to confirm you trust:\n"
                f"    {repo_id}"
            )

        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ImportError(
                "huggingface_hub is required for from_pretrained().  "
                "Install with:  pip install huggingface_hub"
            ) from exc

        # Serve from cache silently if possible; download only on first use.
        try:
            from huggingface_hub.utils import LocalEntryNotFoundError
            local_dir = Path(snapshot_download(
                repo_id=repo_id,
                revision=revision,
                token=token,
                local_files_only=True,
            ))
        except (LocalEntryNotFoundError, Exception):
            local_dir = Path(snapshot_download(
                repo_id=repo_id,
                revision=revision,
                token=token,
            ))

        arch_path   = local_dir / "_iresnet_hcn.py"
        params_path = local_dir / "params.json"

        if not arch_path.exists():
            raise FileNotFoundError(
                f"Architecture file '_iresnet_hcn.py' not found in downloaded repo.\n"
                f"Local cache: {local_dir}"
            )
        if not params_path.exists():
            raise FileNotFoundError(
                f"Parameter file 'params.json' not found in downloaded repo.\n"
                f"Local cache: {local_dir}"
            )

        spec   = importlib.util.spec_from_file_location("_iresnet_hcn_hf", arch_path)
        module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
        spec.loader.exec_module(module)  # type: ignore[union-attr]

        return cls(
            params_path=params_path,
            _fwd_fn=module.forward,
            _inv_fn=module.inverse,
        )
