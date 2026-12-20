"""Pretrained iResNet coordinate transformations.

The architecture lives in pyhami (:mod:`pyhami.core.flax_iresnet`); each
HuggingFace model repository holds only data::

    config.json          hyperparameters  (see flax_iresnet.from_config)
    flax_model.msgpack   trained weights   {"params": ...}
    README.md            model card

A molecule subclass supplies only
the repository and the commit it is pinned to::

    class H2SIResNetTransformation(IResNetTransformation):
        _HF_REPO     = "Robochimps/h2s-iresnet-valence"
        _HF_REVISION = "<commit hash>"

Frozen -- the default -- the object is an inert pytree with no leaves, so JAX
transformations treat it as a constant.  With ``trainable=True`` the flax
parameters become pytree leaves: ``jax.grad(loss)(transf)`` returns a
transformation-shaped gradient and optax can update the object directly;
:class:`~pyhami.core.keo.KEO` and :class:`~pyhami.core.pes.PES` need no
knowledge of any of it.  Both modes evaluate the same flax model, so they agree
bit for bit.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import jax

from pyhami.core import flax_iresnet
from pyhami.core.coords import CoordinateTransformation, _Frozen
from pyhami.core.flax_iresnet import CONFIG_NAME, WEIGHTS_NAME, IResNetFlow

_UNSET = object()


class _Static:
    """Non-array state shared by every copy of a transformation."""

    __slots__ = ("model", "config", "fwd", "inv")

    def __init__(self, model: IResNetFlow, config: Mapping[str, Any]) -> None:
        self.model = model
        self.config = dict(config)
        self.fwd, self.inv = flax_iresnet.make_flow_fns(model)



def _resolve_files(
    repo_id: str | Path, revision: str | None, token: str | None
) -> tuple[Path, Path]:
    """Return local paths of ``config.json`` and the weight file.

    ``repo_id`` may be a local directory (used as is) or a HuggingFace
    ``"owner/repo"``.  Hub files are served from the local cache when present,
    so after the first download no network access happens.
    """
    local = Path(repo_id).expanduser()
    if local.is_dir():
        paths = local / CONFIG_NAME, local / WEIGHTS_NAME
        for p in paths:
            if not p.exists():
                raise FileNotFoundError(f"{p.name} not found in model directory {local}")
        return paths

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required to download pretrained models.  "
            "Install with:  pip install huggingface_hub"
        ) from exc

    def fetch(filename: str) -> Path:
        kw = dict(repo_id=str(repo_id), filename=filename, revision=revision, token=token)
        try:
            return Path(hf_hub_download(**kw, local_files_only=True))
        except Exception:
            pass
        try:
            return Path(hf_hub_download(**kw))
        except Exception as exc:
            if type(exc).__name__ in ("EntryNotFoundError", "RemoteEntryNotFoundError"):
                raise FileNotFoundError(
                    f"{filename} not found in {repo_id} at revision {revision}.  "
                    "This pyhami expects a model repository holding config.json and "
                    f"{WEIGHTS_NAME} only; the revision may predate that format."
                ) from exc
            raise

    return fetch(CONFIG_NAME), fetch(WEIGHTS_NAME)



class IResNetTransformation(CoordinateTransformation):
    """Trained iResNet bijection between physical and flow coordinates.

    Calling a molecule subclass with no arguments is the recommended usage:
    it loads the pinned pretrained model (downloaded once, then cached).

    Parameters
    ----------
    trainable : bool
        Expose the flax parameters to JAX as differentiable pytree leaves.
        ``False`` (the default) makes the object inert under every JAX
        transformation.

    Notes
    -----
    See also :meth:`from_pretrained` (other repository, revision or a local
    directory), :meth:`from_model` (a config and, optionally, variables; freshly
    initialised without them) and :meth:`save_pretrained`.
    """

    #: HuggingFace repository in ``"owner/repo"`` form.
    _HF_REPO: str = ""
    #: Commit hash to pin.  ``None`` means the default branch.
    _HF_REVISION: str | None = None

    def __init__(self, *, trainable: bool = False) -> None:
        cls = type(self)
        cfg_path, w_path = _resolve_files(cls._HF_REPO, cls._HF_REVISION, None)
        self._setup(*_load(cfg_path, w_path), trainable)

    # ── construction ─────────────────────────────────────────────────────────

    def _setup(self, static: _Static, variables: Any, trainable: bool) -> None:
        self.trainable = bool(trainable)
        self._static = static
        self._params = variables

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str | Path | None = None,
        *,
        revision: str | None = _UNSET,   # type: ignore[assignment]
        token: str | None = None,
        trainable: bool = False,
    ) -> "IResNetTransformation":
        """Load a model from a HuggingFace repository or a local directory.

        Parameters
        ----------
        repo_id : str or path, optional
            ``"owner/repo"`` on the Hub, or a local directory containing
            ``config.json`` and ``flax_model.msgpack`` (e.g. one written by
            :meth:`save_pretrained`).  Defaults to the subclass's repository.
        revision : str, optional
            Commit hash or tag.  Defaults to the subclass's pinned revision when
            ``repo_id`` is omitted, otherwise to the default branch.  Ignored
            for local directories.
        token : str, optional
            HuggingFace token, for private repositories.
        trainable : bool
            See the class docstring.
        """
        if repo_id is None:
            repo_id = cls._HF_REPO
            if revision is _UNSET:
                revision = cls._HF_REVISION
        if revision is _UNSET:
            revision = None
        cfg_path, w_path = _resolve_files(repo_id, revision, token)
        obj = object.__new__(cls)
        obj._setup(*_load(cfg_path, w_path), trainable)
        return obj

    @classmethod
    def from_model(
        cls,
        config: Mapping[str, Any],
        variables: Any | None = None,
        *,
        key: int | jax.Array = 0,
        trainable: bool = False,
    ) -> "IResNetTransformation":
        """Build from a config dict and (optionally) variables.

        With ``variables=None`` the flow is freshly initialised from ``key`` --
        the starting point for training a new model.
        """
        model = flax_iresnet.from_config(config)
        if variables is None:
            variables = flax_iresnet.init_variables(model, key)
        else:
            flax_iresnet.check_variables(model, variables)
        obj = object.__new__(cls)
        obj._setup(_Static(model, config), variables, trainable)
        return obj

    def save_pretrained(self, directory: str | Path) -> Path:
        """Write ``config.json`` and ``flax_model.msgpack`` to ``directory``.

        The result can be reloaded with ``from_pretrained(directory)`` or
        uploaded as a model repository.
        """
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        flax_iresnet.save_config(d / CONFIG_NAME, self.config)
        flax_iresnet.save_variables(d / WEIGHTS_NAME, self._params)
        return d


    def forward(self, q: jax.Array) -> jax.Array:
        """Physical coords -> iResNet flow coords.

        Fully JAX-traceable: ``jax.jit``, ``jax.grad``, ``jax.hessian`` and
        ``jax.vmap`` all work through this method.
        """
        return self._static.fwd(self._params, q)

    def inverse(self, q_tilde: jax.Array) -> jax.Array:
        """iResNet flow coords -> physical coords.

        Inversion uses a fixed-point iteration whose derivative comes from the
        inverse function theorem -- one forward pass plus an n_dof x n_dof
        solve -- rather than unrolling the iteration, which is what keeps
        ``keo.Gmat(q_tilde)`` affordable.
        """
        return self._static.inv(self._params, q_tilde)

    # ── accessors ────────────────────────────────────────────────────────────

    @property
    def params(self) -> Any:
        """The flax variables dict ``{"params": {...}}`` of the flow."""
        return self._params

    @property
    def model(self) -> IResNetFlow:
        """The flax module."""
        return self._static.model

    @property
    def config(self) -> dict:
        """The hyperparameters (contents of ``config.json``)."""
        return dict(self._static.config)

    @property
    def n_dof(self) -> int:
        return self._static.model.n_dof

    # ── pytree protocol ──────────────────────────────────────────────────────

    def tree_flatten(self):
        if self.trainable:
            # Parameters become leaves, so jax.grad(loss)(transf) returns a
            # transformation-shaped gradient and optax can update this object
            # directly.  The model and config ride along as static aux data.
            return (self._params,), (True, _Frozen(self._static))
        return (), _Frozen(self)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        if isinstance(aux_data, _Frozen):
            return aux_data.value
        _, static = aux_data
        obj = object.__new__(cls)
        obj._setup(static.value, children[0], True)
        return obj

    def __repr__(self) -> str:
        kind = "trainable" if self.trainable else "frozen"
        return f"{type(self).__name__}({kind}, n_dof={self.n_dof})"


def _load(cfg_path: Path, w_path: Path) -> tuple[_Static, Any]:
    config = flax_iresnet.load_config(cfg_path)
    model = flax_iresnet.from_config(config)
    variables = flax_iresnet.load_variables(w_path)
    flax_iresnet.check_variables(model, variables)
    return _Static(model, config), variables
