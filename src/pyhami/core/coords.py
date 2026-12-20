"""Abstract base classes for molecular coordinate systems and transformations.

The four classes here form the coordinate half of the pyhami core:

* :class:`CoordinateSystem`            — maps internal coords q → Cartesian
* :class:`CoordinateTransformation`    — parameterised bijection q_old ↔ q_new
* :class:`TransformedCoordinateSystem` — composes the two
* :class:`LinearTransformation`        — diagonal linear bijection

A :class:`~pyhami.core.keo.KEO` built on any of these automatically
produces the correct G-matrix and pseudo-potential via JAX autodiff.

To work with a PES in transformed coordinates, wrap it with
:class:`~pyhami.core.pes.TransformedPES`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------------------
# Pytree plumbing
# ---------------------------------------------------------------------------

class _Frozen:
    """Hashable, identity-compared box for static (non-trainable) pytree data.

    JAX uses a pytree's *aux data* as part of the :func:`jax.jit` cache key,
    so aux data must be hashable and comparable with ``==``.  A parameter
    dict of arrays is neither.  Boxing it here makes the aux data hashable
    by *identity*, which is sound because the frozen path never mutates the
    parameters it holds.

    Trade-off: two structurally identical frozen objects are distinct cache
    keys, so a jitted function taking a frozen transformation as an
    *argument* recompiles once per instance.  Frozen transformations are
    normally closed over rather than passed in, so this rarely bites.
    """

    __slots__ = ("value",)

    def __init__(self, value: object) -> None:
        self.value = value

    def __hash__(self) -> int:
        return id(self.value)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Frozen) and other.value is self.value

    def __repr__(self) -> str:
        return f"_Frozen({type(self.value).__name__})"


def _display_name(cls: type) -> str:
    """Class name as users write it: ``xy2.Valence`` for the ready-made
    systems in :mod:`pyhami.coords`, the bare class name otherwise."""
    module = cls.__module__
    if module.startswith("pyhami.coords."):
        return f"{module.rsplit('.', 1)[1]}.{cls.__qualname__}"
    return cls.__qualname__


def _register_pytree(cls: type) -> None:
    """Register *cls* as a JAX pytree via its own ``tree_flatten``/``tree_unflatten``.

    Idempotent — re-registration (e.g. after a module reload) is ignored
    rather than raising.
    """
    try:
        jax.tree_util.register_pytree_node(
            cls,
            lambda obj: obj.tree_flatten(),
            lambda aux, children: cls.tree_unflatten(aux, children),
        )
    except ValueError:
        pass   # already registered


class CoordinateSystem(ABC):
    """Maps internal coordinates q to CoM-frame Cartesian coordinates.

    Subclass this for each coordinate family and molecular topology; ready-made
    classes live in :mod:`pyhami.coords` and are named
    ``<Family><Topology>[<Variant>]`` (e.g. ``xy2.Valence``, ``xyz.Jacobi``).
    Masses are stored at construction time — no global state.

    Subclasses implement :meth:`to_cartesian`, which only has to describe
    the molecular geometry: the origin may be anywhere (typically a
    reference atom).  Calling the object, ``coords(q)``, applies
    :meth:`to_cartesian` followed by the centre-of-mass shift, so every
    coordinate system hands CoM-frame Cartesians to
    :class:`~pyhami.core.keo.KEO`, whose rotational and translational
    columns assume the origin is the centre of mass.  Always use
    ``coords(q)`` rather than ``coords.to_cartesian(q)`` downstream.

    **Canonical unit convention** (enforced across the entire framework):

    * Stretches (bond lengths, intermolecular distances): **Ångström**
    * Angles: **radians**

    This convention is recorded in the class attribute :attr:`units` as a
    tuple of strings — one entry per degree of freedom.  The
    :class:`~pyhami.core.pes.PES` base class reads ``units`` to document
    which coordinate system a surface was fitted in.  Any
    :class:`~pyhami.core.pes.PES` subclass that receives coordinates in a
    different convention must convert internally before evaluation.

    Parameters
    ----------
    masses : array-like, shape (natoms,)
        Atomic masses in amu.

    Class Attributes
    ----------------
    units : tuple[str, ...] or None
        One label per degree of freedom, e.g.
        ``("angstrom", "angstrom", "radian")``.  ``None`` means
        unspecified (legacy or multi-purpose systems).

    Examples
    --------
    Implement :meth:`to_cartesian` as a pure JAX function; all transforms
    (``jit``, ``grad``, ``vmap``, ``jacfwd``) will work through it::

        class xy2.Valence(CoordinateSystem):
            units = ("angstrom", "angstrom", "radian")
            coordinate_names = ("r1", "r2", "alpha")
            atom_order = ("X", "Y1", "Y2")
            frame = "bisector"

            def to_cartesian(self, q):
                r1, r2, a = q
                return jnp.array([...])   # any origin; no CoM shift needed
    """

    #: Unit label for each degree of freedom.  Subclasses must set this.
    units: tuple[str, ...] | None = None

    #: Name of each degree of freedom, in the order of ``q``, e.g.
    #: ``("r1", "r2", "alpha")``.
    coordinate_names: tuple[str, ...] | None = None

    #: Role of each atom, in the order of the rows of the Cartesian output
    #: and of ``masses``, e.g. ``("X", "Y1", "Y2")`` for an XY2 molecule.
    atom_order: tuple[str, ...] | None = None

    #: Body-fixed frame of the Cartesian output, e.g. ``"bisector"``.
    frame: str | None = None

    #: Number of atoms fixed by the topology (set by the topology bases in
    #: :mod:`pyhami.coords`), or ``None`` if any number is allowed.
    natoms: int | None = None

    def __init__(self, masses) -> None:
        self.masses = jnp.asarray(masses, dtype=jnp.float64)
        if self.natoms is not None and self.masses.shape != (self.natoms,):
            raise ValueError(
                f"{_display_name(type(self))} takes {self.natoms} masses, "
                f"got an array of shape {self.masses.shape}"
            )

    def __repr__(self) -> str:
        parts = []
        if self.coordinate_names is not None:
            units = self.units or (None,) * len(self.coordinate_names)
            abbrev = {"angstrom": "Å", "radian": "rad"}
            parts.append(
                "q=("
                + ", ".join(
                    f"{n}[{abbrev.get(u, u)}]" if u else n
                    for n, u in zip(self.coordinate_names, units)
                )
                + ")"
            )
        if self.atom_order is not None:
            parts.append(f"atoms=({', '.join(self.atom_order)})")
        if self.frame is not None:
            parts.append(f"frame={self.frame}")
        return f"{_display_name(type(self))}({', '.join(parts)})"

    @abstractmethod
    def to_cartesian(self, q: jax.Array) -> jax.Array:
        """Map internal coordinates to Cartesian coordinates (any origin).

        This is the one method every :class:`CoordinateSystem` subclass
        **must** implement.  It is the link between internal coordinates
        and molecular geometry, and is the foundation on which the KEO,
        the G-matrix, and the pseudo-potential are all built via JAX
        autodiff.  The centre-of-mass shift is applied afterwards by
        :meth:`__call__`, so implementations need not (and should not)
        subtract it themselves.

        Parameters
        ----------
        q : jax.Array, shape (n_dof,)
            Internal coordinates in the canonical convention
            (Å for stretches, radians for angles).

        Returns
        -------
        jax.Array, shape (natoms, 3)
            Cartesian coordinates [Å], origin arbitrary.
        """

    def __call__(self, q: jax.Array) -> jax.Array:
        """Return CoM-frame Cartesian coordinates, shape (natoms, 3) [Å].

        Applies :meth:`to_cartesian` and then shifts the origin to the
        centre of mass using ``self.masses``.  This is what
        :class:`~pyhami.core.keo.KEO` and every other consumer call.
        """
        cart = self.to_cartesian(q)
        com = jnp.dot(self.masses, cart) / jnp.sum(self.masses)
        return cart - com[None, :]

    def inverse(self, cart: jax.Array) -> jax.Array:
        """Return internal coordinates from Cartesian coordinates.

        Optional — not required by :class:`~pyhami.core.keo.KEO`.

        Parameters
        ----------
        cart : jax.Array, shape (natoms, 3)

        Returns
        -------
        jax.Array, shape (n_dof,)
        """
        raise NotImplementedError(
            f"{_display_name(type(self))} does not implement inverse()."
        )


class CoordinateTransformation(ABC):
    """Parameterised bijection between two internal coordinate sets.

    Subclass this for each named set of optimised or trained coordinates.
    Parameters (e.g. neural-network weights) are loaded at construction
    time so no arguments are needed at call time — exactly like a
    :class:`~pyhami.core.pes.PES` subclass.

    Convention: *forward* maps base (physical) coords to optimised coords;
    *inverse* maps back, and is what :class:`~pyhami.core.keo.KEO` uses
    at runtime when composed via :class:`TransformedCoordinateSystem`.
    Both must be JAX-differentiable and support ``jax.vmap``.
    """

    #: Whether this transformation's parameters are exposed to JAX as
    #: differentiable pytree leaves.  ``False`` (the default) makes the whole
    #: object static: zero leaves, and a compile-time constant under every
    #: JAX transformation.
    trainable: bool = False

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        _register_pytree(cls)

    # ── JAX pytree protocol ─────────────────────────────────────────────────
    #
    # A transformation is a pytree so that its parameters can cross a
    # ``jax.grad`` / ``jax.jit`` boundary *inside the object*.  That is what
    # makes ``jax.grad(loss)(transf)`` meaningful, and what lets an optax
    # update be applied straight to the transformation — with no parameter
    # argument threaded through :class:`~pyhami.core.keo.KEO` or
    # :class:`~pyhami.core.pes.PES`, which need no changes at all.
    #
    # The frozen/trainable distinction *is* the leaves/aux-data split:
    #
    #   trainable=False → zero leaves; parameters are static aux data
    #   trainable=True  → parameters are leaves, hence differentiable
    #
    # Subclasses supporting training override both methods.  The defaults
    # below give a zero-leaf, fully static pytree, so every existing
    # subclass keeps its behaviour unchanged with no edits.

    def tree_flatten(self):
        """Return ``(children, aux_data)``.  Default: no leaves, all static."""
        return (), _Frozen(self)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """Rebuild from ``(aux_data, children)``.

        **Never call ``__init__`` here.**  JAX calls this on every ``grad`` /
        ``jit`` / ``vmap`` entry and on every optimiser update, and the values
        in *children* may be tracers rather than concrete arrays.  Subclasses
        use ``object.__new__`` and assign attributes directly.
        """
        return aux_data.value

    @abstractmethod
    def forward(self, q_old: jax.Array) -> jax.Array:
        """Base internal coords → optimised coords.

        Parameters
        ----------
        q_old : jax.Array, shape (n_dof,)

        Returns
        -------
        jax.Array, shape (n_dof,)
        """

    @abstractmethod
    def inverse(self, q_new: jax.Array) -> jax.Array:
        """Optimised coords → base internal coords.

        Parameters
        ----------
        q_new : jax.Array, shape (n_dof,)

        Returns
        -------
        jax.Array, shape (n_dof,)
        """


class TransformedCoordinateSystem(CoordinateSystem):
    """CoordinateSystem expressed in transformed (optimised) coordinates.

    Composes a base :class:`CoordinateSystem` with a
    :class:`CoordinateTransformation` so that::

        self(q_new) = base(transform.inverse(q_new))

    JAX traces through the full composition, so a
    :class:`~pyhami.core.keo.KEO` built on this object automatically
    produces the G-matrix in *q_new* — no explicit Jacobian
    manipulation required.

    To evaluate a PES in transformed coordinates, wrap it with
    :class:`~pyhami.core.pes.TransformedPES` using the same transform::

        keo = KEO(transf_coords)
        pes = TransformedPES(Azzam(base_coords), transf)
        # both keo and pes now accept q_new

    Parameters
    ----------
    base : CoordinateSystem
        The underlying geometric coordinate system.
    transform : CoordinateTransformation
        The named parameterised bijection q_old ↔ q_new.
    """

    def __init__(
        self,
        base: CoordinateSystem,
        transform: CoordinateTransformation,
    ) -> None:
        super().__init__(base.masses)
        self.base = base
        self.transform = transform

    @property
    def frame(self) -> str | None:
        """Body-fixed frame of the base coordinate system."""
        return self.base.frame

    @property
    def atom_order(self) -> tuple[str, ...] | None:
        """Atom order of the base coordinate system."""
        return self.base.atom_order

    def __repr__(self) -> str:
        return f"TransformedCoordinateSystem({self.base!r}, {type(self.transform).__name__})"

    def to_cartesian(self, q_new: jax.Array) -> jax.Array:
        return self.base(self.transform.inverse(q_new))

    def __call__(self, q_new: jax.Array) -> jax.Array:
        # ``base(...)`` already returns CoM-frame Cartesians; skip the
        # (redundant) second shift so results are bit-identical to base.
        return self.to_cartesian(q_new)

    def inverse(self, cart: jax.Array) -> jax.Array:
        q_old = self.base.inverse(cart)
        return self.transform.forward(q_old)


# ---------------------------------------------------------------------------
# TransformedCoordinateSystem is a pytree whose only child is the
# transformation, so a trainable transformation's parameters remain reachable
# through the composed coordinate system.  ``base`` (and the masses it holds)
# is static.
# ---------------------------------------------------------------------------

def _tcs_tree_flatten(obj: "TransformedCoordinateSystem"):
    return (obj.transform,), _Frozen(obj.base)


def _tcs_tree_unflatten(aux_data, children) -> "TransformedCoordinateSystem":
    base = aux_data.value
    obj = object.__new__(TransformedCoordinateSystem)
    # Bypass __init__ deliberately: it runs jnp.asarray on the masses, and
    # this is called on every grad/jit/vmap entry and optimiser step.
    obj.base = base
    obj.masses = base.masses
    obj.transform = children[0]
    return obj


try:
    jax.tree_util.register_pytree_node(
        TransformedCoordinateSystem, _tcs_tree_flatten, _tcs_tree_unflatten
    )
except ValueError:
    pass   # already registered


# ---------------------------------------------------------------------------
# Diagonal linear transformation
#
# The two formulas live in free functions so that the frozen path and the
# trainable (flax) path share a single source of truth.  Two independent
# implementations of the same three-line map would eventually disagree, and
# would do so silently.
# ---------------------------------------------------------------------------

def _linear_forward(params, q_old: jax.Array) -> jax.Array:
    """Physical coords -> dimensionless coords:  (q - b) / a."""
    return (q_old - params["b"]) / params["a"]


def _linear_inverse(params, q_new: jax.Array) -> jax.Array:
    """Dimensionless coords -> physical coords:  b + a * q_tilde."""
    return params["b"] + params["a"] * q_new


class LinearTransformation(CoordinateTransformation):
    """Diagonal linear bijection.

    Maps physical internal coordinates to dimensionless (shifted, scaled)
    coordinates centred at a reference geometry::

        forward(q)  =  (q − b) / a      # physical → dimensionless
        inverse(q̃)  =  b + a * q̃        # dimensionless → physical

    A physically motivated choice is::

        b  = equilibrium geometry  (centre)
        a  = Hermite oscillator width  a_i = (μ_i / ω_i)^(1/4)

    but any positive *a* is valid.

    Parameters
    ----------
    a : array-like, shape (n_dof,)
        Scale factors (must be positive).
    b : array-like, shape (n_dof,)
        Shift (reference geometry in the original coordinate units).

    Examples
    --------
    ::

        a      = jnp.array([0.09456401, 0.09456401, 0.15006231])
        xref   = jnp.array([1.3358387,  1.3358387,  92.2705139 * jnp.pi / 180])
        transf = LinearTransformation(a, xref)

        q_phys = jnp.array([1.34, 1.34, 1.60])
        q_dim  = transf.forward(q_phys)   # dimensionless
        q_back = transf.inverse(q_dim)    # should equal q_phys
    """

    def __init__(self, a, b, *, trainable: bool = False) -> None:
        a = jnp.asarray(a, dtype=jnp.float64)
        b = jnp.asarray(b, dtype=jnp.float64)
        if a.ndim != 1 or a.shape != b.shape:
            raise ValueError(
                "a and b must be 1-D arrays of the same shape, got "
                f"{a.shape} and {b.shape}."
            )

        self.trainable = bool(trainable)
        # One storage layout for both paths: a flax-linen variables dict.
        self._variables = {"params": {"a": a, "b": b}}
        self._model = None

        if self.trainable:
            try:
                from pyhami.core._flax_linear import LinearFlow
            except ImportError as exc:
                raise ImportError(
                    "trainable=True requires flax, a pyhami dependency.  "
                    "Install with:  pip install flax"
                ) from exc
            self._model = LinearFlow(n_dof=int(a.shape[0]))

    # ── Parameter access ────────────────────────────────────────────────────

    @property
    def params(self):
        """The flax-linen variables dict ``{"params": {"a": ..., "b": ...}}``."""
        return self._variables

    @property
    def a(self) -> jax.Array:
        """Scale factors."""
        return self._variables["params"]["a"]

    @property
    def b(self) -> jax.Array:
        """Shift (reference geometry)."""
        return self._variables["params"]["b"]

    # Retained for backwards compatibility with code that read the private
    # attributes before the parameters moved into a variables dict.
    @property
    def _a(self) -> jax.Array:
        return self.a

    @property
    def _b(self) -> jax.Array:
        return self.b

    # ── CoordinateTransformation interface ──────────────────────────────────

    def forward(self, q_old: jax.Array) -> jax.Array:
        """Physical coords -> dimensionless coords:  (q - b) / a."""
        if self.trainable:
            return self._model.apply(self._variables, q_old)
        return _linear_forward(self._variables["params"], q_old)

    def inverse(self, q_new: jax.Array) -> jax.Array:
        """Dimensionless coords -> physical coords:  b + a * q_tilde."""
        if self.trainable:
            from pyhami.core._flax_linear import LinearFlow
            return self._model.apply(
                self._variables, q_new, method=LinearFlow.inverse
            )
        return _linear_inverse(self._variables["params"], q_new)

    # ── JAX pytree protocol ─────────────────────────────────────────────────

    def tree_flatten(self):
        if self.trainable:
            # Parameters become leaves -> differentiable, and an optax update
            # applied to this object lands back in _variables.
            return (self._variables,), (True, self._model)
        return (), _Frozen(self)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        if isinstance(aux_data, _Frozen):
            return aux_data.value
        _, model = aux_data
        obj = object.__new__(cls)
        obj.trainable = True
        obj._model = model
        obj._variables = children[0]
        return obj

    def __repr__(self) -> str:
        kind = "trainable" if self.trainable else "frozen"
        return f"{type(self).__name__}({kind}, n_dof={self.a.shape[0]})"


# ---------------------------------------------------------------------------
# Change between two coordinate systems of the same molecule
# ---------------------------------------------------------------------------

class CoordinateChange(CoordinateTransformation):
    """Bijection between the internal coordinates of two coordinate systems.

    Both systems describe the same molecule; the map goes through the
    Cartesian geometry::

        forward(q_old) = new.inverse(old(q_old))      # old coords → new coords
        inverse(q_new) = old.inverse(new(q_new))      # new coords → old coords

    Its main use is to evaluate a PES that was fitted in one set of
    coordinates while working in another, e.g. a Z-matrix with a different
    connectivity::

        old    = xy2.Valence(masses)                        # coordinates of the PES
        new    = ZMatrix(masses, zmat)                     # coordinates you want
        coords = TransformedCoordinateSystem(old, CoordinateChange(old, new))
        keo    = KEO(coords)                              # KEO in the new coordinates
        pes    = Azzam(coords)                         # PES in the new coordinates

    Requirements: both systems implement :meth:`CoordinateSystem.inverse`
    with rotation- and translation-invariant internal coordinates, list the
    atoms in the same order, and the region of interest is one where both
    are single-valued (e.g. dihedral branch cuts at ±π).

    Parameters
    ----------
    old, new : CoordinateSystem
        Same atoms (masses) in the same order.
    """

    def __init__(self, old: CoordinateSystem, new: CoordinateSystem) -> None:
        if old.masses.shape != new.masses.shape or not bool(
            jnp.allclose(old.masses, new.masses)
        ):
            raise ValueError(
                "CoordinateChange: the two coordinate systems must have the same "
                "atoms (masses) in the same order"
            )
        self.old = old
        self.new = new

    def forward(self, q_old: jax.Array) -> jax.Array:
        return self.new.inverse(self.old(q_old))

    def inverse(self, q_new: jax.Array) -> jax.Array:
        return self.old.inverse(self.new(q_new))

    def __repr__(self) -> str:
        return f"CoordinateChange({_display_name(type(self.old))} → {_display_name(type(self.new))})"
