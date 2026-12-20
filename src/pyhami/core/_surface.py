"""Shared base for coordinate-aware molecular surfaces.

Both potential energy surfaces (:class:`~pyhami.core.pes.PES`) and dipole
moment surfaces (:class:`~pyhami.core.dms.DipoleSurface`) are functions of
the same internal coordinates and share the same coordinate-handling
machinery:

1. **Coordinate type safety** — each concrete surface declares
   :attr:`_coord_system_type`.  The constructor validates that the
   :class:`~pyhami.core.coords.CoordinateSystem` passed at construction is
   the correct type (or a
   :class:`~pyhami.core.coords.TransformedCoordinateSystem` wrapping the
   correct type), raising :class:`TypeError` immediately on a mismatch.

2. **Transparent transformed-coordinate support** — if a
   :class:`~pyhami.core.coords.TransformedCoordinateSystem` is passed, the
   inverse transform is stored and applied automatically before every
   ``__call__``.  Subclass code never sees the transformation::

       transf_coords = TransformedCoordinateSystem(base_coords, transf)
       surf = ConcreteSurface(transf_coords)
       y = surf(q_tilde)   # q_tilde → q_physical → raw __call__ internally

3. **Transparent frame support** — if the coordinate system uses an
   alternative body-fixed frame (:class:`~pyhami.core.frames.Frame`, e.g.
   ``Eckart(base, q_ref)``), the raw ``__call__`` still sees only the
   internal coordinates of the declared coordinate system.  After it
   returns, :meth:`_postprocess` is applied to the result.  It does nothing
   for a scalar surface such as a PES; a dipole surface rotates its vector
   into the frame (:class:`~pyhami.core.dms.DipoleSurface`).

The unit/return contract (scalar cm⁻¹ for a PES, a Debye vector for a
dipole) is **not** defined here — that belongs to each surface family's
own base class.
"""
from __future__ import annotations

import copy
from abc import ABC
from typing import TYPE_CHECKING

import jax

if TYPE_CHECKING:
    from pyhami.core.coords import CoordinateSystem


class _CoordSurface(ABC):
    """Coordinate-aware surface base: type checking + transparent transforms.

    Not meant to be subclassed directly by users — subclass
    :class:`~pyhami.core.pes.PES` or
    :class:`~pyhami.core.dms.DipoleSurface` instead, which add the
    return-value contract on top of this machinery.

    Parameters
    ----------
    coord_system : CoordinateSystem
        The coordinate system the surface was fitted in (physical units),
        or a :class:`~pyhami.core.coords.TransformedCoordinateSystem`
        whose base is the required type.
    """

    #: The :class:`~pyhami.core.coords.CoordinateSystem` type this surface
    #: expects.  Set in every concrete subclass.  ``None`` disables the
    #: type check (legacy or generic surfaces).
    _coord_system_type: type | None = None

    def __init_subclass__(cls, **kwargs) -> None:
        """Wrap ``__call__`` in any subclass to apply the transform and frame.

        The wrapper is injected once at class-definition time.  At call
        time it checks ``self._transf``; if it is not ``None`` it maps the
        incoming ``q`` back to physical coordinates before forwarding to
        the original surface code.  The result of the surface code is then
        passed through :meth:`_postprocess` together with the physical
        ``q``.  A ``__pyhami_wrapped__`` marker prevents double-wrapping
        when a subclass is further subclassed without redefining
        ``__call__``.

        ``self._transf`` is read defensively via :func:`getattr` so that a
        subclass which forgets to call ``super().__init__`` simply behaves
        as if no transform were present, rather than raising
        :class:`AttributeError`.

        Every class in a hierarchy that defines ``__call__`` gets its own
        wrapper, so a subclass which overrides ``__call__`` for unit
        conversion and delegates with ``super().__call__(q_internal)``
        re-enters this machinery.  Only the outermost wrapper may apply the
        transform and :meth:`_postprocess`: ``type(self).__call__`` still
        resolves to the most derived wrapper on that inner hop, so the
        comparison below is false there and both are applied exactly once,
        the transform before any unit conversion and :meth:`_postprocess`
        after it.
        """
        super().__init_subclass__(**kwargs)
        if "__call__" in cls.__dict__:
            raw_call = cls.__dict__["__call__"]
            if getattr(raw_call, "__pyhami_wrapped__", False):
                return   # already wrapped — skip
            def _wrapped_call(self, q: jax.Array) -> jax.Array:
                if type(self).__call__ is not _wrapped_call:
                    return raw_call(self, q)      # inner hop: no transform, no frame
                transf = getattr(self, "_transf", None)
                if transf is not None:
                    q = transf.inverse(q)
                return self._postprocess(q, raw_call(self, q))
            _wrapped_call.__pyhami_wrapped__ = True
            _wrapped_call.__doc__  = raw_call.__doc__
            _wrapped_call.__name__ = raw_call.__name__
            cls.__call__ = _wrapped_call

    def __init__(self, coord_system: "CoordinateSystem") -> None:
        self._bind(coord_system)

    def _postprocess(self, q: jax.Array, out: jax.Array) -> jax.Array:
        """Map the raw result to the bound coordinate system.

        Called once per evaluation, after the raw ``__call__``, with *q* in
        the internal coordinates of :attr:`base_coord_system`.  The default
        returns *out* unchanged, which is correct for any rotation-invariant
        result such as a potential energy.  Frame-dependent surfaces
        override it (see :meth:`pyhami.core.dms.DipoleSurface._postprocess`).
        """
        return out

    def _bind(self, coord_system: "CoordinateSystem") -> None:
        """Validate *coord_system* and store its layers on ``self``.

        Accepted layouts, with ``B`` the declared
        :attr:`_coord_system_type`::

            B
            Frame(B)                                  # e.g. Eckart(B, q_ref)
            TransformedCoordinateSystem(B, transf)
            TransformedCoordinateSystem(Frame(B), transf)

        Frames may be nested, e.g. ``PAS(Eckart(B, q_ref), q_ref)``.

        Sets ``coord_system`` (as passed), ``base_coord_system`` (``B``,
        without any frame or transformation), ``_frames`` (the frame layers,
        innermost first) and ``_transf`` (the transformation or ``None``).
        """
        from pyhami.core.coords import TransformedCoordinateSystem
        from pyhami.core.frames import Frame

        if isinstance(coord_system, TransformedCoordinateSystem):
            transf, physical = coord_system.transform, coord_system.base
        else:
            transf, physical = None, coord_system

        base, frames = physical, []
        while isinstance(base, Frame):
            frames.append(base)
            base = base.base
        frames.reverse()                     # innermost first

        if self._coord_system_type is not None and not isinstance(
            base, self._coord_system_type
        ):
            raise TypeError(
                f"{type(self).__name__} requires a "
                f"{self._coord_system_type.__name__} coordinate system "
                f"(optionally in a Frame and/or wrapped in a "
                f"TransformedCoordinateSystem), got {type(coord_system).__name__}."
            )

        self.coord_system = coord_system
        #: The declared coordinate system in its default frame, without any
        #: frame or transformation.  Surface code that needs the Cartesian
        #: geometry evaluates it with ``self.base_coord_system(q)``.
        self.base_coord_system = base
        self._frames = tuple(frames)
        self._transf = transf

    def rebind(self, coord_system: "CoordinateSystem") -> "_CoordSurface":
        """Return a copy of this surface bound to another coordinate system.

        Constructing a surface is not always cheap.
        :class:`~pyhami.core.pes.FortranPES` opens its shared library with
        ``ctypes`` and registers XLA FFI targets in its constructor, so
        building one inside a traced function would repeat that on every
        trace.  This keeps the compiled handle and swaps only the coordinate
        system and the transform applied at call time -- which is what a loss
        function needs when it differentiates with respect to a trainable
        coordinate transformation::

            pes = AzzamFortran(base_coords)          # once, outside

            def loss(transf):
                tc = TransformedCoordinateSystem(base_coords, transf)
                return my_objective(KEO(tc), pes.rebind(tc))

        Parameters
        ----------
        coord_system : CoordinateSystem
            The coordinate system to bind to, plain, in a frame, or transformed.

        Returns
        -------
        _CoordSurface
            A shallow copy; the original is left untouched.
        """
        obj = copy.copy(self)
        obj._bind(coord_system)
        return obj
