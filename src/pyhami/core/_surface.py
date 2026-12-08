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
        """Wrap ``__call__`` in any subclass to apply the stored transform.

        The wrapper is injected once at class-definition time.  At call
        time it checks ``self._transf``; if it is not ``None`` it maps the
        incoming ``q`` back to physical coordinates before forwarding to
        the original surface code.  A ``__pyhami_wrapped__`` marker
        prevents double-wrapping when a subclass is further subclassed
        without redefining ``__call__``.

        ``self._transf`` is read defensively via :func:`getattr` so that a
        subclass which forgets to call ``super().__init__`` simply behaves
        as if no transform were present, rather than raising
        :class:`AttributeError`.

        Every class in a hierarchy that defines ``__call__`` gets its own
        wrapper, so a subclass which overrides ``__call__`` for unit
        conversion and delegates with ``super().__call__(q_internal)``
        re-enters this machinery.  Only the outermost wrapper may apply the
        transform: ``type(self).__call__`` still resolves to the most derived
        wrapper on that inner hop, so the comparison below is false there and
        the transform is applied exactly once, before any unit conversion.
        """
        super().__init_subclass__(**kwargs)
        if "__call__" in cls.__dict__:
            raw_call = cls.__dict__["__call__"]
            if getattr(raw_call, "__pyhami_wrapped__", False):
                return   # already wrapped — skip
            def _wrapped_call(self, q: jax.Array) -> jax.Array:
                if type(self).__call__ is _wrapped_call:
                    transf = getattr(self, "_transf", None)
                    if transf is not None:
                        q = transf.inverse(q)
                return raw_call(self, q)
            _wrapped_call.__pyhami_wrapped__ = True
            _wrapped_call.__doc__  = raw_call.__doc__
            _wrapped_call.__name__ = raw_call.__name__
            cls.__call__ = _wrapped_call

    #: Whether the surface may be bound to a coordinate system defined in a
    #: rotated molecule-fixed frame (:class:`~pyhami.core.frames.Frame`).
    #: Frames only rotate the Cartesian geometry and leave the internal
    #: coordinates unchanged, so rotation-invariant surfaces (every PES)
    #: accept them.  Frame-dependent surfaces (dipoles) must opt in.
    _accepts_frames: bool = True

    def __init__(self, coord_system: "CoordinateSystem") -> None:
        self._bind(coord_system)

    def _bind(self, coord_system: "CoordinateSystem") -> None:
        """Validate *coord_system* and store its layers on ``self``.

        Accepted layouts, with ``B`` the declared
        :attr:`_coord_system_type`::

            B
            Frame(B)                                  # e.g. Eckart(B, q_ref)
            TransformedCoordinateSystem(B, transf)
            TransformedCoordinateSystem(Frame(B), transf)

        Sets ``coord_system`` (as passed), ``_transf`` (the transformation
        or ``None``) and ``_physical_system`` (the system in whose internal
        coordinates the raw ``__call__`` is evaluated, including any frame).
        """
        from pyhami.core.coords import TransformedCoordinateSystem
        from pyhami.core.frames import Frame

        if isinstance(coord_system, TransformedCoordinateSystem):
            transf, physical = coord_system.transform, coord_system.base
        else:
            transf, physical = None, coord_system

        geometric, has_frame = physical, False
        while isinstance(geometric, Frame):
            geometric, has_frame = geometric.base, True

        if self._coord_system_type is not None and not isinstance(
            geometric, self._coord_system_type
        ):
            raise TypeError(
                f"{type(self).__name__} requires a "
                f"{self._coord_system_type.__name__} coordinate system "
                f"(optionally in a Frame and/or wrapped in a "
                f"TransformedCoordinateSystem), got {type(coord_system).__name__}."
            )
        if has_frame and not self._accepts_frames:
            raise TypeError(
                f"{type(self).__name__} returns its result in a fixed frame "
                "convention and cannot follow a rotated molecule-fixed frame "
                f"({type(physical).__name__}).  Bind it to the unrotated "
                "coordinate system and rotate the result explicitly."
            )

        self.coord_system = coord_system
        self._transf = transf
        self._physical_system = physical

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
