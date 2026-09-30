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

    def __init__(self, coord_system: "CoordinateSystem") -> None:
        from pyhami.core.coords import TransformedCoordinateSystem

        if self._coord_system_type is not None:
            direct_match  = isinstance(coord_system, self._coord_system_type)
            wrapped_match = (
                isinstance(coord_system, TransformedCoordinateSystem)
                and isinstance(coord_system.base, self._coord_system_type)
            )
            if not (direct_match or wrapped_match):
                raise TypeError(
                    f"{type(self).__name__} requires a "
                    f"{self._coord_system_type.__name__} coordinate system "
                    f"(or a TransformedCoordinateSystem wrapping one), "
                    f"got {type(coord_system).__name__}."
                )

        self.coord_system = coord_system
        self._transf = (
            coord_system.transform
            if isinstance(coord_system, TransformedCoordinateSystem)
            else None
        )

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

            pes = TyuterevFortran(base_coords)          # once, outside

            def loss(transf):
                tc = TransformedCoordinateSystem(base_coords, transf)
                return my_objective(KEO(tc), pes.rebind(tc))

        Parameters
        ----------
        coord_system : CoordinateSystem
            The coordinate system to bind to, plain or transformed.

        Returns
        -------
        _CoordSurface
            A shallow copy; the original is left untouched.
        """
        from pyhami.core.coords import TransformedCoordinateSystem

        obj = copy.copy(self)
        obj.coord_system = coord_system
        obj._transf = (
            coord_system.transform
            if isinstance(coord_system, TransformedCoordinateSystem)
            else None
        )
        return obj
