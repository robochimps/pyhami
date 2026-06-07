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
        """
        super().__init_subclass__(**kwargs)
        if "__call__" in cls.__dict__:
            raw_call = cls.__dict__["__call__"]
            if getattr(raw_call, "__pyhami_wrapped__", False):
                return   # already wrapped — skip
            def _wrapped_call(self, q: jax.Array) -> jax.Array:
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
