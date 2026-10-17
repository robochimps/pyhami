"""Coordinate systems for NH₃.

Base geometry
-------------
:class:`~pyhami.coords.MorbidXY3` — MORBID-style coordinates q = (r1, r2, r3, s4, s5, tau); masses ordered [N, H, H, H].

``X3YCoords`` is a deprecated alias of :class:`~pyhami.coords.MorbidXY3`.
"""
from pyhami.coords import MorbidXY3
from pyhami.core._deprecation import deprecated_aliases

__all__ = ["MorbidXY3"]

__getattr__ = deprecated_aliases(__name__, {"X3YCoords": MorbidXY3})
