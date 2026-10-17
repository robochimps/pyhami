"""Coordinate systems for H₂O.

Base geometry
-------------
:class:`~pyhami.coords.ValenceXY2` — valence coordinates q = (r1, r2, alpha), bisector frame; masses ordered [O, H, H].

``XYZCoords`` is a deprecated alias of :class:`~pyhami.coords.ValenceXY2`.
"""
from pyhami.coords import ValenceXY2
from pyhami.core._deprecation import deprecated_aliases

__all__ = ["ValenceXY2"]

__getattr__ = deprecated_aliases(__name__, {"XYZCoords": ValenceXY2})
