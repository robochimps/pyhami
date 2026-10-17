"""Coordinate systems for OCS.

Base geometry
-------------
:class:`~pyhami.coords.ValenceXYZ` — valence coordinates q = (r1, r2, alpha), bisector frame; masses ordered [C, O, S].  OCS is linear at equilibrium (alpha = π).

``XYZCoords`` is a deprecated alias of :class:`~pyhami.coords.ValenceXYZ`.
"""
from pyhami.coords import ValenceXYZ
from pyhami.core._deprecation import deprecated_aliases

__all__ = ["ValenceXYZ"]

__getattr__ = deprecated_aliases(__name__, {"XYZCoords": ValenceXYZ})
