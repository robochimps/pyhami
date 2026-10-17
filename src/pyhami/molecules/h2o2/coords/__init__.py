"""Coordinate systems for H₂O₂.

Base geometry
-------------
:class:`~pyhami.coords.ValenceX2Y2` — valence coordinates q = (r0, r1, r2, alpha1, alpha2, tau); masses ordered [O, O, H, H].

``XYZTCoords`` is a deprecated alias of :class:`~pyhami.coords.ValenceX2Y2`.
"""
from pyhami.coords import ValenceX2Y2
from pyhami.core._deprecation import deprecated_aliases

__all__ = ["ValenceX2Y2"]

__getattr__ = deprecated_aliases(__name__, {"XYZTCoords": ValenceX2Y2})
