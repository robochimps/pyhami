"""Coordinate systems for H₂O₂.

Base geometry
-------------
:class:`~pyhami.coords.x2y2.Valence` — valence coordinates q = (r0, r1, r2, alpha1, alpha2, tau); masses ordered [O, O, H, H].
"""
from pyhami.coords.x2y2 import Valence

__all__ = ["Valence"]
