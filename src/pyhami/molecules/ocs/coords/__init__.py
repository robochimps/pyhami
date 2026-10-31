"""Coordinate systems for OCS.

Base geometry
-------------
:class:`~pyhami.coords.ValenceXYZ` — valence coordinates q = (r1, r2, alpha), bisector frame; masses ordered [C, O, S].  OCS is linear at equilibrium (alpha = π).
"""
from pyhami.coords import ValenceXYZ

__all__ = ["ValenceXYZ"]
