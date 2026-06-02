"""Coordinate systems for H₂O.

Base geometry
-------------
:class:`XYZCoords` — standard bond-length / bond-angle internal coordinates,
  q = (r1, r2, alpha).
"""
from .xyz import XYZCoords

__all__ = ["XYZCoords"]
