"""Coordinate systems for OCS.

Base geometry
-------------
:class:`XYZCoords` — standard bond-length / bond-angle internal coordinates,
  q = (r1, r2, alpha).  OCS is linear at equilibrium (alpha = π).
"""
from .xyz import XYZCoords

__all__ = ["XYZCoords"]
