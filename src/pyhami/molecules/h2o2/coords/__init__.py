"""Coordinate systems for H₂O₂.

Base geometry
-------------
:class:`XYZTCoords` — standard bond-length / bond-angle / torsion internal
  coordinates, q = (rOO, rOH1, rOH2, aHOO1, aHOO2, tau).
"""
from .xyzt import XYZTCoords

__all__ = ["XYZTCoords"]
