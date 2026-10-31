"""Coordinate systems for HCN.

Base geometry
-------------
:class:`~pyhami.coords.JacobiXYZ` — Jacobi coordinates q = (r, R, gamma); masses ordered [H, C, N].
"""
from pyhami.coords import JacobiXYZ
from .iresnet import HCNIResNetTransformation

__all__ = ["JacobiXYZ", "HCNIResNetTransformation"]
