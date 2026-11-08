"""Coordinate systems for HCN.

Base geometry
-------------
:class:`~pyhami.coords.xyz.Jacobi` — Jacobi coordinates q = (r, R, gamma); masses ordered [H, C, N].
"""
from pyhami.coords.xyz import Jacobi
from .iresnet import HCNIResNetTransformation

__all__ = ["Jacobi", "HCNIResNetTransformation"]
