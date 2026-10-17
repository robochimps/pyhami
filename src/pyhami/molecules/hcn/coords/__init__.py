"""Coordinate systems for HCN.

Base geometry
-------------
:class:`~pyhami.coords.JacobiXYZ` — Jacobi coordinates q = (r, R, gamma); masses ordered [H, C, N].

``JacobiCoords`` is a deprecated alias of :class:`~pyhami.coords.JacobiXYZ`.
"""
from pyhami.coords import JacobiXYZ
from .iresnet import HCNIResNetTransformation
from pyhami.core._deprecation import deprecated_aliases

__all__ = ["JacobiXYZ", "HCNIResNetTransformation"]

__getattr__ = deprecated_aliases(__name__, {"JacobiCoords": JacobiXYZ})
