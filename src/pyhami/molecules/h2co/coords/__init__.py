"""Coordinate systems for H₂CO.

Base geometry
-------------
:class:`~pyhami.coords.ValenceZXY2` — valence coordinates q = (r0, r1, r2, alpha1, alpha2, tau); masses ordered [C, O, H, H].

``X2YZCoords`` is a deprecated alias of :class:`~pyhami.coords.ValenceZXY2`.
"""
from pyhami.coords import ValenceZXY2
from .linear import H2COLinearTransformation
from .iresnet import H2COIResNetTransformation
from pyhami.core._deprecation import deprecated_aliases

__all__ = ["ValenceZXY2", "H2COLinearTransformation", "H2COIResNetTransformation"]

__getattr__ = deprecated_aliases(__name__, {"X2YZCoords": ValenceZXY2})
