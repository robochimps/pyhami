"""Coordinate systems for NH₃.

Base geometry
-------------
:class:`~pyhami.coords.xy3.ValenceUmbrella` — valence coordinates with an umbrella coordinate, q = (r1, r2, r3, s4, s5, tau); masses ordered [N, H, H, H].
"""
from pyhami.coords.xy3 import ValenceUmbrella

__all__ = ["ValenceUmbrella"]
