"""Coordinate systems for CH₃F.

Base geometry
-------------
:class:`~pyhami.coords.zxy3.ValenceSymTau` — valence coordinates with symmetrized dihedrals q = (r0, …, r3, alpha1, …, alpha3, stau1, stau2); masses ordered [C, F, H, H, H].
"""
from pyhami.coords.zxy3 import ValenceSymTau

__all__ = ["ValenceSymTau"]
