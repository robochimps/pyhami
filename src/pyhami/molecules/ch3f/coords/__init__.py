"""Coordinate systems for CH₃F.

Base geometry
-------------
:class:`~pyhami.coords.ValenceZXY3SymTau` — valence coordinates with symmetrized dihedrals q = (r0, …, r3, alpha1, …, alpha3, stau1, stau2); masses ordered [C, F, H, H, H].
"""
from pyhami.coords import ValenceZXY3SymTau

__all__ = ["ValenceZXY3SymTau"]
