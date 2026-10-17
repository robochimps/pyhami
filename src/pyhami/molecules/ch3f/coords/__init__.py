"""Coordinate systems for CH₃F.

Base geometry
-------------
:class:`~pyhami.coords.ValenceZXY3SymTau` — valence coordinates with symmetrized dihedrals q = (r0, …, r3, alpha1, …, alpha3, stau1, stau2); masses ordered [C, F, H, H, H].

``RAlphaSymTau`` is a deprecated alias of :class:`~pyhami.coords.ValenceZXY3SymTau`.
"""
from pyhami.coords import ValenceZXY3SymTau
from pyhami.core._deprecation import deprecated_aliases

__all__ = ["ValenceZXY3SymTau"]

__getattr__ = deprecated_aliases(__name__, {"RAlphaSymTau": ValenceZXY3SymTau})
