"""Deprecated module: use :class:`pyhami.coords.ValenceZXY3SymTau`."""
from pyhami.coords import ValenceZXY3SymTau
from pyhami.core._deprecation import deprecated_aliases

__getattr__ = deprecated_aliases(__name__, {"RAlphaSymTau": ValenceZXY3SymTau})
