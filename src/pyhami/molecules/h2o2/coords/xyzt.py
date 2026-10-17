"""Deprecated module: use :class:`pyhami.coords.ValenceX2Y2`."""
from pyhami.coords import ValenceX2Y2
from pyhami.core._deprecation import deprecated_aliases

__getattr__ = deprecated_aliases(__name__, {"XYZTCoords": ValenceX2Y2})
