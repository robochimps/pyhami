"""Deprecated module: use :class:`pyhami.coords.ValenceXY2`."""
from pyhami.coords import ValenceXY2
from pyhami.core._deprecation import deprecated_aliases

__getattr__ = deprecated_aliases(__name__, {"XYZCoords": ValenceXY2})
