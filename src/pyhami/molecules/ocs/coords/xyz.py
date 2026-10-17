"""Deprecated module: use :class:`pyhami.coords.ValenceXYZ`."""
from pyhami.coords import ValenceXYZ
from pyhami.core._deprecation import deprecated_aliases

__getattr__ = deprecated_aliases(__name__, {"XYZCoords": ValenceXYZ})
