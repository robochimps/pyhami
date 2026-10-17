"""Deprecated module: use :class:`pyhami.coords.ValenceZXY2`."""
from pyhami.coords import ValenceZXY2
from pyhami.core._deprecation import deprecated_aliases

__getattr__ = deprecated_aliases(__name__, {"X2YZCoords": ValenceZXY2})
