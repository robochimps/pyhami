"""Deprecated module: use :class:`pyhami.coords.MorbidXY3`."""
from pyhami.coords import MorbidXY3
from pyhami.core._deprecation import deprecated_aliases

__getattr__ = deprecated_aliases(__name__, {"X3YCoords": MorbidXY3})
