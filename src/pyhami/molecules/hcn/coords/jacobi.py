"""Deprecated module: use :class:`pyhami.coords.JacobiXYZ`."""
from pyhami.coords import JacobiXYZ
from pyhami.core._deprecation import deprecated_aliases

__getattr__ = deprecated_aliases(__name__, {"JacobiCoords": JacobiXYZ})
