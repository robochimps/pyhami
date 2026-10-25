"""Deprecated-name support for renamed public classes."""
from __future__ import annotations

import warnings


def deprecated_aliases(module_name: str, aliases: dict, public_module: str = "pyhami.coords"):
    """Return a module ``__getattr__`` that serves old names with a warning.

    Parameters
    ----------
    module_name : str
        ``__name__`` of the module defining the aliases.
    aliases : dict[str, type]
        Old name → new class.
    public_module : str
        Module named in the warning as the new home of the class.

    Examples
    --------
    ::

        __getattr__ = deprecated_aliases(__name__, {"XYZCoords": ValenceXY2})
    """

    def __getattr__(name):
        if name in aliases:
            new = aliases[name]
            warnings.warn(
                f"{module_name}.{name} is deprecated and will be removed in a "
                f"future release; use {public_module}.{new.__name__} instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            return new
        raise AttributeError(f"module {module_name!r} has no attribute {name!r}")

    return __getattr__
