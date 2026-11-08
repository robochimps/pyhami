"""Triatomic molecules with two equivalent atoms (topology XY2: H₂O, H₂S, …).

X is the central atom and Y₁, Y₂ the two equivalent ligands.  XY2 is the
symmetric special case of :mod:`pyhami.coords.xyz`, so every class here is
also an XYZ coordinate system.

The centre-of-mass shift is applied by
:meth:`~pyhami.core.coords.CoordinateSystem.__call__`, so each
``to_cartesian`` below only fixes the body-fixed frame.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from pyhami.coords.xyz import XYZ
from pyhami.coords.xyz import Valence as _ValenceXYZ

jax.config.update("jax_enable_x64", True)

__all__ = ["XY2", "Valence"]


class XY2(XYZ):
    """Topology base for XY2: three atoms, the two Y equivalent.

    Molecules in pyhami using this topology:

    * H₂O — :class:`Valence` (:mod:`pyhami.molecules.h2o`)
    * H₂S — :class:`Valence` (:mod:`pyhami.molecules.h2s`)

    Fixes only ``natoms``; each family subclasses it and sets the
    coordinates, ``atom_order`` and ``frame``.  Not instantiable on its own.
    """

    natoms = 3


class Valence(XY2, _ValenceXYZ):
    """Valence coordinates of a symmetric triatomic XY2 (H₂O, H₂S, …).

    Same mapping and frame as :class:`~pyhami.coords.xyz.Valence`, with two equivalent
    ligands:

    * ``q[0]`` = r1    — X–Y₁ bond length   **[Å]**
    * ``q[1]`` = r2    — X–Y₂ bond length   **[Å]**
    * ``q[2]`` = alpha — Y₁–X–Y₂ bond angle **[rad]**

    Frame: bisector.

    Parameters
    ----------
    masses : array-like, shape (3,)
        Atomic masses in amu, ordered [X, Y1, Y2].
        For H₂S: ``molecular_masses([Atom.S, Atom.H, Atom.H])``.

    Examples
    --------
    ::

        from pyhami.coords import xy2
        from pyhami.masses import molecular_masses, Atom

        coords = xy2.Valence(molecular_masses([Atom.S, Atom.H, Atom.H]))
        xyz    = coords(jnp.array([1.34, 1.34, 1.61]))   # (3, 3) CoM frame
    """

    atom_order = ("X", "Y1", "Y2")
