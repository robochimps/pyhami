"""Ready-to-use coordinate systems, grouped by molecular topology.

Every class maps internal coordinates ``q`` to centre-of-mass Cartesians and
is shared by all molecules of the same topology; only the masses passed at
construction differ.  Import the topology module and pick a family from it::

    >>> from pyhami.coords import xy2
    >>> from pyhami.masses import molecular_masses, Atom
    >>> xy2.Valence(molecular_masses([Atom.S, Atom.H, Atom.H]))
    xy2.Valence(q=(r1[Å], r2[Å], alpha[rad]), atoms=(X, Y1, Y2), frame=bisector)

Each molecule package re-exports the class it uses, e.g.
``from pyhami.molecules.h2s.coords import Valence``.

Layout
------
* **Module = topology**, in spectroscopic notation: the number of atoms and
  which of them are equivalent.  X is the central atom (or central pair),
  Y are equivalent atoms, Z is a distinct atom.  Each module defines an
  abstract topology base (``xy2.XY2``, …) that fixes ``natoms``; the
  masses passed to any of its classes must have that length.
* **Class = family** of coordinates (``Valence``, ``Jacobi``, …), plus a
  variant suffix when one family and topology admit several definitions,
  e.g. ``ValenceSymTau`` for symmetrized dihedrals.
* The topology does not fix which atom a letter denotes beyond the
  equivalences: each class records its own ``atom_order`` (the expected
  order of the masses), along with ``coordinate_names``, ``units`` and
  ``frame``.  See :mod:`pyhami.coords.xyz` for a case where two families
  order the same three atoms differently.

===========  ===================  =========  ==================================
Module       Class                Example    Coordinates
===========  ===================  =========  ==================================
``xyz``      ``Valence``          OCS        r1, r2, alpha
``xyz``      ``Jacobi``           HCN        r, R, gamma
``xy2``      ``Valence``          H₂O, H₂S   r1, r2, alpha
``x2y2``     ``Valence``          H₂O₂       r0, r1, r2, alpha1, alpha2, tau
``zxy2``     ``Valence``          H₂CO       r0, r1, r2, alpha1, alpha2, tau
``xy3``      ``ValenceUmbrella``  NH₃        r1, r2, r3, s4, s5, tau
``zxy3``     ``ValenceSymTau``    CH₃F       r0–r3, alpha1–alpha3, stau1, stau2
``generic``  ``Cartesian``        HCOOH      x1, y1, z1, …
``generic``  ``ZMatrix``          any        from a user-supplied Z-matrix
===========  ===================  =========  ==================================
"""
from pyhami.coords import generic, x2y2, xy2, xy3, xyz, zxy2, zxy3

__all__ = ["xyz", "xy2", "x2y2", "zxy2", "xy3", "zxy3", "generic"]
