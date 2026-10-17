"""Ready-to-use coordinate systems.

Every class maps internal coordinates ``q`` to centre-of-mass Cartesians and
is shared by all molecules of the same topology; only the masses passed at
construction differ.

Naming
------
Class names follow ``<Family><Topology>[<Variant>]``:

* **Family** — the kind of coordinates: ``Valence``, ``Jacobi``,
  ``Morbid``, ``Cartesian``, ``ZMatrix``.
* **Topology** — spectroscopic notation for the molecule type.  X is the
  central atom (or central pair), Y are equivalent ligands, Z is a distinct
  ligand: ``XY2`` (H₂O), ``XYZ`` (OCS), ``XY3`` (NH₃), ``ZXY2`` (H₂CO),
  ``X2Y2`` (H₂O₂), ``ZXY3`` (CH₃F).  Omitted when the family is
  topology-free (``Cartesian``, ``ZMatrix``).
* **Variant** — only when one family and topology admit several
  definitions, e.g. ``SymTau`` for symmetrized dihedrals.

Each class also records ``coordinate_names``, ``units``, ``atom_order``
(the expected order of the masses) and ``frame``; ``repr`` prints them::

    >>> ValenceXY2(molecular_masses([Atom.S, Atom.H, Atom.H]))
    ValenceXY2(q=(r1[Å], r2[Å], alpha[rad]), atoms=(X, Y1, Y2), frame=bisector)

=====================  ==========  ==========================================
Class                  Example     Coordinates
=====================  ==========  ==========================================
``ValenceXY2``         H₂O, H₂S    r1, r2, alpha
``ValenceXYZ``         OCS         r1, r2, alpha
``JacobiXYZ``          HCN         r, R, gamma
``ValenceX2Y2``        H₂O₂        r0, r1, r2, alpha1, alpha2, tau
``ValenceZXY2``        H₂CO        r0, r1, r2, alpha1, alpha2, tau
``MorbidXY3``          NH₃         r1, r2, r3, s4, s5, tau
``ValenceZXY3SymTau``  CH₃F        r0–r3, alpha1–alpha3, stau1, stau2
``Cartesian``          HCOOH       x1, y1, z1, …
``ZMatrix``            any         from a user-supplied Z-matrix
=====================  ==========  ==========================================
"""
from pyhami.coords.valence import (
    ValenceXYZ,
    ValenceXY2,
    ValenceX2Y2,
    ValenceZXY2,
    ValenceZXY3SymTau,
)
from pyhami.coords.jacobi import JacobiXYZ
from pyhami.coords.morbid import MorbidXY3
from pyhami.coords.cartesian import Cartesian
from pyhami.core.zmatrix import ZMatrix

__all__ = [
    "ValenceXYZ",
    "ValenceXY2",
    "ValenceX2Y2",
    "ValenceZXY2",
    "ValenceZXY3SymTau",
    "JacobiXYZ",
    "MorbidXY3",
    "Cartesian",
    "ZMatrix",
]
