"""Core abstractions for pyhami.

Submodules
----------
:mod:`pyhami.core.pes`    — :class:`PES`, :class:`FortranPES`
:mod:`pyhami.core.dms`    — :class:`DipoleSurface`, :class:`FortranDipoleSurface`
:mod:`pyhami.core.coords` — :class:`CoordinateSystem`, :class:`CoordinateTransformation`,
                             :class:`TransformedCoordinateSystem`, :class:`CoordinateChange`
:mod:`pyhami.core.zmatrix` — :class:`ZMatrixCoords` (generic Z-matrix coordinates)
:mod:`pyhami.core.keo`    — :class:`KEO`, :data:`G_to_invcm`, :data:`eps`
:mod:`pyhami.core.frames` — :class:`Eckart`, :class:`PAS` (body-fixed frames:
                             rotations of the Cartesian coordinates)
"""
