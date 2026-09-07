"""H₂S linear coordinate transformation — local parameters.

:class:`H2SLinearOptTransformation` subclasses
:class:`~pyhami.core.coords.LinearTransformation` and uses the optimised
scale vector *a* (Hermite oscillator widths) and shift vector *b*
(equilibrium geometry), hardcoded below.

The physical coordinates are (r₁ [Å], r₂ [Å], α [rad]).  The
transformed (dimensionless) coordinates are::

    q̃ = (q − b) / a     →  q̃ ≈ 0 at equilibrium
    q  = b + a * q̃

Optimised parameters (computed by minimizing the lowest 100 vibrational energy levels):

    a  = [0.12496022946648039, 0.12511741248730698, 0.18308391380432135]
    b  = [1.3995212095103036 Å, 1.3926010940769495 Å, 1.6227015616268008 rad]

Usage
-----
::

    from pyhami.masses import molecular_masses, Atom
    from pyhami.molecules.h2s.coords import XYZCoords
    from pyhami.molecules.h2s.coords.linear_opt import H2SLinearOptTransformation
    from pyhami.core.coords import TransformedCoordinateSystem
    from pyhami.molecules.h2s.pes import Tyuterev
    from pyhami.core.keo import KEO

    masses      = molecular_masses([Atom.S, Atom.H, Atom.H])
    base_coords = XYZCoords(masses)
    transf      = H2SLinearOptTransformation()

    # Wrap the base coordinates with the transformation, then build the
    # PES and KEO directly on the transformed coordinate system.
    transf_coords = TransformedCoordinateSystem(base_coords, transf)
    pes = Tyuterev(transf_coords)
    keo = KEO(transf_coords)

    # Both now accept dimensionless q̃
    energy = pes(q_tilde)
    G      = keo.Gmat(q_tilde)
"""
from __future__ import annotations

import numpy as np

from pyhami.core.coords import LinearTransformation

#: Optimised scale factors *a* (Hermite oscillator widths).
LINEAR_A: tuple[float, float, float] = (
    0.12496022946648039,
    0.12511741248730698,
    0.18308391380432135,
)

#: Optimised shift *b* — equilibrium geometry (r₁ [Å], r₂ [Å], α [rad]).
LINEAR_B: tuple[float, float, float] = (
    1.3995212095103036,
    1.3926010940769495,
    1.6227015616268008,
)


class H2SLinearOptTransformation(LinearTransformation):
    """Linear coordinate transformation for H₂S, with hardcoded parameters.

    Uses the optimised scale (*a*) and shift (*b*) vectors defined by the
    module constants :data:`LINEAR_A` and :data:`LINEAR_B`.  No constructor
    arguments are required — just like a :class:`~pyhami.core.pes.PES`
    subclass.

    Parameters
    ----------
    a : array-like, shape (3,), optional
        Override the hardcoded scale factors.
    b : array-like, shape (3,), optional
        Override the hardcoded shift (reference geometry).

    Examples
    --------
    ::

        transf = H2SLinearOptTransformation()
        q_tilde = transf.forward(q_phys)
        q_back  = transf.inverse(q_tilde)  # should equal q_phys
    """

    def __init__(self, a=None, b=None, *, trainable: bool = False) -> None:
        a = np.asarray(LINEAR_A if a is None else a, dtype=np.float64)
        b = np.asarray(LINEAR_B if b is None else b, dtype=np.float64)
        super().__init__(a=a, b=b, trainable=trainable)
