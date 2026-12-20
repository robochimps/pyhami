"""H₂CO linear coordinate transformation — local parameters.

:class:`H2COLinearTransformation` subclasses
:class:`~pyhami.core.coords.LinearTransformation` and uses the scale
vector *a* (Hermite oscillator widths) and shift vector *b* (equilibrium
geometry), hardcoded below — exactly as
:class:`~pyhami.molecules.h2s.coords.linear.H2SLinearTransformation` does
for H₂S.

The physical coordinates are (rCO [Å], rCH₁ [Å], rCH₂ [Å], αOCH₁ [rad],
αOCH₂ [rad], τ [rad]).  The transformed (dimensionless) coordinates are::

    q̃ = (q − b) / a     →  q̃ ≈ 0 at equilibrium
    q  = b + a * q̃

Parameters (computed by ``examples/h2co_compute_lin_params.py``): *b* is the
equilibrium geometry of the :class:`~pyhami.molecules.h2co.pes.AlRefaie` PES
and *a* the harmonic-oscillator widths a_k = (G_kk / (2 F_kk))^(1/4), with
G the vibrational G-matrix and F the Hessian of the PES at *b*:

    a = [0.04402037, 0.09278758, 0.09278758, 0.12978853, 0.12978853, 0.25259684]
    b = [1.2, 1.1, 1.1, 2.13, 2.13, np.pi]

Usage
-----
::

    from pyhami.masses import molecular_masses, Atom
    from pyhami.coords import zxy2
    from pyhami.molecules.h2co.coords.linear import H2COLinearTransformation
    from pyhami.core.coords import TransformedCoordinateSystem
    from pyhami.molecules.h2co.pes import AlRefaie
    from pyhami.core.keo import KEO

    masses      = molecular_masses([Atom.C, Atom.O, Atom.H, Atom.H])
    base_coords = zxy2.Valence(masses)
    transf      = H2COLinearTransformation()

    # Wrap the base coordinates with the transformation, then build the
    # PES and KEO directly on the transformed coordinate system.
    transf_coords = TransformedCoordinateSystem(base_coords, transf)
    pes = AlRefaie(transf_coords)
    keo = KEO(transf_coords)

    # Both now accept dimensionless q̃
    energy = pes(q_tilde)
    G      = keo.Gmat(q_tilde)
"""
from __future__ import annotations

import numpy as np

from pyhami.core.coords import LinearTransformation

#: Scale factors *a* (Hermite oscillator widths).
LINEAR_A: tuple[float, float, float, float, float, float] = (
    0.04402037,
    0.09278758,
    0.09278758,
    0.12978853,
    0.12978853,
    0.25259684,
)

#: Shift *b* — equilibrium geometry
#: (rCO [Å], rCH₁ [Å], rCH₂ [Å], αOCH₁ [rad], αOCH₂ [rad], τ [rad]).
LINEAR_B: tuple[float, float, float, float, float, float] = (
    1.2,
    1.1,
    1.1,
    2.13,
    2.13,
    np.pi,
)


class H2COLinearTransformation(LinearTransformation):
    """Linear coordinate transformation for H₂CO, with hardcoded parameters.

    Uses the scale (*a*) and shift (*b*) vectors defined by the module
    constants :data:`LINEAR_A` and :data:`LINEAR_B`.  No constructor
    arguments are required — just like a :class:`~pyhami.core.pes.PES`
    subclass.

    Parameters
    ----------
    a : array-like, shape (6,), optional
        Override the hardcoded scale factors.
    b : array-like, shape (6,), optional
        Override the hardcoded shift (reference geometry).

    Examples
    --------
    ::

        transf = H2COLinearTransformation()
        q_tilde = transf.forward(q_phys)
        q_back  = transf.inverse(q_tilde)  # should equal q_phys
    """

    def __init__(self, a=None, b=None, *, trainable: bool = False) -> None:
        a = np.asarray(LINEAR_A if a is None else a, dtype=np.float64)
        b = np.asarray(LINEAR_B if b is None else b, dtype=np.float64)
        super().__init__(a=a, b=b, trainable=trainable)
