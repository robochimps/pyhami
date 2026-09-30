"""Coordinate systems for H₂S.

Base geometry
-------------
:class:`XYZCoords` — standard bond-length / bond-angle internal coordinates,
  q = (r1, r2, alpha).

Named transformations
---------------------
:class:`H2SLinearTransformation` — diagonal linear bijection centred at the
  H₂S equilibrium with Hermite oscillator widths as scale factors.
  Parameters (optimised scale *a* and shift *b*) are hardcoded in
  ``coords/linear.py`` as ``LINEAR_A`` and ``LINEAR_B``.

:class:`H2SIResNetTransformation` — trained iResNet normalising flow.
  Architecture: :class:`pyhami.core.flax_iresnet.IResNetFlow`.  Config and
  weights are downloaded from the pinned HuggingFace repository on first use
  and served from the local cache thereafter.
"""
from .xyz import XYZCoords
from .linear_opt import H2SLinearOptTransformation
from .iresnet import H2SIResNetTransformation
from .linear import H2SLinearTransformation as H2SLinearTransformation
__all__ = ["XYZCoords", "H2SLinearTransformation", "H2SIResNetTransformation", "H2SLinearOptTransformation"]
