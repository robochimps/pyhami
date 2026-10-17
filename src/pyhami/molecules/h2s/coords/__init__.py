"""Coordinate systems for H₂S.

Base geometry
-------------
:class:`~pyhami.coords.ValenceXY2` — valence coordinates q = (r1, r2, alpha), bisector frame; masses ordered [S, H, H].

``XYZCoords`` is a deprecated alias of :class:`~pyhami.coords.ValenceXY2`.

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
from pyhami.coords import ValenceXY2
from .linear_opt import H2SLinearOptTransformation
from .iresnet import H2SIResNetTransformation
from .linear import H2SLinearTransformation
from pyhami.core._deprecation import deprecated_aliases

__all__ = ["ValenceXY2", "H2SLinearTransformation", "H2SIResNetTransformation", "H2SLinearOptTransformation"]

__getattr__ = deprecated_aliases(__name__, {"XYZCoords": ValenceXY2})
