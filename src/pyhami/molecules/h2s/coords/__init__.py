"""Coordinate systems for H₂S.

Base geometry
-------------
:class:`XYZCoords` — standard bond-length / bond-angle internal coordinates,
  q = (r1, r2, alpha).

Named transformations
---------------------
:class:`H2SLinearTransformation` — diagonal linear bijection centred at the
  H₂S equilibrium with Hermite oscillator widths as scale factors.
  Parameters are loaded from the bundled ``params/linear_transf.npz`` file.

:class:`H2SIResNetTransformation` — trained iResNet normalising flow.
  Parameters are loaded from ``params/iresnet_transf/params.json``
  (joblib format); architecture from ``params/iresnet_transf/config.json``.
  Requires the compiled ``_iresnet_h2s`` extension (``build_all.sh iresnet_h2s``).
"""
from .xyz import XYZCoords
from .linear import H2SLinearTransformation
from .iresnet import H2SIResNetTransformation

__all__ = ["XYZCoords", "H2SLinearTransformation", "H2SIResNetTransformation"]
