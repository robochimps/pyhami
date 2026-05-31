"""H₂S linear coordinate transformation — local parameters.

:class:`H2SLinearTransformation` subclasses
:class:`~pyhami.core.coords.LinearTransformation` and loads the scale
vector *a* (Hermite oscillator widths) and shift vector *b* (equilibrium
geometry) from the bundled parameter file::

    pyhami/molecules/h2s/params/linear_transf.npz

The physical coordinates are (r₁ [Å], r₂ [Å], α [rad]).  The
transformed (dimensionless) coordinates are::

    q̃ = (q − b) / a     →  q̃ ≈ 0 at equilibrium
    q  = b + a * q̃

Scale parameters (Hermite oscillator widths from the Tyuterev PES Hessian
and G-matrix diagonal at the H₂S equilibrium geometry):

    a  = [0.09456401, 0.09456401, 0.15006231]
    b  = [1.3358387 Å, 1.3358387 Å, 92.2705139° in rad]

Usage
-----
::

    from pyhami.masses import molecular_masses, Atom
    from pyhami.molecules.h2s.coords import XYZCoords
    from pyhami.molecules.h2s.coords.linear import H2SLinearTransformation
    from pyhami.core.coords import TransformedCoordinateSystem
    from pyhami.core.pes import TransformedPES
    from pyhami.molecules.h2s.pes import Tyuterev
    from pyhami.core.keo import KEO

    masses      = molecular_masses([Atom.S, Atom.H, Atom.H])
    base_coords = XYZCoords(masses)
    transf      = H2SLinearTransformation()

    keo = KEO(TransformedCoordinateSystem(base_coords, transf))
    pes = TransformedPES(Tyuterev(base_coords), transf)

    # Both now accept dimensionless q̃
    energy = pes(q_tilde)
    G      = keo.Gmat(q_tilde)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from pyhami.core.coords import LinearTransformation

_PARAMS_PATH = Path(__file__).parent.parent / "params" / "linear_transf.npz"


class H2SLinearTransformation(LinearTransformation):
    """Linear coordinate transformation for H₂S, with bundled parameters.

    Loads scale (*a*) and shift (*b*) from the local
    ``params/linear_transf.npz`` file.  No constructor arguments are
    required — just like a :class:`~pyhami.core.pes.PES` subclass.

    Parameters
    ----------
    params_path : path-like, optional
        Override the bundled parameter file.  Useful for testing or for
        loading alternative optimised parameters.

    Examples
    --------
    ::

        transf = H2SLinearTransformation()
        q_tilde = transf.forward(q_phys)
        q_back  = transf.inverse(q_tilde)  # should equal q_phys
    """

    def __init__(self, params_path: str | Path | None = None) -> None:
        path = Path(params_path) if params_path is not None else _PARAMS_PATH
        data = np.load(path)
        super().__init__(a=data["a"], b=data["b"])

    @classmethod
    def from_pretrained(cls, repo_id: str = "pyhami/h2s-linear-transf") -> "H2SLinearTransformation":
        """Load parameters from a HuggingFace Hub repository.

        .. note::
            Not yet implemented — placeholder for future HuggingFace support.
            Install ``huggingface_hub`` and this method will download
            ``linear_transf.npz`` from *repo_id* and cache it locally.

        Parameters
        ----------
        repo_id : str
            HuggingFace repository in the form ``"owner/repo"``.

        Returns
        -------
        H2SLinearTransformation
        """
        raise NotImplementedError(
            "from_pretrained() is not yet implemented. "
            "Install huggingface_hub and re-check for updates, or pass "
            "params_path= to load a local file directly."
        )
