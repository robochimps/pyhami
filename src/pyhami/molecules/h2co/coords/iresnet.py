"""H₂CO iResNet coordinate transformation.

Pretrained iResNet normalising flow on the H₂CO valence coordinates (rCO, rCH₁, rCH₂, αOCH₁, αOCH₂, τ).
The architecture is :class:`pyhami.core.flax_iresnet.IResNetFlow`; the
HuggingFace repository ``Robochimps/h2co-iresnet-valence`` holds only ``config.json`` and
``flax_model.msgpack``, downloaded once and served from the local cache.

Usage
-----
::

    from pyhami.masses import molecular_masses, Atom
    from pyhami.coords import zxy2
    from pyhami.molecules.h2co.coords import H2COIResNetTransformation
    from pyhami.core.coords import TransformedCoordinateSystem
    from pyhami.molecules.h2co.pes import AlRefaie
    from pyhami.core.keo import KEO

    masses        = molecular_masses([Atom.C, Atom.O, Atom.H, Atom.H])
    transf        = H2COIResNetTransformation()
    transf_coords = TransformedCoordinateSystem(zxy2.Valence(masses), transf)
    keo = KEO(transf_coords)
    pes = AlRefaie(transf_coords)

    energy = pes(q_tilde)
    G      = keo.Gmat(q_tilde)

Trainable (flax parameters as pytree leaves)::

    transf = H2COIResNetTransformation(trainable=True)
"""
from __future__ import annotations

from pyhami.core.iresnet import IResNetTransformation


class H2COIResNetTransformation(IResNetTransformation):
    """Pretrained iResNet coordinate transformation for H₂CO.

    ``H2COIResNetTransformation()`` loads the pinned model; pass ``trainable=True`` to
    fine-tune it.  Use :meth:`from_pretrained` for another revision, repository
    or a local directory.
    """

    _HF_REPO = "Robochimps/h2co-iresnet-valence"
    # Pinned commit (immutable).  Update when publishing a new checkpoint, and
    # bump the pyhami version at the same time so the pairing is traceable.
    # First flax-format checkpoint (config.json + flax_model.msgpack).
    _HF_REVISION = "e56a3d76910a6650bf5ed09cebe7e55fd9e3790c"
