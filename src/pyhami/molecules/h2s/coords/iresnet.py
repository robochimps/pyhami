"""H₂S iResNet coordinate transformation.

Pretrained iResNet normalising flow on the H₂S valence coordinates (r₁, r₂, α).
The architecture is :class:`pyhami.core.flax_iresnet.IResNetFlow`; the
HuggingFace repository ``Robochimps/h2s-iresnet-valence`` holds only ``config.json`` and
``flax_model.msgpack``, downloaded once and served from the local cache.

Usage
-----
::

    from pyhami.masses import molecular_masses, Atom
    from pyhami.coords import xy2
    from pyhami.molecules.h2s.coords import H2SIResNetTransformation
    from pyhami.core.coords import TransformedCoordinateSystem
    from pyhami.molecules.h2s.pes import Azzam
    from pyhami.core.keo import KEO

    masses        = molecular_masses([Atom.S, Atom.H, Atom.H])
    transf        = H2SIResNetTransformation()
    transf_coords = TransformedCoordinateSystem(xy2.Valence(masses), transf)
    keo = KEO(transf_coords)
    pes = Azzam(transf_coords)

    energy = pes(q_tilde)
    G      = keo.Gmat(q_tilde)

Trainable (flax parameters as pytree leaves)::

    transf = H2SIResNetTransformation(trainable=True)
"""
from __future__ import annotations

from pyhami.core.iresnet import IResNetTransformation


class H2SIResNetTransformation(IResNetTransformation):
    """Pretrained iResNet coordinate transformation for H₂S.

    ``H2SIResNetTransformation()`` loads the pinned model; pass ``trainable=True`` to
    fine-tune it.  Use :meth:`from_pretrained` for another revision, repository
    or a local directory.
    """

    _HF_REPO = "Robochimps/h2s-iresnet-valence"
    # Pinned commit (immutable).  Update when publishing a new checkpoint, and
    # bump the pyhami version at the same time so the pairing is traceable.
    # First flax-format checkpoint (config.json + flax_model.msgpack).
    _HF_REVISION = "c011a1913e69f97f05574537ad5944830d86c189"
