"""HCN iResNet coordinate transformation.

Pretrained iResNet normalising flow on the HCN Jacobi coordinates (r, R, γ).
The architecture is :class:`pyhami.core.flax_iresnet.IResNetFlow`; the
HuggingFace repository ``Robochimps/hcn-iresnet-jacobi`` holds only ``config.json`` and
``flax_model.msgpack``, downloaded once and served from the local cache.

Usage
-----
::

    from pyhami.masses import molecular_masses, Atom
    from pyhami.coords import xyz
    from pyhami.molecules.hcn.coords import HCNIResNetTransformation
    from pyhami.core.coords import TransformedCoordinateSystem
    from pyhami.molecules.hcn.pes import VanMourik
    from pyhami.core.keo import KEO

    masses        = molecular_masses([Atom.H, Atom.C, Atom.N])
    transf        = HCNIResNetTransformation()
    transf_coords = TransformedCoordinateSystem(xyz.Jacobi(masses), transf)
    keo = KEO(transf_coords)
    pes = VanMourik(transf_coords)

    energy = pes(q_tilde)
    G      = keo.Gmat(q_tilde)

Trainable (flax parameters as pytree leaves)::

    transf = HCNIResNetTransformation(trainable=True)
"""
from __future__ import annotations

from pyhami.core.iresnet import IResNetTransformation


class HCNIResNetTransformation(IResNetTransformation):
    """Pretrained iResNet coordinate transformation for HCN.

    ``HCNIResNetTransformation()`` loads the pinned model; pass ``trainable=True`` to
    fine-tune it.  Use :meth:`from_pretrained` for another revision, repository
    or a local directory.
    """

    _HF_REPO = "Robochimps/hcn-iresnet-jacobi"
    # Pinned commit (immutable).  Update when publishing a new checkpoint, and
    # bump the pyhami version at the same time so the pairing is traceable.
    # First flax-format checkpoint (config.json + flax_model.msgpack).
    _HF_REVISION = "10f3d7a0d05a281a94969ea80836e53a9fb5d985"
