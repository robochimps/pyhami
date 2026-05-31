"""H₂S Tyuterev (2013) potential energy surface — JAX-native implementation.

``params`` and ``poten`` are module-level so external bridges can import them.
The :class:`Tyuterev` class wraps ``poten`` in the standard
:class:`~pyhami.core.pes.PES` interface.

Public interface (canonical framework convention):
    q = (r₁ [Å], r₂ [Å], alpha [rad])
        r₁, r₂ — S–H bond lengths in Ångström
        alpha   — H–S–H bond angle in radians
    output — cm⁻¹

``poten`` already uses Å and radians internally, so no unit conversion
is needed in :meth:`Tyuterev.__call__`.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from pyhami.core.pes import PES
from pyhami.molecules.h2s.coords import XYZCoords

jax.config.update("jax_enable_x64", True)

params = [
       1.3359007e0,
       1.70400000e0,
       92.265883e0,
       0.80000000000000e+06,
       0.80000000000000e+05,
       0.13000000000000e+02,
       0.55000000000000e+01,
       0.00000000000000e+00,
       0.25298724728304e+01,
       0.76001446034650e+01,
       0.19119869561970e+05,
      -0.26337942369521e+04,
      -0.34641383728936e+03,
       0.37146640335080e+05,
       0.10372456946123e+04,
      -0.48366811961179e+04,
       0.31178979423415e+04,
      -0.12711176182111e+04,
      -0.18726215609860e+03,
      -0.11796148983875e+04,
       0.47473763424544e+04,
      -0.13610350468586e+04,
       0.29144380025635e+04,
      -0.50653357937930e+04,
      -0.11097146714230e+04,
       0.10375282984635e+03,
       0.48047328722297e+04,
      -0.14060018110572e+03,
       0.22425353263397e+04,
       0.17914500029660e+04,
      -0.98184202293571e+03,
       0.61294305063749e+02,
      -0.27151696719548e+04,
       0.26119013667838e+04,
      -0.61703073530707e+04,
      -0.48833736184025e+04,
       0.10049289144454e+04,
       0.28708061338852e+03,
       0.67852017509792e+04,
      -0.10489708631647e+04,
       0.74727382498639e+03,
       0.20496523413380e+04,
       0.24807517966824e+03,
      -0.19578362789532e+04,
       0.70166633265091e+02,
       0.51823676755422e+04,
      -0.29736603824162e+04,
      -0.39068887749886e+04,
       0.22707809418082e+04,
       0.23793551966211e+05,
      -0.34932314882947e+04,
       0.85923207392547e+03,
      -0.11327987267957e+05,
       0.37668571305335e+03,
      -0.15953549707091e+05,
       0.14890386471456e+04,
       0.51484402685677e+03,
      -0.54617014746870e+04,
      -0.69943515992655e+02,
       0.17427705522754e+04,
       0.29147560120520e+03,
      -0.33646004327917e+04,
      -0.11202273117182e+04,
      -0.38323335633188e+03,
       0.26441151817245e+04,
       0.19366049577246e+04,
       0.38175718811604e+04,
       0.30778367811357e+04,
      -0.26353881747532e+04,
       0.83999500575225e+04,
      -0.52450951528119e+04,
      -0.34729416630406e+03,
      -0.50050684462558e+04,
      -0.28211904320344e+04,
      -0.10580696087439e+05,
       0.53782996209764e+04,
      -0.99734750908249e+03,
      -0.74046834718425e+03,
       0.00000000000000e+00,
       0.00000000000000e+00,
       0.00000000000000e+00,
       0.00000000000000e+00,
       0.00000000000000e+00,
       0.00000000000000e+00,
       0.00000000000000e+00,
       0.00000000000000e+00,
       0.00000000000000e+00,
       0.00000000000000e+00,
       0.00000000000000e+00,
       0.00000000000000e+00,
       0.00000000000000e+00,
       0.00000000000000e+00,
       0.00000000000000e+00,
       0.00000000000000e+00,
       0.00000000000000e+00,
       0.00000000000000e+00,
       0.00000000000000e+00,
       0.00000000000000e+00,
       0.00000000000000e+00,
       0.00000000000000e+00,
       0.00000000000000e+00,
       0.00000000000000e+00]


def poten(q):
    r12, r32, alpha = q.T
    re12   = params[0]
    aa1    = params[1]
    alphae = params[2] * jnp.pi/180.0
    force = [0.0] + [p for p in params[3:]]

    b1   = force[1]
    b2   = force[2]
    g1   = force[3]
    g2   = force[4]

    rhh=jnp.sqrt(r12**2+r32**2-2*r12*r32*jnp.cos(alpha))
    vhh=b1*jnp.exp(-g1*rhh)+b2*jnp.exp(-g2*rhh**2)

    y1 = 1.0-jnp.exp(-aa1*(r12-re12))
    y2 = 1.0-jnp.exp(-aa1*(r32-re12))
    y3 = jnp.cos(alpha)-jnp.cos(alphae)

    v0 = force[5]*y1**0*y2**0*y3**0

    v1 = force[6]*y1**0*y2**0*y3**1 \
       + force[7]*y1**1*y2**0*y3**0 \
       + force[7]*y1**0*y2**1*y3**0

    v2 = force[8]*y1**0*y2**0*y3**2 \
       + force[9]*y1**1*y2**0*y3**1 \
       + force[9]*y1**0*y2**1*y3**1 \
       + force[10]*y1**1*y2**1*y3**0 \
       + force[11]*y1**2*y2**0*y3**0 \
       + force[11]*y1**0*y2**2*y3**0

    v3 = force[12]*y1**0*y2**0*y3**3 \
       + force[13]*y1**1*y2**0*y3**2 \
       + force[13]*y1**0*y2**1*y3**2 \
       + force[14]*y1**1*y2**1*y3**1 \
       + force[15]*y1**2*y2**0*y3**1 \
       + force[15]*y1**0*y2**2*y3**1 \
       + force[16]*y1**2*y2**1*y3**0 \
       + force[16]*y1**1*y2**2*y3**0 \
       + force[17]*y1**3*y2**0*y3**0 \
       + force[17]*y1**0*y2**3*y3**0

    v4 = force[18]*y1**0*y2**0*y3**4 \
      + force[19]*y1**1*y2**0*y3**3 \
      + force[19]*y1**0*y2**1*y3**3 \
      + force[20]*y1**1*y2**1*y3**2 \
      + force[21]*y1**2*y2**0*y3**2 \
      + force[21]*y1**0*y2**2*y3**2 \
      + force[22]*y1**2*y2**1*y3**1 \
      + force[22]*y1**1*y2**2*y3**1 \
      + force[23]*y1**2*y2**2*y3**0 \
      + force[24]*y1**3*y2**0*y3**1 \
      + force[24]*y1**0*y2**3*y3**1 \
      + force[25]*y1**3*y2**1*y3**0 \
      + force[25]*y1**1*y2**3*y3**0 \
      + force[26]*y1**4*y2**0*y3**0 \
      + force[26]*y1**0*y2**4*y3**0

    v5 = force[27]*y1**0*y2**0*y3**5 \
      + force[28]*y1**1*y2**0*y3**4 \
      + force[28]*y1**0*y2**1*y3**4 \
      + force[29]*y1**1*y2**1*y3**3 \
      + force[30]*y1**2*y2**0*y3**3 \
      + force[30]*y1**0*y2**2*y3**3 \
      + force[31]*y1**2*y2**1*y3**2 \
      + force[31]*y1**1*y2**2*y3**2 \
      + force[32]*y1**2*y2**2*y3**1 \
      + force[33]*y1**3*y2**0*y3**2 \
      + force[33]*y1**0*y2**3*y3**2 \
      + force[34]*y1**3*y2**1*y3**1 \
      + force[34]*y1**1*y2**3*y3**1 \
      + force[35]*y1**3*y2**2*y3**0 \
      + force[35]*y1**2*y2**3*y3**0 \
      + force[36]*y1**4*y2**0*y3**1 \
      + force[36]*y1**0*y2**4*y3**1 \
      + force[37]*y1**4*y2**1*y3**0 \
      + force[37]*y1**1*y2**4*y3**0 \
      + force[38]*y1**5*y2**0*y3**0 \
      + force[38]*y1**0*y2**5*y3**0

    v6 = force[39]*y1**0*y2**0*y3**6 \
      + force[40]*y1**1*y2**0*y3**5 \
      + force[40]*y1**0*y2**1*y3**5 \
      + force[41]*y1**1*y2**1*y3**4 \
      + force[42]*y1**2*y2**0*y3**4 \
      + force[42]*y1**0*y2**2*y3**4 \
      + force[43]*y1**2*y2**1*y3**3 \
      + force[43]*y1**1*y2**2*y3**3 \
      + force[44]*y1**2*y2**2*y3**2 \
      + force[45]*y1**3*y2**0*y3**3 \
      + force[45]*y1**0*y2**3*y3**3 \
      + force[46]*y1**3*y2**1*y3**2 \
      + force[46]*y1**1*y2**3*y3**2 \
      + force[47]*y1**3*y2**2*y3**1 \
      + force[47]*y1**2*y2**3*y3**1 \
      + force[48]*y1**3*y2**3*y3**0 \
      + force[49]*y1**4*y2**0*y3**2 \
      + force[49]*y1**0*y2**4*y3**2 \
      + force[50]*y1**4*y2**1*y3**1 \
      + force[50]*y1**1*y2**4*y3**1 \
      + force[51]*y1**4*y2**2*y3**0 \
      + force[51]*y1**2*y2**4*y3**0 \
      + force[52]*y1**5*y2**0*y3**1 \
      + force[52]*y1**0*y2**5*y3**1 \
      + force[53]*y1**5*y2**1*y3**0 \
      + force[53]*y1**1*y2**5*y3**0 \
      + force[54]*y1**6*y2**0*y3**0 \
      + force[54]*y1**0*y2**6*y3**0

    v7 = force[55]*y1**0*y2**0*y3**7 \
      + force[56]*y1**1*y2**0*y3**6 \
      + force[56]*y1**0*y2**1*y3**6 \
      + force[57]*y1**1*y2**1*y3**5 \
      + force[58]*y1**2*y2**0*y3**5 \
      + force[58]*y1**0*y2**2*y3**5 \
      + force[59]*y1**2*y2**1*y3**4 \
      + force[59]*y1**1*y2**2*y3**4 \
      + force[60]*y1**2*y2**2*y3**3 \
      + force[61]*y1**3*y2**0*y3**4 \
      + force[61]*y1**0*y2**3*y3**4 \
      + force[62]*y1**3*y2**1*y3**3 \
      + force[62]*y1**1*y2**3*y3**3 \
      + force[63]*y1**3*y2**2*y3**2 \
      + force[63]*y1**2*y2**3*y3**2 \
      + force[64]*y1**3*y2**3*y3**1 \
      + force[65]*y1**4*y2**0*y3**3 \
      + force[65]*y1**0*y2**4*y3**3 \
      + force[66]*y1**4*y2**1*y3**2 \
      + force[66]*y1**1*y2**4*y3**2 \
      + force[67]*y1**4*y2**2*y3**1 \
      + force[67]*y1**2*y2**4*y3**1 \
      + force[68]*y1**4*y2**3*y3**0 \
      + force[68]*y1**3*y2**4*y3**0 \
      + force[69]*y1**5*y2**0*y3**2 \
      + force[69]*y1**0*y2**5*y3**2 \
      + force[70]*y1**5*y2**1*y3**1 \
      + force[70]*y1**1*y2**5*y3**1 \
      + force[71]*y1**5*y2**2*y3**0 \
      + force[71]*y1**2*y2**5*y3**0 \
      + force[72]*y1**6*y2**0*y3**1 \
      + force[72]*y1**0*y2**6*y3**1 \
      + force[73]*y1**6*y2**1*y3**0 \
      + force[73]*y1**1*y2**6*y3**0 \
      + force[74]*y1**7*y2**0*y3**0 \
      + force[74]*y1**0*y2**7*y3**0

    v8 = force[75]*y1**0*y2**0*y3**8 \
      + force[76]*y1**1*y2**0*y3**7 \
      + force[76]*y1**0*y2**1*y3**7 \
      + force[77]*y1**1*y2**1*y3**6 \
      + force[78]*y1**2*y2**0*y3**6 \
      + force[78]*y1**0*y2**2*y3**6 \
      + force[79]*y1**2*y2**1*y3**5 \
      + force[79]*y1**1*y2**2*y3**5 \
      + force[80]*y1**2*y2**2*y3**4 \
      + force[81]*y1**3*y2**0*y3**5 \
      + force[81]*y1**0*y2**3*y3**5 \
      + force[82]*y1**3*y2**1*y3**4 \
      + force[82]*y1**1*y2**3*y3**4 \
      + force[83]*y1**3*y2**2*y3**3 \
      + force[83]*y1**2*y2**3*y3**3 \
      + force[84]*y1**3*y2**3*y3**2 \
      + force[85]*y1**4*y2**0*y3**4 \
      + force[85]*y1**0*y2**4*y3**4 \
      + force[86]*y1**4*y2**1*y3**3 \
      + force[86]*y1**1*y2**4*y3**3 \
      + force[87]*y1**4*y2**2*y3**2 \
      + force[87]*y1**2*y2**4*y3**2 \
      + force[88]*y1**4*y2**3*y3**1 \
      + force[88]*y1**3*y2**4*y3**1 \
      + force[89]*y1**4*y2**4*y3**0 \
      + force[90]*y1**5*y2**0*y3**3 \
      + force[90]*y1**0*y2**5*y3**3 \
      + force[91]*y1**5*y2**1*y3**2 \
      + force[91]*y1**1*y2**5*y3**2 \
      + force[92]*y1**5*y2**2*y3**1 \
      + force[92]*y1**2*y2**5*y3**1 \
      + force[93]*y1**5*y2**3*y3**0 \
      + force[93]*y1**3*y2**5*y3**0 \
      + force[94]*y1**6*y2**0*y3**2 \
      + force[94]*y1**0*y2**6*y3**2 \
      + force[95]*y1**6*y2**1*y3**1 \
      + force[95]*y1**1*y2**6*y3**1 \
      + force[96]*y1**6*y2**2*y3**0 \
      + force[96]*y1**2*y2**6*y3**0 \
      + force[97]*y1**7*y2**0*y3**1 \
      + force[97]*y1**0*y2**7*y3**1 \
      + force[98]*y1**7*y2**1*y3**0 \
      + force[98]*y1**1*y2**7*y3**0 \
      + force[99]*y1**8*y2**0*y3**0 \
      + force[99]*y1**0*y2**8*y3**0

    return v0+v1+v2+v3+v4+v5+v6+v7+v8+vhh


class Tyuterev(PES):
    """Tyuterev et al. (2013) analytic potential energy surface for H₂S.

    Polynomial expansion in Morse–cosine internal coordinates fitted to
    high-level ab initio (CCSD(T)/aug-cc-pV5Z) data; reproduces
    experimental vibrational levels up to 13 000 cm⁻¹ with rms error
    below 1 cm⁻¹.

    Coordinates ``q = (r₁, r₂, α)`` — canonical Å/rad convention:

    * *r₁*, *r₂* — S–H bond lengths **[Å]**
    * *α*        — H–S–H bond angle **[rad]**

    Parameters
    ----------
    coord_system : XYZCoords
        XYZ coordinate system for the H₂S molecule.  Must be an
        :class:`~pyhami.molecules.h2s.coords.XYZCoords` instance
        (typically built with S, H, H masses).

    Notes
    -----
    The expansion uses Morse bond coordinates
    ``yᵢ = 1 − exp(−a(rᵢ − rₑ))`` and cosine angular displacement
    ``y₃ = cos α − cos αₑ``, with an additional Hulburt–Hirschfelder
    H–H repulsion term.  All 99 force constants are stored in
    :data:`params`; the 8th-order polynomial contains 95 symmetry-unique
    terms (C₂ᵥ symmetry enforces ``f(r₁, r₂) = f(r₂, r₁)``).

    References
    ----------
    .. [1] Tyuterev, V.G., Kochanov, R.V., Tashkun, S.A., Holka, F.,
           Szalay, P.G.
           "New analytical model for the h2s potential energy surface
           and accurate ab initio vibrational predictions up to 13000 cm⁻¹."
           *J. Chem. Phys.*, **139**, 014303 (2013).
           https://doi.org/10.1063/1.4811729

    Examples
    --------
    ::

        from pyhami.masses import molecular_masses, Atom
        from pyhami.molecules.h2s.coords import XYZCoords
        from pyhami.molecules.h2s.pes import Tyuterev
        import jax, jax.numpy as jnp

        coords = XYZCoords(molecular_masses([Atom.S, Atom.H, Atom.H]))
        pes = Tyuterev(coords)
        q = jnp.array([1.3359007, 1.3359007, jnp.deg2rad(92.265883)])
        pes(q)                              # energy at equilibrium [cm⁻¹]
        jax.grad(pes)(q)                    # gradient (~0 at minimum)
        jax.vmap(pes)(q[None].repeat(4, axis=0))    # batch evaluation
    """

    _coord_system_type = XYZCoords

    def __init__(self, coord_system: XYZCoords) -> None:
        super().__init__(coord_system)

    def __call__(self, q: jax.Array) -> jax.Array:
        """Return potential energy in cm⁻¹.

        Parameters
        ----------
        q : jax.Array, shape (3,)
            ``(r₁ [Å], r₂ [Å], alpha [rad])`` — S–H bond lengths and
            H–S–H bond angle.

        Returns
        -------
        jax.Array
            Scalar potential energy in cm⁻¹.
        """
        # poten() already uses Å and radians — no unit conversion needed.
        # Pure JAX: traced through Python, differentiable on any XLA device.
        q = jnp.asarray(q, dtype=jnp.float64)
        return poten(q)
