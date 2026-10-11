"""Z-matrix coordinates and CoordinateChange — H₂S example.

The Tyuterev PES of H₂S is fitted in valence coordinates

    q_val = (r(S-H1), r(S-H2), a(H1-S-H2))

Here the molecule is instead described by a Z-matrix with a different
connectivity — H2 is attached to H1 rather than to S:

    q_z   = (r(S-H1), r(H1-H2), a(H2-H1-S))

``CoordinateChange`` maps between the two through the Cartesian geometry, so
the PES (and the KEO) can be used directly in the new coordinates.

Check: harmonic frequencies from Wilson's GF method,

    ω_k = sqrt( eig(G F) ),   G = vibrational G-matrix, F = Hessian of the PES,

both at the equilibrium geometry.  They do not depend on the choice of
coordinates, so the two coordinate sets must give the same numbers.

Usage
-----
    cd /path/to/repo && python examples/h2s_zmatrix_coordinates.py
"""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
from scipy import optimize

jax.config.update("jax_enable_x64", True)

from pyhami.masses import molecular_masses, Atom
from pyhami.molecules.h2s.coords import XYZCoords
from pyhami.molecules.h2s.pes import Tyuterev
from pyhami.core.keo import KEO
from pyhami.core.coords import TransformedCoordinateSystem, CoordinateChange
from pyhami.core.zmatrix import ZMatrixCoords


def harmonic_frequencies(keo: KEO, pes, q_eq: jax.Array) -> np.ndarray:
    """Harmonic frequencies (cm⁻¹) from the GF method at q_eq."""
    nq = q_eq.shape[0]
    G  = keo.Gmat(q_eq)[:nq, :nq]        # cm⁻¹ Å² (or cm⁻¹ for angles)
    F  = jax.hessian(pes)(q_eq)          # cm⁻¹ / Å²
    return np.sort(np.sqrt(np.linalg.eigvals(G @ F).real))


if __name__ == "__main__":
    # ── Valence coordinates: the coordinates of the PES ───────────────────────
    masses  = molecular_masses([Atom.S, Atom.H, Atom.H])
    valence = XYZCoords(masses)
    pes_val = Tyuterev(valence)
    keo_val = KEO(valence)

    q_eq_val = jnp.array(optimize.minimize(
        lambda q: float(pes_val(jnp.array(q))),
        x0=[1.34, 1.34, 1.6],
        jac=lambda q: np.array(jax.grad(pes_val)(jnp.array(q))),
    ).x)

    # ── Z-matrix with a different connectivity ────────────────────────────────
    # Atoms in the order [S, H1, H2]; each row lists earlier reference atoms.
    zmat = ZMatrixCoords(masses, [
        (),          # S   at the origin
        (0,),        # H1  bonded to S                   → r(S-H1)
        (1, 0),      # H2  bonded to H1, angle with S    → r(H1-H2), a(H2-H1-S)
    ])
    print("Z-matrix coordinates:", zmat.coordinate_names)

    # ── Use the PES and KEO in the Z-matrix coordinates ───────────────────────
    change = CoordinateChange(valence, zmat)            # q_val ↔ q_z via Cartesians
    coords = TransformedCoordinateSystem(valence, change)

    pes_z = Tyuterev(coords)      # takes q_z, evaluates the PES at q_val(q_z)
    keo_z = KEO(coords)           # same as KEO(zmat): the KEO in q_z

    q_eq_z = change.forward(q_eq_val)

    # ── Compare ───────────────────────────────────────────────────────────────
    print("\nEquilibrium geometry")
    print(f"  valence  (Å, Å, rad): {np.round(np.asarray(q_eq_val), 6)}")
    print(f"  Z-matrix (Å, Å, rad): {np.round(np.asarray(q_eq_z), 6)}")
    print(f"  V(q_eq): {float(pes_val(q_eq_val)):.6f} cm⁻¹ (valence),"
          f" {float(pes_z(q_eq_z)):.6f} cm⁻¹ (Z-matrix)")

    w_val = harmonic_frequencies(keo_val, pes_val, q_eq_val)
    w_z   = harmonic_frequencies(keo_z,   pes_z,   q_eq_z)

    print("\nHarmonic frequencies (cm⁻¹)")
    print("     valence     Z-matrix")
    for a, b in zip(w_val, w_z):
        print(f"  {a:10.4f}   {b:10.4f}")
