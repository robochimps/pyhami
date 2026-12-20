"""
Computes physics-motivated linear parameters for H2CO.

The shift b is the equilibrium geometry of the AlRefaie PES.  The scale a_k is
the width of the harmonic-oscillator ground state along coordinate k,

    a_k = (G_kk / (2 F_kk))^(1/4),

where G is the vibrational G-matrix and F the Hessian of the PES, both at the
equilibrium geometry.  These are the parameters of H2COLinearTransformation.

Usage
-----
    cd /path/to/repo && python examples/h2co_compute_lin_params.py
"""
import jax, jax.numpy as jnp
import numpy as np
from scipy import optimize

jax.config.update("jax_enable_x64", True)

from pyhami.masses import molecular_masses, Atom
from pyhami.coords import zxy2
from pyhami.core.keo import KEO
from pyhami.molecules.h2co.pes import AlRefaie

if __name__ == "__main__":
    masses = molecular_masses([Atom.C, Atom.O, Atom.H, Atom.H])
    coords = zxy2.Valence(masses)     # (rCO, rCH1, rCH2, aOCH1, aOCH2, tau)
    keo    = KEO(coords)
    pes    = AlRefaie(coords)

    # equilibrium geometry
    pes_jit, grad_jit = jax.jit(pes), jax.jit(jax.grad(pes))
    vmin = optimize.minimize(
        lambda q: float(pes_jit(jnp.array(q))),
        x0=[1.21, 1.10, 1.10, 2.12, 2.12, np.pi - 0.01],
        jac=lambda q: np.asarray(grad_jit(jnp.array(q))),
        method="BFGS",
        options=dict(gtol=1e-9),
    )
    q_eq = jnp.array(vmin.x)
    print("equilibrium coordinates and potential energy:", np.asarray(q_eq), vmin.fun)

    # harmonic-oscillator widths
    F = np.diag(jax.hessian(pes)(q_eq))             # cm⁻¹ / Å² (or / rad²)
    G = np.diag(keo.Gmat(q_eq)[:6, :6])             # cm⁻¹ Å² (or rad²)
    a = (G / (2 * F)) ** 0.25
    b = np.asarray(q_eq)
    print("scaling parameters a:", a)
    print("shift parameters b:  ", b)
