"""Vibrational energies of HCN/HNC in iResNet coordinates (Podolsky KEO).

Reproduces the normalizing-flow energies E_i of the pyhami paper (Table
'tab:1'), with the masses, basis truncation pmax and quadrature stored in
``data/vib_reference.json``, and compares them with the paper's values.

Coordinates: Jacobi (r_CN, R, gamma), masses ordered [H, C, N], mapped by the
iResNet to flow coordinates (q~_1, q~_2, q~_3).

Basis: Hermite functions in q~_1 and q~_2, and Legendre functions in q~_3 on
[-c, c], where c is the flow's output scale ``xmax`` for the angle; truncated
as 2 n_1 + 2 n_2 + l <= pmax.  Quadrature: Gauss-Hermite x Gauss-Hermite x
Gauss-Legendre (mapped to [-c, c]).

KEO: Podolsky form with A = 1/4 grad ln det g_vib, where g_vib is the 3x3
vibrational block of the metric tensor in flow coordinates; no pseudo-potential.

Usage (from the repository root)::

    python benchmarks/hcn_compute_vib_spectra.py            # full run, compares 100 states
    python benchmarks/hcn_compute_vib_spectra.py --smoke    # tiny run, checks the script works
"""
import time

import jax
import jax.numpy as jnp

import _vib

jax.config.update("jax_enable_x64", True)

from pyhami.coords import xyz
from pyhami.core.coords import TransformedCoordinateSystem
from pyhami.core.keo import KEO
from pyhami.molecules.hcn.coords import HCNIResNetTransformation
from pyhami.molecules.hcn.pes import VanMourik
from utils import podolsky_T_full


def main() -> int:
    s = _vib.load_settings("hcn", _vib.parse_args("hcn"))
    t0 = time.time()

    transf = HCNIResNetTransformation()
    coords = TransformedCoordinateSystem(xyz.Jacobi(s["masses"]), transf)
    pes, keo = VanMourik(coords), KEO(coords)
    D = 3
    c = float(transf._static.model.xmax[2])   # half-width of the Legendre interval

    def det_gvib(q):
        return jnp.linalg.det(keo._gmat(q)[:D, :D])

    def operators_at(q):
        A = 0.25 * jax.grad(det_gvib)(q) / det_gvib(q)
        return keo.Gmat(q)[:D, :D], A, pes(q)

    operators = _vib.batched_operator(operators_at, batch=64)

    quanta = _vib.truncated_quanta(s["basis"]["weights"], s["pmax"])
    nmax = quanta.max(axis=0)
    points, weights = _vib.quadrature(s["quadrature"])
    points[:, 2] *= c                      # Gauss-Legendre [-1, 1] -> [-c, c]
    weights = weights * c
    K = len(quanta)
    _vib.describe(s, K, len(points))

    def matrix_elements(x, W, ops):
        G, A, V = ops
        f = [_vib.hermite_functions(x[:, 0], nmax[0]),
             _vib.hermite_functions(x[:, 1], nmax[1]),
             _vib.legendre_functions(x[:, 2], nmax[2], c)]
        psi, dpsi = _vib.product_basis([a for a, _ in f], [b for _, b in f], quanta)
        return podolsky_T_full(psi, dpsi, G, A, W) + (psi * (W * V)[:, None]).T @ psi

    chunk = s["chunk"] or _vib.default_chunk(K, D)
    H = _vib.assemble(points, weights, chunk, operators, matrix_elements, K)
    evals = _vib.lowest_eigenvalues(H, s["nstates"])
    return _vib.report(s, evals, time.time() - t0)


if __name__ == "__main__":
    raise SystemExit(main())
