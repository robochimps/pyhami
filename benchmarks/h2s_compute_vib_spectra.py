"""Vibrational energies of H2S in iResNet coordinates (Watson KEO).

Reproduces the normalizing-flow energies E_i of the pyhami paper (Table
'tab:1'), with the masses, basis truncation pmax and quadrature stored in
``data/vib_reference.json``, and compares them with the paper's values.

Basis: Hermite functions in the three flow coordinates, truncated as
2 n_1 + 2 n_2 + n_3 <= pmax.  Quadrature: tensor-product Gauss-Hermite.
KEO: Watson form, T + U with U the pseudo-potential.

Usage (from the repository root)::

    python benchmarks/h2s_compute_vib_spectra.py            # full run, compares 100 states
    python benchmarks/h2s_compute_vib_spectra.py --smoke    # tiny run, checks the script works
    python benchmarks/h2s_compute_vib_spectra.py --help
"""
import time

import jax

import _vib

jax.config.update("jax_enable_x64", True)

from pyhami.coords import xy2
from pyhami.core.coords import TransformedCoordinateSystem
from pyhami.core.keo import KEO
from pyhami.molecules.h2s.coords.iresnet import H2SIResNetTransformation
from pyhami.molecules.h2s.pes import Azzam
from utils import watson_T


def main() -> int:
    s = _vib.load_settings("h2s", _vib.parse_args("h2s"))
    t0 = time.time()

    coords = TransformedCoordinateSystem(xy2.Valence(s["masses"]), H2SIResNetTransformation())
    pes, keo = Azzam(coords), KEO(coords)
    D = 3

    def operators_at(q):
        return keo.Gmat(q)[:D, :D], keo.pseudo(q) + pes(q)

    operators = _vib.batched_operator(operators_at, batch=64)

    quanta = _vib.truncated_quanta(s["basis"]["weights"], s["pmax"])
    nmax = quanta.max(axis=0)
    points, weights = _vib.quadrature(s["quadrature"])
    K = len(quanta)
    _vib.describe(s, K, len(points))

    def matrix_elements(x, W, ops):
        G, VU = ops
        f = [_vib.hermite_functions(x[:, d], nmax[d]) for d in range(D)]
        psi, dpsi = _vib.product_basis([a for a, _ in f], [b for _, b in f], quanta)
        return watson_T(dpsi, G, W) + (psi * (W * VU)[:, None]).T @ psi

    chunk = s["chunk"] or _vib.default_chunk(K, D)
    H = _vib.assemble(points, weights, chunk, operators, matrix_elements, K)
    evals = _vib.lowest_eigenvalues(H, s["nstates"])
    return _vib.report(s, evals, time.time() - t0)


if __name__ == "__main__":
    raise SystemExit(main())
