"""Vibrational energies of H2CO in iResNet coordinates (Watson KEO).

Reproduces the normalizing-flow energies E_i of the pyhami paper (Table
'tab:1'), with the masses, basis truncation pmax and quadrature stored in
``data/vib_reference.json``, and compares them with the paper's values.

Coordinates: valence (r_CO, r_CH1, r_CH2, alpha_OCH1, alpha_OCH2, tau), masses
ordered [C, O, H, H], mapped by the iResNet to six flow coordinates.

Basis: Hermite functions in all six flow coordinates, truncated as
2 n_1 + 2 n_2 + 2 n_3 + n_4 + n_5 + n_6 <= pmax.  Quadrature: the anisotropic
sparse Gauss-Hermite grid of Tasmanian (``pip install Tasmanian``), as in the
original calculation.  KEO: Watson form, T + U with U the pseudo-potential.

Cost: at pmax = 16 there are K = 14 223 basis functions and the level-40 grid
has 6.78 million points.  Assembly is about 2 (D + 1) K^2 N ~ 2e16 floating-point
operations, i.e. many hours on a CPU.  Memory stays at a few GB.

Usage (from the repository root)::

    python benchmarks/h2co_compute_vib_spectra.py            # full run, compares 100 states
    python benchmarks/h2co_compute_vib_spectra.py --smoke    # tiny run, checks the script works
"""
import time

import jax

import _vib

jax.config.update("jax_enable_x64", True)

from pyhami.coords import zxy2
from pyhami.core.coords import TransformedCoordinateSystem
from pyhami.core.keo import KEO
from pyhami.molecules.h2co.coords import H2COIResNetTransformation
from pyhami.molecules.h2co.pes import AlRefaie
from utils import watson_T


def main() -> int:
    s = _vib.load_settings("h2co", _vib.parse_args("h2co"))
    t0 = time.time()

    coords = TransformedCoordinateSystem(zxy2.Valence(s["masses"]), H2COIResNetTransformation())
    pes, keo = AlRefaie(coords), KEO(coords)
    D = 6

    def operators_at(q):
        return keo.Gmat(q)[:D, :D], keo.pseudo(q) + pes(q)

    operators = _vib.batched_operator(operators_at, batch=32)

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
