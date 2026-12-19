"""Shared machinery for the vibrational-spectrum benchmark scripts.

Each ``<molecule>_compute_vib_spectra.py`` script defines the physics (coordinates,
transformation, PES, KEO form, basis functions) and uses this module for the
parts that are the same for every molecule:

* reading the settings and the target energies from ``data/vib_reference.json``,
* the command-line interface (``--smoke``, ``--pmax``, ``--nstates``, ...),
* 1-D basis functions and quadrature rules,
* building the Hamiltonian matrix by accumulating over chunks of grid points,
* comparing the computed energies with the target energies.

Matrix assembly
---------------
All matrix elements are sums over quadrature points,

    H_kl = sum_j W_j h_kl(x_j),

where ``x_j`` is a quadrature point, ``W_j`` its weight for the flat (Lebesgue)
measure, and ``h_kl(x_j)`` the integrand for basis functions ``k`` and ``l``.
The sum is accumulated over chunks of ``chunk`` points, so peak memory is
O(chunk * K * D + K**2) rather than O(N * K * D), with N the number of
quadrature points, K the number of basis functions and D the number of
vibrational coordinates.  This also works for sparse (non-tensor-product)
grids such as the Tasmanian grid used for H2CO.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
REPO_DIR = BENCH_DIR.parent
REFERENCE_FILE = BENCH_DIR / "data" / "vib_reference.json"
RESULTS_DIR = BENCH_DIR / "results"

# ``utils`` (keo_assembly) lives at the repository root, outside the package.
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))


# ─────────────────────────────────────────────────────────────────────────────
# Settings and command line
# ─────────────────────────────────────────────────────────────────────────────

def parse_args(molecule: str) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=f"Vibrational energies of {molecule.upper()} in iResNet "
                    f"coordinates, compared with {REFERENCE_FILE.name}.")
    p.add_argument("--smoke", action="store_true",
                   help="Tiny basis and grid from the 'smoke' entry of the reference "
                        "file. Checks that the script runs; energies are not compared.")
    p.add_argument("--pmax", type=int, default=None,
                   help="Override the basis truncation sum_d w_d n_d <= pmax.")
    p.add_argument("--nstates", type=int, default=100,
                   help="Number of lowest states to compare (default 100).")
    p.add_argument("--tol", type=float, default=None,
                   help="Tolerance in cm^-1 (default: 'tolerance' in the reference file).")
    p.add_argument("--chunk", type=int, default=None,
                   help="Quadrature points per assembly chunk (default: from a ~2 GB budget).")
    p.add_argument("--out", type=Path, default=None,
                   help="Results file (default: results/<molecule>.json; none in --smoke mode).")
    return p.parse_args()


def load_settings(molecule: str, args: argparse.Namespace) -> dict:
    """Settings for ``molecule``, with the smoke and command-line overrides applied.

    Returns a dict with the molecule entry of the reference file plus
    ``masses`` (array in the order of ``atoms``), ``tolerance`` and ``smoke``.
    """
    ref = json.loads(REFERENCE_FILE.read_text())
    mol = dict(ref["molecules"][molecule])
    mol["name"] = molecule
    mol["masses"] = np.array([ref["masses"][a] for a in mol["atoms"]], dtype=float)
    mol["tolerance"] = args.tol if args.tol is not None else float(ref["tolerance"])
    mol["is_smoke"] = bool(args.smoke)
    if args.smoke:
        mol["pmax"] = mol["smoke"]["pmax"]
        mol["quadrature"] = mol["smoke"]["quadrature"]
    if args.pmax is not None:
        mol["pmax"] = args.pmax
    mol["nstates"] = args.nstates
    mol["chunk"] = args.chunk
    mol["out"] = args.out if args.out is not None else (
        None if args.smoke else RESULTS_DIR / f"{molecule}.json")
    return mol


# ─────────────────────────────────────────────────────────────────────────────
# Basis
# ─────────────────────────────────────────────────────────────────────────────

def truncated_quanta(weights: Sequence[int], pmax: int) -> np.ndarray:
    """Multi-indices n = (n_1, ..., n_D) with sum_d w_d n_d <= pmax, shape (K, D)."""
    weights = np.asarray(weights, dtype=int)
    q = np.zeros((1, 0), dtype=int)
    for w in weights:
        n = np.arange(pmax // w + 1)
        q = np.concatenate(
            [np.repeat(q, len(n), axis=0), np.tile(n, len(q))[:, None]], axis=1)
    return q[(q @ weights) <= pmax]


def hermite_functions(x: np.ndarray, nmax: int) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal Hermite functions phi_n(x) = H_n(x) exp(-x^2/2) / sqrt(2^n n! sqrt(pi)).

    Evaluated with the normalised three-term recurrence, which stays accurate
    at high order (n ~ 60) where summing the unnormalised polynomial does not.

    Returns ``phi`` and ``dphi = d phi / dx``, each of shape (nmax + 1, len(x)).
    """
    x = np.asarray(x, dtype=float)
    phi = np.empty((nmax + 1, x.size))
    phi[0] = np.pi ** -0.25 * np.exp(-0.5 * x ** 2)
    if nmax >= 1:
        phi[1] = np.sqrt(2.0) * x * phi[0]
    for n in range(1, nmax):
        phi[n + 1] = np.sqrt(2.0 / (n + 1)) * x * phi[n] - np.sqrt(n / (n + 1)) * phi[n - 1]
    dphi = -x * phi
    n = np.arange(1, nmax + 1)[:, None]
    dphi[1:] += np.sqrt(2.0 * n) * phi[:-1]
    return phi, dphi


def legendre_functions(q: np.ndarray, lmax: int, half_width: float
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal Legendre functions on [-c, c], with c = ``half_width``.

    chi_l(q) = sqrt((2l + 1) / (2c)) P_l(q / c), so that the integral of
    chi_l chi_m over [-c, c] is delta_lm.  Returns ``chi`` and ``d chi / dq``,
    each of shape (lmax + 1, len(q)).
    """
    u = np.asarray(q, dtype=float) / half_width
    P = np.empty((lmax + 1, u.size))
    dP = np.zeros_like(P)
    P[0] = 1.0
    if lmax >= 1:
        P[1] = u
        dP[1] = 1.0
    for l in range(1, lmax):
        P[l + 1] = ((2 * l + 1) * u * P[l] - l * P[l - 1]) / (l + 1)
        dP[l + 1] = dP[l - 1] + (2 * l + 1) * P[l]
    norm = np.sqrt((2 * np.arange(lmax + 1) + 1) / (2.0 * half_width))[:, None]
    return norm * P, norm * dP / half_width


def product_basis(phi1d: Sequence[np.ndarray], dphi1d: Sequence[np.ndarray],
                  quanta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Product basis Phi_k(x) = prod_d phi^d_{n_kd}(x_d) and its gradient.

    ``phi1d[d]`` and ``dphi1d[d]`` have shape (nmax_d + 1, C) for C points.
    Returns ``psi`` of shape (C, K) and ``dpsi`` of shape (C, K, D).
    """
    D = len(phi1d)
    f = [phi1d[d][quanta[:, d]].T for d in range(D)]       # each (C, K)
    df = [dphi1d[d][quanta[:, d]].T for d in range(D)]
    psi = np.prod(f, axis=0)
    dpsi = np.empty(psi.shape + (D,))
    for d in range(D):
        g = df[d].copy()
        for e in range(D):
            if e != d:
                g *= f[e]
        dpsi[:, :, d] = g
    return psi, dpsi


# ─────────────────────────────────────────────────────────────────────────────
# Quadrature
# ─────────────────────────────────────────────────────────────────────────────

def _rule_1d(rule: str, n: int) -> tuple[np.ndarray, np.ndarray]:
    """1-D rule with weights for the flat measure dx."""
    if rule == "gauss-hermite":
        x, w = np.polynomial.hermite.hermgauss(n)
        return x, w * np.exp(x ** 2)
    if rule == "gauss-legendre":          # on [-1, 1]; scripts rescale
        return np.polynomial.legendre.leggauss(n)
    raise ValueError(f"unknown quadrature rule {rule!r}")


def quadrature(spec: dict) -> tuple[np.ndarray, np.ndarray]:
    """Points (N, D) and flat-measure weights (N,) for a quadrature spec.

    ``{"type": "tensor", "rules": [...], "points": [...]}`` gives the tensor
    product of 1-D rules.  ``{"type": "tasmanian", ...}`` gives the anisotropic
    sparse Gauss-Hermite grid of Tasmanian's ``makeGlobalGrid``, as used to
    produce the H2CO energies.
    """
    if spec["type"] == "tensor":
        rules = [_rule_1d(r, n) for r, n in zip(spec["rules"], spec["points"])]
        x = np.stack(np.meshgrid(*[r[0] for r in rules], indexing="ij"), -1)
        w = np.prod(np.stack(np.meshgrid(*[r[1] for r in rules], indexing="ij"), -1), -1)
        return x.reshape(-1, len(rules)), w.ravel()
    if spec["type"] == "tasmanian":
        try:
            import Tasmanian
        except ImportError as exc:
            raise SystemExit("This quadrature needs Tasmanian: pip install Tasmanian") from exc
        aniso = list(spec["anisotropy"])
        grid = Tasmanian.TasmanianSparseGrid()
        grid.makeGlobalGrid(len(aniso), 0, int(spec["level"]), spec["depth_type"],
                            spec["rule"], aniso)
        x = grid.getPoints()
        w = grid.getQuadratureWeights() / np.prod(np.exp(-x ** 2), axis=-1)
        return x, w
    raise ValueError(f"unknown quadrature type {spec['type']!r}")


# ─────────────────────────────────────────────────────────────────────────────
# Assembly
# ─────────────────────────────────────────────────────────────────────────────

def batched_operator(fn: Callable, batch: int) -> Callable:
    """Jitted map of ``fn`` (one point -> pytree) over an array of points.

    ``lax.map(..., batch_size=batch)`` vectorises ``batch`` points at a time
    inside a loop, which avoids the XLA compile-time blow-up seen for
    ``jit(vmap(keo.pseudo))`` over large batches.
    """
    import jax
    return jax.jit(lambda x: jax.lax.map(fn, x, batch_size=batch))


def default_chunk(K: int, D: int, budget_bytes: float = 2e9) -> int:
    """Chunk size so that psi, dpsi and the weighted copies fit in ``budget_bytes``."""
    return int(np.clip(budget_bytes / (8.0 * K * (2 * D + 2)), 64, 8192))


def assemble(points: np.ndarray, weights: np.ndarray, chunk: int,
             operators: Callable, matrix_elements: Callable, K: int) -> np.ndarray:
    """Accumulate the (K, K) Hamiltonian over chunks of quadrature points.

    ``operators(x)`` evaluates the operator values at a chunk ``x`` of shape
    (chunk, D) and returns a tuple of arrays.  ``matrix_elements(x, W, ops)``
    returns the chunk's (K, K) contribution.  The last chunk is padded with
    copies of a point that carry zero weight, so every call has the same
    shape and is compiled once.
    """
    N = len(points)
    H = np.zeros((K, K))
    nchunks = math.ceil(N / chunk)
    t0 = time.time()
    report_every = max(1, nchunks // 20)
    for i in range(nchunks):
        x = points[i * chunk:(i + 1) * chunk]
        W = weights[i * chunk:(i + 1) * chunk]
        n = len(x)
        if n < chunk:
            x = np.concatenate([x, np.repeat(x[:1], chunk - n, axis=0)])
            W = np.concatenate([W, np.zeros(chunk - n)])
        ops = tuple(np.asarray(o) for o in operators(x))
        H += matrix_elements(x, W, ops)
        if (i + 1) % report_every == 0 or i + 1 == nchunks:
            el = time.time() - t0
            print(f"  chunk {i + 1}/{nchunks}   {el:8.1f} s elapsed, "
                  f"~{el / (i + 1) * (nchunks - i - 1):8.1f} s left", flush=True)
    return 0.5 * (H + H.T)


def lowest_eigenvalues(H: np.ndarray, n: int) -> np.ndarray:
    n = min(n, len(H))
    try:
        from scipy.linalg import eigh
        return eigh(H, eigvals_only=True, subset_by_index=[0, n - 1])
    except ImportError:
        return np.linalg.eigvalsh(H)[:n]


# ─────────────────────────────────────────────────────────────────────────────
# Comparison
# ─────────────────────────────────────────────────────────────────────────────

def describe(s: dict, K: int, N: int) -> None:
    q = s["quadrature"]
    grid = (f"tensor {q['points']}" if q["type"] == "tensor"
            else f"Tasmanian {q['rule']} level {q['level']} ({q['depth_type']})")
    print(f"{s['name'].upper()}{'  [smoke]' if s['is_smoke'] else ''}: "
          f"pmax={s['pmax']}, weights={s['basis']['weights']}, K={K} basis functions, "
          f"grid {grid}, N={N} points, KEO={s['keo']}", flush=True)


def report(s: dict, evals: np.ndarray, elapsed: float) -> int:
    """Print the comparison, write the results file, return the exit code."""
    if not np.all(np.isfinite(evals)):
        print("FAILED: non-finite eigenvalues")
        return 1
    E = evals - evals[0]
    print(f"Zero-point energy: {evals[0]:.4f} cm^-1")
    result = {
        "molecule": s["name"], "smoke": s["is_smoke"], "pmax": s["pmax"],
        "quadrature": s["quadrature"], "masses": dict(zip(s["atoms"], s["masses"].tolist())),
        "zero_point_energy": float(evals[0]), "energies": E.tolist(),
        "elapsed_seconds": elapsed,
    }
    code = 0
    if s["is_smoke"]:
        print("Lowest levels (cm^-1):", np.array2string(E[:10], precision=2))
        print("SMOKE OK: finite energies (not compared)")
    else:
        target = np.asarray(s["energies"])
        n = min(s["nstates"], len(target), len(E))
        dev = E[:n] - target[:n]
        bad = np.abs(dev) > s["tolerance"]
        print(f"{'i':>4} {'computed':>12} {'paper':>12} {'diff':>8}")
        for i in range(n):
            print(f"{i + 1:4d} {E[i]:12.2f} {target[i]:12.2f} {dev[i]:8.3f}"
                  f"{'  <--' if bad[i] else ''}")
        imax = int(np.argmax(np.abs(dev)))
        print(f"max |diff| = {abs(dev[imax]):.4f} cm^-1 at state {imax + 1}; "
              f"{int(bad.sum())}/{n} states outside tolerance {s['tolerance']} cm^-1")
        result.update(nstates=n, tolerance=s["tolerance"], max_abs_diff=float(abs(dev[imax])),
                      n_outside_tolerance=int(bad.sum()), passed=not bad.any())
        print("PASSED" if not bad.any() else "FAILED")
        code = 0 if not bad.any() else 1
    if s["out"] is not None:
        out = Path(s["out"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n")
        print(f"results written to {out}")
    return code
