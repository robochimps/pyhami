#!/usr/bin/env python3
"""
Benchmark: Python/JAX  vs  Fortran/FFI (XLA FFI bridge)

Measures wall time and peak heap memory for energy and gradient evaluation
as a function of N (number of grid points).

Run from the repo root:
    PYTHONPATH=. python tests/benchmark.py

Both implementations share the identical calling convention:

    coords = XYZCoords(molecular_masses([Atom.S, Atom.H, Atom.H]))
    pes = Tyuterev(coords)           # or TyuterevFortran(coords)
    batch_e = jax.jit(jax.vmap(pes))(coords)   # (N, 3) → (N,)
    batch_g = jax.jit(jax.vmap(jax.grad(pes)))(coords)

Python/JAX   — XLA traces native ops and emits SIMD-vectorised code.
Fortran/FFI  — jax.vmap with broadcast_all routes (N, 3) to poten_batch
               in a single XLA dispatch; Enzyme gradient via custom_vjp.
"""

import csv
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

try:
    import psutil
    _PROC = psutil.Process()
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False
    print("psutil not installed — RSS tracking disabled  (pip install psutil)\n")

# ── PES instances ─────────────────────────────────────────────────────────────

try:
    from pyhami.masses import molecular_masses, Atom
    from pyhami.molecules.h2s.coords import XYZCoords
    from pyhami.molecules.h2s.pes import Tyuterev, TyuterevFortran
except ModuleNotFoundError:
    sys.exit(
        "ERROR: cannot import pyhami — run with PYTHONPATH=.\n"
        "    PYTHONPATH=. python tests/benchmark.py"
    )

_coords      = XYZCoords(molecular_masses([Atom.S, Atom.H, Atom.H]))
_pes_jax     = Tyuterev(_coords)
_pes_fortran = TyuterevFortran(_coords)

# Identical interface for both — jax.vmap dispatches to the native batch
# loop for TyuterevFortran via vmap_method="broadcast_all"
py_jax_energy_fn = jax.jit(jax.vmap(_pes_jax))
py_jax_grad_fn   = jax.jit(jax.vmap(jax.grad(_pes_jax)))

ffi_energy_fn    = jax.jit(jax.vmap(_pes_fortran))
ffi_grad_fn      = jax.jit(jax.vmap(jax.grad(_pes_fortran)))

# ── Grid generator ────────────────────────────────────────────────────────────

_XREF = np.array([1.3358387, 1.3358387, 92.2705139 * np.pi / 180])
_A    = np.array([0.09456401, 0.09456401, 0.15006231])


def make_grid(N: int, seed: int = 42) -> np.ndarray:
    """Random displacements around equilibrium geometry.  Returns (N, 3)."""
    rng = np.random.default_rng(seed)
    return (_XREF + rng.normal(scale=_A * 0.5, size=(N, 3))).astype(np.float64)


# ── Benchmark helpers ─────────────────────────────────────────────────────────

def _block_ready(x):
    try:
        jax.block_until_ready(x)
    except Exception:
        pass
    return x


def time_fn(fn, arr, n_repeat: int, n_warmup: int = 3):
    """Returns (mean_ms, std_ms) over n_repeat timed calls."""
    for _ in range(n_warmup):
        _block_ready(fn(arr))
    times = []
    for _ in range(n_repeat):
        t0 = time.perf_counter()
        _block_ready(fn(arr))
        times.append(time.perf_counter() - t0)
    arr_ms = np.array(times) * 1e3
    return float(arr_ms.mean()), float(arr_ms.std())


def peak_heap_mb(fn, arr) -> float:
    tracemalloc.start()
    _block_ready(fn(arr))
    _, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak_b / 1024 ** 2


def rss_delta_mb(fn, arr) -> float:
    if not HAS_PSUTIL:
        return float("nan")
    before = _PROC.memory_info().rss
    _block_ready(fn(arr))
    return (_PROC.memory_info().rss - before) / 1024 ** 2


# ── Printing ──────────────────────────────────────────────────────────────────

_COL = 26


def _header(names):
    return f"{'N':>8}" + "".join(f"  {n:^{_COL}}" for n in names)


def _divider(names):
    return "─" * (8 + (2 + _COL) * len(names))


def print_timing_table(label: str, results: dict):
    names = list(results.keys())
    print(f"\n{'═'*60}")
    print(f"  {label.upper()} — wall time (ms)")
    print(f"{'═'*60}")
    print(_header([f"{n}  ms ± std" for n in names]))
    print(_divider(names))

    by_N = {}
    for name, rows in results.items():
        for N, mean_ms, std_ms, heap_mb, rss_mb in rows:
            by_N.setdefault(N, {})[name] = (mean_ms, std_ms, heap_mb, rss_mb)

    for N in sorted(by_N):
        row = f"{N:>8}"
        vals = by_N[N]
        for name in names:
            if name in vals:
                m, s, _, _ = vals[name]
                row += f"  {m:>10.3f} ± {s:>6.3f}  "
            else:
                row += f"  {'—':^{_COL}}"
        if len(names) == 2 and all(n in vals for n in names):
            t0 = vals[names[0]][0]
            t1 = vals[names[1]][0]
            row += f"  ratio JAX/FFI: {t0/t1:.2f}x"
        print(row)

    print(f"\n{'═'*60}")
    print(f"  {label.upper()} — peak heap (MB)")
    print(f"{'═'*60}")
    print(_header(names))
    print(_divider(names))
    for N in sorted(by_N):
        row = f"{N:>8}"
        for name in names:
            heap = by_N[N][name][2] if name in by_N[N] else float("nan")
            row += f"  {heap:^{_COL}.3f}"
        print(row)


def save_csv(path: Path, results_energy: dict, results_grad: dict):
    rows = []
    for name, data in results_energy.items():
        for N, mean_ms, std_ms, heap_mb, rss_mb in data:
            rows.append(dict(impl=name, op="energy", N=N,
                             mean_ms=mean_ms, std_ms=std_ms,
                             heap_mb=heap_mb, rss_mb=rss_mb))
    for name, data in results_grad.items():
        for N, mean_ms, std_ms, heap_mb, rss_mb in data:
            rows.append(dict(impl=name, op="gradient", N=N,
                             mean_ms=mean_ms, std_ms=std_ms,
                             heap_mb=heap_mb, rss_mb=rss_mb))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nResults saved → {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

N_VALUES = [100, 500, 1000, 5000, 10000, 50000, 100000]

IMPLS = {
    "Python/JAX":  {"energy": py_jax_energy_fn, "gradient": py_jax_grad_fn},
    "Fortran/FFI": {"energy": ffi_energy_fn,     "gradient": ffi_grad_fn},
}


def n_repeat_for(N: int) -> int:
    if N <= 1_000:  return 20
    if N <= 10_000: return 10
    return 5


if __name__ == "__main__":
    print(f"JAX version  : {jax.__version__}")
    print(f"JAX devices  : {jax.devices()}")
    print(f"Tyuterev     : {_pes_jax.__class__.__name__}")
    print(f"TyuterevFFI  : {_pes_fortran.__class__.__name__}")
    print()

    results_energy: dict = {name: [] for name in IMPLS}
    results_grad:   dict = {name: [] for name in IMPLS}

    for N in N_VALUES:
        grid_jnp = jnp.array(make_grid(N))
        nr = n_repeat_for(N)

        print(f"N = {N:>7}  (repeats={nr})")

        for impl_name, fns in IMPLS.items():
            mean_ms, std_ms = time_fn(fns["energy"], grid_jnp, n_repeat=nr)
            heap_mb = peak_heap_mb(fns["energy"], grid_jnp)
            rss_mb  = rss_delta_mb(fns["energy"], grid_jnp)
            results_energy[impl_name].append((N, mean_ms, std_ms, heap_mb, rss_mb))
            print(f"  {impl_name:<22}  energy   {mean_ms:8.3f} ms  heap {heap_mb:.3f} MB")

            mean_ms, std_ms = time_fn(fns["gradient"], grid_jnp, n_repeat=nr)
            heap_mb = peak_heap_mb(fns["gradient"], grid_jnp)
            rss_mb  = rss_delta_mb(fns["gradient"], grid_jnp)
            results_grad[impl_name].append((N, mean_ms, std_ms, heap_mb, rss_mb))
            print(f"  {impl_name:<22}  gradient {mean_ms:8.3f} ms  heap {heap_mb:.3f} MB")

    print_timing_table("Energy evaluation", results_energy)
    print_timing_table("Gradient evaluation", results_grad)
    save_csv(Path("tests") / "benchmark_results.csv", results_energy, results_grad)
