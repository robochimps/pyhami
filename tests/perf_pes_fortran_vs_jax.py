"""Performance study: JAX-native vs Fortran/Enzyme potential energy surfaces.

Covers every molecule for which Pyhami ships both implementations of the
same surface: H2S (Tyuterev), HCN (Harris), NH3 (Polyansky), CH3F (Owens).

For each molecule the script reports

* agreement of energies and gradients between the two backends
  (maximum absolute deviation over a sample of geometries);
* wall time per geometry for the energy and for the gradient, for a batched
  ``jax.jit(jax.vmap(...))`` call (median of repeated calls, compilation
  excluded), together with the compilation time;
* the increase of the peak resident set size caused by compiling and running
  the energy and gradient.

Each (molecule, backend) pair runs in its own process, so the peak memory
belongs to that configuration alone.  The Fortran surfaces need the shared
libraries produced by ``build_all.sh`` for the current platform.

Run::

    python tests/perf_pes_fortran_vs_jax.py
    python tests/perf_pes_fortran_vs_jax.py --molecules h2s nh3 --batch 10000
"""
from __future__ import annotations

import argparse
import json
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

MOLECULES = ("h2s", "hcn", "nh3", "ch3f")
BACKENDS = ("jax", "fortran")


# ── helpers ──────────────────────────────────────────────────────────────────

def peak_rss_mb() -> float:
    """Peak resident set size in MB (10^6 bytes)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB, macOS reports bytes
    nbytes = rss * 1024 if sys.platform.startswith("linux") else rss
    return nbytes / 1e6


def timed(fn, *args, reps: int):
    import jax
    t0 = time.perf_counter()
    out = fn(*args)
    jax.block_until_ready(out)
    compile_s = time.perf_counter() - t0
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn(*args)
        jax.block_until_ready(out)
        ts.append(time.perf_counter() - t0)
    return compile_s, statistics.median(ts), out


def build(molecule: str, backend: str | None = None):
    """Return (surfaces dict, q_equilibrium, spread)."""
    import numpy as np
    from pyhami.masses import molecular_masses, Atom

    if molecule == "h2s":
        from pyhami.molecules.h2s.coords import XYZCoords
        from pyhami.molecules.h2s.pes import Tyuterev as J, TyuterevFortran as F
        c = XYZCoords(molecular_masses([Atom.S, Atom.H, Atom.H]))
        q0, s = [1.3359, 1.3359, 1.6104], [0.05, 0.05, 0.08]
    elif molecule == "hcn":
        from pyhami.molecules.hcn.coords import JacobiCoords
        from pyhami.molecules.hcn.pes import Harris as J, HarrisFortran as F
        c = JacobiCoords(molecular_masses([Atom.H, Atom.C, Atom.N]))
        q0, s = [1.1528, 1.6857, 1.5708], [0.05, 0.08, 0.20]
    elif molecule == "nh3":
        from pyhami.molecules.nh3.coords import X3YCoords
        from pyhami.molecules.nh3.pes import Polyansky as J, PolyanskiFortran as F
        c = X3YCoords(molecular_masses([Atom.N, Atom.H, Atom.H, Atom.H]))
        q0, s = [1.012, 1.012, 1.012, 0.1, 0.1, 0.05], [0.03] * 3 + [0.05] * 3
    elif molecule == "ch3f":
        from pyhami.molecules.ch3f.coords import RAlphaSymTau
        from pyhami.molecules.ch3f.pes import Owens as J, OwensFortran as F
        c = RAlphaSymTau(molecular_masses([Atom.C, Atom.F, Atom.H, Atom.H, Atom.H]))
        q0 = [1.383, 1.087, 1.087, 1.087, 1.897, 1.897, 1.897, 0.0, 0.0]
        s = [0.03] * 9
    else:
        raise SystemExit(f"unknown molecule {molecule!r}")

    classes = {"jax": J, "fortran": F}
    wanted = BACKENDS if backend is None else (backend,)
    return {b: classes[b](c) for b in wanted}, np.array(q0), np.array(s)


def sample(q0, spread, n, seed):
    import numpy as np
    import jax.numpy as jnp
    rng = np.random.default_rng(seed)
    return jnp.asarray(q0 + spread * rng.standard_normal((n, q0.size)))


# ── workers ──────────────────────────────────────────────────────────────────

def worker(args) -> None:
    """Timing and memory for one (molecule, backend)."""
    import jax
    jax.config.update("jax_enable_x64", True)
    pes, q0, s = build(args.molecule, args.backend)
    pes = pes[args.backend]
    Q = sample(q0, s, args.batch, args.seed)
    f_E = jax.jit(jax.vmap(pes))
    f_G = jax.jit(jax.vmap(jax.grad(pes)))
    rss0 = peak_rss_mb()
    cE, tE, _ = timed(f_E, Q, reps=args.reps)
    cG, tG, _ = timed(f_G, Q, reps=args.reps)
    print("RESULT " + json.dumps(dict(
        molecule=args.molecule, backend=args.backend, n_batch=args.batch,
        compile_E_s=cE, compile_grad_s=cG,
        us_per_geom_E=1e6 * tE / args.batch,
        us_per_geom_grad=1e6 * tG / args.batch,
        mem_mb=peak_rss_mb() - rss0)), flush=True)


def check(args) -> None:
    """Agreement of energies and gradients between the backends."""
    import numpy as np
    import jax
    jax.config.update("jax_enable_x64", True)
    pes, q0, s = build(args.molecule)
    Q = sample(q0, s, args.n_check, args.seed + 1)
    E = {b: np.asarray(jax.jit(jax.vmap(p))(Q)) for b, p in pes.items()}
    G = {b: np.asarray(jax.jit(jax.vmap(jax.grad(p)))(Q)) for b, p in pes.items()}
    dE = np.abs(E["jax"] - E["fortran"])
    dG = np.abs(G["jax"] - G["fortran"])
    print("RESULT " + json.dumps(dict(
        molecule=args.molecule, dof=int(q0.size), n_check=args.n_check,
        E_min=float(E["jax"].min()), E_max=float(E["jax"].max()),
        max_abs_dE=float(dE.max()), max_abs_dgrad=float(dG.max()))), flush=True)


# ── driver ───────────────────────────────────────────────────────────────────

def _run(extra):
    cmd = [sys.executable, __file__] + extra
    out = subprocess.run(cmd, capture_output=True, text=True)
    lines = [l for l in out.stdout.splitlines() if l.startswith("RESULT ")]
    if out.returncode != 0 or not lines:
        sys.stderr.write(out.stderr[-3000:])
        raise SystemExit(f"worker failed: {' '.join(extra)}")
    return json.loads(lines[-1][len("RESULT "):])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--molecules", nargs="+", default=list(MOLECULES), choices=MOLECULES)
    ap.add_argument("--batch", type=int, default=1000, help="geometries per call")
    ap.add_argument("--n-check", type=int, default=2000,
                    help="geometries for the agreement check")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--molecule", help=argparse.SUPPRESS)
    ap.add_argument("--backend", help=argparse.SUPPRESS)
    ap.add_argument("--mode", default="driver", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.mode == "worker":
        return worker(args)
    if args.mode == "check":
        return check(args)

    common = ["--batch", str(args.batch), "--n-check", str(args.n_check),
              "--reps", str(args.reps), "--seed", str(args.seed)]
    print(f"PES: JAX-native vs Fortran/Enzyme "
          f"(batch={args.batch}, platform={sys.platform})")
    rows = []
    for m in args.molecules:
        chk = _run(["--mode", "check", "--molecule", m] + common)
        res = {b: _run(["--mode", "worker", "--molecule", m, "--backend", b] + common)
               for b in BACKENDS}
        rows.append((m, chk, res))
        print(f"  {m}: done", flush=True)

    print()
    print(f"{'molecule':<9}{'dof':>4}  {'max|dE|':>9}{'max|dgrad|':>11}  "
          f"{'E JAX':>8}{'F90':>8}  {'grad JAX':>9}{'F90':>8}  "
          f"{'compile JAX':>12}{'F90':>7}  {'mem JAX':>8}{'F90':>7}")
    print(f"{'':<9}{'':>4}  {'(cm-1)':>9}{'':>11}  "
          f"{'(us/geom)':>16}  {'(us/geom)':>17}  "
          f"{'E+grad (s)':>19}  {'(MB)':>15}")
    print("-" * 104)
    for m, chk, res in rows:
        j, f = res["jax"], res["fortran"]
        print(f"{m.upper():<9}{chk['dof']:>4}  {chk['max_abs_dE']:>9.1e}"
              f"{chk['max_abs_dgrad']:>11.1e}  "
              f"{j['us_per_geom_E']:>8.2f}{f['us_per_geom_E']:>8.2f}  "
              f"{j['us_per_geom_grad']:>9.2f}{f['us_per_geom_grad']:>8.2f}  "
              f"{j['compile_E_s'] + j['compile_grad_s']:>12.1f}"
              f"{f['compile_E_s'] + f['compile_grad_s']:>7.1f}  "
              f"{j['mem_mb']:>8.0f}{f['mem_mb']:>7.0f}")
    print()
    for m, chk, res in rows:
        j, f = res["jax"], res["fortran"]
        print(f"{m.upper()}: Fortran/JAX time ratio energy = "
              f"{f['us_per_geom_E'] / j['us_per_geom_E']:.2f}, gradient = "
              f"{f['us_per_geom_grad'] / j['us_per_geom_grad']:.2f}; "
              f"energy range of the sample {chk['E_min']:.0f}-{chk['E_max']:.0f} cm-1")


if __name__ == "__main__":
    main()
