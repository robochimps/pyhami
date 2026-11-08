"""Performance study: KEO in optimized coordinates, automatic vs manual.

Two ways of obtaining the kinetic energy operator (KEO) in coordinates
q~ = f(q) produced by an iResNet normalizing flow are compared:

  AD      Pyhami composes the flow with the base coordinate system
          (TransformedCoordinateSystem) and JAX differentiates through the
          whole map.  Output per point: G~(q~) and the pseudopotential U~(q~).

  manual  The classical chain-rule route.  The point is mapped back,
          q = f^{-1}(q~), the KEO is evaluated in the base coordinates, and
          the Jacobian J = dq~/dq of the flow and grad ln|det J| are used to
          pull the vibrational G-matrix back to q~:
              G~  = J G J^T                       (gvib1)
              g2  = 1/2 J G grad ln|det J|        (gvib2)
              g3  = 1/2 grad ln|det J|^T G J^T    (gvib3)
              g4  = 1/4 grad ln|det J|^T G grad ln|det J|   (gvib4)
          These are the tensors of the Hermitian (4-term) kinetic matrix
          element used in tests/h2s_benchmark_watson_analytic_vs_ad.py.

Both routes give the same Hamiltonian (see h2s_spectra_watson_analytic_vs_ad.py);
the script checks G~ = gvib1 on every point and reports, per molecule:
wall time per geometry (median of repeated calls, compilation excluded),
compilation time, and the increase of the peak resident set size.

Each (molecule, method) pair runs in its own process, so the peak memory
belongs to that configuration alone.

Run::

    python tests/perf_keo_ad_vs_manual.py                 # trained flows (HF cache)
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

MOLECULES = ("h2s", "h2co")
METHODS = ("ad", "manual")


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
    out = fn(*args) # 1st call: trace + XLA compile + run
    jax.block_until_ready(out)
    compile_s = time.perf_counter() - t0 #compute compilation time
    ts = []
    for _ in range(reps): #compute run calls for the remaining repititions
        t0 = time.perf_counter()
        out = fn(*args)
        jax.block_until_ready(out)
        ts.append(time.perf_counter() - t0)
    return compile_s, statistics.median(ts), out


def setup(molecule: str, n_batch: int, seed: int):
    """Return (base_coords, transformation, q_tilde batch)."""
    import numpy as np
    import jax
    import jax.numpy as jnp
    from pyhami.masses import molecular_masses, Atom

    if molecule == "h2s":
        from pyhami.coords import xy2
        from pyhami.molecules.h2s.coords import H2SIResNetTransformation
        base = xy2.Valence(molecular_masses([Atom.S, Atom.H, Atom.H]))
        q0 = np.array([1.3359, 1.3359, 1.6104])
        spread = np.array([0.05, 0.05, 0.08])
        Pretrained = H2SIResNetTransformation
    elif molecule == "h2co":
        from pyhami.coords import zxy2
        from pyhami.molecules.h2co.coords import H2COIResNetTransformation
        base = zxy2.Valence(molecular_masses([Atom.C, Atom.O, Atom.H, Atom.H]))
        # equilibrium (rCO, rCH1, rCH2, aOCH1, aOCH2, tau), as LINEAR_B in
        # h2co/coords/linear.py.  tau = pi is the planar geometry.
        q0 = np.array([1.20337419, 1.10377465, 1.10377465,
                       2.1265833, 2.1265833, np.pi])
        spread = np.array([0.03, 0.03, 0.03, 0.05, 0.05, 0.05])
        Pretrained = H2COIResNetTransformation
    else:
        raise SystemExit(f"unknown molecule {molecule!r}")

    transf = Pretrained()

    rng = np.random.default_rng(seed)
    q = jnp.asarray(q0 + spread * rng.standard_normal((n_batch, q0.size)))
    q_tilde = jax.vmap(transf.forward)(q)
    return base, transf, q_tilde


def make_functions(base, transf):
    """Return jitted batch functions for both methods."""
    import jax
    import jax.numpy as jnp
    from pyhami.core.coords import TransformedCoordinateSystem
    from pyhami.core.keo import KEO

    keo_t = KEO(TransformedCoordinateSystem(base, transf))
    keo_b = KEO(base)

    def ad_point(qt):
        return keo_t.Gmat(qt), keo_t.pseudo(qt)

    def manual_point(qt):
        q = transf.inverse(qt)
        n = q.shape[0]
        G = keo_b.Gmat(q)[:n, :n]
        U = keo_b.pseudo(q)
        J = jax.jacrev(transf.forward)(q)
        dld = jax.grad(lambda x: jnp.log(jnp.abs(
            jnp.linalg.det(jax.jacrev(transf.forward)(x)))))(q)
        g1 = J @ G @ J.T
        g2 = 0.5 * J @ G @ dld
        g3 = 0.5 * dld @ G @ J.T
        g4 = 0.25 * dld @ G @ dld
        return g1, g2, g3, g4, U

    return (jax.jit(jax.vmap(ad_point)), jax.jit(jax.vmap(manual_point)))


# ── worker: one (molecule, method) per process ───────────────────────────────

def worker(args) -> None:
    import jax
    jax.config.update("jax_enable_x64", True)
    base, transf, q_tilde = setup(args.molecule, args.batch, args.seed)
    f_ad, f_manual = make_functions(base, transf)
    fn = f_ad if args.method == "ad" else f_manual
    rss0 = peak_rss_mb()
    compile_s, t, _ = timed(fn, q_tilde, reps=args.reps)
    print("RESULT " + json.dumps(dict(
        molecule=args.molecule, method=args.method, n_batch=args.batch,
        compile_s=compile_s, us_per_geom=1e6 * t / args.batch,
        mem_mb=peak_rss_mb() - rss0)), flush=True)


def check(args) -> None:
    """Agreement G~(AD) = J G J^T (manual) on the same points."""
    import numpy as np
    import jax
    jax.config.update("jax_enable_x64", True)
    base, transf, q_tilde = setup(args.molecule, args.batch, args.seed)
    f_ad, f_manual = make_functions(base, transf)
    G_ad, _ = f_ad(q_tilde)
    g1 = f_manual(q_tilde)[0]
    n = g1.shape[-1]
    G_ad = np.asarray(G_ad)[:, :n, :n]
    dG = np.abs(G_ad - np.asarray(g1))
    print("RESULT " + json.dumps(dict(
        molecule=args.molecule, dof=n,
        max_abs_dG=float(dG.max()),
        max_rel_dG=float(dG.max() / np.abs(G_ad).max()))), flush=True)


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
    ap.add_argument("--batch", type=int, default=32,
                    help="geometries per call (the batched Watson pseudopotential "
                         "has a compile-time cliff above ~32 points for 6 dof)")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--molecule", help=argparse.SUPPRESS)
    ap.add_argument("--method", help=argparse.SUPPRESS)
    ap.add_argument("--mode", default="driver", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.mode == "worker":
        return worker(args)
    if args.mode == "check":
        return check(args)

    common = ["--batch", str(args.batch),
              "--reps", str(args.reps), "--seed", str(args.seed)]
    print(f"KEO in optimized coordinates: AD vs manual chain rule "
          f"(batch={args.batch}, platform={sys.platform})")
    rows = []
    for m in args.molecules:
        chk = _run(["--mode", "check", "--molecule", m] + common)
        res = {meth: _run(["--mode", "worker", "--molecule", m, "--method", meth] + common)
               for meth in METHODS}
        rows.append((m, chk, res))
        print(f"  {m}: done", flush=True)

    print()
    print(f"{'molecule':<9}{'dof':>4}  {'max|dG|':>9}  "
          f"{'time/geom AD':>13}{'manual':>10}  {'compile AD':>11}{'manual':>9}  "
          f"{'mem AD':>9}{'manual':>9}")
    print(f"{'':<9}{'':>4}  {'(cm-1)':>9}  {'(us)':>13}{'(us)':>10}  "
          f"{'(s)':>11}{'(s)':>9}  {'(MB)':>9}{'(MB)':>9}")
    print("-" * 90)
    for m, chk, res in rows:
        a, b = res["ad"], res["manual"]
        print(f"{m.upper():<9}{chk['dof']:>4}  {chk['max_abs_dG']:>9.1e}  "
              f"{a['us_per_geom']:>13.1f}{b['us_per_geom']:>10.1f}  "
              f"{a['compile_s']:>11.1f}{b['compile_s']:>9.1f}  "
              f"{a['mem_mb']:>9.0f}{b['mem_mb']:>9.0f}")
    print()
    for m, chk, res in rows:
        a, b = res["ad"], res["manual"]
        print(f"{m.upper()}: manual/AD time ratio = {b['us_per_geom'] / a['us_per_geom']:.2f}, "
              f"memory ratio = {b['mem_mb'] / max(a['mem_mb'], 1e-9):.2f}, "
              f"relative max|dG| = {chk['max_rel_dG']:.1e}")


if __name__ == "__main__":
    main()
