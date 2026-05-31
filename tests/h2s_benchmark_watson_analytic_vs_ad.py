"""Benchmark: Watson KEO — Approach 1 (transformed, JAX) vs Approach 2 (chain rule).

Both approaches compute the same Watson Hamiltonian matrix (confirmed by
h2s_spectra_watson_analytic_vs_ad.py), but differ in how the coordinate
transformation is handled:

  Approach 1 — Transformed (JAX handles everything):
    Work entirely in flow coordinates x~. JAX automatically accounts for the
    coordinate change via TransformedCoordinateSystem. Needs Gmat, pseudo, and
    PES evaluated at x~; T is assembled with a single 2-term einsum.

      Gmat(x~)  +  pseudo U(x~)  +  PES(x~)
      T = 0.5 * einsum(dpsi, G3, dpsi, W)
      V = einsum(psi, (U + V) * W, psi)

  Approach 2 — Chain rule (original coords + manual Jacobian):
    Evaluate Gmat, pseudo, and PES at physical coordinates r = f^{-1}(x~).
    Account for the coordinate change by pulling the G-matrix back to x~ space
    using the Jacobian df = d(x~)/dr and its log-det gradient:

      Gmat(r)  +  pseudo U(r)  +  PES(r)
      +  df = jac(forward)(r)
      +  grad ln|det df|
      T assembled via 4-term einsum using pulled-back gvib1..gvib4

Run with::

    cd /path/to/repo && python tests/h2s_benchmark_watson_analytic_vs_ad.py

Requires: tracemalloc (stdlib), time (stdlib)
"""
from __future__ import annotations

import sys
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import jax
import jax.numpy as jnp
from numpy.polynomial.hermite import hermgauss

jax.config.update("jax_enable_x64", True)

from pyhami.masses import molecular_masses, Atom
from pyhami.molecules.h2s.coords import XYZCoords
from pyhami.molecules.h2s.coords.iresnet import H2SIResNetTransformation
from pyhami.molecules.h2s.pes import Tyuterev
from pyhami.core.keo import KEO
from pyhami.core.coords import TransformedCoordinateSystem
from utils import hermite_basis


# ── Helpers ───────────────────────────────────────────────────────────────────

def _peak_mb(fn):
    """Run *fn()* under tracemalloc; return (result, peak_MB)."""
    tracemalloc.start()
    result = fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, peak / 1024 ** 2


def _timed(fn, n_reps: int = 3):
    """Run *fn()* *n_reps* times; return (last_result, min_wall_s)."""
    best = float("inf")
    result = None
    for _ in range(n_reps):
        t0 = time.perf_counter()
        result = fn()
        jax.block_until_ready(result)
        best = min(best, time.perf_counter() - t0)
    return result, best


def _header(title: str) -> None:
    w = 72
    print("\n" + "=" * w)
    print(f"  {title}")
    print("=" * w)


def _row(label: str, t_s: float | None, mem_mb: float | None) -> None:
    ts  = f"{t_s  * 1000:8.1f} ms" if t_s   is not None else "        —"
    mem = f"{mem_mb:8.1f} MB"       if mem_mb is not None else "        —"
    print(f"  {label:<44s}  {ts}   {mem}")


# ── Chain-rule primitives (Approach 2) ───────────────────────────────────────

def _jac_forward(transf, r_batch: jax.Array) -> jax.Array:
    """Batch Jacobian df = d(x~)/dr at each r in r_batch."""
    return jax.vmap(lambda r: jax.jacrev(transf.forward)(r))(r_batch)


def _grad_log_abs_det_jac(transf, r_batch: jax.Array) -> jax.Array:
    """Batch gradient of ln|det df| w.r.t. r at each point in r_batch."""
    def log_det(r):
        return jnp.log(jnp.abs(jnp.linalg.det(jax.jacrev(transf.forward)(r))))
    return jax.vmap(jax.grad(log_det))(r_batch)


# ── Setup ─────────────────────────────────────────────────────────────────────

print("Setting up molecular system ...")
masses        = molecular_masses([Atom.S, Atom.H, Atom.H])
base_coords   = XYZCoords(masses)
transf        = H2SIResNetTransformation()
transf_coords = TransformedCoordinateSystem(base_coords, transf)

# Approach 1: KEO/PES in flow coordinates
keo_transf = KEO(transf_coords)
pes_transf = Tyuterev(transf_coords)

# Approach 2: KEO/PES in original physical coordinates
keo_orig = KEO(base_coords)
pes_orig = Tyuterev(base_coords)

ndof = 3

# ── Grid (same as h2s_spectra_watson_analytic_vs_ad.py) ──────────────────────
xi, w  = hermgauss(20)
xb, wb = hermgauss(40)
grids  = np.meshgrid(*([xi] * 2 + [xb]), indexing="ij")
w_3d   = np.prod(np.meshgrid(*([w] * 2 + [wb]), indexing="ij"), axis=0).flatten()
x      = np.stack(grids, axis=-1).reshape(-1, 3)

n_pts = x.shape[0]
psi, dpsi, _ = hermite_basis(x, weights=[2, 2, 1], pmax=15)
n_basis = psi.shape[1]
W = w_3d * np.exp(np.sum(x ** 2, axis=1))

print(f"  Grid points : {n_pts:,}")
print(f"  Basis size  : {n_basis}")

# Map flow-coord grid back to physical coords for Approach 2
r = np.array(jax.vmap(transf.inverse)(x))

# ── Batched JAX functions ─────────────────────────────────────────────────────

# --- Approach 1 ---
batch_Gmat_transf   = jax.jit(jax.vmap(keo_transf.Gmat))
batch_pseudo_transf = jax.jit(jax.vmap(keo_transf.pseudo))
batch_pes_transf    = jax.jit(jax.vmap(pes_transf))

# --- Approach 2 ---
batch_Gmat_orig          = jax.jit(jax.vmap(keo_orig.Gmat))
batch_pseudo_orig        = jax.jit(jax.vmap(keo_orig.pseudo))
batch_pes_orig           = jax.jit(jax.vmap(pes_orig))
batch_jac_fwd            = jax.jit(lambda rb: _jac_forward(transf, rb))
batch_grad_log_det_jac   = jax.jit(lambda rb: _grad_log_abs_det_jac(transf, rb))

# ── Warm-up (compilation, not counted) ───────────────────────────────────────

_header("Warm-up / JIT compilation (not counted)")
t0 = time.perf_counter()
for fn, arg in [
    (batch_Gmat_transf,        x),
    (batch_pseudo_transf,      x),
    (batch_pes_transf,         x),
    (batch_Gmat_orig,          r),
    (batch_pseudo_orig,        r),
    (batch_pes_orig,           r),
    (batch_jac_fwd,            r),
    (batch_grad_log_det_jac,   r),
]:
    jax.block_until_ready(fn(arg))
print(f"  Compilation wall time: {time.perf_counter() - t0:.1f} s")

# ═══════════════════════════════════════════════════════════════════════════════
# APPROACH 1 — Transformed (JAX handles the coordinate change)
# ═══════════════════════════════════════════════════════════════════════════════

_header("Approach 1: Transformed (JAX, flow coordinates x~)")

(G1_full, t1_G), p1_G = _peak_mb(lambda: _timed(lambda: batch_Gmat_transf(x)))
_row("Gmat(x~)", t1_G, p1_G)

(U1, t1_U), p1_U = _peak_mb(lambda: _timed(lambda: batch_pseudo_transf(x)))
_row("pseudo U(x~)", t1_U, p1_U)

(V1, t1_V), p1_V = _peak_mb(lambda: _timed(lambda: batch_pes_transf(x)))
_row("PES(x~)", t1_V, p1_V)

G3_1 = np.array(G1_full)[:, :ndof, :ndof]

def _approach1_T():
    return 0.5 * np.einsum("gik,gkl,gjl,g->ij", dpsi, G3_1, dpsi, W)

def _approach1_V():
    return np.einsum("jk,j,jl->kl", psi, (np.array(U1) + np.array(V1)) * W, psi)

(T1, t1_T), p1_T = _peak_mb(lambda: _timed(_approach1_T))
_row("T einsum (2-term)", t1_T, p1_T)

(V1_mat, t1_Vm), p1_Vm = _peak_mb(lambda: _timed(_approach1_V))
_row("V+U einsum", t1_Vm, p1_Vm)

def _approach1_diag():
    return np.linalg.eigh(T1 + V1_mat)

(res1, t1_eig), p1_eig = _peak_mb(lambda: _timed(_approach1_diag))
_row("Diagonalization", t1_eig, p1_eig)
evals1 = res1[0]

t1_total = t1_G + t1_U + t1_V + t1_T + t1_Vm + t1_eig
p1_total = p1_G + p1_U + p1_V + p1_T + p1_Vm + p1_eig
_row("--- Approach 1 TOTAL ---", t1_total, p1_total)

# ═══════════════════════════════════════════════════════════════════════════════
# APPROACH 2 — Chain rule (original physical coordinates r)
# ═══════════════════════════════════════════════════════════════════════════════

_header("Approach 2: Chain rule (original coords r, manual Jacobian)")

(G2_full, t2_G), p2_G = _peak_mb(lambda: _timed(lambda: batch_Gmat_orig(r)))
_row("Gmat(r)", t2_G, p2_G)

(U2, t2_U), p2_U = _peak_mb(lambda: _timed(lambda: batch_pseudo_orig(r)))
_row("pseudo U(r)", t2_U, p2_U)

(V2, t2_V), p2_V = _peak_mb(lambda: _timed(lambda: batch_pes_orig(r)))
_row("PES(r)", t2_V, p2_V)

(df, t2_df), p2_df = _peak_mb(lambda: _timed(lambda: batch_jac_fwd(r)))
_row("Jacobian df = d(x~)/dr", t2_df, p2_df)

(dlog_det, t2_dld), p2_dld = _peak_mb(lambda: _timed(lambda: batch_grad_log_det_jac(r)))
_row("grad ln|det df|", t2_dld, p2_dld)

G3_2 = np.array(G2_full)[:, :ndof, :ndof]

def _approach2_T():
    df_     = np.array(df)
    dlog_   = np.array(dlog_det)
    # Pull-back Watson G-tensors to x~ space
    gvib1 = np.einsum("gka,gab,glb->gkl",   df_, G3_2, df_)
    gvib2 = 0.5 * np.einsum("gka,gab,gb->gk", df_, G3_2, dlog_)
    gvib3 = 0.5 * np.einsum("ga,gab,gkb->gk", dlog_, G3_2, df_)
    gvib4 = 0.25 * np.einsum("ga,gab,gb->g",  dlog_, G3_2, dlog_)
    return (
        np.einsum("gik,gkl,gjl,g->ij", dpsi, gvib1, dpsi, W)
        + np.einsum("gik,gk,gj,g->ij",  dpsi, gvib2, psi,  W)
        + np.einsum("gi,gk,gjk,g->ij",  psi,  gvib3, dpsi, W)
        + np.einsum("gi,g,gj,g->ij",    psi,  gvib4, psi,  W)
    )

def _approach2_V():
    return np.einsum("jk,j,jl->kl", psi, (np.array(U2) + np.array(V2)) * W, psi)

(T2, t2_T), p2_T = _peak_mb(lambda: _timed(_approach2_T))
_row("T einsum (4-term, chain rule)", t2_T, p2_T)

(V2_mat, t2_Vm), p2_Vm = _peak_mb(lambda: _timed(_approach2_V))
_row("V+U einsum", t2_Vm, p2_Vm)

def _approach2_diag():
    return np.linalg.eigh(0.5 * T2 + V2_mat)

(res2, t2_eig), p2_eig = _peak_mb(lambda: _timed(_approach2_diag))
_row("Diagonalization", t2_eig, p2_eig)
evals2 = res2[0]

t2_total = t2_G + t2_U + t2_V + t2_df + t2_dld + t2_T + t2_Vm + t2_eig
p2_total = p2_G + p2_U + p2_V + p2_df + p2_dld + p2_T + p2_Vm + p2_eig
_row("--- Approach 2 TOTAL ---", t2_total, p2_total)

# ── Summary table ─────────────────────────────────────────────────────────────

_header("Summary")

def _fmt(t):
    return f"{t*1000:8.1f} ms" if t is not None else "         —"

print(f"  {'Step':<46s}  {'Approach 1':>12s}   {'Approach 2':>12s}")
print(f"  {'-'*46}  {'-'*12}   {'-'*12}")

rows = [
    ("Gmat(q)",                               t1_G,   t2_G),
    ("pseudo U(q)",                           t1_U,   t2_U),
    ("PES(q)",                                t1_V,   t2_V),
    ("Jacobian df = d(x~)/dr  [Appr.2 only]", None,   t2_df),
    ("grad ln|det df|         [Appr.2 only]", None,   t2_dld),
    ("T einsum assembly",                      t1_T,   t2_T),
    ("V+U einsum assembly",                    t1_Vm,  t2_Vm),
    ("Diagonalization",                        t1_eig, t2_eig),
]
for label, ta, tb in rows:
    print(f"  {label:<46s}  {_fmt(ta)}   {_fmt(tb)}")

print(f"  {'─'*46}  {'─'*12}   {'─'*12}")
print(f"  {'TOTAL':<46s}  {_fmt(t1_total)}   {_fmt(t2_total)}")
print(f"  {'Peak memory (sum of steps)':<46s}  {p1_total:7.1f} MB      {p2_total:7.1f} MB")
print(f"\n  Speed ratio Approach 1 / Approach 2: {t2_total / t1_total:.2f}x  (>1 means Appr.1 is faster)")

# ── Numerical agreement check ─────────────────────────────────────────────────

_header("Numerical agreement")
rel = np.abs(evals1[:10] - evals2[:10])
print(f"  Ground state Approach 1: {evals1[0]:.4f} cm-1")
print(f"  Ground state Approach 2: {evals2[0]:.4f} cm-1")
print(f"  Max |delta E| first 10 levels: {rel.max():.3e} cm-1")
if rel.max() < 1.0:
    print("  OK  Both approaches agree to < 1 cm-1")
else:
    print("  WARNING: approaches disagree -- check sign/block conventions")
