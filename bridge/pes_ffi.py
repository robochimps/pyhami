"""XLA FFI bridge for the H2S Tyuterev PES — low-level batch API.

Registers two JAX FFI targets backed by libpes_ffi.{dylib,so}:

  pes_energy — (N, 3) float64 → (N,)   float64   energy batch
  pes_grad   — (N, 3) float64 → (N, 3) float64   gradient batch

These are the raw batch entry points.  For the standard PES class
interface (scalar __call__, jax.grad, jax.hessian, jax.vmap) use
:class:`pyhami.molecules.H2S.pes.TyuterevFortran` instead.

Direct batch usage (when you want to bypass the class layer):

    from pyhami.bridge.pes_ffi import pes_energy_batch, pes_grad_batch

    energies = pes_energy_batch(coords)   # coords: (N, 3) jnp float64
    grads    = pes_grad_batch(coords)     # (N, 3) float64

Both are jit-compiled.

vmap_method="broadcast_all"
────────────────────────────
The underlying FFI handlers accept any leading batch dimension.
Setting broadcast_all means jax.vmap over these functions adds another
batch dimension and routes it to the same handler in one dispatch —
consistent with the TyuterevFortran scalar interface.
"""

from __future__ import annotations

import ctypes
import platform
from pathlib import Path

import jax
import jax.numpy as jnp

# ── locate shared library ──────────────────────────────────────────────────
_LIBEXT = "dylib" if platform.system() == "Darwin" else "so"
_BUILD  = Path(__file__).parent.parent / "build"
_LIBPATH = _BUILD / f"libpes_ffi.{_LIBEXT}"

if not _LIBPATH.exists():
    raise ImportError(
        f"libpes_ffi.{_LIBEXT} not found at {_LIBPATH}.\n"
        "Run:  cd pyhami && bash build_one.sh"
    )

# ── load and register FFI targets ─────────────────────────────────────────
_lib = ctypes.CDLL(str(_LIBPATH))
_lib.PesEnergyHandler.restype = ctypes.c_void_p
_lib.PesGradHandler.restype   = ctypes.c_void_p

jax.ffi.register_ffi_target(
    "pes_energy",
    jax.ffi.pycapsule(_lib.PesEnergyHandler),
    platform="cpu",
    api_version=1,
)
jax.ffi.register_ffi_target(
    "pes_grad",
    jax.ffi.pycapsule(_lib.PesGradHandler),
    platform="cpu",
    api_version=1,
)


# ── batch wrappers ─────────────────────────────────────────────────────────

@jax.custom_vjp
def _energy(coords: jax.Array) -> jax.Array:
    """Batch energy: (N, 3) → (N,).  Custom VJP calls grad handler."""
    call = jax.ffi.ffi_call(
        "pes_energy",
        jax.ShapeDtypeStruct(coords.shape[:1], jnp.float64),
        vmap_method="broadcast_all",
    )
    return call(coords)


def _energy_fwd(coords):
    return _energy(coords), coords


def _energy_bwd(coords, g):
    call = jax.ffi.ffi_call(
        "pes_grad",
        jax.ShapeDtypeStruct(coords.shape, jnp.float64),
        vmap_method="broadcast_all",
    )
    return (g[:, None] * call(coords),)


_energy.defvjp(_energy_fwd, _energy_bwd)


def _grad(coords: jax.Array) -> jax.Array:
    """Batch gradient: (N, 3) → (N, 3)."""
    call = jax.ffi.ffi_call(
        "pes_grad",
        jax.ShapeDtypeStruct(coords.shape, jnp.float64),
        vmap_method="broadcast_all",
    )
    return call(coords)


# ── Public JIT-compiled entry points ──────────────────────────────────────

pes_energy_batch: callable = jax.jit(_energy)
"""Batch energy.  coords: (N, 3) jnp float64 → (N,) float64."""

pes_grad_batch: callable = jax.jit(_grad)
"""Batch gradient.  coords: (N, 3) jnp float64 → (N, 3) float64."""
