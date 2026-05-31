/*
 * ffi_bridge.cpp
 *
 * XLA FFI (api_version=1) bridge for Fortran PESs.
 *
 * Wraps the C batch functions from enzyme_bridge.c:
 *   poten_batch(int n, double *coords, double *energies)
 *   poten_batch_grad(int n, double *coords, double *grads)
 *
 * and exposes them as typed XLA FFI handlers registered via:
 *   jax.ffi.register_ffi_target("pes_energy", jax.ffi.pycapsule(lib.PesEnergyHandler), ...)
 *   jax.ffi.register_ffi_target("pes_grad",   jax.ffi.pycapsule(lib.PesGradHandler),   ...)
 *
 * Scalar and batch calls — unified via n=1 trick
 * ─────────────────────────────────────────────
 * The Python layer declares a scalar base function (dof,)→() with
 * vmap_method="broadcast_all".  Under jax.vmap, JAX prepends the batch
 * dimension and calls the handler with (N, dof)→(N,) in a single dispatch.
 * For a plain scalar call the handler receives (dof,) — a 1-D buffer.
 *
 * A (dof,) C-contiguous buffer is memory-identical to a (1, dof) row-major
 * array: elements are [q0, q1, q2, ...].  So we simply set n=1 when the
 * input is 1-D and call poten_batch / poten_batch_grad either way.
 * No branching on computation — just on which N to pass.
 *
 * GPU portability: replace the CPU poten_batch symbols with OpenACC
 * deviceptr wrappers and register platform="cuda" targets.  The Python
 * layer (pes_ffi.py / TyuterevFortran) needs no changes.
 *
 * Build (see build_one.sh Part B):
 *   clang++ -O2 -shared -fPIC -std=c++17 -I<jaxlib>/include \
 *       ffi_bridge.cpp -lpes -o libpes_ffi.{dylib,so}
 */

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

// ── Forward declarations ───────────────────────────────────────────────────
// Symbols live in libpes.{dylib,so} (built by build_one.sh Part A).

extern "C" {
    void poten_batch(int n, double *coords, double *energies);
    void poten_batch_grad(int n, double *coords, double *grads);
}

// ── Energy handler ─────────────────────────────────────────────────────────
// Scalar call (no vmap):  coords (dof,),    energies ()
// Batch  call (vmap):     coords (N, dof),  energies (N,)
//
// A 1-D input (dof,) is layout-equivalent to (1, dof): we pass n=1.

static ffi::Error PesEnergyImpl(
    ffi::Buffer<ffi::DataType::F64> coords,
    ffi::Result<ffi::Buffer<ffi::DataType::F64>> energies)
{
    auto dims = coords.dimensions();
    int n = (dims.size() == 1) ? 1 : static_cast<int>(dims[0]);
    poten_batch(n,
                const_cast<double *>(coords.typed_data()),
                energies->typed_data());
    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PesEnergyHandler, PesEnergyImpl,
    ffi::Ffi::Bind()
        .Arg<ffi::Buffer<ffi::DataType::F64>>()   // coords
        .Ret<ffi::Buffer<ffi::DataType::F64>>()   // energies
);

// ── Gradient handler ───────────────────────────────────────────────────────
// Scalar call (no vmap):  coords (dof,),   grads (dof,)
// Batch  call (vmap):     coords (N, dof), grads (N, dof)

static ffi::Error PesGradImpl(
    ffi::Buffer<ffi::DataType::F64> coords,
    ffi::Result<ffi::Buffer<ffi::DataType::F64>> grads)
{
    auto dims = coords.dimensions();
    int n = (dims.size() == 1) ? 1 : static_cast<int>(dims[0]);
    poten_batch_grad(n,
                     const_cast<double *>(coords.typed_data()),
                     grads->typed_data());
    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PesGradHandler, PesGradImpl,
    ffi::Ffi::Bind()
        .Arg<ffi::Buffer<ffi::DataType::F64>>()   // coords
        .Ret<ffi::Buffer<ffi::DataType::F64>>()   // grads
);
