/*
 * ffi_bridge.cpp  —  GENERIC XLA FFI (api_version=1) bridge for all pyhami
 * Fortran PESs.
 *
 * Wraps the generic C batch functions from enzyme_bridge.c:
 *   poten_batch(int n, int dof, double *coords, double *energies)
 *   poten_batch_grad(int n, int dof, double *coords, double *grads)
 *
 * and exposes them as typed XLA FFI handlers registered from Python via:
 *   jax.ffi.register_ffi_target("pes_energy", jax.ffi.pycapsule(lib.PesEnergyHandler), ...)
 *   jax.ffi.register_ffi_target("pes_grad",   jax.ffi.pycapsule(lib.PesGradHandler),   ...)
 *
 * Fully molecule-agnostic: the number of degrees of freedom (dof) is read
 * from the input buffer's trailing dimension and forwarded to the batch
 * functions, so the same compiled bridge serves any surface that follows
 * the unified `poten(x, f)` ABI.
 *
 * Scalar and batch calls — unified via the n=1 trick
 * ──────────────────────────────────────────────────
 * The Python layer declares a base function (dof,)→() with
 * vmap_method="broadcast_all".  Under jax.vmap, JAX prepends the batch
 * dimension and calls the handler with (N, dof)→(N,) in one dispatch.
 * A plain scalar call hands the handler a 1-D (dof,) buffer, which is
 * memory-identical to (1, dof); we set n=1 in that case.  No branching on
 * computation — only on which (n, dof) to pass.
 *
 * GPU portability: replace the CPU poten_batch symbols with OpenACC
 * deviceptr wrappers and register platform="cuda" targets; the Python layer
 * (pes.py / the FortranPES subclasses) needs no changes.
 *
 * Build (see build_all.sh Part B):
 *   clang++ -O2 -shared -fPIC -std=c++17 -I<jaxlib>/include \
 *       ffi_bridge.cpp -lpes_<mol>_<surface> -o libpes_ffi_<mol>_<surface>.{dylib,so}
 */

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

// ── Forward declarations ───────────────────────────────────────────────────
// Symbols live in libpes_<mol>_<surface>.{dylib,so} (built by build_all.sh Part A).

extern "C" {
    void poten_batch(int n, int dof, double *coords, double *energies);
    void poten_batch_grad(int n, int dof, double *coords, double *grads);
}

// ── Energy handler ─────────────────────────────────────────────────────────
// Scalar call (no vmap):  coords (dof,),    energies ()
// Batch  call (vmap):     coords (N, dof),  energies (N,)

static ffi::Error PesEnergyImpl(
    ffi::Buffer<ffi::DataType::F64> coords,
    ffi::Result<ffi::Buffer<ffi::DataType::F64>> energies)
{
    auto dims = coords.dimensions();
    int dof = static_cast<int>(dims.back());
    int n   = (dims.size() == 1) ? 1 : static_cast<int>(dims[0]);
    poten_batch(n, dof,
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
    int dof = static_cast<int>(dims.back());
    int n   = (dims.size() == 1) ? 1 : static_cast<int>(dims[0]);
    poten_batch_grad(n, dof,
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
