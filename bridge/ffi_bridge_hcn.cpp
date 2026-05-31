/*
 * ffi_bridge_hcn.cpp
 *
 * XLA FFI (api_version=1) bridge for the HCN VQZANO+ Fortran PES.
 *
 * Parallel to ffi_bridge.cpp (H2S/poten_batch).  The only difference is
 * that the C batch symbols here are:
 *
 *   potv_batch(int n, double *coords, double *energies)   [Hartree output]
 *   potv_batch_grad(int n, double *coords, double *grads) [Hartree/coord]
 *
 * from enzyme_bridge_hcn.c / libpes_hcn.  Unit conversion Hartree → cm⁻¹
 * is performed in Python (HarrisFortran.__call__ multiplies by 219474.624).
 *
 * Handler layout contract (same as ffi_bridge.cpp):
 *   Scalar call  (no vmap) — input (3,):    treated as n=1
 *   Batched call (vmap)    — input (N, 3):  n=N
 *   Both cases are memory-compatible (row-major C-contiguous).
 *
 * Build (see build_all.sh Part B — HCN):
 *   clang++ -O2 -shared -fPIC -std=c++17 -I<jaxlib>/include \
 *       ffi_bridge_hcn.cpp -lpes_hcn -o libpes_ffi_hcn.{dylib,so}
 */

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

// ── Forward declarations ───────────────────────────────────────────────────
// Symbols live in libpes_hcn.{dylib,so} (built by build_all.sh Part A — HCN).

extern "C" {
    void potv_batch     (int n, double *coords, double *energies);
    void potv_batch_grad(int n, double *coords, double *grads);
}

// ── Energy handler ─────────────────────────────────────────────────────────
// Scalar call (no vmap):  coords (3,),    energies ()      [Hartree]
// Batch  call (vmap):     coords (N, 3),  energies (N,)    [Hartree]

static ffi::Error PesEnergyImpl(
    ffi::Buffer<ffi::DataType::F64> coords,
    ffi::Result<ffi::Buffer<ffi::DataType::F64>> energies)
{
    auto dims = coords.dimensions();
    int n = (dims.size() == 1) ? 1 : static_cast<int>(dims[0]);
    potv_batch(n,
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
// Scalar call (no vmap):  coords (3,),   grads (3,)        [Hartree/coord]
// Batch  call (vmap):     coords (N, 3), grads (N, 3)      [Hartree/coord]

static ffi::Error PesGradImpl(
    ffi::Buffer<ffi::DataType::F64> coords,
    ffi::Result<ffi::Buffer<ffi::DataType::F64>> grads)
{
    auto dims = coords.dimensions();
    int n = (dims.size() == 1) ? 1 : static_cast<int>(dims[0]);
    potv_batch_grad(n,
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
