/*
 * ffi_bridge_nh3.cpp
 *
 * XLA FFI (api_version=1) bridge for the NH3 Polyansky (2016) PES.
 *
 * Parallel to ffi_bridge_hcn.cpp (HCN/potv_batch).  The only difference is
 * that the C batch symbols here are:
 *
 *   poten_nh3_batch(int n, double *coords, double *energies)   [cm⁻¹ output]
 *   poten_nh3_batch_grad(int n, double *coords, double *grads) [cm⁻¹/coord]
 *
 * from enzyme_bridge_nh3.c / libpes_nh3.  The NH3 PES (polyansky.f90) already
 * returns energy in cm⁻¹, so no unit conversion is needed here or in Python.
 *
 * Handler layout contract (same as ffi_bridge.cpp / ffi_bridge_hcn.cpp):
 *   Scalar call  (no vmap) — input (6,):    treated as n=1
 *   Batched call (vmap)    — input (N, 6):  n=N
 *   Both cases are memory-compatible (row-major C-contiguous).
 *
 * Build (see build_all.sh Part B — NH3):
 *   clang++ -O2 -shared -fPIC -std=c++17 -I<jaxlib>/include \
 *       ffi_bridge_nh3.cpp -lpes_nh3 -o libpes_ffi_nh3.{dylib,so}
 */

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

// ── Forward declarations ───────────────────────────────────────────────────
// Symbols live in libpes_nh3.{dylib,so} (built by build_all.sh Part A — NH3).

extern "C" {
    void poten_nh3_batch     (int n, double *coords, double *energies);
    void poten_nh3_batch_grad(int n, double *coords, double *grads);
}

// ── Energy handler ─────────────────────────────────────────────────────────
// Scalar call (no vmap):  coords (6,),    energies ()      [cm⁻¹]
// Batch  call (vmap):     coords (N, 6),  energies (N,)    [cm⁻¹]

static ffi::Error PesEnergyImpl(
    ffi::Buffer<ffi::DataType::F64> coords,
    ffi::Result<ffi::Buffer<ffi::DataType::F64>> energies)
{
    auto dims = coords.dimensions();
    int n = (dims.size() == 1) ? 1 : static_cast<int>(dims[0]);
    poten_nh3_batch(n,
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
// Scalar call (no vmap):  coords (6,),   grads (6,)        [cm⁻¹/coord]
// Batch  call (vmap):     coords (N, 6), grads (N, 6)      [cm⁻¹/coord]

static ffi::Error PesGradImpl(
    ffi::Buffer<ffi::DataType::F64> coords,
    ffi::Result<ffi::Buffer<ffi::DataType::F64>> grads)
{
    auto dims = coords.dimensions();
    int n = (dims.size() == 1) ? 1 : static_cast<int>(dims[0]);
    poten_nh3_batch_grad(n,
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
