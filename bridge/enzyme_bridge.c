/*
 * enzyme_bridge.c  —  GENERIC Enzyme bridge for all pyhami Fortran PESs.
 *
 * Unified ABI (every molecule's clean Fortran source must expose this):
 *
 *   subroutine poten(x, f)
 *     double precision, intent(in)  :: x(<dof>)   ! canonical units: Å, rad
 *     double precision, intent(out) :: f          ! energy in cm^-1
 *
 * i.e. a single array-in / scalar-out entry point named `poten`
 * (Fortran-mangled `poten_`).  Each surface unpacks `x` and converts
 * units internally, so this bridge needs no per-molecule knowledge — the
 * number of degrees of freedom `dof` is passed in at run time by the FFI
 * bridge (derived from the input buffer shape).
 *
 * This file is compiled to LLVM IR, linked with the molecule's PES IR, and
 * run through the Enzyme reverse-mode AD pass (see build_all.sh Part A).
 *
 * Exports (consumed by ffi_bridge.cpp):
 *   poten_batch(int n, int dof, double *coords, double *energies)
 *   poten_batch_grad(int n, int dof, double *coords, double *grads)
 *
 * coords layout: row-major (n, dof) — [x0_0..x0_{dof-1}, x1_0.., ...],
 * matching NumPy's default C-contiguous layout.
 *
 * ── If the build fails in the Enzyme pass ([4/5] in build_all.sh) ──────────
 * Enzyme can only differentiate a "clean" numeric routine.  The usual causes
 * of failure are constructs left on the active (differentiated) code path:
 *   • I/O               — print / write / read / open / close / format
 *   • string handling   — character variables, trim(), select case(trim(...))
 *   • hard stops        — stop / error stop
 *   • mutable global state — common blocks, save variables, module state
 * Provide a clean `poten(x, f)` (a thin shim calling your numeric kernel is
 * fine) with none of the above on the path from `poten` to the value `f`.
 * See CONTRIBUTING.md → "Adding a potential energy surface (Fortran)".
 */

extern int enzyme_dup;
void __enzyme_autodiff(void *, ...);

/* Unified Fortran entry point: subroutine poten(x, f)  →  symbol poten_ */
void poten_(double *x, double *f);

/* Reverse-mode gradient of poten w.r.t. the coordinate array x.
 *
 *   dx must be zero-initialised (gradient accumulator)
 *   *df = 1.0 is the reverse-mode seed
 * On return, dx[0..dof-1] = d f / d x.
 */
static void poten_grad(double *x, double *dx, double *f, double *df)
{
    __enzyme_autodiff((void *)poten_,
                      enzyme_dup, x,  dx,
                      enzyme_dup, f,  df);
}

/* Energy only: (n, dof) → (n,). */
void poten_batch(int n, int dof, double *coords, double *energies)
{
    int i;
    for (i = 0; i < n; i++)
        poten_(&coords[(long)i * dof], &energies[i]);
}

/* Gradient only: (n, dof) → (n, dof). */
void poten_batch_grad(int n, int dof, double *coords, double *grads)
{
    int i, k;
    for (i = 0; i < n; i++) {
        double f  = 0.0;
        double df = 1.0;                 /* reverse-mode seed */
        double *xi = &coords[(long)i * dof];
        double *gi = &grads[(long)i * dof];
        for (k = 0; k < dof; k++) gi[k] = 0.0;   /* zero accumulator */
        poten_grad(xi, gi, &f, &df);
    }
}
