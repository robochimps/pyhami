/*
 * enzyme_bridge.c
 *
 * Enzyme bridge for legacy Fortran PESs with signature:
 *
 *   subroutine poten(f, r12, r32, theta)
 *     double precision, intent(out) :: f
 *     double precision, intent(in)  :: r12, r32, theta
 *
 * Output comes first, then individual scalar coordinates.
 * This matches the convention of most published Fortran PESs.
 *
 * Enzyme reverse-mode ABI:
 *   - f     is active output  → enzyme_dup  (f, df pair)
 *   - r12   is active input   → enzyme_dup  (r12, dr12 pair)
 *   - r32   is active input   → enzyme_dup  (r32, dr32 pair)
 *   - theta is active input   → enzyme_dup  (theta, dtheta pair)
 *
 * To add a new PES with the same signature, add:
 *   1. A forward declaration
 *   2. One ENZYME_GRAD_POTEN3() call (or ENZYME_GRAD_POTEN2 for 2 coords, etc.)
 */

extern int enzyme_dup;
extern int enzyme_const;
void __enzyme_autodiff(void *, ...);

/* ── Forward declarations ────────────────────────────────────────────────── */
/* signature: (output, coord1, coord2, ...) all double* */
void poten_(double *f, double *r12, double *r32, double *theta);

/* ── Macros for common arities ───────────────────────────────────────────── *
 *                                                                            *
 * ENZYME_GRAD_POTEN1(fn)  — 1 coordinate:  fn(f, r1)                       *
 * ENZYME_GRAD_POTEN2(fn)  — 2 coordinates: fn(f, r1, r2)                   *
 * ENZYME_GRAD_POTEN3(fn)  — 3 coordinates: fn(f, r1, r2, r3)               *
 * ENZYME_GRAD_POTEN4(fn)  — 4 coordinates: fn(f, r1, r2, r3, r4)           *
 *                                                                            *
 * Each macro generates:                                                      *
 *   void <fn>_grad(double *f,  double *df,                                  *
 *                  double *r1, double *dr1, ...)                             *
 *                                                                            *
 * Caller must:                                                               *
 *   - set *df = 1.0   (reverse-mode seed)                                   *
 *   - zero-initialise all dr* arrays   (gradient accumulators)              *
 * ─────────────────────────────────────────────────────────────────────────── */

#define ENZYME_GRAD_POTEN1(fn)                                   \
void fn##_grad(double *f,  double *df,                           \
               double *r1, double *dr1)                          \
{                                                                \
    __enzyme_autodiff((void *)fn,                                \
                      enzyme_dup, f,  df,                        \
                      enzyme_dup, r1, dr1);                      \
}

#define ENZYME_GRAD_POTEN2(fn)                                   \
void fn##_grad(double *f,  double *df,                           \
               double *r1, double *dr1,                          \
               double *r2, double *dr2)                          \
{                                                                \
    __enzyme_autodiff((void *)fn,                                \
                      enzyme_dup, f,  df,                        \
                      enzyme_dup, r1, dr1,                       \
                      enzyme_dup, r2, dr2);                      \
}

#define ENZYME_GRAD_POTEN3(fn)                                   \
void fn##_grad(double *f,  double *df,                           \
               double *r1, double *dr1,                          \
               double *r2, double *dr2,                          \
               double *r3, double *dr3)                          \
{                                                                \
    __enzyme_autodiff((void *)fn,                                \
                      enzyme_dup, f,  df,                        \
                      enzyme_dup, r1, dr1,                       \
                      enzyme_dup, r2, dr2,                       \
                      enzyme_dup, r3, dr3);                      \
}

#define ENZYME_GRAD_POTEN4(fn)                                   \
void fn##_grad(double *f,  double *df,                           \
               double *r1, double *dr1,                          \
               double *r2, double *dr2,                          \
               double *r3, double *dr3,                          \
               double *r4, double *dr4)                          \
{                                                                \
    __enzyme_autodiff((void *)fn,                                \
                      enzyme_dup, f,  df,                        \
                      enzyme_dup, r1, dr1,                       \
                      enzyme_dup, r2, dr2,                       \
                      enzyme_dup, r3, dr3,                       \
                      enzyme_dup, r4, dr4);                      \
}

/* ── Gradient wrappers ───────────────────────────────────────────────────── */
ENZYME_GRAD_POTEN3(poten_)   /* poten(f, r12, r32, theta) — 3 coords */

/* ── Batch wrappers (single C-level call for N points) ───────────────────── *
 *                                                                             *
 * coords layout: row-major (N, 3) — [r12_0, r32_0, th_0, r12_1, r32_1, ...] *
 * This matches NumPy's default C-contiguous layout for a (N, 3) array.       *
 *                                                                             *
 * poten_batch      — energy only    (N,3) → (N,)                             *
 * poten_batch_grad — gradient only  (N,3) → (N,3)                            *
 * ─────────────────────────────────────────────────────────────────────────── */

void poten_batch(int n, double *coords, double *energies)
{
    int i;
    for (i = 0; i < n; i++) {
        double r12 = coords[3*i    ];
        double r32 = coords[3*i + 1];
        double th  = coords[3*i + 2];
        poten_(&energies[i], &r12, &r32, &th);
    }
}

void poten_batch_grad(int n, double *coords, double *grads)
{
    int i;
    for (i = 0; i < n; i++) {
        double f    = 0.0, df   = 1.0;   /* reverse-mode seed df = 1 */
        double r12  = coords[3*i    ],  dr12 = 0.0;
        double r32  = coords[3*i + 1],  dr32 = 0.0;
        double th   = coords[3*i + 2],  dth  = 0.0;
        poten__grad(&f,   &df,
                    &r12, &dr12,
                    &r32, &dr32,
                    &th,  &dth);
        grads[3*i    ] = dr12;
        grads[3*i + 1] = dr32;
        grads[3*i + 2] = dth;
    }
}