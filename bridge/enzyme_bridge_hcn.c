/*
 * enzyme_bridge_hcn.c
 *
 * Enzyme bridge for the HCN VQZANO+ Fortran PES with signature:
 *
 *   subroutine potv(pot, smallr, bigR, xgamma)
 *     double precision, intent(out) :: pot      ! energy in Hartree
 *     double precision, intent(in)  :: smallr   ! CN bond length [Bohr]
 *     double precision, intent(in)  :: bigR     ! H–CN–COM distance [Bohr]
 *     double precision, intent(in)  :: xgamma   ! cos(gamma)
 *
 * Enzyme reverse-mode ABI:
 *   - pot    is active output  → enzyme_dup  (pot, dpot pair)
 *   - smallr is active input   → enzyme_dup  (smallr, dsmalr pair)
 *   - bigR   is active input   → enzyme_dup  (bigR,   dbigR  pair)
 *   - xgamma is active input   → enzyme_dup  (xgamma, dxgamma pair)
 *
 * Parallel to enzyme_bridge.c (H2S/poten_); the same ENZYME_GRAD_POTEN3
 * pattern applies — only the function name changes from poten_ to potv_.
 *
 * Batch layout: row-major (N, 3) — [sr_0, bR_0, xg_0, sr_1, bR_1, xg_1, ...]
 *
 * Exports:
 *   potv_batch(int n, double *coords, double *energies) — energy only
 *   potv_batch_grad(int n, double *coords, double *grads) — gradient only
 */

extern int enzyme_dup;
extern int enzyme_const;
void __enzyme_autodiff(void *, ...);

/* ── Forward declaration ─────────────────────────────────────────────────── */
/* Fortran mangling: subroutine potv → potv_                                  */
void potv_(double *pot, double *smallr, double *bigR, double *xgamma);

/* ── Macros for common arities ───────────────────────────────────────────── *
 * (duplicated from enzyme_bridge.c so this file is self-contained)           *
 *                                                                             *
 * ENZYME_GRAD_POTEN3(fn) generates:                                           *
 *   void fn##_grad(double *f,  double *df,                                    *
 *                  double *r1, double *dr1,                                   *
 *                  double *r2, double *dr2,                                   *
 *                  double *r3, double *dr3)                                   *
 *                                                                             *
 * Caller must:                                                                 *
 *   - set *df = 1.0       (reverse-mode seed)                                 *
 *   - zero-initialise all dr* arrays (gradient accumulators)                  *
 * ─────────────────────────────────────────────────────────────────────────── */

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

/* ── Gradient wrapper ────────────────────────────────────────────────────── */
/* potv_(pot, smallr, bigR, xgamma) — 3 coordinate inputs                    */
ENZYME_GRAD_POTEN3(potv_)

/* ── Batch wrappers ──────────────────────────────────────────────────────── */

void potv_batch(int n, double *coords, double *energies)
{
    int i;
    for (i = 0; i < n; i++) {
        double sr  = coords[3*i    ];
        double bR  = coords[3*i + 1];
        double xg  = coords[3*i + 2];
        potv_(&energies[i], &sr, &bR, &xg);
    }
}

void potv_batch_grad(int n, double *coords, double *grads)
{
    int i;
    for (i = 0; i < n; i++) {
        double pot  = 0.0, dpot  = 1.0;   /* reverse-mode seed dpot = 1 */
        double sr   = coords[3*i    ],  dsr  = 0.0;
        double bR   = coords[3*i + 1],  dbR  = 0.0;
        double xg   = coords[3*i + 2],  dxg  = 0.0;
        potv__grad(&pot,  &dpot,
                   &sr,   &dsr,
                   &bR,   &dbR,
                   &xg,   &dxg);
        grads[3*i    ] = dsr;
        grads[3*i + 1] = dbR;
        grads[3*i + 2] = dxg;
    }
}
