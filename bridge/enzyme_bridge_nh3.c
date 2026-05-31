/*
 * enzyme_bridge_nh3.c
 *
 * Enzyme bridge for the NH3 Polyansky (2016) PES with signature:
 *
 *   subroutine poten_nh3_(pot, r1, r2, r3, a4, a5, a6)
 *     double precision, intent(out) :: pot   ! energy in cm⁻¹
 *     double precision, intent(in)  :: r1    ! N-H1 bond length [Å]
 *     double precision, intent(in)  :: r2    ! N-H2 bond length [Å]
 *     double precision, intent(in)  :: r3    ! N-H3 bond length [Å]
 *     double precision, intent(in)  :: a4    ! local(4)=alpha3 (H1-N-H2) [rad]
 *     double precision, intent(in)  :: a5    ! local(5)=alpha2 (H1-N-H3) [rad]
 *     double precision, intent(in)  :: a6    ! local(6)=alpha1 (H2-N-H3) [rad]
 *
 * Enzyme reverse-mode ABI:
 *   - pot is active output  → enzyme_dup  (pot, dpot pair)
 *   - r1..a6 are active inputs → enzyme_dup pairs each
 *
 * Parallel to enzyme_bridge_hcn.c (3-DOF HCN); extends to 6-DOF NH3.
 *
 * Batch layout: row-major (N, 6) — [r1_0, r2_0, r3_0, a4_0, a5_0, a6_0, ...]
 *
 * Exports:
 *   poten_nh3_batch(int n, double *coords, double *energies) — energy only
 *   poten_nh3_batch_grad(int n, double *coords, double *grads) — gradient only
 */

extern int enzyme_dup;
extern int enzyme_const;
void __enzyme_autodiff(void *, ...);

/* ── Forward declaration ─────────────────────────────────────────────────── */
/* Fortran mangling: subroutine poten_nh3_ → poten_nh3_                       */
void poten_nh3_(double *pot,
                double *r1, double *r2, double *r3,
                double *a4, double *a5, double *a6);

/* ── Gradient macro for 6-input Fortran subroutine ──────────────────────── *
 *                                                                            *
 * ENZYME_GRAD_POTEN6(fn) generates:                                          *
 *   void fn##_grad(double *f,  double *df,                                   *
 *                  double *c1, double *dc1,                                  *
 *                  double *c2, double *dc2,                                  *
 *                  double *c3, double *dc3,                                  *
 *                  double *c4, double *dc4,                                  *
 *                  double *c5, double *dc5,                                  *
 *                  double *c6, double *dc6)                                  *
 *                                                                            *
 * Caller must:                                                                *
 *   - set *df = 1.0       (reverse-mode seed)                                *
 *   - zero-initialise all dc* arrays (gradient accumulators)                 *
 * ─────────────────────────────────────────────────────────────────────────── */

#define ENZYME_GRAD_POTEN6(fn)                                   \
void fn##_grad(double *f,  double *df,                           \
               double *c1, double *dc1,                          \
               double *c2, double *dc2,                          \
               double *c3, double *dc3,                          \
               double *c4, double *dc4,                          \
               double *c5, double *dc5,                          \
               double *c6, double *dc6)                          \
{                                                                \
    __enzyme_autodiff((void *)fn,                                \
                      enzyme_dup, f,  df,                        \
                      enzyme_dup, c1, dc1,                       \
                      enzyme_dup, c2, dc2,                       \
                      enzyme_dup, c3, dc3,                       \
                      enzyme_dup, c4, dc4,                       \
                      enzyme_dup, c5, dc5,                       \
                      enzyme_dup, c6, dc6);                      \
}

/* ── Gradient wrapper ────────────────────────────────────────────────────── */
/* poten_nh3_(pot, r1, r2, r3, a4, a5, a6) — 6 coordinate inputs             */
ENZYME_GRAD_POTEN6(poten_nh3_)

/* ── Batch wrappers ──────────────────────────────────────────────────────── */

void poten_nh3_batch(int n, double *coords, double *energies)
{
    int i;
    for (i = 0; i < n; i++) {
        double r1 = coords[6*i    ];
        double r2 = coords[6*i + 1];
        double r3 = coords[6*i + 2];
        double a4 = coords[6*i + 3];
        double a5 = coords[6*i + 4];
        double a6 = coords[6*i + 5];
        poten_nh3_(&energies[i], &r1, &r2, &r3, &a4, &a5, &a6);
    }
}

void poten_nh3_batch_grad(int n, double *coords, double *grads)
{
    int i;
    for (i = 0; i < n; i++) {
        double pot = 0.0, dpot = 1.0;   /* reverse-mode seed dpot = 1 */
        double r1  = coords[6*i    ],  dr1  = 0.0;
        double r2  = coords[6*i + 1],  dr2  = 0.0;
        double r3  = coords[6*i + 2],  dr3  = 0.0;
        double a4  = coords[6*i + 3],  da4  = 0.0;
        double a5  = coords[6*i + 4],  da5  = 0.0;
        double a6  = coords[6*i + 5],  da6  = 0.0;
        poten_nh3__grad(&pot, &dpot,
                        &r1,  &dr1,
                        &r2,  &dr2,
                        &r3,  &dr3,
                        &a4,  &da4,
                        &a5,  &da5,
                        &a6,  &da6);
        grads[6*i    ] = dr1;
        grads[6*i + 1] = dr2;
        grads[6*i + 2] = dr3;
        grads[6*i + 3] = da4;
        grads[6*i + 4] = da5;
        grads[6*i + 5] = da6;
    }
}
