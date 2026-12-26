#ifndef ICEMAN_V4_H
#define ICEMAN_V4_H

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

/* Flat C ABI. All inputs are row major, outputs are caller-owned.
   dims = G,n,p,patients,plates,q,r,cap. offsets[patients+1] delimit
   contiguous patient blocks. plate[n] is zero based. curves[G,2] hold
   limit and noise. L[r,p] tests the original fixed effects.
   beta,se[G,r], stats[3,G] (t or F, p, BH), re[G,q*q+1] (Sigma, tau),
   alignment[r,cap+1] (omega followed by alpha), status[G], k[1], df[1]. */
int ice_unified_v4_c(const int *dims, const double *y, const double *x,
                     const int *offsets, const int *plate, const double *z,
                     const double *L, const double *curves, double *beta,
                     double *se, double *stats, double *re, double *alignment,
                     int *status, int *k, double *df);

/* Same fit with per-protein denominator df_test[G] (zero if masked).
   df[1] is the complete-design ceiling for both entry points. */
int ice_unified_v4_rows_c(const int *dims, const double *y, const double *x,
                     const int *offsets, const int *plate, const double *z,
                     const double *L, const double *curves, double *beta,
                     double *se, double *stats, double *re, double *alignment,
                     int *status, int *k, double *df, double *df_test);

/* Optional binary controls[G] for alignment. Set anchor_factors to
   restrict extraction too. risk[3,r] = joint R2, attenuation, IRLS fallback. */
int ice_unified_v41_c(const int *dims, const double *y, const double *x,
                     const int *offsets, const int *plate, const double *z,
                     const double *L, const double *curves, double *beta,
                     double *se, double *stats, double *re, double *alignment,
                     int *status, int *k, double *df, double *df_test,
                     const int *controls, int anchor_factors, double *risk);

/* curves[n,3] = logistic intercept, slope, ceiling. NULL for complete Y.
   out[10,G] = beta, se, signed root, LR, df, p, BH, d_obs, d_eff, refined.
   status[G], selected[1]. Family 0 auto, 1 lognormal, 2 Weibull. */
int ice_survival_v4_c(int G, int n, int p, int family, const double *y,
                      const double *time, const double *event, const double *x,
                      const double *curves, double *out, int *status, int *selected);
int ice_unified_v41_c_receipt(const int *dims, const double *y, const double *x,
                     const int *offsets, const int *plate, const double *z,
                     const double *L, const double *curves, double *beta,
                     double *se, double *stats, double *re, double *alignment,
                     int *status, int *k, double *df, double *df_test,
                     const int *controls, int anchor_factors, double *risk, double *receipt);
int ice_survival_v4_c_receipt(int G, int n, int p, int family, const double *y,
                      const double *time, const double *event, const double *x,
                      const double *curves, double *out, int *status, int *selected, double *receipt);
#endif
