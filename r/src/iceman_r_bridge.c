/* Native bindings to the locked ICE v8 ABI. All buffers are in C order.
 * The caller owns the inputs. Attach each new output immediately to the
 * protected result so later allocations and interrupts are safe. */
#define R_NO_REMAP
/* R 4.4 uses an anonymous C11 struct in Rcomplex, unused here. */
#define R_LEGACY_RCOMPLEX
#include <R.h>
#include <R_ext/Rdynload.h>
#include <R_ext/Visibility.h>
#include <Rinternals.h>
#include "iceman_v4.h"
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#define MAX_N_LIMIT INT_MAX

static int scalar(SEXP x, int lo, int hi, const char *name) {
    if (XLENGTH(x) != 1 || !(Rf_isNumeric(x) || Rf_isLogical(x)))
        Rf_error("Expected scalar %s", name);
    double a = Rf_asReal(x);
    if (!R_FINITE(a) || a < lo || a > hi || a != (int)a)
        Rf_error("Invalid %s", name);
    return (int)a;
}
static double value(SEXP x, const char *name) {
    if (!Rf_isNumeric(x) || XLENGTH(x) != 1 || !R_FINITE(Rf_asReal(x)))
        Rf_error("Expected finite %s", name);
    return Rf_asReal(x);
}
static const void *input(SEXP x, SEXPTYPE type, R_xlen_t n, const char *name) {
    if ((SEXPTYPE)TYPEOF(x) != type || XLENGTH(x) != n)
        Rf_error("Invalid type or length for %s", name);
    if (type == REALSXP)
        return REAL_RO(x);
    if (type == INTSXP)
        return INTEGER_RO(x);
    if (type == LGLSXP)
        return LOGICAL_RO(x);
    Rf_error("Unsupported native input type for %s", name);
}
static void *output(SEXP res, int i, SEXPTYPE type, R_xlen_t n) {
    const size_t width = type == REALSXP ? sizeof(double) : sizeof(int);
    if (n < 0 || n > R_XLEN_T_MAX || (uint64_t)n > SIZE_MAX / width)
        Rf_error("Native output exceeds R allocation limits");
    SEXP x = PROTECT(Rf_allocVector(type, n));
    SET_VECTOR_ELT(res, i, x);
    void *ptr = type == REALSXP ? (void *)REAL(x)
              : type == INTSXP  ? (void *)INTEGER(x)
              : type == LGLSXP  ? (void *)LOGICAL(x) : NULL;
    if (!ptr) {
        UNPROTECT(1);
        Rf_error("Unsupported native output type");
    }
    /* Some kernels only fill a prefix after duplicate pooling or rank reduction. */
    memset(ptr, 0, (size_t)n * width);
    UNPROTECT(1);
    return ptr;
}
static SEXP result(int n, const char **names) {
    SEXP res = PROTECT(Rf_allocVector(VECSXP, n)), keys = PROTECT(Rf_allocVector(STRSXP, n));
    for (int i = 0; i < n; ++i)
        SET_STRING_ELT(keys, i, Rf_mkChar(names[i]));
    Rf_setAttrib(res, R_NamesSymbol, keys);
    UNPROTECT(2);
    return res;
}

/* Match the v7 reference's fixed seed-42 PCG64 permutation. Four
 * little-endian 32-bit limbs keep the 128-bit update portable in C99. */
static uint64_t next64(uint32_t s[4]) {
    const uint32_t mul[] = {0x9fccf645, 0x4385df64, 0x1fc65da4, 0x2360ed05};
    uint32_t t[] = {0x8d25abff, 0x66caf2e2, 0xc9a8416e, 0xfa505436};
    for (int i = 0; i < 4; i++) {
        uint64_t carry = 0;
        for (int j = 0; i + j < 4; j++) {
            uint64_t x = (uint64_t)s[i] * mul[j] + t[i + j] + carry;
            t[i + j] = (uint32_t)x;
            carry = x >> 32;
        }
    }
    memcpy(s, t, sizeof(t));
    uint64_t x = ((uint64_t)(s[1] ^ s[3]) << 32) | (s[0] ^ s[2]);
    unsigned r = s[3] >> 26;
    return (x >> r) | (x << ((64 - r) & 63));
}
static int *make_folds(const double *t, const double *df, int G) {
    int m = 0;
    for (int i = 0; i < G; i++)
        if (R_FINITE(t[i]) && R_FINITE(df[i]) && df[i] > 0)
            m++;
    if (m < 50)
        return NULL;
    int *perm = (int *)R_alloc(m, sizeof(int)), *fold = (int *)R_alloc(m, sizeof(int));
    uint32_t s[] = {0x68860ac8, 0xacbc7c9d, 0x98798f2a, 0xcea44f67};
    for (int i = 0; i < m; i++)
        perm[i] = i;
    int upper = 0;
    uint64_t bits = 0;
    for (int i = m - 1; i > 0; i--) {
        uint32_t mask = (uint32_t)i, j;
        for (int k = 1; k <= 16; k *= 2)
            mask |= mask >> k;
        do {
            if (!upper)
                bits = next64(s);
            j = (uint32_t)(upper ? bits >> 32 : bits) & mask;
            upper = !upper;
        } while (j > (uint32_t)i);
        int tmp = perm[i];
        perm[i] = perm[j];
        perm[j] = tmp;
    }
    for (int i = 0; i < m; i++)
        fold[perm[i]] = i % 5;
    return fold;
}

int pairwise_mode_sync_shorth_v8_c(const double *P0, const int *k_per_prot, int G, int N, int min_k,
                                   int min_overlap, double shorth_frac, double *out_shifts);
int oof_shorth_sync_v8_c(const double *Y_in, const int *starts, const int *ends, int M, int G,
                         int N, int n_bins, int n_iter, double shorth_frac, double pw_shorth_frac,
                         double smooth_lambda, double r_cross_gate, double rms_gate,
                         double sv2_ratio_gate, int force_apply, double *out_Y_norm,
                         double *out_cell_shifts, double *out_diag6);
int fit_ion_var_prior_v8_c(const double *Yn_hard, const double *ion_ss, const double *ion_df,
                           const double *qc_sorted, const int *starts, const int *ends, int M,
                           int G, int N, int enforce_k1_floor, double *out_im_safe,
                           double *out_s0_geom, double *out_jensen_mult, int *out_n_valid);
int fit_cell_var_oof_v8_c(const double *Yn_hard, const double *im_safe, const double *sig2_base,
                          const double *cell_resid, const double *cell_sc, const double *cf_sorted,
                          const int *starts, const int *ends, int M, int G, int N, int D,
                          int cross_fit, int enforce_k1_floor, double *out_sig2_cell,
                          int *out_applied, int *out_min_fold_cells);
int fit_ovc_eb_v8_c(const double *s2_rep, const double *df_rep, const double *v_tech_bar,
                    const double *ave_expr, const int *k_eff, int G, double g_clin, double p_lo,
                    double p_hi, double gamma_floor, double brentq_xtol, double *out_sigma0,
                    double *out_tau0_sq, double *out_d0_base, double *out_d0_eff,
                    double *out_scalars6);
int estimate_prot_mcar_beta_v8_c(const double *eta_obs, const int *obs_runs, const int *k_eff,
                                 double dpc_alpha, double dpc_beta, double dpc_pi0, int G, int N,
                                 double *out_bb_alpha, double *out_bb_beta);
int ice_ortho_lrt(int stride, const double *Y_ion, const double *Q_sub, const double *alpha_ion,
                 const double *pi_ion, const double *sigma2_cell, const int *keep_ion,
                 const int *prot_starts, const int *prot_ends, int M, const double *eta_obs,
                 const double *v_tech_diag, const double *V_tech_full, int use_full_schur,
                 int use_ascertainment, double rho_miss, const double *rho_miss_vec,
                 const int *obs_runs, const double *tau_tilde_sq, double gamma_scale,
                 const double *dpc_alpha, const double *dpc_beta, const double *dpc_pi0,
                 const double *decoy_mu, const double *decoy_var, const double *X_null, int p_null,
                 const double *v_contrast, double tau_delta, const double *protein_offset,
                 const double *protein_offset_var, double bb_alpha, double bb_beta,
                 const double *gh_z, const double *gh_log_w, int Q, int G, int N, double *out_delta,
                 double *out_se, double *out_lrt, int *out_status, const double *robust_df);
int ice_lrt_ptm_v8_c(const double *Y_ion, const double *Q_sub, const double *alpha_ion,
                     const double *pi_ion, const double *sigma2_cell, const int *keep_ion,
                     const int *prot_starts, const int *prot_ends, int M, const double *eta_obs,
                     const double *v_tech_diag, const double *V_tech_full, int use_full_schur,
                     int use_ascertainment, double rho_miss, const double *rho_miss_vec,
                     const int *obs_runs, const double *tau_tilde_sq, double gamma_scale,
                     const double *dpc_alpha, const double *dpc_beta, const double *dpc_pi0,
                     const double *decoy_mu, const double *decoy_var, const double *X_null,
                     int p_null, const double *v_contrast, double tau_delta,
                     const double *protein_offset, const double *protein_offset_var,
                     double bb_alpha, double bb_beta, const double *gh_z, const double *gh_log_w,
                     int Q, int G, int N, double *out_delta, double *out_se, double *out_lrt,
                     int *out_status);
int dcov_bh_v8_c(const double *t_stat, const double *df_eff, const double *p_bh,
                 const double *cov_in, const int *k_eff, const int *cap_w1_mask,
                 const int *folds_in, int G, int D_cov, double alpha, double w_lo, double w_hi,
                 int dir_min_sym_calls, int cov_min_sym_calls, uint64_t seed, int use_mcbky,
                 int mcbky_min_k, double mcbky_eta_damp, double *out_w_dcov, double *out_p_dcov,
                 double *out_q_stage1, double *out_q_dcov, int *out_dir_active,
                 int *out_mcbky_active, int *out_mcbky_r1, double *out_mcbky_gamma,
                 int *out_mcbky_n_elig);

int prelim_profiles_c(const double *Y_ion, const int *prot_starts, const int *prot_ends, int M,
                      int G, int N, double *out_P0);
int ion_medpolish_resid_c(const double *Y_ion, const int *prot_starts, const int *prot_ends, int M,
                          int G, int N, double *out_ion_ss, double *out_ion_df,
                          double *out_cell_resid, double *out_cell_df_scale);
int huber_schur_v6_c_packed(int stride, const double *Y_ion, const double *sigma2_cell, const double *s0_prior_ion,
                     const double *pi_ion, const int *prot_starts, const int *prot_ends,
                     const double *grp, int M, int G, int N, double huber_k, double t_df_polish,
                     double bridge_sigma_alpha_sq, double *out_eta_obs, double *out_v_tech_diag,
                     double *out_V_tech_full, int *out_obs_runs, double *out_alpha_ion,
                     int *out_keep_ion, int *out_k_eff, double *out_phi_int, double *out_df_int,
                     double *out_U_xi, double *out_ms_pw_raw, double *out_df_pw,
                     double *out_ms_pc_raw, double *out_df_pc, double *out_c_omega,
                     double *out_phi_pw, int *out_huber_status, double *out_huber_score_err,
                     int *out_is_bridged);
int canonical_glm_reparam_c(const double *X_design, const double *c_contrast, int N, int P,
                            double *out_X_null, int *out_p_null, double *out_v_contrast);
int f_sf_vec_v7_c(const double *x, double df1, const double *df2, int n, double *out_p);
int fit_smooth_trend_1d_v7_c(const double *x, const double *y, const double *w, int n, int n_knots,
                             double *out_grid64, double *out_pred64);
int pairwise_mode_sync_v7_c(const double *P0, const int *k_per_prot, int G, int N, int min_k,
                            int min_overlap, double *out_shifts);
int smooth_shorth_sync_v7_c(const double *Y_in, const int *starts, const int *ends, int M, int G,
                            int N, int n_bins, int n_iter, double shorth_frac, double smooth_lambda,
                            double rms_gate, double f_poly_gate, double lag1_gate,
                            double sv2_ratio_gate, int force_apply, double *out_Y_norm,
                            double *out_cell_shifts, double *out_diag6);
int pool_and_collinearity_v7_c(const double *Y_in, const double *Y_hard_in, const int *starts_in,
                               const int *ends_in, const double *qc_in, const double *cf_in,
                               int D_cf, const double *cs_in, const double *qsub_in, int M, int G,
                               int N, double *out_Y, double *out_Y_hard, int *out_starts,
                               int *out_ends, double *out_qc, double *out_cf, double *out_cs,
                               double *out_qsub, int *out_M_new, int *out_n_collapsed);
int compute_collinearity_all_v7_c(const double *Yn_hard, const double *sig2_cell, const int *starts,
                                  const int *ends, int M, int G, int N, double *out_k_indep,
                                  double *out_rho_col);
int compute_2group_resid_tech_var_v7_c_packed(int stride, const double *W_full, const double *w_diag,
                                       const int *obs_runs, const int *is_A, int G, int N,
                                       double *out_v_tech_rep, double *out_v_tech_sym,
                                       double *out_v_tech_hc2);
int compute_glm_resid_tech_var_v2_c_packed(int stride, const double *eta_obs, const double *W_full,
                                    const double *w_diag, const int *obs_runs, const double *Xn,
                                    int p_null, const double *vc, int G, int N, double *out_df_rep,
                                    double *out_s2_rep, double *out_v_tech_rep,
                                    double *out_v_tech_sym, double *out_v_tech_hc2,
                                    int *out_is_obs_estimable, double *out_norm2_vc_perp,
                                    int *out_b2_hc2, double *out_vhc2, double *out_vols, double *out_bf);
int stratified_mode_sync_v7_c(const double *Y_hard, const double *P0, const int *starts,
                              const int *ends, int M, int G, int N, int n_bins, int min_k,
                              double *out_cell_shifts, double *out_mean_shifts);
int fit_d0_mixed_df_winsor_v7_c(const double *e_raw, const double *dfv, int n_v, double p_lo,
                                double p_hi, double d0_min, double d0_max, double brentq_xtol,
                                double *out_d0_eb, double *out_bias_corr);
int fit_dpc_12start_v7_c(const double *Yn, const int *starts, const int *ends, const double *P0,
                         int M, int G, int N, double anchor_kappa, double *out_alpha_s,
                         double *out_beta_s, double *out_pi0_s, double *out_globals4,
                         int *out_is_saturated);
int estimate_rho_miss_gh7_v7_c(const double *Yn_hard, const int *starts, const int *ends,
                               const double *eta_obs, const int *obs_runs, const double *v_diag,
                               const double *alpha_ion, const int *keep_ion,
                               const double *sig2_cell, const double *dpc_alpha,
                               const double *dpc_beta, const double *dpc_pi0, double tau0_med,
                               int M, int G, int N, double *out_rho3);
int estimate_per_prot_rho_eb_v7_c(const double *Yn_hard, const int *starts, const int *ends,
                                  const double *eta_obs, const int *obs_runs, const double *v_diag,
                                  const double *alpha_ion, const int *keep_ion,
                                  const double *sig2_cell, const double *dpc_alpha,
                                  const double *dpc_beta, const double *dpc_pi0, double tau0_med,
                                  double rho_global, double h_clin, double prior_c0, int M, int G,
                                  int N, double *out_rho_vec);
int bh_adjust_v7_c(const double *pvals, int n, double *out_q);
int project_box_simplex_mean1_v7_c(const double *raw_w, int n, double lo, double hi, double *out_w);
int mc_stopped_bky_v7_c(const double *p_w, const int *k_eff, int G, double alpha, int min_k_adapt,
                        double eta_damp, double *out_q_stage1, double *out_q_mcbky, int *out_active,
                        int *out_r1, double *out_gamma, int *out_n_elig);
int digamma_vec_v7_c(const double *z, int n, double *out);
int trigamma_vec_v7_c(const double *z, int n, double *out);
int t_sf_two_sided_vec_v7_c(const double *t_stat, const double *df, int n, double *out);
int scale_or_blend_w_tech_v7_c_packed(int stride, const double *V_full, const double *v_diag, const double *U_xi,
                               const int *obs_runs, const double *scale_g, const double *rho_g,
                               int G, int N, double *out_W_tech, double *out_w_diag);

static SEXP iceman_prelim_profiles(SEXP a_Y_ion, SEXP a_prot_starts, SEXP a_prot_ends, SEXP a_M,
                                   SEXP a_G, SEXP a_N) {
    int M = scalar(a_M, 1, 2000000000, "M");
    int G = scalar(a_G, 1, 2000000000, "G");
    int N = scalar(a_N, 2, MAX_N_LIMIT, "N");
    if ((double)M * N > R_XLEN_T_MAX)
        Rf_error("Matrix too large");
    const double *Y_ion = input(a_Y_ion, REALSXP, (R_xlen_t)M * N, "Y_ion");
    const int *prot_starts = input(a_prot_starts, INTSXP, G, "prot_starts");
    const int *prot_ends = input(a_prot_ends, INTSXP, G, "prot_ends");
    const char *names[] = {"P0"};
    SEXP res = PROTECT(result(1, names));
    double *out_P0 = output(res, 0, REALSXP, (R_xlen_t)G * N);
    int rc = prelim_profiles_c(Y_ion, prot_starts, prot_ends, M, G, N, out_P0);
    if (rc)
        Rf_error("prelim_profiles_c failed (status %d)", rc);
    UNPROTECT(1);
    return res;
}

static SEXP iceman_ion_medpolish_resid(SEXP a_Y_ion, SEXP a_prot_starts, SEXP a_prot_ends, SEXP a_M,
                                       SEXP a_G, SEXP a_N) {
    int M = scalar(a_M, 1, 2000000000, "M");
    int G = scalar(a_G, 1, 2000000000, "G");
    int N = scalar(a_N, 2, MAX_N_LIMIT, "N");
    if ((double)M * N > R_XLEN_T_MAX)
        Rf_error("Matrix too large");
    const double *Y_ion = input(a_Y_ion, REALSXP, (R_xlen_t)M * N, "Y_ion");
    const int *prot_starts = input(a_prot_starts, INTSXP, G, "prot_starts");
    const int *prot_ends = input(a_prot_ends, INTSXP, G, "prot_ends");
    const char *names[] = {"ion_ss", "ion_df", "cell_resid", "cell_df_scale"};
    SEXP res = PROTECT(result(4, names));
    double *out_ion_ss = output(res, 0, REALSXP, M);
    double *out_ion_df = output(res, 1, REALSXP, M);
    double *out_cell_resid = output(res, 2, REALSXP, (R_xlen_t)M * N);
    double *out_cell_df_scale = output(res, 3, REALSXP, (R_xlen_t)M * N);
    int rc = ion_medpolish_resid_c(Y_ion, prot_starts, prot_ends, M, G, N, out_ion_ss, out_ion_df,
                                   out_cell_resid, out_cell_df_scale);
    if (rc)
        Rf_error("ion_medpolish_resid_c failed (status %d)", rc);
    UNPROTECT(1);
    return res;
}

static int covariance_width(SEXP x, int g, int n) {
    if ((R_xlen_t)g > R_XLEN_T_MAX / n)
        Rf_error("Invalid covariance dimensions");
    R_xlen_t runs = (R_xlen_t)g * n;
    /* Validate the complete CSR row table before exposing it to C. */
    if (n>128 && XLENGTH(x)!=runs && (runs > R_XLEN_T_MAX / 5 || XLENGTH(x) != (R_xlen_t)5 * runs) &&
        TYPEOF(x)==REALSXP && XLENGTH(x)>g &&
        (XLENGTH(x)-g-1)%n==0 && REAL(x)[0]==0) {
        const double *a=REAL(x);
        for(int i=0;i<g;i++){
            double width=a[i+1]-a[i];
            if(!R_FINITE(width) || width<5 || width>INT_MAX || width!=(int)width ||
               (((int)width-2)%3 && (width<69 || (int)width%3))) Rf_error("Invalid covariance offsets");
        }
        if(a[g]!=(XLENGTH(x)-g-1)/n) Rf_error("Invalid covariance length");
        for(int i=0;i<g;i++) if((int)(a[i+1]-a[i])%3==0){
            const double *row=a+g+1+((R_xlen_t)a[i+1]-64)*n;
            for(R_xlen_t j=0;j<64*(R_xlen_t)n;j+=2)
                if(!(row[j]>=0 && row[j]<=n && row[j]==(int)row[j]))
                    Rf_error("Invalid plex neighbour");
        }
        return -1;
    }
    R_xlen_t w=XLENGTH(x)/runs;
    if (XLENGTH(x)%runs || w>n || (w<n && w<5 && w!=1))
        Rf_error("Invalid covariance dimensions");
    return (int)w;
}

static SEXP iceman_huber_schur(SEXP a_Y_ion, SEXP a_sigma2_cell, SEXP a_s0_prior_ion,
                               SEXP a_prot_starts, SEXP a_prot_ends, SEXP a_grp, SEXP a_M, SEXP a_G,
                               SEXP a_N, SEXP a_t_df_polish, SEXP a_bridge_sigma_alpha_sq, SEXP a_width) {
    int M = scalar(a_M, 1, 2000000000, "M");
    int G = scalar(a_G, 1, 2000000000, "G");
    int N = scalar(a_N, 2, MAX_N_LIMIT, "N");
    double t_df_polish = value(a_t_df_polish, "t_df_polish");
    int width = scalar(a_width, -2, N, "width");
    if(width!=N && width<5 && !(width<0 && N>128)) Rf_error("Invalid width");
    double rows=width<0 ? (width==-2 ? 66. : 2.)*G+3.*M : (double)G*width;
    if(rows*N+G+1>R_XLEN_T_MAX) Rf_error("Covariance too large");
    R_xlen_t length=(R_xlen_t)rows*N+(width<0 ? (R_xlen_t)G+1 : 0);
    double bridge_sigma_alpha_sq = value(a_bridge_sigma_alpha_sq, "bridge_sigma_alpha_sq");
    if ((double)M * N > R_XLEN_T_MAX)
        Rf_error("Matrix too large");
    const double *Y_ion = input(a_Y_ion, REALSXP, (R_xlen_t)M * N, "Y_ion");
    const double *sigma2_cell = input(a_sigma2_cell, REALSXP, (R_xlen_t)M * N, "sigma2_cell");
    const double *s0_prior_ion = input(a_s0_prior_ion, REALSXP, M, "s0_prior_ion");
    const int *prot_starts = input(a_prot_starts, INTSXP, G, "prot_starts");
    const int *prot_ends = input(a_prot_ends, INTSXP, G, "prot_ends");
    const double *grp = a_grp == R_NilValue ? NULL : input(a_grp, REALSXP, N, "grp");
    const char *names[] = {"eta_obs",   "v_tech_diag",  "V_tech_full",     "obs_runs",  "alpha_ion",
                           "keep_ion",  "k_eff",        "phi_int",         "df_int",    "U_xi",
                           "ms_pw_raw", "df_pw",        "ms_pc_raw",       "df_pc",     "c_omega",
                           "phi_pw",    "huber_status", "huber_score_err", "is_bridged"};
    SEXP res = PROTECT(result(19, names));
    double *out_eta_obs = output(res, 0, REALSXP, (R_xlen_t)G * N);
    double *out_v_tech_diag = output(res, 1, REALSXP, (R_xlen_t)G * N);
    double *out_V_tech_full = output(res, 2, REALSXP, length);
    int *out_obs_runs = output(res, 3, INTSXP, (R_xlen_t)G * N);
    double *out_alpha_ion = output(res, 4, REALSXP, M);
    int *out_keep_ion = output(res, 5, INTSXP, M);
    int *out_k_eff = output(res, 6, INTSXP, G);
    double *out_phi_int = output(res, 7, REALSXP, G);
    double *out_df_int = output(res, 8, REALSXP, G);
    double *out_U_xi = width<0 ? out_V_tech_full : output(res, 9, REALSXP, length);
    if(width<0) SET_VECTOR_ELT(res,9,VECTOR_ELT(res,2));
    double *out_ms_pw_raw = output(res, 10, REALSXP, G);
    double *out_df_pw = output(res, 11, REALSXP, G);
    double *out_ms_pc_raw = output(res, 12, REALSXP, G);
    double *out_df_pc = output(res, 13, REALSXP, G);
    double *out_c_omega = output(res, 14, REALSXP, G);
    double *out_phi_pw = output(res, 15, REALSXP, G);
    int *out_huber_status = output(res, 16, INTSXP, G);
    double *out_huber_score_err = output(res, 17, REALSXP, G);
    int *out_is_bridged = output(res, 18, INTSXP, G);
    int rc = huber_schur_v6_c_packed(width == N ? 0 : width, Y_ion, sigma2_cell, s0_prior_ion, NULL, prot_starts, prot_ends, grp,
                              M, G, N, 1.345, t_df_polish, bridge_sigma_alpha_sq, out_eta_obs,
                              out_v_tech_diag, out_V_tech_full, out_obs_runs, out_alpha_ion,
                              out_keep_ion, out_k_eff, out_phi_int, out_df_int, out_U_xi,
                              out_ms_pw_raw, out_df_pw, out_ms_pc_raw, out_df_pc, out_c_omega,
                              out_phi_pw, out_huber_status, out_huber_score_err, out_is_bridged);
    if (rc)
        Rf_error("huber_schur_v6_c failed (status %d)", rc);
    UNPROTECT(1);
    return res;
}

static SEXP iceman_canonical_glm_reparam(SEXP a_X_design, SEXP a_c_contrast, SEXP a_N, SEXP a_P) {
    int N = scalar(a_N, 2, MAX_N_LIMIT, "N");
    int P = scalar(a_P, 1, MAX_N_LIMIT, "P");
    const double *X_design = input(a_X_design, REALSXP, (R_xlen_t)N * P, "X_design");
    const double *c_contrast = input(a_c_contrast, REALSXP, P, "c_contrast");
    const char *names[] = {"X_null", "p_null", "v_contrast"};
    SEXP res = PROTECT(result(3, names));
    double *out_X_null = output(res, 0, REALSXP, (R_xlen_t)N * P);
    int *out_p_null = output(res, 1, INTSXP, 1);
    double *out_v_contrast = output(res, 2, REALSXP, N);
    int rc =
        canonical_glm_reparam_c(X_design, c_contrast, N, P, out_X_null, out_p_null, out_v_contrast);
    if (rc)
        Rf_error("canonical_glm_reparam_c failed (status %d)", rc);
    UNPROTECT(1);
    return res;
}

int iceman_omnibus_adjust(int G, int D, const double *cov,
                                             const int *cap, double *o);
int iceman_omnibus_coordinates(int n, int p, const double *x, const double *c, double *out);
int iceman_omnibus_anchor(int n, int p, int q,
                                             const double *x, const double *l,
                                             const double *anchor,
                                             double *out);
int iceman_omnibus_precursor(
    int layout, const double *Y_ion, const double *Q_sub,
    const double *alpha_ion, const double *pi_ion, const double *sigma2_cell,
    const int *keep_ion, const int *prot_starts, const int *prot_ends, int M,
    const double *eta_obs, const double *v_tech_diag, const double *V_tech_full,
    int use_full_schur, int use_ascertainment, double rho_miss,
    const double *rho_miss_vec, const int *obs_runs, const double *tau_tilde_sq,
    double gamma_scale, const double *dpc_alpha, const double *dpc_beta,
    const double *dpc_pi0, const double *decoy_mu, const double *decoy_var,
    const double *X_null, int p_null, const double *v_contrast,
    double tau_delta, const double *protein_offset, /* G x N or NULL */
    const double *protein_offset_var,               /* G x N or NULL */
    double bb_alpha, double bb_beta, const double *gh_z, const double *gh_log_w,
    int gh_count, int G, int N, int p, int q, const double *X, const double *L,
    const double *df, double *out);
int iceman_omnibus_summary(int G, int n, int p, int q,
                                              const double *X, const double *L,
                                              const double *Y,
                                              const double *given, int moderate,
                                              double *diag, double *out,
                                              double *fitted);

static SEXP r_omnibus_summary(SEXP y, SEXP x, SEXP l, SEXP curves, SEXP moderate,
                               SEXP g_, SEXP n_, SEXP p_, SEXP q_) {
    int g = scalar(g_, 1, INT_MAX/16, "G"), n = scalar(n_, 2, 1000000, "N");
    int p = scalar(p_, 1, 32, "P"), q = scalar(q_, 1, p, "q");
    if (g > INT_MAX/n) Rf_error("Summary input too large");
    const char *names[] = {"out", "diag", "fitted"};
    SEXP res = PROTECT(result(3, names));
    double *out = output(res, 0, REALSXP, 5*g);
    double *diag = output(res, 1, REALSXP, 5);
    double *fit = output(res, 2, REALSXP, 2*g);
    int rc = iceman_omnibus_summary(g,n,p,q,input(x,REALSXP,n*p,"design"),
        input(l,REALSXP,q*p,"contrast_matrix"),input(y,REALSXP,g*n,"Y"),
        curves == R_NilValue ? NULL : input(curves,REALSXP,3*n,"dpc"),
        scalar(moderate,0,1,"moderate"),diag,out,fit);
    if (rc) Rf_error("Omnibus failed (%d). Check rank, curves and residual variance", rc);
    UNPROTECT(1);
    return res;
}

int iceman_ns_basis(int,int,const double*,const double*,const double*,double*);
int iceman_full_frame(int,int,int,const double*,const double*,double*);
static SEXP r_ns_basis(SEXP x, SEXP df_, SEXP k, SEXP b) {
    int df=scalar(df_,1,31,"df");
    if (XLENGTH(x)<1 || XLENGTH(x)>1000000) Rf_error("Invalid x length");
    int n=(int)XLENGTH(x);
    SEXP a=PROTECT(Rf_allocVector(REALSXP,n*df));
    if (iceman_ns_basis(n,df,input(x,REALSXP,n,"x"),
        k==R_NilValue ? NULL : input(k,REALSXP,df-1,"knots"),
        b==R_NilValue ? NULL : input(b,REALSXP,2,"boundary_knots"),REAL(a)))
        Rf_error("Expected finite values and distinct internal knots");
    UNPROTECT(1);
    return a;
}

static SEXP r_omnibus_anchor(SEXP x, SEXP l, SEXP anchor, SEXP n_, SEXP p_, SEXP q_) {
    int n = scalar(n_, 2, 1000000, "N"), p = scalar(p_, 1, 32, "P");
    int q = scalar(q_, 1, p, "q");
    /* Original anchor followed by the joint QR of [design; anchor]. */
    SEXP out = PROTECT(Rf_allocVector(REALSXP,(n+2)*p));
    int rc;
    if (q>1) {
        memset(REAL(out),0,sizeof(double)*p);
        rc=iceman_full_frame(n,p,q,input(x,REALSXP,n*p,"design"),
            input(l,REALSXP,q*p,"contrast_matrix"),REAL(out)+p);
    } else rc = iceman_omnibus_anchor(n,p,q,input(x,REALSXP,n*p,"design"),
        input(l,REALSXP,q*p,"contrast_matrix"),
        anchor == R_NilValue ? NULL : input(anchor,REALSXP,p,"calibration_contrast"),REAL(out));
    if (q==1 && !rc) rc = iceman_omnibus_coordinates(n,p,REAL(x),REAL(out),REAL(out)+p);
    if (rc) Rf_error("Invalid omnibus design, contrast rank or calibration contrast");
    UNPROTECT(1);
    return out;
}

static SEXP r_omnibus_adjust(SEXP x, SEXP cov, SEXP cap, SEXP g_, SEXP d_) {
    int g = scalar(g_,1,INT_MAX/16,"G"), d = scalar(d_,1,15,"D");
    input(x,REALSXP,g*5,"out");
    SEXP out = PROTECT(Rf_duplicate(x));
    int rc = iceman_omnibus_adjust(g,d,input(cov,REALSXP,g*d,"covariates"),
        cap == R_NilValue ? NULL : input(cap,INTSXP,g,"cap"),REAL(out));
    if (rc) Rf_error("Omnibus adjustment failed (%d)", rc);
    UNPROTECT(1);
    return out;
}

extern int ice_de_snapshot(int, int, int, int, const double *, const double *,
    const double *, const int *, const int *, const int *, const double *,
    double, const double *, double *);

static int want_snapshot(SEXP x) {
    return Rf_asLogical(Rf_getAttrib(x, Rf_install("receipt"))) == TRUE;
}

static SEXP iceman_ice_lrt(SEXP a_Y_ion, SEXP a_Q_sub, SEXP a_alpha_ion, SEXP a_sigma2_cell,
                           SEXP a_keep_ion, SEXP a_prot_starts, SEXP a_prot_ends, SEXP a_M,
                           SEXP a_eta_obs, SEXP a_v_tech_diag, SEXP a_V_tech_full,
                           SEXP a_use_full_schur, SEXP a_use_ascertainment, SEXP a_rho_miss,
                           SEXP a_rho_miss_vec, SEXP a_obs_runs, SEXP a_tau_tilde_sq,
                           SEXP a_gamma_scale, SEXP a_dpc_alpha, SEXP a_dpc_beta, SEXP a_dpc_pi0,
                           SEXP a_decoy_mu, SEXP a_decoy_var, SEXP a_X_null, SEXP a_p_null,
                           SEXP a_v_contrast, SEXP a_gh_z, SEXP a_gh_log_w, SEXP a_G, SEXP a_N,
                           SEXP a_offset, SEXP a_var, SEXP a_bb, SEXP omnibus, SEXP df_rep) {
    int M = scalar(a_M, 1, 2000000000, "M");
    int use_full_schur = scalar(a_use_full_schur, 0, 1, "use_full_schur");
    int use_ascertainment = scalar(a_use_ascertainment, 0, 1, "use_ascertainment");
    double rho_miss = value(a_rho_miss, "rho_miss");
    double gamma_scale = value(a_gamma_scale, "gamma_scale");
    int p_null = scalar(a_p_null, 0, MAX_N_LIMIT-1, "p_null");
    int G = scalar(a_G, 1, 2000000000, "G");
    int N = scalar(a_N, 2, MAX_N_LIMIT, "N");
    if ((double)M * N > R_XLEN_T_MAX)
        Rf_error("Matrix too large");
    const double *Y_ion = input(a_Y_ion, REALSXP, (R_xlen_t)M * N, "Y_ion");
    const double *Q_sub =
        a_Q_sub == R_NilValue ? NULL : input(a_Q_sub, REALSXP, (R_xlen_t)M * N, "Q_sub");
    const double *alpha_ion = input(a_alpha_ion, REALSXP, M, "alpha_ion");
    const double *sigma2_cell = input(a_sigma2_cell, REALSXP, (R_xlen_t)M * N, "sigma2_cell");
    const int *keep_ion = input(a_keep_ion, INTSXP, M, "keep_ion");
    const int *prot_starts = input(a_prot_starts, INTSXP, G, "prot_starts");
    const int *prot_ends = input(a_prot_ends, INTSXP, G, "prot_ends");
    const double *eta_obs = input(a_eta_obs, REALSXP, (R_xlen_t)G * N, "eta_obs");
    const double *v_tech_diag = input(a_v_tech_diag, REALSXP, (R_xlen_t)G * N, "v_tech_diag");
    /* A plain singleton table has no Schur covariance. The positive
       layout selects the diagonal Woodbury path, which reads no factors. */
    int zero = a_V_tech_full == R_NilValue && !use_full_schur && M == G &&
               N > 256 && omnibus == R_NilValue && p_null == 1;
    int width = zero ? 5 : covariance_width(a_V_tech_full,G,N);
    const double *V_tech_full = zero ? NULL : input(a_V_tech_full, REALSXP, XLENGTH(a_V_tech_full), "V_tech_full");
    const double *rho_miss_vec =
        a_rho_miss_vec == R_NilValue ? NULL : input(a_rho_miss_vec, REALSXP, G, "rho_miss_vec");
    const int *obs_runs = input(a_obs_runs, INTSXP, (R_xlen_t)G * N, "obs_runs");
    const double *tau_tilde_sq = input(a_tau_tilde_sq, REALSXP, G, "tau_tilde_sq");
    const double *dpc_alpha = input(a_dpc_alpha, REALSXP, N, "dpc_alpha");
    const double *dpc_beta = input(a_dpc_beta, REALSXP, N, "dpc_beta");
    const double *dpc_pi0 = input(a_dpc_pi0, REALSXP, N, "dpc_pi0");
    const double *decoy_mu =
        a_decoy_mu == R_NilValue ? NULL : input(a_decoy_mu, REALSXP, N, "decoy_mu");
    const double *decoy_var =
        a_decoy_var == R_NilValue ? NULL : input(a_decoy_var, REALSXP, N, "decoy_var");
    const double *X_null =
        p_null == 0 ? NULL : input(a_X_null, REALSXP, (R_xlen_t)N * p_null, "X_null");
    const double *v_contrast = input(a_v_contrast, REALSXP, N, "v_contrast");
    const double *gh_z = input(a_gh_z, REALSXP, 16, "gh_z");
    const double *gh_log_w = input(a_gh_log_w, REALSXP, 16, "gh_log_w");
    if ((Q_sub != NULL) != (decoy_mu != NULL) || (Q_sub != NULL) != (decoy_var != NULL))
        Rf_error("Incomplete decoy data");
    const double *offset =
        a_offset == R_NilValue ? NULL : input(a_offset, REALSXP, (R_xlen_t)G * N, "protein_offset");
    const double *variance =
        a_var == R_NilValue ? NULL : input(a_var, REALSXP, (R_xlen_t)G * N, "protein_offset_var");
    /* Condition-specific latent variance can be present without a mean offset. */
    const double *bb = input(a_bb, REALSXP, 2, "beta-binomial parameters");
    if (omnibus != R_NilValue) {
        if (TYPEOF(omnibus) != VECSXP || XLENGTH(omnibus) != 4 || G > INT_MAX/16 ||
            N > 1000000 || p_null >= 32) Rf_error("Invalid omnibus arguments");
        int p = p_null+1, q = scalar(VECTOR_ELT(omnibus,0),2,p,"q");
        const double *x = input(VECTOR_ELT(omnibus,1),REALSXP,N*p,"design");
        const double *l = input(VECTOR_ELT(omnibus,2),REALSXP,q*p,"contrast_matrix");
        const double *df = input(VECTOR_ELT(omnibus,3),REALSXP,G,"df");
        SEXP out = PROTECT(Rf_allocVector(REALSXP,5*G));
        int status = iceman_omnibus_precursor(width == N ? 0 : width,
        Y_ion, Q_sub, alpha_ion, NULL, sigma2_cell, keep_ion, prot_starts, prot_ends, M, eta_obs,
        v_tech_diag, V_tech_full, use_full_schur, use_ascertainment, rho_miss, rho_miss_vec,
        obs_runs, tau_tilde_sq, gamma_scale, dpc_alpha, dpc_beta, dpc_pi0, decoy_mu, decoy_var,
        X_null, p_null, v_contrast, 6.0, offset, variance, bb[0], bb[1], gh_z, gh_log_w, 16, G, N,
        p, q, x, l, df, REAL(out));
        if (status) Rf_error("Precursor omnibus failed (%d)",status);
        UNPROTECT(1);
        return out;
    }
    const char *names[] = {"delta", "se", "lrt", "status", "snapshot"};
    int capture = want_snapshot(a_bb);
    SEXP res = PROTECT(result(4+capture, names));
    double *snapshot = capture ? output(res, 4, REALSXP, 5*(R_xlen_t)G + M*(1+2*(R_xlen_t)N)) : NULL;
    double *out_delta = output(res, 0, REALSXP, G);
    double *out_se = output(res, 1, REALSXP, G);
    double *out_lrt = output(res, 2, REALSXP, G);
    int *out_status = output(res, 3, INTSXP, G);
    const double *robust = df_rep == R_NilValue ? NULL : input(df_rep, REALSXP, G, "df_rep");
    if (capture && ice_de_snapshot(width == N ? 0 : width, G, N, M, Y_ion,
            alpha_ion, sigma2_cell, keep_ion, prot_starts, prot_ends,
            use_full_schur ? V_tech_full : NULL, rho_miss, rho_miss_vec, snapshot))
        Rf_error("Could not capture precursor state");
    int rc = ice_ortho_lrt(width == N ? 0 : width,
        Y_ion, Q_sub, alpha_ion, NULL, sigma2_cell, keep_ion, prot_starts, prot_ends, M, eta_obs,
        v_tech_diag, V_tech_full, use_full_schur, use_ascertainment, rho_miss, rho_miss_vec,
        obs_runs, tau_tilde_sq, gamma_scale, dpc_alpha, dpc_beta, dpc_pi0, decoy_mu, decoy_var,
        X_null, p_null, v_contrast, 6.0, offset, variance, bb[0], bb[1], gh_z, gh_log_w, 16, G, N,
        out_delta, out_se, out_lrt, out_status, robust);
    if (rc)
        Rf_error("%s failed (status %d)", offset ? "ice_lrt_ptm_v8_c" : "ice_lrt_v8_c", rc);
    UNPROTECT(1);
    return res;
}

static SEXP iceman_f_sf_vec(SEXP a_x, SEXP a_df1, SEXP a_df2, SEXP a_n) {
    double df1 = value(a_df1, "df1");
    int n = scalar(a_n, 1, 2000000000, "n");
    const double *x = input(a_x, REALSXP, n, "x");
    const double *df2 = input(a_df2, REALSXP, n, "df2");
    const char *names[] = {"p"};
    SEXP res = PROTECT(result(1, names));
    double *out_p = output(res, 0, REALSXP, n);
    int rc = f_sf_vec_v7_c(x, df1, df2, n, out_p);
    if (rc)
        Rf_error("f_sf_vec_v7_c failed (status %d)", rc);
    UNPROTECT(1);
    return res;
}

static SEXP iceman_fit_smooth_trend_1d(SEXP a_x, SEXP a_y, SEXP a_w, SEXP a_n) {
    int n = scalar(a_n, 1, 2000000000, "n");
    const double *x = input(a_x, REALSXP, n, "x");
    const double *y = input(a_y, REALSXP, n, "y");
    const double *w = input(a_w, REALSXP, n, "w");
    const char *names[] = {"grid64", "pred64"};
    SEXP res = PROTECT(result(2, names));
    double *out_grid64 = output(res, 0, REALSXP, 64);
    double *out_pred64 = output(res, 1, REALSXP, 64);
    int rc = fit_smooth_trend_1d_v7_c(x, y, w, n, 4, out_grid64, out_pred64);
    if (rc)
        Rf_error("fit_smooth_trend_1d_v7_c failed (status %d)", rc);
    UNPROTECT(1);
    return res;
}

int ice_ortho_norm(int g, int n, int p, const double *y, const int *count,
                   const double *x, double *shift);
int ortho_disp(int g, int n, const double *grp, const int *obs, const double *eta,
               const double *alpha, const double *beta, double *s2);
int ortho_sparse(int g, int n, const double *miss, const double *delta,
                 double *se, double *lrt, double *scale);

static SEXP r_ortho_disp(SEXP G, SEXP N, SEXP group, SEXP obs, SEXP eta,
                         SEXP alpha, SEXP beta, SEXP s2) {
    int g = scalar(G, 1, INT_MAX, "G"), n = scalar(N, 2, MAX_N_LIMIT, "N");
    R_xlen_t cells = (R_xlen_t)g * n;
    input(s2, REALSXP, g, "s2");
    SEXP out = PROTECT(Rf_duplicate(s2));
    int rc = ortho_disp(g, n, input(group, REALSXP, n, "group"),
        input(obs, INTSXP, cells, "obs"), input(eta, REALSXP, cells, "eta"),
        input(alpha, REALSXP, n, "alpha"), input(beta, REALSXP, n, "beta"), REAL(out));
    if (rc) Rf_error("ortho_disp failed (%d)", rc);
    UNPROTECT(1);
    return out;
}

static SEXP r_ortho_sparse(SEXP G, SEXP N, SEXP missing, SEXP delta, SEXP se, SEXP lrt) {
    int g = scalar(G, 1, INT_MAX, "G"), n = scalar(N, 2, MAX_N_LIMIT, "N");
    const char *names[] = {"se", "lrt"};
    SEXP res = PROTECT(result(2, names));
    double *s = output(res, 0, REALSXP, g), *l = output(res, 1, REALSXP, g), scales[5];
    memcpy(s, input(se, REALSXP, g, "se"), (size_t)g * sizeof(double));
    memcpy(l, input(lrt, REALSXP, g, "lrt"), (size_t)g * sizeof(double));
    int rc = ortho_sparse(g, n, input(missing, REALSXP, g, "missing"),
        input(delta, REALSXP, g, "delta"), s, l, scales);
    if (rc) Rf_error("ortho_sparse failed (%d)", rc);
    UNPROTECT(1);
    return res;
}

static SEXP iceman_pairwise_mode_sync(SEXP a_P0, SEXP a_k_per_prot, SEXP a_G, SEXP a_N, SEXP frac, SEXP design, SEXP columns) {
    int G = scalar(a_G, 1, 2000000000, "G");
    int N = scalar(a_N, 2, MAX_N_LIMIT, "N");
    const double *P0 = input(a_P0, REALSXP, (R_xlen_t)G * N, "P0");
    const int *k_per_prot = input(a_k_per_prot, INTSXP, G, "k_per_prot");
    const char *names[] = {"shifts"};
    SEXP res = PROTECT(result(1, names));
    double *out_shifts = output(res, 0, REALSXP, N);
    int rc = frac == R_NilValue
                 ? pairwise_mode_sync_v7_c(P0, k_per_prot, G, N, 3, 50, out_shifts)
                 : pairwise_mode_sync_shorth_v8_c(P0, k_per_prot, G, N, 3, 50,
                                                  value(frac, "shorth_frac"), out_shifts);
    if (!rc && design != R_NilValue) {
        int p = scalar(columns, 1, N, "design columns");
        rc = ice_ortho_norm(G, N, p, P0, k_per_prot,
                             input(design, REALSXP, (R_xlen_t)N * p, "design"), out_shifts);
    }
    if (rc)
        Rf_error("pairwise normalisation failed (status %d)", rc);
    UNPROTECT(1);
    return res;
}

static SEXP iceman_oof_shorth_sync(SEXP a_Y_in, SEXP a_starts, SEXP a_ends, SEXP a_M, SEXP a_G,
                                   SEXP a_N, SEXP frac) {
    int M = scalar(a_M, 1, 2000000000, "M");
    int G = scalar(a_G, 1, 2000000000, "G");
    int N = scalar(a_N, 2, MAX_N_LIMIT, "N");
    if ((double)M * N > R_XLEN_T_MAX)
        Rf_error("Matrix too large");
    const double *Y_in = input(a_Y_in, REALSXP, (R_xlen_t)M * N, "Y_in");
    const int *starts = input(a_starts, INTSXP, G, "starts");
    const int *ends = input(a_ends, INTSXP, G, "ends");
    const char *names[] = {"Y_norm", "cell_shifts", "diag6"};
    SEXP res = PROTECT(result(3, names));
    double *out_Y_norm = output(res, 0, REALSXP, (R_xlen_t)M * N);
    double *out_cell_shifts = output(res, 1, REALSXP, (R_xlen_t)M * N);
    double *out_diag6 = output(res, 2, REALSXP, 6);
    int rc = oof_shorth_sync_v8_c(Y_in, starts, ends, M, G, N, 12, 2, 0.35,
                                  value(frac, "pw_shorth_frac"), 1.5, 0.72, 0.025, 0.15, 0,
                                  out_Y_norm, out_cell_shifts, out_diag6);
    if (rc)
        Rf_error("oof_shorth_sync_v8_c failed (status %d)", rc);
    UNPROTECT(1);
    return res;
}

static SEXP iceman_smooth_shorth_sync(SEXP a_Y_in, SEXP a_starts, SEXP a_ends, SEXP a_M, SEXP a_G,
                                      SEXP a_N, SEXP a_force_apply) {
    int M = scalar(a_M, 1, 2000000000, "M");
    int G = scalar(a_G, 1, 2000000000, "G");
    int N = scalar(a_N, 2, MAX_N_LIMIT, "N");
    int force_apply = scalar(a_force_apply, 0, 1, "force_apply");
    if ((double)M * N > R_XLEN_T_MAX)
        Rf_error("Matrix too large");
    const double *Y_in = input(a_Y_in, REALSXP, (R_xlen_t)M * N, "Y_in");
    const int *starts = input(a_starts, INTSXP, G, "starts");
    const int *ends = input(a_ends, INTSXP, G, "ends");
    const char *names[] = {"Y_norm", "cell_shifts", "diag6"};
    SEXP res = PROTECT(result(3, names));
    double *out_Y_norm = output(res, 0, REALSXP, (R_xlen_t)M * N);
    double *out_cell_shifts = output(res, 1, REALSXP, (R_xlen_t)M * N);
    double *out_diag6 = output(res, 2, REALSXP, 6);
    int rc = smooth_shorth_sync_v7_c(Y_in, starts, ends, M, G, N, 12, 3, 0.35, 1.5, 0.03, 0.25, 0.2,
                                     0.08, force_apply, out_Y_norm, out_cell_shifts, out_diag6);
    if (rc)
        Rf_error("smooth_shorth_sync_v7_c failed (status %d)", rc);
    UNPROTECT(1);
    return res;
}

static SEXP iceman_pool_and_collinearity(SEXP a_Y_in, SEXP a_Y_hard_in, SEXP a_starts_in,
                                         SEXP a_ends_in, SEXP a_qc_in, SEXP a_cf_in, SEXP a_D_cf,
                                         SEXP a_cs_in, SEXP a_qsub_in, SEXP a_M, SEXP a_G,
                                         SEXP a_N) {
    int D_cf = scalar(a_D_cf, 0, 33, "D_cf");
    int M = scalar(a_M, 1, 2000000000, "M");
    int G = scalar(a_G, 1, 2000000000, "G");
    int N = scalar(a_N, 2, MAX_N_LIMIT, "N");
    if ((double)M * N > R_XLEN_T_MAX)
        Rf_error("Matrix too large");
    const double *Y_in = input(a_Y_in, REALSXP, (R_xlen_t)M * N, "Y_in");
    const double *Y_hard_in = input(a_Y_hard_in, REALSXP, (R_xlen_t)M * N, "Y_hard_in");
    const int *starts_in = input(a_starts_in, INTSXP, G, "starts_in");
    const int *ends_in = input(a_ends_in, INTSXP, G, "ends_in");
    const double *qc_in = a_qc_in == R_NilValue ? NULL : input(a_qc_in, REALSXP, M, "qc_in");
    const double *cf_in =
        a_cf_in == R_NilValue ? NULL : input(a_cf_in, REALSXP, (R_xlen_t)M * N * D_cf, "cf_in");
    const double *cs_in = a_cs_in == R_NilValue ? NULL : input(a_cs_in, REALSXP, M, "cs_in");
    const double *qsub_in =
        a_qsub_in == R_NilValue ? NULL : input(a_qsub_in, REALSXP, (R_xlen_t)M * N, "qsub_in");
    if ((D_cf > 0) != (cf_in != NULL))
        Rf_error("Feature dimension mismatch");
    const char *names[] = {"Y",  "Y_hard", "starts", "ends",  "qc",
                           "cf", "cs",     "qsub",   "M_new", "n_collapsed"};
    SEXP res = PROTECT(result(10, names));
    double *out_Y = output(res, 0, REALSXP, (R_xlen_t)M * N);
    double *out_Y_hard = output(res, 1, REALSXP, (R_xlen_t)M * N);
    int *out_starts = output(res, 2, INTSXP, G);
    int *out_ends = output(res, 3, INTSXP, G);
    double *out_qc = qc_in ? output(res, 4, REALSXP, M) : NULL;
    double *out_cf = cf_in ? output(res, 5, REALSXP, (R_xlen_t)M * N * D_cf) : NULL;
    double *out_cs = cs_in ? output(res, 6, REALSXP, M) : NULL;
    double *out_qsub = qsub_in ? output(res, 7, REALSXP, (R_xlen_t)M * N) : NULL;
    int *out_M_new = output(res, 8, INTSXP, 1);
    int *out_n_collapsed = output(res, 9, INTSXP, 1);
    int rc =
        pool_and_collinearity_v7_c(Y_in, Y_hard_in, starts_in, ends_in, qc_in, cf_in, D_cf, cs_in,
                                   qsub_in, M, G, N, out_Y, out_Y_hard, out_starts, out_ends,
                                   out_qc, out_cf, out_cs, out_qsub, out_M_new, out_n_collapsed);
    if (rc)
        Rf_error("pool_and_collinearity_v7_c failed (status %d)", rc);
    UNPROTECT(1);
    return res;
}

static SEXP iceman_compute_collinearity_all(SEXP a_Yn_hard, SEXP a_sig2_cell, SEXP a_starts,
                                            SEXP a_ends, SEXP a_M, SEXP a_G, SEXP a_N) {
    int M = scalar(a_M, 1, 2000000000, "M");
    int G = scalar(a_G, 1, 2000000000, "G");
    int N = scalar(a_N, 2, MAX_N_LIMIT, "N");
    if ((double)M * N > R_XLEN_T_MAX)
        Rf_error("Matrix too large");
    const double *Yn_hard = input(a_Yn_hard, REALSXP, (R_xlen_t)M * N, "Yn_hard");
    const double *sig2_cell = input(a_sig2_cell, REALSXP, (R_xlen_t)M * N, "sig2_cell");
    const int *starts = input(a_starts, INTSXP, G, "starts");
    const int *ends = input(a_ends, INTSXP, G, "ends");
    const char *names[] = {"k_indep", "rho_col"};
    SEXP res = PROTECT(result(2, names));
    double *out_k_indep = output(res, 0, REALSXP, G);
    double *out_rho_col = output(res, 1, REALSXP, G);
    int rc = compute_collinearity_all_v7_c(Yn_hard, sig2_cell, starts, ends, M, G, N, out_k_indep,
                                           out_rho_col);
    if (rc)
        Rf_error("compute_collinearity_all_v7_c failed (status %d)", rc);
    UNPROTECT(1);
    return res;
}

static SEXP iceman_fit_cell_var_oof(SEXP a_Yn_hard, SEXP a_im_safe, SEXP a_sig2_base,
                                    SEXP a_cell_resid, SEXP a_cell_sc, SEXP a_cf_sorted,
                                    SEXP a_starts, SEXP a_ends, SEXP a_M, SEXP a_G, SEXP a_N,
                                    SEXP a_D, SEXP a_cross_fit, SEXP floor_flag) {
    int M = scalar(a_M, 1, 2000000000, "M");
    int G = scalar(a_G, 1, 2000000000, "G");
    int N = scalar(a_N, 2, MAX_N_LIMIT, "N");
    int D = scalar(a_D, 1, 31, "D");
    int cross_fit = scalar(a_cross_fit, 0, 1, "cross_fit");
    if ((double)M * N > R_XLEN_T_MAX)
        Rf_error("Matrix too large");
    const double *Yn_hard = input(a_Yn_hard, REALSXP, (R_xlen_t)M * N, "Yn_hard");
    const double *im_safe = input(a_im_safe, REALSXP, M, "im_safe");
    const double *sig2_base = input(a_sig2_base, REALSXP, (R_xlen_t)M * N, "sig2_base");
    const double *cell_resid = input(a_cell_resid, REALSXP, (R_xlen_t)M * N, "cell_resid");
    const double *cell_sc = input(a_cell_sc, REALSXP, (R_xlen_t)M * N, "cell_sc");
    const double *cf_sorted = input(a_cf_sorted, REALSXP, (R_xlen_t)M * N * D, "cf_sorted");
    const int *starts = input(a_starts, INTSXP, G, "starts");
    const int *ends = input(a_ends, INTSXP, G, "ends");
    const char *names[] = {"sig2_cell", "applied", "min_fold_cells"};
    SEXP res = PROTECT(result(3, names));
    double *out_sig2_cell = output(res, 0, REALSXP, (R_xlen_t)M * N);
    int *out_applied = output(res, 1, INTSXP, 1);
    int *out_min_fold_cells = output(res, 2, INTSXP, 1);
    int rc = fit_cell_var_oof_v8_c(Yn_hard, im_safe, sig2_base, cell_resid, cell_sc, cf_sorted,
                                   starts, ends, M, G, N, D, cross_fit,
                                   scalar(floor_flag, 0, 1, "enforce_k1_floor"), out_sig2_cell,
                                   out_applied, out_min_fold_cells);
    if (rc)
        Rf_error("fit_cell_var_oof_v8_c failed (status %d)", rc);
    UNPROTECT(1);
    return res;
}

static SEXP iceman_compute_2group_resid_tech_var(SEXP a_W_full, SEXP a_w_diag, SEXP a_obs_runs,
                                                 SEXP a_is_A, SEXP a_G, SEXP a_N) {
    int G = scalar(a_G, 1, 2000000000, "G");
    int N = scalar(a_N, 2, MAX_N_LIMIT, "N");
    int width = covariance_width(a_W_full,G,N);
    const double *W_full = input(a_W_full, REALSXP, XLENGTH(a_W_full), "W_full");
    const double *w_diag = input(a_w_diag, REALSXP, (R_xlen_t)G * N, "w_diag");
    const int *obs_runs = input(a_obs_runs, INTSXP, (R_xlen_t)G * N, "obs_runs");
    const int *is_A = input(a_is_A, INTSXP, N, "is_A");
    const char *names[] = {"v_tech_rep", "v_tech_sym", "v_tech_hc2"};
    SEXP res = PROTECT(result(3, names));
    double *out_v_tech_rep = output(res, 0, REALSXP, G);
    double *out_v_tech_sym = output(res, 1, REALSXP, G);
    double *out_v_tech_hc2 = output(res, 2, REALSXP, G);
    int rc = compute_2group_resid_tech_var_v7_c_packed(width == N ? 0 : width, W_full, w_diag, obs_runs, is_A, G, N,
                                                out_v_tech_rep, out_v_tech_sym, out_v_tech_hc2);
    if (rc)
        Rf_error("compute_2group_resid_tech_var_v7_c failed (status %d)", rc);
    UNPROTECT(1);
    return res;
}

static SEXP iceman_compute_glm_resid_tech_var(SEXP a_eta_obs, SEXP a_W_full, SEXP a_w_diag,
                                              SEXP a_obs_runs, SEXP a_Xn, SEXP a_p_null, SEXP a_vc,
                                              SEXP a_G, SEXP a_N) {
    int p_null = scalar(a_p_null, 0, MAX_N_LIMIT-1, "p_null");
    int G = scalar(a_G, 1, 2000000000, "G");
    int N = scalar(a_N, 2, MAX_N_LIMIT, "N");
    const double *eta_obs = input(a_eta_obs, REALSXP, (R_xlen_t)G * N, "eta_obs");
    int width = covariance_width(a_W_full,G,N);
    const double *W_full = input(a_W_full, REALSXP, XLENGTH(a_W_full), "W_full");
    const double *w_diag = input(a_w_diag, REALSXP, (R_xlen_t)G * N, "w_diag");
    const int *obs_runs = input(a_obs_runs, INTSXP, (R_xlen_t)G * N, "obs_runs");
    const double *Xn = p_null == 0 ? NULL : input(a_Xn, REALSXP, (R_xlen_t)N * p_null, "Xn");
    const double *vc = input(a_vc, REALSXP, N, "vc");
    const char *names[] = {
        "df_rep",           "s2_rep",        "v_tech_rep", "v_tech_sym", "v_tech_hc2",
        "is_obs_estimable", "norm2_vc_perp", "b2_hc2",     "vhc2",       "vols", "df_bf"};
    SEXP res = PROTECT(result(11, names));
    double *out_df_rep = output(res, 0, REALSXP, G);
    double *out_s2_rep = output(res, 1, REALSXP, G);
    double *out_v_tech_rep = output(res, 2, REALSXP, G);
    double *out_v_tech_sym = output(res, 3, REALSXP, G);
    double *out_v_tech_hc2 = output(res, 4, REALSXP, G);
    int *out_is_obs_estimable = output(res, 5, INTSXP, G);
    double *out_norm2_vc_perp = output(res, 6, REALSXP, G);
    int *out_b2_hc2 = output(res, 7, INTSXP, G);
    double *out_vhc2 = output(res, 8, REALSXP, G);
    double *out_vols = output(res, 9, REALSXP, G);
    int rc = compute_glm_resid_tech_var_v2_c_packed(width == N ? 0 : width, eta_obs, W_full, w_diag, obs_runs, Xn, p_null, vc, G,
                                             N, out_df_rep, out_s2_rep, out_v_tech_rep,
                                             out_v_tech_sym, out_v_tech_hc2, out_is_obs_estimable,
                                             out_norm2_vc_perp, out_b2_hc2, out_vhc2, out_vols, output(res, 10, REALSXP, G));
    if (rc)
        Rf_error("compute_glm_resid_tech_var_v2_c failed (status %d)", rc);
    UNPROTECT(1);
    return res;
}

static SEXP iceman_stratified_mode_sync(SEXP a_Y_hard, SEXP a_P0, SEXP a_starts, SEXP a_ends,
                                        SEXP a_M, SEXP a_G, SEXP a_N) {
    int M = scalar(a_M, 1, 2000000000, "M");
    int G = scalar(a_G, 1, 2000000000, "G");
    int N = scalar(a_N, 2, MAX_N_LIMIT, "N");
    if ((double)M * N > R_XLEN_T_MAX)
        Rf_error("Matrix too large");
    const double *Y_hard = input(a_Y_hard, REALSXP, (R_xlen_t)M * N, "Y_hard");
    const double *P0 = input(a_P0, REALSXP, (R_xlen_t)G * N, "P0");
    const int *starts = input(a_starts, INTSXP, G, "starts");
    const int *ends = input(a_ends, INTSXP, G, "ends");
    const char *names[] = {"cell_shifts", "mean_shifts"};
    SEXP res = PROTECT(result(2, names));
    double *out_cell_shifts = output(res, 0, REALSXP, (R_xlen_t)M * N);
    double *out_mean_shifts = output(res, 1, REALSXP, N);
    int rc = stratified_mode_sync_v7_c(Y_hard, P0, starts, ends, M, G, N, 5, 3, out_cell_shifts,
                                       out_mean_shifts);
    if (rc)
        Rf_error("stratified_mode_sync_v7_c failed (status %d)", rc);
    UNPROTECT(1);
    return res;
}

static SEXP iceman_fit_ion_var_prior(SEXP a_Yn_hard, SEXP a_ion_ss, SEXP a_ion_df, SEXP a_qc_sorted,
                                     SEXP a_M, SEXP a_N, SEXP st, SEXP en, SEXP g,
                                     SEXP floor_flag) {
    int G = scalar(g, 1, 2000000000, "G");
    const int *starts = input(st, INTSXP, G, "starts"), *ends = input(en, INTSXP, G, "ends");
    int M = scalar(a_M, 1, 2000000000, "M");
    int N = scalar(a_N, 2, MAX_N_LIMIT, "N");
    if ((double)M * N > R_XLEN_T_MAX)
        Rf_error("Matrix too large");
    const double *Yn_hard = input(a_Yn_hard, REALSXP, (R_xlen_t)M * N, "Yn_hard");
    const double *ion_ss = input(a_ion_ss, REALSXP, M, "ion_ss");
    const double *ion_df = input(a_ion_df, REALSXP, M, "ion_df");
    const double *qc_sorted =
        a_qc_sorted == R_NilValue ? NULL : input(a_qc_sorted, REALSXP, M, "qc_sorted");
    const char *names[] = {"im_safe", "s0_geom", "jensen_mult", "n_valid"};
    SEXP res = PROTECT(result(4, names));
    double *out_im_safe = output(res, 0, REALSXP, M);
    double *out_s0_geom = output(res, 1, REALSXP, M);
    double *out_jensen_mult = output(res, 2, REALSXP, 1);
    int *out_n_valid = output(res, 3, INTSXP, 1);
    int rc = fit_ion_var_prior_v8_c(Yn_hard, ion_ss, ion_df, qc_sorted, starts, ends, M, G, N,
                                    scalar(floor_flag, 0, 1, "enforce_k1_floor"), out_im_safe,
                                    out_s0_geom, out_jensen_mult, out_n_valid);
    if (rc)
        Rf_error("fit_ion_var_prior_v8_c failed (status %d)", rc);
    UNPROTECT(1);
    return res;
}

static SEXP iceman_fit_d0_mixed_df_winsor(SEXP a_e_raw, SEXP a_dfv, SEXP a_n_v,
                                          SEXP a_brentq_xtol) {
    int n_v = scalar(a_n_v, 1, 2000000000, "n_v");
    double brentq_xtol = value(a_brentq_xtol, "brentq_xtol");
    const double *e_raw = input(a_e_raw, REALSXP, n_v, "e_raw");
    const double *dfv = input(a_dfv, REALSXP, n_v, "dfv");
    const char *names[] = {"d0_eb", "bias_corr"};
    SEXP res = PROTECT(result(2, names));
    double *out_d0_eb = output(res, 0, REALSXP, 1);
    double *out_bias_corr = output(res, 1, REALSXP, 1);
    *out_d0_eb = 4.0;
    *out_bias_corr = 1.0;
    int rc = n_v < 10 ? 0 : fit_d0_mixed_df_winsor_v7_c(
        e_raw, dfv, n_v, 0.05, 0.1, 0.5, 20, brentq_xtol, out_d0_eb, out_bias_corr);
    if (rc)
        Rf_error("fit_d0_mixed_df_winsor_v7_c failed (status %d)", rc);
    UNPROTECT(1);
    return res;
}

static SEXP iceman_fit_ovc_eb(SEXP a_s2_rep, SEXP a_df_rep, SEXP a_v_tech_bar, SEXP a_ave_expr,
                              SEXP a_k_eff, SEXP a_G, SEXP a_g_clin, SEXP a_gamma_floor,
                              SEXP a_brentq_xtol) {
    int G = scalar(a_G, 1, 2000000000, "G");
    double g_clin = value(a_g_clin, "g_clin");
    double gamma_floor = value(a_gamma_floor, "gamma_floor");
    double brentq_xtol = value(a_brentq_xtol, "brentq_xtol");
    const double *s2_rep = input(a_s2_rep, REALSXP, G, "s2_rep");
    const double *df_rep = input(a_df_rep, REALSXP, G, "df_rep");
    const double *v_tech_bar = input(a_v_tech_bar, REALSXP, G, "v_tech_bar");
    const double *ave_expr = input(a_ave_expr, REALSXP, G, "ave_expr");
    const int *k_eff = input(a_k_eff, INTSXP, G, "k_eff");
    const char *names[] = {"sigma0", "tau0_sq", "d0_base", "d0_eff", "scalars6"};
    SEXP res = PROTECT(result(5, names));
    double *out_sigma0 = output(res, 0, REALSXP, G);
    double *out_tau0_sq = output(res, 1, REALSXP, G);
    double *out_d0_base = output(res, 2, REALSXP, G);
    double *out_d0_eff = output(res, 3, REALSXP, G);
    double *out_scalars6 = output(res, 4, REALSXP, 6);
    int rc = fit_ovc_eb_v8_c(s2_rep, df_rep, v_tech_bar, ave_expr, k_eff, G, g_clin, 0.05, 0.1,
                             gamma_floor, brentq_xtol, out_sigma0, out_tau0_sq, out_d0_base,
                             out_d0_eff, out_scalars6);
    if (rc)
        Rf_error("fit_ovc_eb_v8_c failed (status %d)", rc);
    UNPROTECT(1);
    return res;
}

static SEXP iceman_fit_dpc_12start(SEXP a_Yn, SEXP a_starts, SEXP a_ends, SEXP a_P0, SEXP a_M,
                                   SEXP a_G, SEXP a_N, SEXP a_anchor_kappa) {
    int M = scalar(a_M, 1, 2000000000, "M");
    int G = scalar(a_G, 1, 2000000000, "G");
    int N = scalar(a_N, 2, MAX_N_LIMIT, "N");
    double anchor_kappa = value(a_anchor_kappa, "anchor_kappa");
    if ((double)M * N > R_XLEN_T_MAX)
        Rf_error("Matrix too large");
    const double *Yn = input(a_Yn, REALSXP, (R_xlen_t)M * N, "Yn");
    const int *starts = input(a_starts, INTSXP, G, "starts");
    const int *ends = input(a_ends, INTSXP, G, "ends");
    const double *P0 = input(a_P0, REALSXP, (R_xlen_t)G * N, "P0");
    const char *names[] = {"alpha_s", "beta_s", "pi0_s", "globals4", "is_saturated"};
    SEXP res = PROTECT(result(5, names));
    double *out_alpha_s = output(res, 0, REALSXP, N);
    double *out_beta_s = output(res, 1, REALSXP, N);
    double *out_pi0_s = output(res, 2, REALSXP, N);
    double *out_globals4 = output(res, 3, REALSXP, 4);
    int *out_is_saturated = output(res, 4, INTSXP, 1);
    int rc = fit_dpc_12start_v7_c(Yn, starts, ends, P0, M, G, N, anchor_kappa, out_alpha_s,
                                  out_beta_s, out_pi0_s, out_globals4, out_is_saturated);
    if (rc)
        Rf_error("fit_dpc_12start_v7_c failed (status %d)", rc);
    UNPROTECT(1);
    return res;
}

static SEXP iceman_estimate_rho_miss_gh7(SEXP a_Yn_hard, SEXP a_starts, SEXP a_ends, SEXP a_eta_obs,
                                         SEXP a_obs_runs, SEXP a_v_diag, SEXP a_alpha_ion,
                                         SEXP a_keep_ion, SEXP a_sig2_cell, SEXP a_dpc_alpha,
                                         SEXP a_dpc_beta, SEXP a_dpc_pi0, SEXP a_tau0_med, SEXP a_M,
                                         SEXP a_G, SEXP a_N) {
    double tau0_med = value(a_tau0_med, "tau0_med");
    int M = scalar(a_M, 1, 2000000000, "M");
    int G = scalar(a_G, 1, 2000000000, "G");
    int N = scalar(a_N, 2, MAX_N_LIMIT, "N");
    if ((double)M * N > R_XLEN_T_MAX)
        Rf_error("Matrix too large");
    const double *Yn_hard = input(a_Yn_hard, REALSXP, (R_xlen_t)M * N, "Yn_hard");
    const int *starts = input(a_starts, INTSXP, G, "starts");
    const int *ends = input(a_ends, INTSXP, G, "ends");
    const double *eta_obs = input(a_eta_obs, REALSXP, (R_xlen_t)G * N, "eta_obs");
    const int *obs_runs = input(a_obs_runs, INTSXP, (R_xlen_t)G * N, "obs_runs");
    const double *v_diag = input(a_v_diag, REALSXP, (R_xlen_t)G * N, "v_diag");
    const double *alpha_ion = input(a_alpha_ion, REALSXP, M, "alpha_ion");
    const int *keep_ion = input(a_keep_ion, INTSXP, M, "keep_ion");
    const double *sig2_cell = input(a_sig2_cell, REALSXP, (R_xlen_t)M * N, "sig2_cell");
    const double *dpc_alpha = input(a_dpc_alpha, REALSXP, N, "dpc_alpha");
    const double *dpc_beta = input(a_dpc_beta, REALSXP, N, "dpc_beta");
    const double *dpc_pi0 = input(a_dpc_pi0, REALSXP, N, "dpc_pi0");
    const char *names[] = {"rho3"};
    SEXP res = PROTECT(result(1, names));
    double *out_rho3 = output(res, 0, REALSXP, 3);
    int rc = estimate_rho_miss_gh7_v7_c(Yn_hard, starts, ends, eta_obs, obs_runs, v_diag, alpha_ion,
                                        keep_ion, sig2_cell, dpc_alpha, dpc_beta, dpc_pi0, tau0_med,
                                        M, G, N, out_rho3);
    if (rc)
        Rf_error("estimate_rho_miss_gh7_v7_c failed (status %d)", rc);
    UNPROTECT(1);
    return res;
}

static SEXP iceman_estimate_per_prot_rho_eb(SEXP a_Yn_hard, SEXP a_starts, SEXP a_ends,
                                            SEXP a_eta_obs, SEXP a_obs_runs, SEXP a_v_diag,
                                            SEXP a_alpha_ion, SEXP a_keep_ion, SEXP a_sig2_cell,
                                            SEXP a_dpc_alpha, SEXP a_dpc_beta, SEXP a_dpc_pi0,
                                            SEXP a_tau0_med, SEXP a_rho_global, SEXP a_h_clin,
                                            SEXP a_M, SEXP a_G, SEXP a_N) {
    double tau0_med = value(a_tau0_med, "tau0_med");
    double rho_global = value(a_rho_global, "rho_global");
    double h_clin = value(a_h_clin, "h_clin");
    int M = scalar(a_M, 1, 2000000000, "M");
    int G = scalar(a_G, 1, 2000000000, "G");
    int N = scalar(a_N, 2, MAX_N_LIMIT, "N");
    if ((double)M * N > R_XLEN_T_MAX)
        Rf_error("Matrix too large");
    const double *Yn_hard = input(a_Yn_hard, REALSXP, (R_xlen_t)M * N, "Yn_hard");
    const int *starts = input(a_starts, INTSXP, G, "starts");
    const int *ends = input(a_ends, INTSXP, G, "ends");
    const double *eta_obs = input(a_eta_obs, REALSXP, (R_xlen_t)G * N, "eta_obs");
    const int *obs_runs = input(a_obs_runs, INTSXP, (R_xlen_t)G * N, "obs_runs");
    const double *v_diag = input(a_v_diag, REALSXP, (R_xlen_t)G * N, "v_diag");
    const double *alpha_ion = input(a_alpha_ion, REALSXP, M, "alpha_ion");
    const int *keep_ion = input(a_keep_ion, INTSXP, M, "keep_ion");
    const double *sig2_cell = input(a_sig2_cell, REALSXP, (R_xlen_t)M * N, "sig2_cell");
    const double *dpc_alpha = input(a_dpc_alpha, REALSXP, N, "dpc_alpha");
    const double *dpc_beta = input(a_dpc_beta, REALSXP, N, "dpc_beta");
    const double *dpc_pi0 = input(a_dpc_pi0, REALSXP, N, "dpc_pi0");
    const char *names[] = {"rho_vec"};
    SEXP res = PROTECT(result(1, names));
    double *out_rho_vec = output(res, 0, REALSXP, G);
    int rc = estimate_per_prot_rho_eb_v7_c(
        Yn_hard, starts, ends, eta_obs, obs_runs, v_diag, alpha_ion, keep_ion, sig2_cell, dpc_alpha,
        dpc_beta, dpc_pi0, tau0_med, rho_global, h_clin, 22, M, G, N, out_rho_vec);
    if (rc)
        Rf_error("estimate_per_prot_rho_eb_v7_c failed (status %d)", rc);
    UNPROTECT(1);
    return res;
}

static SEXP iceman_bh_adjust(SEXP a_pvals, SEXP a_n) {
    int n = scalar(a_n, 1, 2000000000, "n");
    const double *pvals = input(a_pvals, REALSXP, n, "pvals");
    const char *names[] = {"q"};
    SEXP res = PROTECT(result(1, names));
    double *out_q = output(res, 0, REALSXP, n);
    int rc = bh_adjust_v7_c(pvals, n, out_q);
    if (rc)
        Rf_error("bh_adjust_v7_c failed (status %d)", rc);
    UNPROTECT(1);
    return res;
}

static SEXP iceman_project_box_simplex_mean1(SEXP a_raw_w, SEXP a_n, SEXP a_lo, SEXP a_hi) {
    int n = scalar(a_n, 1, 2000000000, "n");
    double lo = value(a_lo, "lo");
    double hi = value(a_hi, "hi");
    const double *raw_w = input(a_raw_w, REALSXP, n, "raw_w");
    const char *names[] = {"w"};
    SEXP res = PROTECT(result(1, names));
    double *out_w = output(res, 0, REALSXP, n);
    int rc = project_box_simplex_mean1_v7_c(raw_w, n, lo, hi, out_w);
    if (rc)
        Rf_error("project_box_simplex_mean1_v7_c failed (status %d)", rc);
    UNPROTECT(1);
    return res;
}

static SEXP iceman_mc_stopped_bky(SEXP a_p_w, SEXP a_k_eff, SEXP a_G, SEXP a_min_k_adapt,
                                  SEXP a_eta_damp) {
    int G = scalar(a_G, 1, 2000000000, "G");
    int min_k_adapt = scalar(a_min_k_adapt, 0, INT_MAX, "min_k_adapt");
    double eta_damp = value(a_eta_damp, "eta_damp");
    const double *p_w = input(a_p_w, REALSXP, G, "p_w");
    const int *k_eff = input(a_k_eff, INTSXP, G, "k_eff");
    const char *names[] = {"q_stage1", "q_mcbky", "active", "r1", "gamma", "n_elig"};
    SEXP res = PROTECT(result(6, names));
    double *out_q_stage1 = output(res, 0, REALSXP, G);
    double *out_q_mcbky = output(res, 1, REALSXP, G);
    int *out_active = output(res, 2, INTSXP, 1);
    int *out_r1 = output(res, 3, INTSXP, 1);
    double *out_gamma = output(res, 4, REALSXP, 1);
    int *out_n_elig = output(res, 5, INTSXP, 1);
    int rc = mc_stopped_bky_v7_c(p_w, k_eff, G, 0.05, min_k_adapt, eta_damp, out_q_stage1,
                                 out_q_mcbky, out_active, out_r1, out_gamma, out_n_elig);
    if (rc)
        Rf_error("mc_stopped_bky_v7_c failed (status %d)", rc);
    UNPROTECT(1);
    return res;
}

static SEXP iceman_dcov_bh_mcbky(SEXP a_t_stat, SEXP a_df_eff, SEXP a_covariates, SEXP a_k_eff,
                                 SEXP a_G, SEXP a_D_cov, SEXP a_use_mcbky, SEXP a_mcbky_min_k,
                                 SEXP a_mcbky_eta_damp, SEXP raw_p, SEXP cap) {
    int G = scalar(a_G, 1, 2000000000, "G");
    int D_cov = scalar(a_D_cov, 1, 15, "D_cov");
    int use_mcbky = scalar(a_use_mcbky, 0, 1, "use_mcbky");
    int mcbky_min_k = scalar(a_mcbky_min_k, 0, INT_MAX, "mcbky_min_k");
    double mcbky_eta_damp = value(a_mcbky_eta_damp, "mcbky_eta_damp");
    const double *t_stat = input(a_t_stat, REALSXP, G, "t_stat");
    const double *df_eff = input(a_df_eff, REALSXP, G, "df_eff");
    const double *covariates = input(a_covariates, REALSXP, (R_xlen_t)G * D_cov, "covariates");
    const int *k_eff = input(a_k_eff, INTSXP, G, "k_eff");
    const char *names[] = {"p_dcov",   "q_stage1",    "q_dcov",       "dir_active", "mcbky_active",
                           "mcbky_r1", "mcbky_gamma", "mcbky_n_elig", "w_dcov"};
    SEXP res = PROTECT(result(9, names));
    double *out_p_dcov = output(res, 0, REALSXP, G);
    double *out_q_stage1 = output(res, 1, REALSXP, G);
    double *out_q_dcov = output(res, 2, REALSXP, G);
    int *out_dir_active = output(res, 3, INTSXP, 1);
    int *out_mcbky_active = output(res, 4, INTSXP, 1);
    int *out_mcbky_r1 = output(res, 5, INTSXP, 1);
    double *out_mcbky_gamma = output(res, 6, REALSXP, 1);
    int *out_mcbky_n_elig = output(res, 7, INTSXP, 1);
    double *weights = output(res, 8, REALSXP, G);
    const double *p = input(raw_p, REALSXP, G, "p_bh");
    const int *mask = cap == R_NilValue ? NULL : input(cap, INTSXP, G, "cap_w1_mask");
    int rc =
        dcov_bh_v8_c(t_stat, df_eff, p, covariates, k_eff, mask, make_folds(t_stat, df_eff, G), G,
                     D_cov, 0.05, 0.35, 2.4, 25, 35, 42, use_mcbky, mcbky_min_k, mcbky_eta_damp,
                     weights, out_p_dcov, out_q_stage1, out_q_dcov, out_dir_active,
                     out_mcbky_active, out_mcbky_r1, out_mcbky_gamma, out_mcbky_n_elig);
    if (rc)
        Rf_error("dcov_bh_v8_c failed (status %d)", rc);
    UNPROTECT(1);
    return res;
}

static SEXP iceman_digamma_vec(SEXP a_z, SEXP a_n) {
    int n = scalar(a_n, 1, 2000000000, "n");
    const double *z = input(a_z, REALSXP, n, "z");
    const char *names[] = {"out"};
    SEXP res = PROTECT(result(1, names));
    double *out = output(res, 0, REALSXP, n);
    int rc = digamma_vec_v7_c(z, n, out);
    if (rc)
        Rf_error("digamma_vec_v7_c failed (status %d)", rc);
    UNPROTECT(1);
    return res;
}

static SEXP iceman_trigamma_vec(SEXP a_z, SEXP a_n) {
    int n = scalar(a_n, 1, 2000000000, "n");
    const double *z = input(a_z, REALSXP, n, "z");
    const char *names[] = {"out"};
    SEXP res = PROTECT(result(1, names));
    double *out = output(res, 0, REALSXP, n);
    int rc = trigamma_vec_v7_c(z, n, out);
    if (rc)
        Rf_error("trigamma_vec_v7_c failed (status %d)", rc);
    UNPROTECT(1);
    return res;
}

static SEXP iceman_t_sf_two_sided_vec(SEXP a_t_stat, SEXP a_df, SEXP a_n) {
    int n = scalar(a_n, 1, 2000000000, "n");
    const double *t_stat = input(a_t_stat, REALSXP, n, "t_stat");
    const double *df = input(a_df, REALSXP, n, "df");
    const char *names[] = {"out"};
    SEXP res = PROTECT(result(1, names));
    double *out = output(res, 0, REALSXP, n);
    int rc = t_sf_two_sided_vec_v7_c(t_stat, df, n, out);
    if (rc)
        Rf_error("t_sf_two_sided_vec_v7_c failed (status %d)", rc);
    UNPROTECT(1);
    return res;
}

int ice_iso_add_c(int compact, int G, int n, const int *st, const int *en,
                  const int *plex, const int *keep, const double *lever,
                  const double *omega, const double *mode, const double *scale,
                  double gamma, double *V);
static int small_plexes(int,const int*);
static SEXP iceman_scale_or_blend_w_tech(SEXP a_V_full, SEXP a_v_diag, SEXP a_U_xi, SEXP a_obs_runs,
                                         SEXP a_scale_g, SEXP a_rho_g, SEXP a_G, SEXP a_N, SEXP iso, SEXP gam) {
    int G = scalar(a_G, 1, 2000000000, "G");
    int N = scalar(a_N, 2, MAX_N_LIMIT, "N");
    int width = covariance_width(a_V_full,G,N);
    const double *V_full = input(a_V_full, REALSXP, XLENGTH(a_V_full), "V_full");
    const double *v_diag = input(a_v_diag, REALSXP, (R_xlen_t)G * N, "v_diag");
    const double *U_xi =
        a_U_xi == R_NilValue ? NULL : input(a_U_xi, REALSXP, XLENGTH(a_V_full), "U_xi");
    const int *obs_runs = input(a_obs_runs, INTSXP, (R_xlen_t)G * N, "obs_runs");
    const double *scale_g = input(a_scale_g, REALSXP, G, "scale_g");
    const double *rho_g = a_rho_g == R_NilValue ? NULL : input(a_rho_g, REALSXP, G, "rho_g");
    const char *names[] = {"W_tech", "w_diag"};
    SEXP res = PROTECT(result(2, names));
    double *out_W_tech = output(res, 0, REALSXP, XLENGTH(a_V_full));
    double *out_w_diag = output(res, 1, REALSXP, (R_xlen_t)G * N);
    int rc = scale_or_blend_w_tech_v7_c_packed(width == N ? 0 : width, V_full, v_diag, U_xi, obs_runs, scale_g, rho_g, G, N,
                                        out_W_tech, out_w_diag);
    if (rc)
        Rf_error("scale_or_blend_w_tech_v7_c failed (status %d)", rc);
    if(iso!=R_NilValue){
        if(TYPEOF(iso)!=VECSXP || XLENGTH(iso)!=7)Rf_error("Invalid IsoPure factors");
        const int *st=input(VECTOR_ELT(iso,0),INTSXP,G,"starts");
        const int *en=input(VECTOR_ELT(iso,1),INTSXP,G,"ends");
        const int *plex=input(VECTOR_ELT(iso,2),INTSXP,N,"plex");
        int m=en[G-1],compact=small_plexes(N,plex);
        if((width!=N)!=compact || st[0]!=0)Rf_error("Invalid layout");
        for(int i=0;i<G;i++)if(en[i]<=st[i]||(i&&st[i]!=en[i-1])||
           (compact && V_full[i+1]!=66.*(i+1)+3.*en[i]))Rf_error("Invalid intervals");
        if(ice_iso_add_c(compact,G,N,st,en,plex,input(VECTOR_ELT(iso,3),INTSXP,m,"keep"),
            input(VECTOR_ELT(iso,4),REALSXP,(R_xlen_t)m*N,"lever"),
            input(VECTOR_ELT(iso,5),REALSXP,(R_xlen_t)N*(compact?32:N),"omega"),
            input(VECTOR_ELT(iso,6),REALSXP,N,"mode"),gam==R_NilValue?scale_g:NULL,
            gam==R_NilValue?1:value(gam,"gamma"),out_W_tech))Rf_error("Invalid IsoPure covariance");
    }
    UNPROTECT(1);
    return res;
}

/* The three-stratum calibration is sensitive to one-ulp changes in exp.
 * Scalar C99 evaluation of the range-reduced high-accuracy exponential
 * used in the reference build (NumPy 2.5.5 SVML exp8_ha coefficients,
 * see inst/NOTICE). No SIMD instructions or external runtime required.
 * The tables give 2^(j/16) rounded to double and its relative remainder. */
static double trend_exp(double x) {
    static const double base[16] = {1,
                                    1.0442737824274138,
                                    1.0905077326652577,
                                    1.1387886347566916,
                                    1.189207115002721,
                                    1.241857812073484,
                                    1.2968395546510096,
                                    1.3542555469368927,
                                    1.4142135623730951,
                                    1.4768261459394993,
                                    1.5422108254079407,
                                    1.6104903319492543,
                                    1.681792830507429,
                                    1.7562521603732995,
                                    1.8340080864093424,
                                    1.9152065613971474};
    static const double tail[16] = {0,
                                    8.189317638195515e-17,
                                    -2.7939114859515733e-17,
                                    7.826573258636076e-17,
                                    3.3484623336251524e-17,
                                    3.750854201303127e-17,
                                    1.9572585293112036e-17,
                                    5.68648095791174e-17,
                                    -6.835808657661922e-17,
                                    -2.3591094770850053e-17,
                                    5.1548301170786783e-17,
                                    1.5341410053603723e-17,
                                    4.875160526227062e-17,
                                    1.685487290628973e-17,
                                    1.790126907604513e-17,
                                    -5.545065618639427e-17};
    if (!isfinite(x) || fabs(x) > 700)
        return exp(x);
    double z = floor(x * 1.4426950408889634 * 16) / 16;
    int e = (int)floor(z), j = (int)((z - e) * 16);
    double r = fma(-z, 0.6931471805599453, x);
    r = fma(-z, 2.3190468138462996e-17, r);
    double a = fma(0.0014193283516881214, r, 0.008331512908898442);
    double b = fma(0.0416667205488057, r, 0.1666666658485894);
    double c = fma(0.5000000000059126, r, 0.999999999999984);
    double p = fma(fma(a, r * r, b), r * r, c);
    return ldexp(fma(fma(r, p, tail[j]), base[j], base[j]), e);
}

static SEXP iceman_trend_exp(SEXP x) {
    if (TYPEOF(x) != REALSXP)
        Rf_error("Expected a double trend");
    SEXP ans = PROTECT(Rf_allocVector(REALSXP, XLENGTH(x)));
    const double *src = REAL(x);
    double *dst = REAL(ans);
    for (R_xlen_t i = 0; i < XLENGTH(x); i++)
        dst[i] = trend_exp(src[i]);
    UNPROTECT(1);
    return ans;
}

/* High-accuracy log2 for raw quantification tables. Use a reciprocal
 * rounded to 1/32, so the polynomial only covers a small interval about 1.
 * Split log2 constants and polynomial from NumPy 2.5.5 SVML log28_ha
 * (see inst/NOTICE). Use C99 nearest-integer rounding for the reciprocal. */
static double intensity_log2(double x) {
    static const double hi[16] = {0,
                                  -0.0874628412502716,
                                  -0.16992500144260703,
                                  -0.24792751344375574,
                                  -0.32192809488697094,
                                  -0.39231742277843296,
                                  -0.45943161863760906,
                                  -0.5235619560571649,
                                  0.4150374992786965,
                                  0.3561438102251486,
                                  0.29956028185915784,
                                  0.24511249783608946,
                                  0.19264507794196106,
                                  0.1420190048720542,
                                  0.09310940439172555,
                                  0.04580368961342174};
    static const double lo[16] = {0,
                                  -6.781363655020842e-14,
                                  2.9466363971563933e-13,
                                  1.7024883460791358e-13,
                                  -3.914087556296025e-13,
                                  -3.273329303085191e-13,
                                  3.1180651700181383e-13,
                                  1.520621696507556e-13,
                                  1.4733181985781966e-13,
                                  1.266771905137232e-13,
                                  -2.500001867992647e-13,
                                  4.4199545957345896e-13,
                                  4.348299516065895e-13,
                                  3.736684162192024e-13,
                                  -2.4407693577178287e-13,
                                  -2.9694741952048217e-13};
    if (!isfinite(x) || x <= 0)
        return log2(x);
    int e;
    double mantissa = 2 * frexp(x, &e);
    int k = (int)nearbyint(32 / mantissa), j = k % 16;
    double r = fma(mantissa, k / 32.0, -1);
    double r2 = r * r;
    double a = fma(-0.14462367230502995, r, 0.16062134196157107);
    double b = fma(-0.18033649651614117, r, 0.20609901529897745);
    double c = fma(-0.2404491736660305, r, 0.28853900827454215);
    double d = fma(-0.3606737602222039, r, 0.48089834696297595);
    double f = fma(-0.7213475204444817, r, 2.058780309571773e-17);
    double p = fma(fma(a, r2, b), r2 * r2, fma(c, r2, d));
    double whole = e - (k >= 24) + hi[j];
    double val = fma(r, 1.4426950408889634, whole);
    double rem = fma(r, 1.4426950408889634, -(val - whole));
    return val + fma(fma(p, r2, f), r, lo[j] + rem);
}

static SEXP iceman_intensity_log2(SEXP x) {
    if (TYPEOF(x) != REALSXP)
        Rf_error("Expected double intensities");
    SEXP ans = PROTECT(Rf_duplicate(x));
    double *dst = REAL(ans);
    for (R_xlen_t i = 0; i < XLENGTH(ans); i++) {
        dst[i] = (R_FINITE(dst[i]) && dst[i] > 0) ? intensity_log2(dst[i]) : NA_REAL;
    }
    UNPROTECT(1);
    return ans;
}

/* Match the high-accuracy log10 and log1p feature transforms of NumPy
 * 2.5.5 (SVML, see inst/NOTICE). Reduce to a small residual using a
 * reciprocal in multiples of 1/32, as in intensity_log2 above. Keep
 * both the rounding error of 1+x and the low part of each logarithm. */
struct LogCoefficients {
    double hi[16], lo[16], polynomial[8], exponent_hi, exponent_lo;
};
static const struct LogCoefficients quality_log = {{
                                                       0,
                                                       -0.026328938722144812,
                                                       -0.051152522447409865,
                                                       -0.07463361829650239,
                                                       -0.09691001300780044,
                                                       -0.11809931207790214,
                                                       -0.13830269816662621,
                                                       -0.15760785336169647,
                                                       0.12493873660787358,
                                                       0.10720996964755614,
                                                       0.09017663034865109,
                                                       0.07378621416137321,
                                                       0.0579919469773813,
                                                       0.042751980420689506,
                                                       0.028028723600073135,
                                                       0.013788284485599434,
                                                   },
                                                   {
                                                       0,
                                                       -2.043353397095547e-13,
                                                       2.857603188831182e-14,
                                                       -4.017898049655052e-13,
                                                       -2.5597032951171317e-13,
                                                       -9.234612513604464e-14,
                                                       3.447594064345272e-13,
                                                       2.8372516019485323e-14,
                                                       4.263736452453345e-13,
                                                       3.122305995789308e-13,
                                                       4.3692380556874144e-13,
                                                       -4.5454502463928193e-13,
                                                       3.0545148822097805e-13,
                                                       2.603827452530852e-13,
                                                       1.704033157336213e-13,
                                                       3.38628644177512e-14,
                                                   },
                                                   {
                                                       0.04836154453005903,
                                                       -0.054382729112418954,
                                                       0.06204196665719165,
                                                       -0.07238234309339653,
                                                       0.08685889642143198,
                                                       -0.10857362049503165,
                                                       0.1447648273010781,
                                                       -0.2171472409516245,
                                                   },
                                                   0.30102999566224753,
                                                   1.7336659603752853e-12};
static const struct LogCoefficients area_log = {{
                                                    0,
                                                    -0.06062462181671435,
                                                    -0.11778303565643,
                                                    -0.17185025692651834,
                                                    -0.22314355131402408,
                                                    -0.27193371548401046,
                                                    -0.3184537311180975,
                                                    -0.3629054936891407,
                                                    0.2876820724513891,
                                                    0.24686007793116005,
                                                    0.2076393647785153,
                                                    0.1698990367949591,
                                                    0.13353139262471814,
                                                    0.09844007281299127,
                                                    0.06453852113736502,
                                                    0.03174869831491378,
                                                },
                                                {
                                                    0,
                                                    2.795098818345971e-13,
                                                    4.654729747598445e-14,
                                                    -1.4088127937111135e-13,
                                                    -1.856757095979601e-13,
                                                    3.687042831583768e-13,
                                                    -4.3712191957429144e-13,
                                                    -2.2774076114039556e-13,
                                                    3.918237769963822e-13,
                                                    3.657488373208597e-13,
                                                    -2.707990980384746e-13,
                                                    4.383710744723666e-13,
                                                    -1.9551393909415374e-13,
                                                    2.6124491647247346e-13,
                                                    2.0614806739842207e-13,
                                                    -3.334802027954729e-13,
                                                },
                                                {
                                                    0.11135561406034511,
                                                    -0.125220000081181,
                                                    0.14285690939597326,
                                                    -0.16666650546695666,
                                                    0.20000000009280938,
                                                    -0.2500000000437373,
                                                    0.33333333333332005,
                                                    -0.4999999999999968,
                                                },
                                                0.6931471805582987,
                                                1.6465949582866463e-12};
static double feature_log(double x, int quality) {
    const struct LogCoefficients *table = quality ? &quality_log : &area_log;
    const double *p = table->polynomial;
    double z = quality ? x : 1 + x;
    int e;
    double m = 2 * frexp(z, &e);
    int k = (int)nearbyint(32 / m), j = k % 16;
    double h = fma(m, k / 32., -1), low = 0;
    if (!quality) {
        double lost = fmin(x, 1) - (z - fmax(x, 1));
        low = scalbn(lost, 1 - e) * (k / 32.);
    }
    double r = h + low;
    double r2 = r * r;
    double a = fma(p[0], r, p[1]), b = fma(p[2], r, p[3]);
    double c = fma(p[4], r, p[5]), d = fma(p[6], r, p[7]);
    double poly = fma(fma(a, r2, b), r2 * r2, fma(c, r2, d));
    double exponent = e - (k >= 24);
    double whole = fma(exponent, table->exponent_hi, table->hi[j]);
    double tail = fma(exponent, table->exponent_lo, table->lo[j] + (low - (r - h)));
    if (quality) {
        double l = fma(r, 0.4342944819032518, whole);
        double rem = fma(r, 0.4342944819032518, -(l - whole));
        return -(l + fma(fma(poly, r, 1.112322122975008e-17), r, tail + rem));
    }
    double l = whole + r;
    return l + (fma(poly, r2, r - (l - whole)) + tail);
}

static SEXP iceman_feature_log(SEXP x, SEXP is_quality) {
    int quality = scalar(is_quality, 0, 1, "is_quality");
    if (TYPEOF(x) != REALSXP)
        Rf_error("Expected double features");
    SEXP ans = PROTECT(Rf_duplicate(x));
    double *dst = REAL(ans);
    for (R_xlen_t i = 0; i < XLENGTH(ans); i++) {
        if (!R_FINITE(dst[i]))
            continue;
        double v = quality ? fmin(1, fmax(1e-8, dst[i])) : fmax(0, dst[i]);
        dst[i] = feature_log(v, quality);
    }
    UNPROTECT(1);
    return ans;
}

static SEXP iceman_mcar(SEXP eta, SEXP obs, SEXP k, SEXP curve, SEXP g, SEXP n) {
    int G = scalar(g, 1, 2000000000, "G"), N = scalar(n, 2, MAX_N_LIMIT, "N");
    const double *dpc = input(curve, REALSXP, 4, "DPC parameters");
    const double *y = input(eta, REALSXP, (R_xlen_t)G * N, "eta");
    const int *seen = input(obs, INTSXP, (R_xlen_t)G * N, "observed runs");
    const int *count = input(k, INTSXP, G, "effective ions");
    SEXP out = PROTECT(Rf_allocVector(REALSXP, 2));
    int rc = estimate_prot_mcar_beta_v8_c(y, seen, count, dpc[0], dpc[1], dpc[2], G, N, REAL(out),
                                          REAL(out) + 1);
    if (rc)
        Rf_error("estimate_prot_mcar_beta_v8_c failed (status %d)", rc);
    UNPROTECT(1);
    return out;
}

int ice_polish_c(int M, int G, int N, const int *st, const int *en,
                 const double *y, const double *s2, const int *obs,
                 const double *vd, const int *keep, const int *k,
                 const int *status, const int *bridge, const double *rho,
                 const double *a, const double *b, const double *pi,
                 double *alpha, double *eta);
static SEXP r_ice_polish_c(SEXP x_M, SEXP x_G, SEXP x_N, SEXP x_st, SEXP x_en,
                           SEXP x_y, SEXP x_s2, SEXP x_obs, SEXP x_vd,
                           SEXP x_keep, SEXP x_k, SEXP x_status, SEXP x_bridge,
                           SEXP x_rho, SEXP x_a, SEXP x_b, SEXP x_pi,
                           SEXP x_alpha, SEXP x_eta) {
  int M = scalar(x_M, 1, INT_MAX / 2, "M");
  int G = scalar(x_G, 1, INT_MAX / 2, "G");
  int N = scalar(x_N, 1, MAX_N_LIMIT, "N");
  const int *st = input(x_st, INTSXP, (R_xlen_t)G, "st");
  const int *en = input(x_en, INTSXP, (R_xlen_t)G, "en");
  const double *y = input(x_y, REALSXP, (R_xlen_t)M * N, "y");
  const double *s2 = input(x_s2, REALSXP, (R_xlen_t)M * N, "s2");
  const int *obs = input(x_obs, INTSXP, (R_xlen_t)G * N, "obs");
  const double *vd = input(x_vd, REALSXP, (R_xlen_t)G * N, "vd");
  const int *keep = input(x_keep, INTSXP, (R_xlen_t)M, "keep");
  const int *k = input(x_k, INTSXP, (R_xlen_t)G, "k");
  const int *status = input(x_status, INTSXP, (R_xlen_t)G, "status");
  const int *bridge = input(x_bridge, INTSXP, (R_xlen_t)G, "bridge");
  const double *rho = input(x_rho, REALSXP, (R_xlen_t)G, "rho");
  const double *a = input(x_a, REALSXP, (R_xlen_t)N, "a");
  const double *b = input(x_b, REALSXP, (R_xlen_t)N, "b");
  const double *pi = input(x_pi, REALSXP, (R_xlen_t)N, "pi");
  const double *alpha = input(x_alpha, REALSXP, (R_xlen_t)M, "alpha");
  const double *eta = input(x_eta, REALSXP, (R_xlen_t)G * N, "eta");
  const char *names[] = {"alpha_ion", "eta_obs"};
  SEXP res = PROTECT(result(2, names));
  double *out0 = output(res, 0, REALSXP, (R_xlen_t)M);
  double *out1 = output(res, 1, REALSXP, (R_xlen_t)G * N);
  memcpy(out0, alpha, (size_t)M * sizeof(double));
  memcpy(out1, eta, (size_t)G * N * sizeof(double));
  int rc = ice_polish_c(M, G, N, st, en, y, s2, obs, vd, keep, k, status,
                        bridge, rho, a, b, pi, out0, out1);
  if (rc)
    Rf_error("ice_polish_c failed (status %d)", rc);
  UNPROTECT(1);
  return res;
}
int ice_blind_c(int M, int G, int N, const int *st, const int *en,
                const double *y, const double *s2, const int *obs,
                const double *eta, const double *ki, const double *rho,
                double miss, const double *dpc, const double *off,
                const double *ov, double *se, double *ave, double *vt);
int ice_om_project_c(int layout, int G, int n, int p, int singleton,
                     const double *X, const double *v, const double *eta,
                     const int *obs, const double *V, const double *phi,
                     const double *df, const double *prior, const double *a,
                     const double *b, const double *ov, double *out,
                     double *meta);
int ice_om_prior_c(int per,int m,int g,int n,const int *st,const int *en,const double *y,
    const double *s2,const int *obs,const double *eta,const double *off,const double *ov,double *prior);

static SEXP r_om(SEXP xm,SEXP xg,SEXP xn,SEXP xp,SEXP st,SEXP en,SEXP y,SEXP s2,
 SEXP obs,SEXP eta,SEXP off,SEXP ov,SEXP xo,SEXP xe,SEXP V,SEXP phi,SEXP df,
 SEXP a,SEXP b,SEXP X,SEXP v,SEXP single){
 int m=scalar(xm,1,INT_MAX,"m"),g=scalar(xg,1,INT_MAX,"g"),n=scalar(xn,3,INT_MAX,"n"),p=scalar(xp,2,n-1,"p");
 int width=covariance_width(V,g,n);
 if(width!=n&&width!=-1)Rf_error("Invalid OrthoMulti layout");
 R_xlen_t gn=(R_xlen_t)g*n,mn=(R_xlen_t)m*n;
 const char *names[]={"U","meta"};
 SEXP res=PROTECT(result(2,names));
 double *u=output(res,0,REALSXP,(R_xlen_t)g*(p+1)),*meta=output(res,1,REALSXP,2);
 double *prior=(double *)R_alloc(g,sizeof(double));
 const double *var=ov==R_NilValue?NULL:input(ov,REALSXP,gn,"ov");
 if(ice_om_prior_c(0,m,g,n,input(st,INTSXP,g,"st"),input(en,INTSXP,g,"en"),
     input(y,REALSXP,mn,"y"),input(s2,REALSXP,mn,"s2"),input(obs,INTSXP,gn,"obs"),
     input(eta,REALSXP,gn,"eta"),off==R_NilValue?NULL:input(off,REALSXP,gn,"off"),var,prior)||
    ice_om_project_c(width==n?0:width,g,n,p,scalar(single,0,1,"singleton"),
     input(X,REALSXP,(R_xlen_t)n*p,"X"),input(v,REALSXP,n,"v"),input(xe,REALSXP,gn,"adjusted"),
     input(xo,INTSXP,gn,"seen"),input(V,REALSXP,XLENGTH(V),"V"),
     input(phi,REALSXP,g,"phi"),input(df,REALSXP,g,"df"),prior,input(a,REALSXP,n,"a"),
     input(b,REALSXP,n,"b"),var,u,meta))Rf_error("OrthoMulti projection failed");
 UNPROTECT(1);return res;
}
static SEXP r_ice_blind_c(SEXP x_M, SEXP x_G, SEXP x_N, SEXP x_st, SEXP x_en,
                          SEXP x_y, SEXP x_s2, SEXP x_obs, SEXP x_eta,
                          SEXP x_ki, SEXP x_rho, SEXP x_miss, SEXP x_dpc,
                          SEXP x_off, SEXP x_ov) {
  int M = scalar(x_M, 1, INT_MAX / 2, "M");
  int G = scalar(x_G, 1, INT_MAX / 2, "G");
  int N = scalar(x_N, 1, MAX_N_LIMIT, "N");
  const int *st = input(x_st, INTSXP, (R_xlen_t)G, "st");
  const int *en = input(x_en, INTSXP, (R_xlen_t)G, "en");
  const double *y = input(x_y, REALSXP, (R_xlen_t)M * N, "y");
  const double *s2 = input(x_s2, REALSXP, (R_xlen_t)M * N, "s2");
  const int *obs = input(x_obs, INTSXP, (R_xlen_t)G * N, "obs");
  const double *eta = input(x_eta, REALSXP, (R_xlen_t)G * N, "eta");
  const double *ki = input(x_ki, REALSXP, (R_xlen_t)G, "ki");
  const double *rho = input(x_rho, REALSXP, (R_xlen_t)G, "rho");
  double miss = value(x_miss, "miss");
  const double *dpc = input(x_dpc, REALSXP, (R_xlen_t)4, "dpc");
  const double *off = x_off == R_NilValue
                          ? NULL
                          : input(x_off, REALSXP, (R_xlen_t)G * N, "off");
  const double *ov =
      x_ov == R_NilValue ? NULL : input(x_ov, REALSXP, (R_xlen_t)G * N, "ov");
  const char *names[] = {"se", "ave", "vt"};
  SEXP res = PROTECT(result(3, names));
  double *out0 = output(res, 0, REALSXP, (R_xlen_t)G);
  double *out1 = output(res, 1, REALSXP, (R_xlen_t)G);
  double *out2 = output(res, 2, REALSXP, (R_xlen_t)G);
  int rc = ice_blind_c(M, G, N, st, en, y, s2, obs, eta, ki, rho, miss, dpc,
                       off, ov, out0, out1, out2);
  if (rc)
    Rf_error("ice_blind_c failed (status %d)", rc);
  UNPROTECT(1);
  return res;
}
int ice_phi_c(int G, int N, int P, const double *X, const double *eta,
              const int *obs, const int *k, double *phi);
static SEXP r_ice_phi_c(SEXP x_G, SEXP x_N, SEXP x_P, SEXP x_X, SEXP x_eta,
                        SEXP x_obs, SEXP x_k) {
  int G = scalar(x_G, 1, INT_MAX / 2, "G");
  int N = scalar(x_N, 1, MAX_N_LIMIT, "N");
  int P = scalar(x_P, 1, MAX_N_LIMIT, "P");
  const double *X = input(x_X, REALSXP, (R_xlen_t)N * P, "X");
  const double *eta = input(x_eta, REALSXP, (R_xlen_t)G * N, "eta");
  const int *obs = input(x_obs, INTSXP, (R_xlen_t)G * N, "obs");
  const int *k = input(x_k, INTSXP, (R_xlen_t)G, "k");
  const char *names[] = {"phi"};
  SEXP res = PROTECT(result(1, names));
  double *out0 = output(res, 0, REALSXP, (R_xlen_t)N);
  int rc = ice_phi_c(G, N, P, X, eta, obs, k, out0);
  if (rc)
    Rf_error("ice_phi_c failed (status %d)", rc);
  UNPROTECT(1);
  return res;
}
int ice_hc_c(int G, int two, double high, double gam, double floor_tau,
             const double *data, double *out);
static SEXP r_ice_hc_c(SEXP x_G, SEXP x_two, SEXP x_high, SEXP x_gam,
                       SEXP x_floor_tau, SEXP x_data) {
  int G = scalar(x_G, 1, INT_MAX / 2, "G");
  int two = scalar(x_two, 0, 1, "two");
  double high = value(x_high, "high");
  double gam = value(x_gam, "gam");
  double floor_tau = value(x_floor_tau, "floor_tau");
  const double *data = input(x_data, REALSXP, (R_xlen_t)16 * G, "data");
  const char *names[] = {"post"};
  SEXP res = PROTECT(result(1, names));
  double *out0 = output(res, 0, REALSXP, (R_xlen_t)3 * G);
  int rc = ice_hc_c(G, two, high, gam, floor_tau, data, out0);
  if (rc)
    Rf_error("ice_hc_c failed (status %d)", rc);
  UNPROTECT(1);
  return res;
}
int ice_ortho_np_receipt(int G, int D, const double *t, const double *df, const double *p,
             const double *se, const double *cov, const int *cap, double high,
             double *w, double *pw, double *stage, double *q, double *budget, const double *U, int pitch, int r_aux, double *max_norm, int N, const double *missing, double *sign_weight);
int ice_log_covariate_c(int n, const double *x, int auxiliary, double *out);

static SEXP r_ice_log_covariate_c(SEXP x, SEXP auxiliary) {
    if (TYPEOF(x) != REALSXP || XLENGTH(x) > INT_MAX)
        Rf_error("Expected a numeric covariate vector");
    int n = Rf_length(x);
    SEXP out = PROTECT(Rf_allocVector(REALSXP, n));
    if (ice_log_covariate_c(n, REAL(x), scalar(auxiliary, 0, 1, "auxiliary"), REAL(out)))
        Rf_error("Invalid log covariate");
    UNPROTECT(1);
    return out;
}

static SEXP r_ice_np_c(SEXP x_G, SEXP x_D, SEXP x_t, SEXP x_df, SEXP x_p,
                       SEXP x_se, SEXP x_cov, SEXP x_cap, SEXP x_high, SEXP x_U, SEXP x_pitch, SEXP x_r,
                       SEXP x_N, SEXP x_missing) {
  int G = scalar(x_G, 1, INT_MAX / 2, "G");
  int D = scalar(x_D, 1, 10, "D");
  const double *t = input(x_t, REALSXP, (R_xlen_t)G, "t");
  const double *df = input(x_df, REALSXP, (R_xlen_t)G, "df");
  const double *p = input(x_p, REALSXP, (R_xlen_t)G, "p");
  const double *se = input(x_se, REALSXP, (R_xlen_t)G, "se");
  const double *cov = input(x_cov, REALSXP, (R_xlen_t)G * D, "cov");
  const int *cap =
      x_cap == R_NilValue ? NULL : input(x_cap, INTSXP, (R_xlen_t)G, "cap");
  double high = value(x_high, "high");
  const char *names[] = {"w_dcov", "p_dcov", "q_stage1", "q_dcov", "budget","norm","sign_weight"};
  int capture = want_snapshot(x_G);
  SEXP res = PROTECT(result(6+capture, names));
  double *sign_weight = capture ? output(res, 6, REALSXP, G) : NULL;
  double *out0 = output(res, 0, REALSXP, (R_xlen_t)G);
  double *out1 = output(res, 1, REALSXP, (R_xlen_t)G);
  double *out2 = output(res, 2, REALSXP, (R_xlen_t)G);
  double *out3 = output(res, 3, REALSXP, (R_xlen_t)G);
  double *out4 = output(res, 4, REALSXP, (R_xlen_t)1);
  double *norm=output(res,5,REALSXP,1);
  int pitch=scalar(x_pitch,1,INT_MAX,"pitch"),r=scalar(x_r,0,pitch-1,"rank");
  if(r && D<3)Rf_error("Missing auxiliary columns");
  int rc = ice_ortho_np_receipt(G,D,t,df,p,se,cov,cap,high,out0,out1,out2,out3,out4,
    r?input(x_U,REALSXP,(R_xlen_t)G*pitch,"U"):NULL,pitch,r,norm,
    scalar(x_N, 2, MAX_N_LIMIT, "N"), x_missing == R_NilValue ? NULL : input(x_missing, REALSXP, G, "missing"), sign_weight);
  if (rc)
    Rf_error("ice_np_c failed (status %d)", rc);
  UNPROTECT(1);
  return res;
}

#include "iceman_lmm_v2.h"
static SEXP r_ice_lmm(SEXP id, SEXP x, SEXP y, SEXP prior, SEXP pen,
                      SEXP order) {
  if (TYPEOF(y) != REALSXP || XLENGTH(y) > INT_MAX)
    Rf_error("Invalid response");
  int n = (int)XLENGTH(y);
  ice_lmm_result fit;
  int rc =
      ice_lmm_fit_c(n, input(id, INTSXP, n, "cluster_id"),
                    input(x, REALSXP, 3 * (R_xlen_t)n, "design"), REAL(y), 1,
                    input(prior, REALSXP, 2, "prior"), value(pen, "penalty"),
                    NULL, scalar(order, 0, 64, "order"), 1, &fit);
  if (rc)
    Rf_error("ice_lmm_fit_c failed (status %d)", rc);
  const char *names[] = {"theta", "contrasts", "order"};
  SEXP res = PROTECT(result(3, names));
  memcpy(output(res, 0, REALSXP, 5), fit.theta, sizeof fit.theta);
  memcpy(output(res, 1, REALSXP, 6), fit.contrast, sizeof fit.contrast);
  *(int *)output(res, 2, INTSXP, 1) = fit.order;
  UNPROTECT(1);
  return res;
}

int ice_wposs_c(int m, int g, int n, int mode, const int *st, const int *en,
                const double *y, const double *meta, double *psi, double *out);
static SEXP r_ice_wposs_c(SEXP x_m, SEXP x_g, SEXP x_n, SEXP x_mode, SEXP x_st,
                          SEXP x_en, SEXP x_y, SEXP x_meta) {
  int m = scalar(x_m, 1, INT_MAX / 2, "m");
  int g = scalar(x_g, 1, INT_MAX / 2, "g");
  int n = scalar(x_n, 2, INT_MAX, "n");
  int mode = scalar(x_mode, 0, 2, "mode");
  const int *st = input(x_st, INTSXP, (R_xlen_t)g, "st");
  const int *en = input(x_en, INTSXP, (R_xlen_t)g, "en");
  const double *y = input(x_y, REALSXP, (R_xlen_t)m * n, "y");
  const double *meta = x_meta == R_NilValue
                           ? NULL
                           : input(x_meta, REALSXP, (R_xlen_t)3 * m, "meta");
  if ((double)m * n > R_XLEN_T_MAX || st[0] != 0 || en[g - 1] != m)
    Rf_error("Invalid precursor intervals");
  for (int i = 0; i < g; i++)
    if (en[i] <= st[i] || (i && st[i] != en[i - 1]))
      Rf_error("Invalid rows");
  const char *names[] = {"psi", "diag"};
  SEXP res = PROTECT(result(2, names));
  double *out_psi = output(res, 0, REALSXP, (R_xlen_t)m * n);
  double *out_out = output(res, 1, REALSXP, (R_xlen_t)10 + n);
  int rc = ice_wposs_c(m, g, n, mode, st, en, y, meta, out_psi, out_out);
  if (rc)
    Rf_error("ice_wposs_c failed (status %d)", rc);
  UNPROTECT(1);
  return res;
}
int ice_shock_lrt_c(int g, int n, int p, const double *X, const double *diag,
                    const int *k, const int *obs, const double *delta,
                    double *se, double *lrt);
static SEXP r_ice_shock_lrt_c(SEXP x_g, SEXP x_n, SEXP x_p, SEXP x_X,
                              SEXP x_diag, SEXP x_k, SEXP x_obs, SEXP x_delta,
                              SEXP x_se, SEXP x_lrt) {
  int g = scalar(x_g, 1, INT_MAX / 2, "g");
  int n = scalar(x_n, 2, INT_MAX, "n");
  int p = scalar(x_p, 1, n, "p");
  const double *X = input(x_X, REALSXP, (R_xlen_t)n * p, "X");
  const double *diag = input(x_diag, REALSXP, (R_xlen_t)10 + n, "diag");
  const int *k = input(x_k, INTSXP, (R_xlen_t)g, "k");
  const int *obs = input(x_obs, INTSXP, (R_xlen_t)g, "obs");
  const double *delta = input(x_delta, REALSXP, (R_xlen_t)g, "delta");
  const double *se = input(x_se, REALSXP, (R_xlen_t)g, "se");
  const double *lrt = input(x_lrt, REALSXP, (R_xlen_t)g, "lrt");

  const char *names[] = {"se", "lrt"};
  SEXP res = PROTECT(result(2, names));
  double *out_se = output(res, 0, REALSXP, (R_xlen_t)g);
  memcpy(out_se, se, ((R_xlen_t)g) * sizeof(double));
  double *out_lrt = output(res, 1, REALSXP, (R_xlen_t)g);
  memcpy(out_lrt, lrt, ((R_xlen_t)g) * sizeof(double));
  int rc = ice_shock_lrt_c(g, n, p, X, diag, k, obs, delta, out_se, out_lrt);
  if (rc)
    Rf_error("ice_shock_lrt_c failed (status %d)", rc);
  UNPROTECT(1);
  return res;
}
static int small_plexes(int n,const int *plex) {
  int *counts=(int *)R_alloc(n,sizeof(int));
  memset(counts,0,(size_t)n*sizeof(int));
  int compact=n>128;
  for(int j=0;j<n;j++){
    if(plex[j]<0 || plex[j]>=n) Rf_error("Invalid plex code");
    if(++counts[plex[j]]>32) compact=0;
  }
  return compact;
}
int ice_iso_prepare_layout_c(int compact,int m, int g, int n, const int *st, const int *en,
                      const int *plex, const double *y, const double *io,
                      const double *rt, const double *sn, double *b,
                      double *omega, double *kappa);
static SEXP r_ice_iso_prepare_c(SEXP x_m, SEXP x_g, SEXP x_n, SEXP x_st,
                                SEXP x_en, SEXP x_plex, SEXP x_y, SEXP x_io,
                                SEXP x_rt, SEXP x_sn) {
  int m = scalar(x_m, 1, INT_MAX / 2, "m");
  int g = scalar(x_g, 1, INT_MAX / 2, "g");
  int n = scalar(x_n, 2, INT_MAX, "n");
  const int *st = input(x_st, INTSXP, (R_xlen_t)g, "st");
  const int *en = input(x_en, INTSXP, (R_xlen_t)g, "en");
  const int *plex = input(x_plex, INTSXP, (R_xlen_t)n, "plex");
  const double *y = input(x_y, REALSXP, (R_xlen_t)m * n, "y");
  const double *io = input(x_io, REALSXP, (R_xlen_t)m * n, "io");
  const double *rt = input(x_rt, REALSXP, (R_xlen_t)m, "rt");
  const double *sn =
      x_sn == R_NilValue ? NULL : input(x_sn, REALSXP, (R_xlen_t)m, "sn");
  if ((double)m * n > R_XLEN_T_MAX || st[0] != 0 || en[g - 1] != m)
    Rf_error("Invalid precursor intervals");
  for (int i = 0; i < g; i++)
    if (en[i] <= st[i] || (i && st[i] != en[i - 1]))
      Rf_error("Invalid rows");
  const char *names[] = {"background", "omega", "kappa"};
  SEXP res = PROTECT(result(3, names));
  double *out_b = output(res, 0, REALSXP, (R_xlen_t)m * n);
  int compact=small_plexes(n,plex);
  double *out_omega = output(res, 1, REALSXP, (R_xlen_t)n * (compact?32:n));
  double *out_kappa = output(res, 2, REALSXP, (R_xlen_t)1);
  int rc = ice_iso_prepare_layout_c(compact,m, g, n, st, en, plex, y, io, rt, sn, out_b,
                             out_omega, out_kappa);
  if (rc)
    Rf_error("ice_iso_prepare_c failed (status %d)", rc);
  UNPROTECT(1);
  return res;
}
int curved_huber_schur_isopure_split_c(int compact,
    int G, int n, const int *st, const int *en, const int *plex,
    const double *aux, const double *omega, const double *raw, const double *y,
    const double *s2, const double *prior, const double *idf, const int *obs,
    const int *keep, const int *status, const int *bridge, double bridge_var,
    const double *rho, const double *df, double *alpha, double *eta, double *vd,
    double *V, double *phi, const double *fac, double *lever);
int ice_iso_modes_c(int compact, int m, int g, int n, const int *st,
                    const int *en, const int *plex, const double *y,
                    const double *bg, const double *omega, double *mode,
                    double *rho);
static SEXP r_curved_huber_schur_isopure_v2_c(
    SEXP x_m, SEXP x_G, SEXP x_n, SEXP x_st, SEXP x_en, SEXP x_plex, SEXP x_aux,
    SEXP x_omega, SEXP x_raw, SEXP x_y, SEXP x_s2, SEXP x_prior, SEXP x_idf,
    SEXP x_obs, SEXP x_keep, SEXP x_status, SEXP x_bridge, SEXP x_bridge_var,
    SEXP x_rho, SEXP x_df, SEXP x_alpha, SEXP x_eta, SEXP x_vd, SEXP x_V,
    SEXP x_phi, SEXP x_fac, SEXP x_mode) {
  int m = scalar(x_m, 1, INT_MAX / 2, "m");
  int G = scalar(x_G, 1, INT_MAX / 2, "G");
  int n = scalar(x_n, 2, INT_MAX, "n");
  const int *st = input(x_st, INTSXP, (R_xlen_t)G, "st");
  const int *en = input(x_en, INTSXP, (R_xlen_t)G, "en");
  const int *plex = input(x_plex, INTSXP, (R_xlen_t)n, "plex");
  const double *aux = input(x_aux, REALSXP, (R_xlen_t)2 * m * n, "aux");
  int compact=small_plexes(n,plex);
  const double *omega = input(x_omega, REALSXP, (R_xlen_t)n * (compact?32:n), "omega");
  const double *raw = input(x_raw, REALSXP, (R_xlen_t)m * n, "raw");
  const double *y = input(x_y, REALSXP, (R_xlen_t)m * n, "y");
  const double *s2 = input(x_s2, REALSXP, (R_xlen_t)m * n, "s2");
  const double *prior = input(x_prior, REALSXP, (R_xlen_t)m, "prior");
  const double *idf = input(x_idf, REALSXP, (R_xlen_t)m, "idf");
  const int *obs = input(x_obs, INTSXP, (R_xlen_t)G * n, "obs");
  const int *keep = input(x_keep, INTSXP, (R_xlen_t)m, "keep");
  const int *status = input(x_status, INTSXP, (R_xlen_t)G, "status");
  const int *bridge = input(x_bridge, INTSXP, (R_xlen_t)G, "bridge");
  double bridge_var = value(x_bridge_var, "bridge_var");
  const double *rho = input(x_rho, REALSXP, (R_xlen_t)G, "rho");
  const double *df = input(x_df, REALSXP, (R_xlen_t)G, "df");
  const double *alpha = input(x_alpha, REALSXP, (R_xlen_t)m, "alpha");
  const double *eta = input(x_eta, REALSXP, (R_xlen_t)G * n, "eta");
  const double *vd = input(x_vd, REALSXP, (R_xlen_t)G * n, "vd");
  R_xlen_t len=compact?((R_xlen_t)66*G+3*(R_xlen_t)m)*n+G+1:(R_xlen_t)G*n*n;
  const double *V = input(x_V, REALSXP, len, "V");
  const double *phi = input(x_phi, REALSXP, (R_xlen_t)G, "phi");
  if ((double)m * n > R_XLEN_T_MAX || st[0] != 0 || en[G - 1] != m)
    Rf_error("Invalid precursor intervals");
  for (int i = 0; i < G; i++)
    if (en[i] <= st[i] || (i && st[i] != en[i - 1]))
      Rf_error("Invalid rows");
  const char *names[] = {"alpha_ion", "eta_obs", "v_tech_diag", "V_tech_full",
                         "phi_int","lever","mode","iso_rho"};
  SEXP res = PROTECT(result(8, names));
  double *out_alpha = output(res, 0, REALSXP, (R_xlen_t)m);
  memcpy(out_alpha, alpha, ((R_xlen_t)m) * sizeof(double));
  double *out_eta = output(res, 1, REALSXP, (R_xlen_t)G * n);
  memcpy(out_eta, eta, ((R_xlen_t)G * n) * sizeof(double));
  double *out_vd = output(res, 2, REALSXP, (R_xlen_t)G * n);
  memcpy(out_vd, vd, ((R_xlen_t)G * n) * sizeof(double));
  if(compact) for(int i=0;i<G;i++)
    if(V[i]!=66.*i+3.*st[i] || V[i+1]!=66.*(i+1)+3.*en[i]) Rf_error("Invalid plex offsets");
  double *out_V = output(res, 3, REALSXP, len);
  memcpy(out_V, V, len * sizeof(double));
  double *out_phi = output(res, 4, REALSXP, (R_xlen_t)G);
  memcpy(out_phi, phi, ((R_xlen_t)G) * sizeof(double));
  double *lever=output(res,5,REALSXP,(R_xlen_t)m*n);
  double *mode=output(res,6,REALSXP,n);
  double *cross=output(res,7,REALSXP,1);
  if(x_mode==R_NilValue){
    double *bg=(double *)R_alloc((R_xlen_t)m*n,sizeof(double));
    for(size_t i=0;i<(size_t)m*n;i++) bg[i]=aux[2*i+1];
    if(ice_iso_modes_c(compact,m,G,n,st,en,plex,raw,bg,omega,mode,cross))
      Rf_error("Invalid plex modes");
  } else memcpy(mode,input(x_mode,REALSXP,n,"mode"),n*sizeof(double));
  int rc = curved_huber_schur_isopure_split_c(compact,
      G, n, st, en, plex, aux, omega, raw, y, s2, prior, idf, obs, keep, status,
      bridge, bridge_var, rho, df, out_alpha, out_eta, out_vd, out_V, out_phi,input(x_fac,REALSXP,(R_xlen_t)m*n,"scale"),lever);
  if (rc)
    Rf_error("curved_huber_schur_isopure_v2_c failed (status %d)", rc);
  UNPROTECT(1);
  return res;
}
int ice_joint_summary_c(int m, int g, int n, int mode, const int *st,
                        const int *en, const double *y, const double *weights,
                        double *eta, double *v, int *ke, double *curve);
static SEXP r_ice_joint_summary_c(SEXP x_m, SEXP x_g, SEXP x_n, SEXP x_mode,
                                  SEXP x_st, SEXP x_en, SEXP x_y,
                                  SEXP x_weights) {
  int m = scalar(x_m, 1, INT_MAX / 2, "m");
  int g = scalar(x_g, 1, INT_MAX / 2, "g");
  int n = scalar(x_n, 2, INT_MAX, "n");
  int mode = scalar(x_mode, 0, 2, "mode");
  const int *st = input(x_st, INTSXP, (R_xlen_t)g, "st");
  const int *en = input(x_en, INTSXP, (R_xlen_t)g, "en");
  const double *y = input(x_y, REALSXP, (R_xlen_t)m * n, "y");
  const double *weights =
      x_weights == R_NilValue
          ? NULL
          : input(x_weights, REALSXP, (R_xlen_t)m, "weights");
  if ((double)m * n > R_XLEN_T_MAX || st[0] != 0 || en[g - 1] != m)
    Rf_error("Invalid precursor intervals");
  for (int i = 0; i < g; i++)
    if (en[i] <= st[i] || (i && st[i] != en[i - 1]))
      Rf_error("Invalid rows");
  const char *names[] = {"eta", "variance", "k", "curve"};
  SEXP res = PROTECT(result(4, names));
  double *out_eta = output(res, 0, REALSXP, (R_xlen_t)g * n);
  double *out_v = output(res, 1, REALSXP, (R_xlen_t)g * n);
  int *out_ke = output(res, 2, INTSXP, (R_xlen_t)g);
  double *out_curve = output(res, 3, REALSXP, (R_xlen_t)3);
  int rc = ice_joint_summary_c(m, g, n, mode, st, en, y, weights, out_eta,
                               out_v, out_ke, out_curve);
  if (rc)
    Rf_error("ice_joint_summary_c failed (status %d)", rc);
  UNPROTECT(1);
  return res;
}
int ice_joint_c_receipt(int g, int h, int n, int p, int hc, int strict,
                const double *design, const double *contrast, const double *S,
                const double *vs, const int *ks, const int *counts,
                const double *H, const double *vh, const int *kh,
                const int *map, const double *cs, const double *ch, double *out,
                double *cov, int *flags, double *diag, double *);
static SEXP r_ice_joint_c(SEXP x_g, SEXP x_h, SEXP x_n, SEXP x_p, SEXP x_hc,
                          SEXP x_strict, SEXP x_design, SEXP x_contrast,
                          SEXP x_S, SEXP x_vs, SEXP x_ks, SEXP x_counts,
                          SEXP x_H, SEXP x_vh, SEXP x_kh, SEXP x_map, SEXP x_cs,
                          SEXP x_ch) {
  int g = scalar(x_g, 1, INT_MAX / 2, "g");
  int h = scalar(x_h, 1, INT_MAX / 2, "h");
  int n = scalar(x_n, 2, INT_MAX, "n");
  int p = scalar(x_p, 1, n, "p");
  int hc = scalar(x_hc, 0, 1, "hc");
  int strict = scalar(x_strict, 0, 1, "strict");
  const double *design = input(x_design, REALSXP, (R_xlen_t)n * p, "design");
  const double *contrast = input(x_contrast, REALSXP, (R_xlen_t)p, "contrast");
  const double *S = input(x_S, REALSXP, (R_xlen_t)g * n, "S");
  const double *vs = input(x_vs, REALSXP, (R_xlen_t)g * n, "vs");
  const int *ks = input(x_ks, INTSXP, (R_xlen_t)g, "ks");
  const int *counts = input(x_counts, INTSXP, (R_xlen_t)g, "counts");
  const double *H = input(x_H, REALSXP, (R_xlen_t)h * n, "H");
  const double *vh = input(x_vh, REALSXP, (R_xlen_t)h * n, "vh");
  const int *kh = input(x_kh, INTSXP, (R_xlen_t)h, "kh");
  const int *map = input(x_map, INTSXP, (R_xlen_t)g, "map");
  const double *cs = input(x_cs, REALSXP, (R_xlen_t)3, "cs");
  const double *ch = input(x_ch, REALSXP, (R_xlen_t)3, "ch");
  if ((double)g * n > R_XLEN_T_MAX || (double)h * n > R_XLEN_T_MAX)
    Rf_error("Invalid joint assay size");
  int capture = Rf_getAttrib(x_design, Rf_install("receipt")) != R_NilValue;
  const char *names[] = {"out", "cov", "flags", "diag", "receipt"};
  SEXP res = PROTECT(result(4 + capture, names));
  double *out_out = output(res, 0, REALSXP, (R_xlen_t)5 * g);
  double *out_cov = output(res, 1, REALSXP, (R_xlen_t)7 * g);
  int *out_flags = output(res, 2, INTSXP, (R_xlen_t)9 * g);
  double *out_diag = output(res, 3, REALSXP, (R_xlen_t)9);
  double *state = capture ? output(res, 4, REALSXP, 4 * (R_xlen_t)g) : NULL;
  int rc = ice_joint_c_receipt(g, h, n, p, hc, strict, design, contrast, S, vs, ks,
                       counts, H, vh, kh, map, cs, ch, out_out, out_cov,
                       out_flags, out_diag, state);
  if (rc)
    Rf_error("ice_joint_c failed (status %d)", rc);
  UNPROTECT(1);
  return res;
}
int ice_iso_polish_c(int M, int G, int N, const int *st, const int *en,
                     const double *y, const double *s2, const int *obs,
                     const double *vd, const int *keep, const int *k,
                     const int *status, const int *bridge, const double *rho,
                     const double *a, const double *b, const double *pi,
                     double *alpha, double *eta);
static SEXP r_ice_iso_polish_c(SEXP x_M, SEXP x_G, SEXP x_N, SEXP x_st,
                               SEXP x_en, SEXP x_y, SEXP x_s2, SEXP x_obs,
                               SEXP x_vd, SEXP x_keep, SEXP x_k, SEXP x_status,
                               SEXP x_bridge, SEXP x_rho, SEXP x_a, SEXP x_b,
                               SEXP x_pi, SEXP x_alpha, SEXP x_eta) {
  int M = scalar(x_M, 1, INT_MAX / 2, "M");
  int G = scalar(x_G, 1, INT_MAX / 2, "G");
  int N = scalar(x_N, 1, MAX_N_LIMIT, "N");
  const int *st = input(x_st, INTSXP, (R_xlen_t)G, "st");
  const int *en = input(x_en, INTSXP, (R_xlen_t)G, "en");
  const double *y = input(x_y, REALSXP, (R_xlen_t)M * N, "y");
  const double *s2 = input(x_s2, REALSXP, (R_xlen_t)M * N, "s2");
  const int *obs = input(x_obs, INTSXP, (R_xlen_t)G * N, "obs");
  const double *vd = input(x_vd, REALSXP, (R_xlen_t)G * N, "vd");
  const int *keep = input(x_keep, INTSXP, (R_xlen_t)M, "keep");
  const int *k = input(x_k, INTSXP, (R_xlen_t)G, "k");
  const int *status = input(x_status, INTSXP, (R_xlen_t)G, "status");
  const int *bridge = input(x_bridge, INTSXP, (R_xlen_t)G, "bridge");
  const double *rho = input(x_rho, REALSXP, (R_xlen_t)G, "rho");
  const double *a = input(x_a, REALSXP, (R_xlen_t)N, "a");
  const double *b = input(x_b, REALSXP, (R_xlen_t)N, "b");
  const double *pi = input(x_pi, REALSXP, (R_xlen_t)N, "pi");
  const double *alpha = input(x_alpha, REALSXP, (R_xlen_t)M, "alpha");
  const double *eta = input(x_eta, REALSXP, (R_xlen_t)G * N, "eta");
  const char *names[] = {"alpha_ion", "eta_obs"};
  SEXP res = PROTECT(result(2, names));
  double *out0 = output(res, 0, REALSXP, (R_xlen_t)M);
  double *out1 = output(res, 1, REALSXP, (R_xlen_t)G * N);
  memcpy(out0, alpha, (size_t)M * sizeof(double));
  memcpy(out1, eta, (size_t)G * N * sizeof(double));
  int rc = ice_iso_polish_c(M, G, N, st, en, y, s2, obs, vd, keep, k, status,
                            bridge, rho, a, b, pi, out0, out1);
  if (rc)
    Rf_error("ice_iso_polish_c failed (status %d)", rc);
  UNPROTECT(1);
  return res;
}

int ice_bridge_tmt_c_receipt(int,int,int,const double*,const int*,const double*,double*,double*, double *);
static SEXP r_bridge_tmt(SEXP yg,SEXP xb,SEXP xc,SEXP y,SEXP arm,SEXP dpc){
  int g=scalar(yg,1,INT_MAX,"G"),b=scalar(xb,1,4096,"B"),c=scalar(xc,1,18,"C");
  int capture = Rf_getAttrib(yg, Rf_install("receipt")) != R_NilValue;
  const char *names[]={"curves","out", "receipt"};
  SEXP res=PROTECT(result(2 + capture,names));
  double *d=output(res,0,REALSXP,3*(b+1));
  double *o=output(res,1,REALSXP,12*(R_xlen_t)g);
  double *state = capture ? output(res, 2, REALSXP, (R_xlen_t)g * b * c) : NULL;
  if(ice_bridge_tmt_c_receipt(g,b,c,input(y,REALSXP,(R_xlen_t)g*b*c,"Y"),
     input(arm,INTSXP,b*c,"arm"),dpc==R_NilValue?NULL:input(dpc,REALSXP,3*(b+1),"dpc"),d,o,state))
    Rf_error("Invalid bridge input or fit failure");
  UNPROTECT(1);
  return res;
}
extern int ice_csva_v41_c_receipt(size_t, size_t, size_t, size_t, size_t, int, int, size_t,
                      int, const int *,
                      const double *, const double *, const double *,
                      const double *, const double *, const int *, const int *,
                      double *, double *, double *, double *, double *, double *, double *);

static SEXP r_csva(SEXP ng, SEXP nn, SEXP np, SEXP cap, SEXP threshold,
                   SEXP method, SEXP moderated, SEXP stride, SEXP y, SEXP x,
                   SEXP contrast, SEXP variance, SEXP curves, SEXP pep,
                   SEXP ctl) {
  int g = scalar(ng, 1, INT_MAX, "G"), n = scalar(nn, 2, INT_MAX, "N");
  int p = scalar(np, 1, 16, "P"),
      width = scalar(stride, 1, n, "variance width");
  const char *names[] = {"factors", "out", "meta", "dpc", "extra", "attenuation", "snapshot"};
  int capture = want_snapshot(ng);
  SEXP res = PROTECT(result(6+capture, names));
  double *snapshot = capture ? output(res, 6, REALSXP, 6+(R_xlen_t)g*(n+2.)) : NULL;
  double *z = output(res, 0, REALSXP, 15 * (R_xlen_t)n);
  double *out = output(res, 1, REALSXP, 8 * (R_xlen_t)g);
  double *meta = output(res, 2, REALSXP, 9);
  double *dpc = output(res, 3, REALSXP, 3 * (R_xlen_t)n);
  double *extra = output(res, 4, REALSXP, 260);
  double *attenuation = output(res, 5, REALSXP, 1);
  int rc = ice_csva_v41_c_receipt(
          g, n, p, scalar(cap, 0, 15, "k_max"),
          scalar(threshold, 0, INT_MAX, "min_df_perp"),
          scalar(method, 0, 5, "mode"), scalar(moderated, 0, 1, "premoderated"),
          width, 0, NULL, input(y, REALSXP, (R_xlen_t)g * n, "Y"),
          input(x, REALSXP, (R_xlen_t)n * p, "X"),
          input(contrast, REALSXP, p, "contrast"),
          variance == R_NilValue
              ? NULL
              : input(variance, REALSXP, (R_xlen_t)g * width, "sigma2"),
          curves == R_NilValue ? NULL
                               : input(curves, REALSXP, (R_xlen_t)n * 3, "dpc"),
          input(pep, INTSXP, g, "peptides"), input(ctl, INTSXP, g, "controls"),
          z, out, meta, dpc, extra, attenuation, snapshot);
  if (rc == -3 && Rf_asInteger(method) >= 3)
    Rf_error("Insufficient controls or non-positive corrected loading Gram");
  if (rc == -3)
    Rf_error("RUV requires observed controls and at least k_hat + 2 usable controls "
             "with informative loadings when factors are retained");
  if (rc)
    Rf_error(
        "csva fit failed. Check rank, contrast, DPC, controls and variances");
  UNPROTECT(1);
  return res;
}
extern int ice_glmm_c_receipt(int, int, int, int, int, int, int, int, int, int,
                      const int *, const int *, const double *, const double *,
                      const double *, const double *, const double *,
                      const double *, double *, double *, double *, int *, double *);

static SEXP r_glmm(SEXP dims, SEXP id, SEXP batch, SEXP y, SEXP x, SEXP c,
                   SEXP z, SEXP curves, SEXP limit) {
  const int *d = input(dims, INTSXP, 9, "dimensions");
  int g = d[0], n = d[1], p = d[2], q = d[3], top = d[6];
  if (g < 1 || n < 2 || p < 1 || p > 64 || q < 1 || q > 3 ||
      top < 0 || top > 2)
    Rf_error("Invalid GLMM dimensions");
  int v = 1 + q + (top != 0);
  R_xlen_t nl = limit == R_NilValue ? 0 : XLENGTH(limit);
  if (limit != R_NilValue && nl != 1 && nl != n)
    Rf_error("Expected one or N limits");
  int capture = Rf_getAttrib(dims, Rf_install("receipt")) != R_NilValue;
  const char *names[] = {"out", "meta", "dpc", "iterations", "receipt"};
  SEXP res = PROTECT(result(4 + capture, names));
  double *out = output(res, 0, REALSXP, (6 + v) * (R_xlen_t)g);
  double *meta = output(res, 1, REALSXP, 2 + v * v);
  double *fit = output(res, 2, REALSXP, 3 * (R_xlen_t)n);
  int *steps = output(res, 3, INTSXP, g);
  double *state = capture ? output(res, 4, REALSXP, (R_xlen_t)g * 8) : NULL;
  int rc = ice_glmm_c_receipt(
      g, n, p, q, d[4], d[5], top, d[7], d[8], (int)nl,
      input(id, INTSXP, n, "cluster_id"),
      top ? input(batch, INTSXP, n, "batch_id") : NULL,
      input(y, REALSXP, (R_xlen_t)g * n, "Y"),
      input(x, REALSXP, (R_xlen_t)n * p, "X"),
      input(c, REALSXP, p, "contrast"), input(z, REALSXP, (R_xlen_t)n * q, "Z"),
      curves == R_NilValue ? NULL : input(curves, REALSXP, 3 * (R_xlen_t)n, "dpc"),
      nl ? input(limit, REALSXP, nl, "limit") : NULL, out, meta, fit, steps, state);
  if (rc < 0)
    Rf_error("GLMM failed (%d). Check rank, replication, nesting, DPC and limits", rc);
  UNPROTECT(1);
  return res;
}

extern int ice_glmm_precursor_c_receipt(int, int, int, int, int, int, const int *,
                                const double *, const int *, const double *,
                                const double *, const double *, double *, int *,
                                double *, double *);

static SEXP r_glmm_precursor(SEXP dims, SEXP id, SEXP y, SEXP cluster,
                             SEXP x, SEXP z, SEXP contrast) {
  const int *d = input(dims, INTSXP, 6, "dimensions");
  int m = d[0], g = d[1], n = d[2], p = d[3], q = d[4];
  if (g < 1 || m < g || n < 2 || m > INT_MAX / n || p < 1 || p > 64 ||
      p >= n || q < 1 || q > 3 || d[5] < 2 || d[5] >= n)
    Rf_error("Invalid precursor GLMM dimensions");
  int capture = Rf_getAttrib(dims, Rf_install("receipt")) != R_NilValue;
  const char *names[] = {"out", "audit", "theta", "receipt"};
  SEXP res = PROTECT(result(3 + capture, names));
  double *out = output(res, 0, REALSXP, 6 * (R_xlen_t)g);
  int *audit = output(res, 1, INTSXP, 2);
  double *theta = output(res, 2, REALSXP, (1 + q) * (R_xlen_t)g);
  double *state = capture ? output(res, 3, REALSXP, (R_xlen_t)g * (11 + (R_xlen_t)n)
                                  + 2 + 4 * (R_xlen_t)n + 3 * (R_xlen_t)m) : NULL;
  int rc = ice_glmm_precursor_c_receipt(
      m, g, n, p, q, d[5], input(id, INTSXP, m, "protein_ids"),
      input(y, REALSXP, (R_xlen_t)m * n, "Y"),
      input(cluster, INTSXP, n, "cluster_ids"),
      input(x, REALSXP, (R_xlen_t)n * p, "design"),
      input(z, REALSXP, (R_xlen_t)n * q, "Z"),
      input(contrast, REALSXP, p, "contrast"), out, audit, theta, state);
  if (rc == -2) Rf_error("Precursor GLMM allocation failed");
  if (rc < 0)
    Rf_error("Precursor GLMM failed (%d). Check design rank and cluster replication", rc);
  UNPROTECT(1);
  return res;
}

static SEXP r_unified_v41(SEXP dims, SEXP y, SEXP x, SEXP offsets, SEXP plate,
                         SEXP z, SEXP L, SEXP curves, SEXP ctl, SEXP anchor) {
    const int *d = input(dims, INTSXP, 8, "dimensions");
    int g = d[0], n = d[1], p = d[2], j = d[3], q = d[5], r = d[6], cap = d[7];
    if (g < 1 || g > INT_MAX / 8 || n < 2 || n > 1000000 ||
        p < 1 || p > 32 || j <= p || j > n || d[4] < 2 || d[4] > 256 ||
        q < 1 || q > 3 || r < 1 || r > p || cap < 0 || cap > 12 ||
        cap > g || p + cap > 32)
        Rf_error("Invalid unified dimensions");
    const char *names[] = {"beta", "se", "stats", "re", "alignment", "status", "k", "df", "df_test", "risk", "snapshot"};
    int capture = want_snapshot(dims);
    SEXP res = PROTECT(result(10+capture, names));
    double *snapshot = capture ? output(res, 10, REALSXP, q*q+1+(R_xlen_t)n*cap+r*r*cap*cap) : NULL;
    double *beta = output(res, 0, REALSXP, (R_xlen_t)g * r);
    double *se = output(res, 1, REALSXP, (R_xlen_t)g * r);
    double *stats = output(res, 2, REALSXP, (R_xlen_t)g * 3);
    double *re = output(res, 3, REALSXP, (R_xlen_t)g * (q*q + 1));
    double *alignment = output(res, 4, REALSXP, r * (cap + 1));
    int *status = output(res, 5, INTSXP, g);
    int *k = output(res, 6, INTSXP, 1);
    double *df = output(res, 7, REALSXP, 1);
    double *df_test = output(res, 8, REALSXP, g);
    double *risk = output(res, 9, REALSXP, 3 * r);
    int rc = ice_unified_v41_c_receipt(d, input(y, REALSXP, (R_xlen_t)g * n, "Y"),
        input(x, REALSXP, n * p, "X"), input(offsets, INTSXP, j + 1, "offsets"),
        input(plate, INTSXP, n, "plate"), input(z, REALSXP, n * q, "Z"),
        input(L, REALSXP, r * p, "contrast"), input(curves, REALSXP, 2 * g, "curves"),
        beta, se, stats, re, alignment, status, k, df, df_test,
        ctl == R_NilValue ? NULL : input(ctl, INTSXP, g, "control_mask"),
        scalar(anchor, 0, 1, "anchor_factors"), risk, snapshot);
    if (rc)
        Rf_error("Unified fit failed (%d). Check rank, crossed replication, censoring and k_max", rc);
    UNPROTECT(1);
    return res;
}

/* Retain the original eight-argument registration for native callers. */
static SEXP r_unified_v4(SEXP dims, SEXP y, SEXP x, SEXP offsets, SEXP plate,
                         SEXP z, SEXP L, SEXP curves) {
    SEXP anchor = PROTECT(Rf_ScalarLogical(0));
    SEXP fit = r_unified_v41(dims, y, x, offsets, plate, z, L, curves,
                             R_NilValue, anchor);
    UNPROTECT(1);
    return fit;
}

static SEXP r_survival_v4(SEXP dims, SEXP y, SEXP time, SEXP event, SEXP x, SEXP curves) {
    const int *d = input(dims, INTSXP, 4, "dimensions");
    int g = d[0], n = d[1], p = d[2];
    if (g < 1 || n < 2 || p < 1 || p > 32 || p >= n || n > INT_MAX / (p + 1))
        Rf_error("Invalid survival dimensions");
    const char *names[] = {"out", "status", "family", "snapshot"};
    int capture = want_snapshot(dims);
    SEXP res = PROTECT(result(3+capture, names));
    double *snapshot = capture ? output(res, 3, REALSXP, p+2+(R_xlen_t)n*(p+1)) : NULL;
    double *out = output(res, 0, REALSXP, (R_xlen_t)g * 10);
    int *status = output(res, 1, INTSXP, g);
    int *family = output(res, 2, INTSXP, 1);
    int rc = ice_survival_v4_c_receipt(g, n, p, d[3], input(y, REALSXP, (R_xlen_t)g * n, "Y"),
        input(time, REALSXP, n, "time"), input(event, REALSXP, n, "status"),
        input(x, REALSXP, n * p, "X"),
        curves == R_NilValue ? NULL : input(curves, REALSXP, (R_xlen_t)n * 3, "curves"),
        out, status, family, snapshot);
    if (rc == -3) Rf_error("AF_EVENTS: need at least 40 events and 8 per column");
    if (rc == -4) Rf_error("AF_RANK: deficient X");
    if (rc == -5) Rf_error("AF_NULL: cohort null fit failed");
    if (rc == -6) Rf_error("AF_DF: insufficient degrees of freedom");
    if (rc == -2) Rf_error("AF_MEMORY");
    if (rc) Rf_error("AF_BAD_INPUT: check time, status, X and detection parameters");
    UNPROTECT(1);
    return res;
}

static const R_CallMethodDef methods[] = {
    {"ice_unified_v4_c", (DL_FUNC)(void (*)(void))r_unified_v4, 8},
    {"ice_unified_v41_c", (DL_FUNC)(void (*)(void))r_unified_v41, 10},
    {"ice_survival_v4_c", (DL_FUNC)(void (*)(void))r_survival_v4, 6},
    {"ice_glmm_precursor_c", (DL_FUNC)(void (*)(void))r_glmm_precursor, 7},
    {"ice_glmm_c", (DL_FUNC)(void (*)(void))r_glmm, 9},
    {"ice_csva_c", (DL_FUNC)(void (*)(void))r_csva, 15},
    {"ice_om_project_c", (DL_FUNC)(void (*)(void))r_om, 22},
    {"ice_bridge_tmt_c", (DL_FUNC)(void (*)(void))r_bridge_tmt, 6},
    {"ice_wposs_c", (DL_FUNC)(void (*)(void))r_ice_wposs_c, 8},
    {"ice_shock_lrt_c", (DL_FUNC)(void (*)(void))r_ice_shock_lrt_c, 10},
    {"ice_iso_prepare_c", (DL_FUNC)(void (*)(void))r_ice_iso_prepare_c, 10},
    {"curved_huber_schur_isopure_v2_c", (DL_FUNC)(void (*)(void))r_curved_huber_schur_isopure_v2_c, 27},
    {"ice_joint_summary_c", (DL_FUNC)(void (*)(void))r_ice_joint_summary_c, 8},
    {"ice_joint_c", (DL_FUNC)(void (*)(void))r_ice_joint_c, 18},
    {"ice_iso_polish_c", (DL_FUNC)(void (*)(void))r_ice_iso_polish_c, 19},
    {"ice_polish_c", (DL_FUNC)(void (*)(void))r_ice_polish_c, 19},
    {"ice_blind_c", (DL_FUNC)(void (*)(void))r_ice_blind_c, 15},
    {"ice_phi_c", (DL_FUNC)(void (*)(void))r_ice_phi_c, 7},
    {"ice_hc_c", (DL_FUNC)(void (*)(void))r_ice_hc_c, 6},
    {"ice_log_covariate_c", (DL_FUNC)(void (*)(void))r_ice_log_covariate_c, 2},
    {"ice_np_c", (DL_FUNC)(void (*)(void))r_ice_np_c, 14},
    {"ice_lmm", (DL_FUNC)(void (*)(void))r_ice_lmm, 6},
    {"iceman_intensity_log2", (DL_FUNC)(void (*)(void))iceman_intensity_log2, 1},
    {"iceman_feature_log", (DL_FUNC)(void (*)(void))iceman_feature_log, 2},
    {"iceman_mcar", (DL_FUNC)(void (*)(void))iceman_mcar, 6},
    {"iceman_trend_exp", (DL_FUNC)(void (*)(void))iceman_trend_exp, 1},
    {"iceman_prelim_profiles", (DL_FUNC)(void (*)(void))iceman_prelim_profiles, 6},
    {"iceman_ion_medpolish_resid", (DL_FUNC)(void (*)(void))iceman_ion_medpolish_resid, 6},
    {"iceman_huber_schur", (DL_FUNC)(void (*)(void))iceman_huber_schur, 12},
    {"iceman_canonical_glm_reparam", (DL_FUNC)(void (*)(void))iceman_canonical_glm_reparam, 4},
    {"iceman_omnibus_summary", (DL_FUNC)(void (*)(void))r_omnibus_summary, 9},
    {"ice_ns_basis", (DL_FUNC)(void (*)(void))r_ns_basis, 4},
    {"iceman_omnibus_anchor", (DL_FUNC)(void (*)(void))r_omnibus_anchor, 6},
    {"iceman_omnibus_adjust", (DL_FUNC)(void (*)(void))r_omnibus_adjust, 5},
    {"iceman_ice_lrt", (DL_FUNC)(void (*)(void))iceman_ice_lrt, 35},
    {"iceman_f_sf_vec", (DL_FUNC)(void (*)(void))iceman_f_sf_vec, 4},
    {"iceman_fit_smooth_trend_1d", (DL_FUNC)(void (*)(void))iceman_fit_smooth_trend_1d, 4},
    {"iceman_pairwise_mode_sync", (DL_FUNC)(void (*)(void))iceman_pairwise_mode_sync, 7},
    {"ortho_disp", (DL_FUNC)(void (*)(void))r_ortho_disp, 8},
    {"ortho_sparse", (DL_FUNC)(void (*)(void))r_ortho_sparse, 6},
    {"iceman_oof_shorth_sync", (DL_FUNC)(void (*)(void))iceman_oof_shorth_sync, 7},
    {"iceman_smooth_shorth_sync", (DL_FUNC)(void (*)(void))iceman_smooth_shorth_sync, 7},
    {"iceman_pool_and_collinearity", (DL_FUNC)(void (*)(void))iceman_pool_and_collinearity, 12},
    {"iceman_compute_collinearity_all", (DL_FUNC)(void (*)(void))iceman_compute_collinearity_all,
     7},
    {"iceman_fit_cell_var_oof", (DL_FUNC)(void (*)(void))iceman_fit_cell_var_oof, 14},
    {"iceman_compute_2group_resid_tech_var",
     (DL_FUNC)(void (*)(void))iceman_compute_2group_resid_tech_var, 6},
    {"iceman_compute_glm_resid_tech_var",
     (DL_FUNC)(void (*)(void))iceman_compute_glm_resid_tech_var, 9},
    {"iceman_stratified_mode_sync", (DL_FUNC)(void (*)(void))iceman_stratified_mode_sync, 7},
    {"iceman_fit_ion_var_prior", (DL_FUNC)(void (*)(void))iceman_fit_ion_var_prior, 10},
    {"iceman_fit_d0_mixed_df_winsor", (DL_FUNC)(void (*)(void))iceman_fit_d0_mixed_df_winsor, 4},
    {"iceman_fit_ovc_eb", (DL_FUNC)(void (*)(void))iceman_fit_ovc_eb, 9},
    {"iceman_fit_dpc_12start", (DL_FUNC)(void (*)(void))iceman_fit_dpc_12start, 8},
    {"iceman_estimate_rho_miss_gh7", (DL_FUNC)(void (*)(void))iceman_estimate_rho_miss_gh7, 16},
    {"iceman_estimate_per_prot_rho_eb", (DL_FUNC)(void (*)(void))iceman_estimate_per_prot_rho_eb,
     18},
    {"iceman_bh_adjust", (DL_FUNC)(void (*)(void))iceman_bh_adjust, 2},
    {"iceman_project_box_simplex_mean1", (DL_FUNC)(void (*)(void))iceman_project_box_simplex_mean1,
     4},
    {"iceman_mc_stopped_bky", (DL_FUNC)(void (*)(void))iceman_mc_stopped_bky, 5},
    {"iceman_dcov_bh_mcbky", (DL_FUNC)(void (*)(void))iceman_dcov_bh_mcbky, 11},
    {"iceman_digamma_vec", (DL_FUNC)(void (*)(void))iceman_digamma_vec, 2},
    {"iceman_trigamma_vec", (DL_FUNC)(void (*)(void))iceman_trigamma_vec, 2},
    {"iceman_t_sf_two_sided_vec", (DL_FUNC)(void (*)(void))iceman_t_sf_two_sided_vec, 3},
    {"iceman_scale_or_blend_w_tech", (DL_FUNC)(void (*)(void))iceman_scale_or_blend_w_tech, 10},
    {NULL, NULL, 0}};
void attribute_visible R_init_iceman(DllInfo *dll) {
    R_registerRoutines(dll, NULL, methods, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
}
