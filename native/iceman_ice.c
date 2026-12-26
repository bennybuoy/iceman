/* iceman_ice.c - ICEMAN v0.1.0 Pure ISO C99 + OpenMP Zero-SciPy Engine for MS Proteomics.
 * Core Extensions:
 *   1. Exact Leave-Two-Out Symmetric Log-DP Beta-Binomial Marginalization of Latent Per-Protein
 *      Run-Level Identification Dropout (estimate_prot_mcar_beta_v8_c, ice_lrt_v8_c), Unverified
 *      Single-Precursor (K == 1) Variance Guard, and 35%-Shorth Pairwise Mode Synchronisation.
 *   2. Empirical Residual-Subspace Technical Variance Calibration (fit_ovc_eb_v8_c) for TMT GLMs.
 *   3. First-Class PTM Site-Level Stoichiometry Mode (ice_lrt_ptm_v8_c) conditioning physical DPC
 *      censoring on host-protein abundance O_{g,s} + (X * beta_g)_s with host variance V^off_{g,s}.
 *   4. Portable Pure ISO C99 Compilation (-std=c99 -fopenmp -lm, zero lgamma/signgam symbols).
 */

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define ICE_WB_API
#define ICE_LMM_API
#include "iceman_woodbury_v2.h"
#include "iceman_lmm_v2.h"

#define MAX_N 32
#define MAX_N_LIMIT INT_MAX
#define MAX_GH_Q 64
#define NEAR_DUP_ABS_TOL 2.0e-3

typedef struct {
    uint64_t *w;
} run_mask_t;

static inline void run_mask_set(run_mask_t *m, int s) {
    m->w[(unsigned)s >> 6] |= (1ULL << ((unsigned)s & 63u));
}

static inline int run_mask_test(const run_mask_t *m, int s) {
    return (int)((m->w[(unsigned)s >> 6] >> ((unsigned)s & 63u)) & 1ULL);
}

static inline int run_mask_eq(const run_mask_t *a, const run_mask_t *b, int n_words) {
    for (int w = 0; w < n_words; ++w) {
        if (a->w[w] != b->w[w]) return 0;
    }
    return 1;
}

static inline int run_mask_cmp(const run_mask_t *a, const run_mask_t *b, int n_words) {
    for (int w = n_words - 1; w >= 0; --w) {
        if (a->w[w] != b->w[w]) return (a->w[w] > b->w[w]) - (a->w[w] < b->w[w]);
    }
    return 0;
}

typedef struct {
    int s0;
    int s1;
} interval_pair_t;

static int cmp_interval_pair(const void *a, const void *b) {
    const interval_pair_t *ia = (const interval_pair_t *)a;
    const interval_pair_t *ib = (const interval_pair_t *)b;
    if (ia->s0 != ib->s0) return (ia->s0 > ib->s0) - (ia->s0 < ib->s0);
    return (ia->s1 > ib->s1) - (ia->s1 < ib->s1);
}

/*
 * Validate that [starts[g], ends[g]) for g = 0..G-1 all satisfy 0 <= s0 <= s1 <= M
 * and that all non-empty intervals (s1 > s0) are pairwise disjoint.
 * Returns 0 if valid, -1 if malformed/overlapping, -2 on allocation failure.
 */
static int validate_disjoint_intervals_c(const int *starts, const int *ends, int G, int M) {
    if (!starts || !ends || G <= 0 || M <= 0) return -1;

    int prev_end = 0;
    int monotonic = 1;
    int n_nonempty = 0;
    for (int g = 0; g < G; ++g) {
        int s0 = starts[g];
        int s1 = ends[g];
        if (s0 < 0 || s1 < s0 || s1 > M) return -1;
        if (s1 > s0) {
            if (s0 < prev_end) monotonic = 0;
            prev_end = s1;
            n_nonempty++;
        }
    }
    if (monotonic || n_nonempty <= 1) return 0;

    if ((size_t)n_nonempty > SIZE_MAX / sizeof(interval_pair_t)) return -2;
    interval_pair_t *pairs = (interval_pair_t *)malloc((size_t)n_nonempty * sizeof(interval_pair_t));
    if (!pairs) return -2;

    int idx = 0;
    for (int g = 0; g < G; ++g) {
        if (ends[g] > starts[g]) {
            pairs[idx].s0 = starts[g];
            pairs[idx].s1 = ends[g];
            idx++;
        }
    }
    qsort(pairs, (size_t)n_nonempty, sizeof(interval_pair_t), cmp_interval_pair);
    for (int i = 1; i < n_nonempty; ++i) {
        if (pairs[i].s0 < pairs[i - 1].s1) {
            free(pairs);
            return -1;
        }
    }
    free(pairs);
    return 0;
}

/*
 * Validate that [starts[g], ends[g]) for g = 0..G-1 are valid pairwise-disjoint
 * sub-intervals of [0, M) AND form a complete cover of all M rows
 * (sum_{g=0}^{G-1} (ends[g] - starts[g]) == M).
 * Required by all routines that scan rows 0..M-1 via row-to-protein / row-to-fold maps.
 */
static int validate_complete_partition_c(const int *starts, const int *ends, int G, int M) {
    int vrc = validate_disjoint_intervals_c(starts, ends, G, M);
    if (vrc != 0) return vrc;
    size_t covered = 0;
    for (int g = 0; g < G; ++g) {
        covered += (size_t)(ends[g] - starts[g]);
    }
    return (covered == (size_t)M) ? 0 : -1;
}

static inline int checked_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0 && b > SIZE_MAX / a) return -1;
    *out = a * b;
    return 0;
}

static inline double norm_cdf(double x) {
    return 0.5 * erfc(-x * 0.70710678118654752440);
}

static inline double norm_pdf(double x) {
    if (x > 37.0 || x < -37.0) return 0.0;
    return 0.39894228040143267794 * exp(-0.5 * x * x);
}

/*
 * High-precision missingness probability p_miss = pi0 + (1 - pi0) * Phi(-z) and log(p_miss).
 */
static inline void eval_pmiss_and_log(double z, double pi0, double *out_pm, double *out_log_pm) {
    if (z < 0.0) {
        double c_obs = (1.0 - pi0) * norm_cdf(z);
        if (c_obs < 0.0) c_obs = 0.0;
        if (c_obs >= 1.0 - 1e-300) {
            *out_pm = 1e-300;
            *out_log_pm = log(1e-300);
        } else {
            *out_pm = 1.0 - c_obs;
            *out_log_pm = log1p(-c_obs);
        }
    } else {
        double pm = pi0 + (1.0 - pi0) * norm_cdf(-z);
        if (pm < 1e-300) pm = 1e-300;
        *out_pm = pm;
        *out_log_pm = log(pm);
    }
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static void sort_double_buf(double *buf, size_t n) {
    if (n <= 1) return;
    if (n <= 32) {
        for (size_t i = 1; i < n; ++i) {
            double v = buf[i];
            size_t j = i;
            while (j > 0 && buf[j - 1] > v) {
                buf[j] = buf[j - 1];
                --j;
            }
            buf[j] = v;
        }
    } else {
        qsort(buf, n, sizeof(double), cmp_double);
    }
}

static double median_buf_size(double *buf, size_t n) {
    if (n == 0) return NAN;
    if (n == 1) return buf[0];
    if (n == 2) return 0.5 * (buf[0] + buf[1]);
    sort_double_buf(buf, n);
    if (n & 1u) return buf[n >> 1];
    return 0.5 * (buf[(n >> 1) - 1] + buf[n >> 1]);
}

static double median_small(double *buf, int n) {
    if (n <= 0) return NAN;
    return median_buf_size(buf, (size_t)n);
}

static double sorted_mean_buf(double *buf, size_t n) {
    if (n == 0) return NAN;
    if (n == 1) return buf[0];
    sort_double_buf(buf, n);
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) acc += buf[i];
    return acc / (double)n;
}

typedef struct {
    int comp_id;
    run_mask_t mask;
    run_mask_t q_mask;
    int n_cols;
    int n_mask_words;
    double *y_vals;
    double *q_vals;
    double *sig2_vals;
    double alpha_val;
    double pi_val;
    int comp_size;
    int min_orig;
} pooled_sort_key_t;

static int cmp_dbl_nan_first(double a, double b) {
    int fa = isfinite(a);
    int fb = isfinite(b);
    if (fa != fb) return fa - fb;
    if (!fa) return 0;
    return (a > b) - (a < b);
}

static int cmp_pooled_key(const void *a, const void *b) {
    const pooled_sort_key_t *ka = (const pooled_sort_key_t *)a;
    const pooled_sort_key_t *kb = (const pooled_sort_key_t *)b;
    int cm = run_mask_cmp(&ka->mask, &kb->mask, ka->n_mask_words);
    if (cm != 0) return cm;
    int cqm = run_mask_cmp(&ka->q_mask, &kb->q_mask, ka->n_mask_words);
    if (cqm != 0) return cqm;
    for (int s = 0; s < ka->n_cols; ++s) {
        int cy = cmp_dbl_nan_first(ka->y_vals[s], kb->y_vals[s]);
        if (cy != 0) return cy;
    }
    for (int s = 0; s < ka->n_cols; ++s) {
        int cq = cmp_dbl_nan_first(ka->q_vals[s], kb->q_vals[s]);
        if (cq != 0) return cq;
    }
    for (int s = 0; s < ka->n_cols; ++s) {
        int cs = cmp_dbl_nan_first(ka->sig2_vals[s], kb->sig2_vals[s]);
        if (cs != 0) return cs;
    }
    int ca = cmp_dbl_nan_first(ka->alpha_val, kb->alpha_val);
    if (ca != 0) return ca;
    int cp = cmp_dbl_nan_first(ka->pi_val, kb->pi_val);
    if (cp != 0) return cp;
    if (ka->comp_size != kb->comp_size) return (ka->comp_size > kb->comp_size) - (ka->comp_size < kb->comp_size);
    return (ka->min_orig > kb->min_orig) - (ka->min_orig < kb->min_orig);
}

/*
 * Symmetric connected-component equivalence-class pooling for within-protein duplicate &
 * near-duplicate precursor rows (|Y_i - Y_j| <= 2e-3 + 1e-8 * 0.5*(|Y_i|+|Y_j|)), followed by
 * full-vector tie-free canonical sorting of pooled components for strict 0-ULP S_K invariance.
 *
 * Wave-5 #68 H1 closure: forms equivalence classes across ALL finite rows first, then retains
 * any component having (keep_in == NULL) or at least one member with keep_in[s0+i] != 0,
 * pooling Y, Q_sub, sigma2_cell (harmonic mean = average precision), s0_prior, and pi_ion across
 * all component members while pooling alpha_ion across kept members. Preserves rejected
 * disconnected components (all members keep_in == 0) while guaranteeing 0-ULP pooled precision
 * propagation across native C huber_schur -> ice_lrt chaining.
 *
 * Returns Ku >= 0 (number of pooled retained active components), or -1 on allocation failure.
 */
static int pool_protein_ions_sym_c(
    const double *Y_ion,
    const double *Q_sub,
    const double *alpha_ion,
    const double *pi_ion,
    const double *sigma2_cell,
    const double *s0_prior_ion,
    const int *keep_in,
    int s0,
    int K,
    int N,
    double *out_Y_p,
    double *out_Q_p,
    double *out_alpha_p,
    double *out_pi_p,
    double *out_sig2_p,
    double *out_s0_p,
    int *out_rep_orig,
    int *out_row_comp
) {
    if (K <= 0 || N <= 0 || N > MAX_N_LIMIT || !out_Y_p) return 0;
    if (out_row_comp) {
        for (int i = 0; i < K; ++i) out_row_comp[i] = -1;
    }

    unsigned char *act = (unsigned char *)calloc((size_t)K, 1);
    int *comp_of = (int *)malloc((size_t)K * sizeof(int));
    int *bfs_q = (int *)malloc((size_t)K * sizeof(int));
    double *tmp_v = (double *)malloc((size_t)K * sizeof(double));
    if (!act || !comp_of || !bfs_q || !tmp_v) {
        free(act); free(comp_of); free(bfs_q); free(tmp_v);
        return -1;
    }

    int n_act = 0;
    for (int i = 0; i < K; ++i) {
        comp_of[i] = -1;
        int ri = s0 + i;
        for (int s = 0; s < N; ++s) {
            if (isfinite(Y_ion[(size_t)ri * (size_t)N + (size_t)s])) {
                act[i] = 1;
                n_act++;
                break;
            }
        }
    }
    if (n_act == 0) {
        free(act); free(comp_of); free(bfs_q); free(tmp_v);
        return 0;
    }

    /* Fast path: single finite row */
    if (n_act == 1) {
        int i0 = 0;
        for (int i = 0; i < K; ++i) if (act[i]) { i0 = i; break; }
        int ri = s0 + i0;
        if (keep_in != NULL && !keep_in[ri]) {
            free(act); free(comp_of); free(bfs_q); free(tmp_v);
            return 0;
        }
        memcpy(out_Y_p, &Y_ion[(size_t)ri * (size_t)N], (size_t)N * sizeof(double));
        if (Q_sub && out_Q_p) memcpy(out_Q_p, &Q_sub[(size_t)ri * (size_t)N], (size_t)N * sizeof(double));
        if (alpha_ion && out_alpha_p) out_alpha_p[0] = alpha_ion[ri];
        if (pi_ion && out_pi_p) out_pi_p[0] = pi_ion[ri];
        if (sigma2_cell && out_sig2_p) memcpy(out_sig2_p, &sigma2_cell[(size_t)ri * (size_t)N], (size_t)N * sizeof(double));
        if (s0_prior_ion && out_s0_p) out_s0_p[0] = s0_prior_ion[ri];
        if (out_rep_orig) out_rep_orig[0] = i0;
        if (out_row_comp) out_row_comp[i0] = 0;
        free(act); free(comp_of); free(bfs_q); free(tmp_v);
        return 1;
    }

    /* BFS connected components across all finite rows (symmetric equivalence classes) */
    int n_comp_all = 0;
    for (int i0 = 0; i0 < K; ++i0) {
        if (!act[i0] || comp_of[i0] >= 0) continue;
        int cid = n_comp_all++;
        size_t qh = 0, qt = 0;
        comp_of[i0] = cid;
        bfs_q[qt++] = i0;
        while (qh < qt) {
            int i = bfs_q[qh++];
            int ri = s0 + i;
            for (int j = 0; j < K; ++j) {
                if (!act[j] || comp_of[j] >= 0) continue;
                int rj = s0 + j;
                /* Check alpha_ion compatibility only when both rows carry active fitted alpha */
                if (alpha_ion != NULL && (keep_in == NULL || (keep_in[ri] && keep_in[rj]))) {
                    double ai = alpha_ion[ri];
                    double aj = alpha_ion[rj];
                    if (isfinite(ai) != isfinite(aj)) continue;
                    if (isfinite(ai)) {
                        double tol_a = NEAR_DUP_ABS_TOL + 1e-8 * 0.5 * (fabs(ai) + fabs(aj));
                        if (fabs(ai - aj) > tol_a) continue;
                    }
                }
                int same = 1;
                for (int s = 0; s < N; ++s) {
                    size_t idx_i = (size_t)ri * (size_t)N + (size_t)s;
                    size_t idx_j = (size_t)rj * (size_t)N + (size_t)s;
                    double yi = Y_ion[idx_i];
                    double yj = Y_ion[idx_j];
                    int fi = isfinite(yi);
                    int fj = isfinite(yj);
                    if (fi != fj) { same = 0; break; }
                    if (fi) {
                        double tol_y = NEAR_DUP_ABS_TOL + 1e-8 * 0.5 * (fabs(yi) + fabs(yj));
                        if (fabs(yi - yj) > tol_y) { same = 0; break; }
                    }
                    if (Q_sub != NULL) {
                        double qi = Q_sub[idx_i];
                        double qj = Q_sub[idx_j];
                        int qi_pos = isfinite(qi) && (qi > 0.0);
                        int qj_pos = isfinite(qj) && (qj > 0.0);
                        if (qi_pos != qj_pos) { same = 0; break; }
                        if (isfinite(qi) && isfinite(qj) && fabs(qi - qj) > NEAR_DUP_ABS_TOL) { same = 0; break; }
                    }
                }
                if (same) {
                    comp_of[j] = cid;
                    bfs_q[qt++] = j;
                }
            }
        }
    }

    size_t kv_cnt = 0, kv_cnt3 = 0;
    if (checked_mul_size((size_t)n_comp_all, (size_t)N, &kv_cnt) != 0 ||
        checked_mul_size(kv_cnt, 3u, &kv_cnt3) != 0) {
        free(act); free(comp_of); free(bfs_q); free(tmp_v);
        return -1;
    }
    pooled_sort_key_t *keys = (pooled_sort_key_t *)calloc((size_t)n_comp_all, sizeof(pooled_sort_key_t));
    double *key_vals = (double *)calloc(kv_cnt3 > 0 ? kv_cnt3 : 1u, sizeof(double));
    const int words = ((size_t)N + 63) >> 6;
    uint64_t *bits = calloc((size_t)n_comp_all * 2 * words, sizeof(*bits));
    if (!keys || !key_vals || !bits) {
        free(bits); free(keys); free(key_vals);
        free(act); free(comp_of); free(bfs_q); free(tmp_v);
        return -1;
    }
    const int n_mask_words = ((size_t)N + 63) >> 6;

    /* Filter to retained components & compute full-vector canonical sort keys (0-ULP S_K invariant) */
    int n_kept = 0;
    for (int cid = 0; cid < n_comp_all; ++cid) {
        int any_kept = (keep_in == NULL) ? 1 : 0;
        int min_orig = K;
        int comp_sz = 0;
        for (int i = 0; i < K; ++i) {
            if (comp_of[i] != cid) continue;
            comp_sz++;
            int is_k = (keep_in == NULL) || (keep_in[s0 + i] != 0);
            if (is_k) {
                any_kept = 1;
                if (i < min_orig) min_orig = i;
            }
        }
        if (!any_kept) continue;
        if (min_orig == K) {
            for (int i = 0; i < K; ++i) if (comp_of[i] == cid) { min_orig = i; break; }
        }

        int slot_k = n_kept++;
        pooled_sort_key_t *ky = &keys[slot_k];
        ky->comp_id = cid;
        ky->n_cols = N;
        ky->n_mask_words = n_mask_words;
        ky->comp_size = comp_sz;
        ky->min_orig = min_orig;
        ky->mask.w = bits + (size_t)slot_k * 2 * words;
        ky->q_mask.w = ky->mask.w + words;
        ky->y_vals = &key_vals[(size_t)slot_k * 3u * (size_t)N];
        ky->q_vals = ky->y_vals + (size_t)N;
        ky->sig2_vals = ky->q_vals + (size_t)N;

        if(comp_sz==1 && !Q_sub) {
            /* Preserve even the reciprocal round trip in singleton precision. */
            size_t base=(size_t)(s0+min_orig)*N;
            for(int s=0;s<N;s++) {
                double y=Y_ion[base+s];
                if(isfinite(y)) run_mask_set(&ky->mask,s);
                ky->y_vals[s]=isfinite(y) ? y : NAN;
                ky->q_vals[s]=0.;
                double v=0.;
                if(sigma2_cell) {
                    double x=sigma2_cell[base+s];
                    if(!(isfinite(x) && x>=0.)) v=1e-4;
                    else if(x>1e-12) {
                        double prec=1./x;
                        v=prec>1e-15 ? 1./prec : 1e-4;
                    }
                }
                ky->sig2_vals[s]=v;
            }
        } else for (int s = 0; s < N; ++s) {
            size_t cnt_y = 0;
            for (int i = 0; i < K; ++i) {
                if (comp_of[i] != cid) continue;
                double y = Y_ion[(size_t)(s0 + i) * (size_t)N + (size_t)s];
                if (isfinite(y)) tmp_v[cnt_y++] = y;
            }
            if (cnt_y > 0) {
                run_mask_set(&ky->mask, s);
                ky->y_vals[s] = sorted_mean_buf(tmp_v, cnt_y);
            } else {
                ky->y_vals[s] = NAN;
            }

            if (Q_sub != NULL) {
                size_t cnt_q = 0;
                for (int i = 0; i < K; ++i) {
                    if (comp_of[i] != cid) continue;
                    double q = Q_sub[(size_t)(s0 + i) * (size_t)N + (size_t)s];
                    if (isfinite(q)) tmp_v[cnt_q++] = q;
                }
                double qm = (cnt_q > 0) ? sorted_mean_buf(tmp_v, cnt_q) : 0.0;
                ky->q_vals[s] = qm;
                if (qm > 0.0) run_mask_set(&ky->q_mask, s);
            } else {
                ky->q_vals[s] = 0.0;
            }

            if (sigma2_cell != NULL) {
                size_t cnt_s2 = 0;
                int any_zero_s2 = 0;
                for (int i = 0; i < K; ++i) {
                    if (comp_of[i] != cid) continue;
                    double s2 = sigma2_cell[(size_t)(s0 + i) * (size_t)N + (size_t)s];
                    if (isfinite(s2) && s2 >= 0.0) {
                        if (s2 <= 1e-12) { any_zero_s2 = 1; break; }
                        tmp_v[cnt_s2++] = 1.0 / s2;
                    }
                }
                if (any_zero_s2) {
                    ky->sig2_vals[s] = 0.0;
                } else if (cnt_s2 > 0) {
                    double mp = sorted_mean_buf(tmp_v, cnt_s2);
                    ky->sig2_vals[s] = (mp > 1e-15) ? (1.0 / mp) : 1e-4;
                } else {
                    ky->sig2_vals[s] = 1e-4;
                }
            } else {
                ky->sig2_vals[s] = 0.0;
            }
        }

        if (alpha_ion != NULL) {
            size_t cnt_a = 0;
            for (int i = 0; i < K; ++i) {
                if (comp_of[i] != cid) continue;
                if (keep_in != NULL && !keep_in[s0 + i]) continue;
                double a = alpha_ion[s0 + i];
                if (isfinite(a)) tmp_v[cnt_a++] = a;
            }
            ky->alpha_val = (cnt_a > 0) ? sorted_mean_buf(tmp_v, cnt_a) : 0.0;
        } else {
            ky->alpha_val = 0.0;
        }

        if (pi_ion != NULL) {
            size_t cnt_p = 0;
            for (int i = 0; i < K; ++i) {
                if (comp_of[i] != cid) continue;
                double pv = pi_ion[s0 + i];
                if (isfinite(pv)) tmp_v[cnt_p++] = pv;
            }
            ky->pi_val = (cnt_p > 0) ? sorted_mean_buf(tmp_v, cnt_p) : 1.0;
        } else {
            ky->pi_val = 1.0;
        }
    }

    if (n_kept == 0) {
        free(bits); free(keys); free(key_vals); free(act); free(comp_of); free(bfs_q); free(tmp_v);
        return 0;
    }

    qsort(keys, (size_t)n_kept, sizeof(pooled_sort_key_t), cmp_pooled_key);

    for (int u = 0; u < n_kept; ++u) {
        const pooled_sort_key_t *ky = &keys[u];
        int cid = ky->comp_id;
        if (out_rep_orig) out_rep_orig[u] = ky->min_orig;
        if (out_row_comp) {
            for (int i = 0; i < K; ++i) {
                if (comp_of[i] == cid) out_row_comp[i] = u;
            }
        }

        for (int s = 0; s < N; ++s) {
            out_Y_p[(size_t)u * (size_t)N + (size_t)s] = ky->y_vals[s];
            if (Q_sub && out_Q_p) out_Q_p[(size_t)u * (size_t)N + (size_t)s] = ky->q_vals[s];
            if (sigma2_cell && out_sig2_p) out_sig2_p[(size_t)u * (size_t)N + (size_t)s] = ky->sig2_vals[s];
        }
        if (alpha_ion && out_alpha_p) out_alpha_p[u] = ky->alpha_val;
        if (pi_ion && out_pi_p) out_pi_p[u] = ky->pi_val;

        if (s0_prior_ion && out_s0_p) {
            size_t cnt_s0 = 0;
            int any_zero_s0 = 0;
            for (int i = 0; i < K; ++i) {
                if (comp_of[i] != cid) continue;
                double sv = s0_prior_ion[s0 + i];
                if (isfinite(sv) && sv >= 0.0) {
                    if (sv <= 1e-12) { any_zero_s0 = 1; break; }
                    tmp_v[cnt_s0++] = 1.0 / sv;
                }
            }
            if (any_zero_s0) {
                out_s0_p[u] = 0.0;
            } else if (cnt_s0 > 0) {
                double mp = sorted_mean_buf(tmp_v, cnt_s0);
                out_s0_p[u] = (mp > 1e-15) ? (1.0 / mp) : 1e-4;
            } else {
                out_s0_p[u] = 1e-4;
            }
        }
    }

    free(bits); free(keys);
    free(key_vals);
    free(act); free(comp_of); free(bfs_q); free(tmp_v);
    return n_kept;
}

/*
 * Layer-2 continuous Kish collinearity frailty rho_col in [0.0, 0.98] across pooled rows
 * sharing identical censored hard-observation masks (2 <= n_hard < N).
 * Returns 0 on success, -1 on allocation failure (#68 Low 2 closed).
 */
static int compute_collinearity_rho_c(
    const double *Y_p,
    const double *Q_p,
    const double *sig2_p,
    int Ku,
    int N,
    double *out_k_indep,
    double *out_rho_col
) {
    if (out_k_indep) *out_k_indep = (double)(Ku > 0 ? Ku : 0);
    if (out_rho_col) *out_rho_col = 0.0;
    if (N > MAX_N_LIMIT) return -1;
    if (Ku < 2 || N < 2) return 0;

    const int n_mask_words = ((size_t)N + 63) >> 6;
    double *deg_col = (double *)calloc((size_t)Ku, sizeof(double));
    run_mask_t *hmask = (run_mask_t *)calloc((size_t)Ku, sizeof(run_mask_t));
    int *nhard = (int *)calloc((size_t)Ku, sizeof(int));
    double *rmean = (double *)calloc((size_t)Ku, sizeof(double));
    uint64_t *bits = calloc((size_t)Ku * n_mask_words, sizeof(*bits));
    if (!bits || !deg_col || !hmask || !nhard || !rmean) {
        free(deg_col); free(bits); free(hmask); free(nhard); free(rmean);
        return -1;
    }

    for (int a = 0; a < Ku; ++a) {
        run_mask_t m = {bits + (size_t)a * n_mask_words};
        int cnt = 0;
        double sm = 0.0;
        for (int s = 0; s < N; ++s) {
            size_t idx = (size_t)a * (size_t)N + (size_t)s;
            double y = Y_p[idx];
            double q = (Q_p != NULL) ? Q_p[idx] : 0.0;
            if (isfinite(y) && !(q > 0.0)) {
                run_mask_set(&m, s);
                sm += y;
                cnt++;
            }
        }
        hmask[a] = m;
        nhard[a] = cnt;
        rmean[a] = (cnt > 0) ? (sm / (double)cnt) : 0.0;
    }

    int any_pair = 0;
    for (int a = 0; a < Ku; ++a) {
        int nh = nhard[a];
        if (nh < 2 || nh >= N) continue;
        for (int b = a + 1; b < Ku; ++b) {
            if (!run_mask_eq(&hmask[b], &hmask[a], n_mask_words)) continue;
            double ss_int = 0.0;
            double v_sum = 0.0;
            for (int s = 0; s < N; ++s) {
                if (!run_mask_test(&hmask[a], s)) continue;
                double da = Y_p[(size_t)a * (size_t)N + (size_t)s] - rmean[a];
                double db = Y_p[(size_t)b * (size_t)N + (size_t)s] - rmean[b];
                double diff = da - db;
                ss_int += diff * diff;
                if (sig2_p != NULL) {
                    double s2a = sig2_p[(size_t)a * (size_t)N + (size_t)s];
                    double s2b = sig2_p[(size_t)b * (size_t)N + (size_t)s];
                    if (isfinite(s2a) && s2a > 0.0) v_sum += s2a;
                    if (isfinite(s2b) && s2b > 0.0) v_sum += s2b;
                }
            }
            double d2 = ss_int / (double)(nh - 1);
            double dm = rmean[a] - rmean[b];
            double v_bar = (sig2_p != NULL && v_sum > 0.0) ? (v_sum / (double)nh) : 0.06;
            if (v_bar < 0.02) v_bar = 0.02;
            double r_ab = (d2 + 0.15 * dm * dm) / v_bar;
            if (r_ab < 0.08) {
                double u = r_ab / 0.08;
                double rho_ab = 1.0 - 3.0 * u * u + 2.0 * u * u * u;
                deg_col[a] += rho_ab;
                deg_col[b] += rho_ab;
                any_pair = 1;
            }
        }
    }

    double rho_col = 0.0;
    if (any_pair) {
        double k_ind = 0.0;
        for (int a = 0; a < Ku; ++a) {
            k_ind += 1.0 / (1.0 + deg_col[a]);
        }
        if (k_ind < 1.0) k_ind = 1.0;
        if (k_ind > (double)Ku) k_ind = (double)Ku;
        if (out_k_indep) *out_k_indep = k_ind;
        rho_col = (((double)Ku / k_ind) - 1.0) / (double)(Ku - 1);
        if (rho_col < 0.0) rho_col = 0.0;
        if (rho_col > 0.98) rho_col = 0.98;
    }
    if (out_rho_col) *out_rho_col = rho_col;

    free(deg_col); free(bits); free(hmask); free(nhard); free(rmean);
    return 0;
}

static int solve_small_sym(int n, const double *A_in, const double *b_in, double *x_out) {
    if (n <= 0 || n > MAX_N_LIMIT) return -1;
    double A_st[MAX_N * MAX_N], b_st[MAX_N];
    double *heap = NULL;
    double *A = A_st, *b = b_st;
    if (n > MAX_N) {
        heap = (double *)malloc(((size_t)n * (size_t)n + (size_t)n) * sizeof(double));
        if (!heap) return -2;
        A = heap;
        b = heap + (size_t)n * (size_t)n;
    }
    memcpy(A, A_in, (size_t)n * (size_t)n * sizeof(double));
    memcpy(b, b_in, (size_t)n * sizeof(double));

    for (int k = 0; k < n; ++k) {
        int piv = k;
        double maxv = fabs(A[(size_t)k * n + k]);
        for (int i = k + 1; i < n; ++i) {
            double v = fabs(A[(size_t)i * n + k]);
            if (v > maxv) { maxv = v; piv = i; }
        }
        if (!(maxv >= 1e-15)) { free(heap); return -1; }
        if (piv != k) {
            for (int j = k; j < n; ++j) {
                double tmp = A[(size_t)k * n + j];
                A[(size_t)k * n + j] = A[(size_t)piv * n + j];
                A[(size_t)piv * n + j] = tmp;
            }
            double tb = b[k]; b[k] = b[piv]; b[piv] = tb;
        }
        double diag = A[(size_t)k * n + k];
        for (int i = k + 1; i < n; ++i) {
            double f = A[(size_t)i * n + k] / diag;
            for (int j = k + 1; j < n; ++j) {
                A[(size_t)i * n + j] -= f * A[(size_t)k * n + j];
            }
            b[i] -= f * b[k];
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = b[i];
        for (int j = i + 1; j < n; ++j) s -= A[(size_t)i * n + j] * x_out[j];
        if (!(fabs(A[(size_t)i * n + i]) >= 1e-15)) { free(heap); return -1; }
        x_out[i] = s / A[(size_t)i * n + i];
        if (!isfinite(x_out[i])) { free(heap); return -1; }
    }
    free(heap);
    return 0;
}

static int inv_and_logdet_spd(int n, const double *A_in, double *A_inv, double *out_logdet) {
    if (n <= 0 || n > MAX_N_LIMIT) return -1;
    double L_st[MAX_N * MAX_N], y_st[MAX_N], x_st[MAX_N];
    double *heap = NULL;
    double *L = L_st, *y = y_st, *x = x_st;
    if (n > MAX_N) {
        heap = (double *)calloc((size_t)n * (size_t)n + 2u * (size_t)n, sizeof(double));
        if (!heap) return -2;
        L = heap;
        y = L + (size_t)n * (size_t)n;
        x = y + (size_t)n;
    } else {
        memset(L, 0, (size_t)n * (size_t)n * sizeof(double));
    }

    double logdet = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = A_in[(size_t)i * n + j];
            for (int k = 0; k < j; ++k) sum -= L[(size_t)i * n + k] * L[(size_t)j * n + k];
            if (i == j) {
                if (!(sum > 1e-15)) { free(heap); return -1; }
                double lii = sqrt(sum);
                L[(size_t)i * n + i] = lii;
                logdet += 2.0 * log(lii);
            } else {
                L[(size_t)i * n + j] = sum / L[(size_t)j * n + j];
            }
        }
    }
    if (out_logdet) *out_logdet = logdet;

    for (int c = 0; c < n; ++c) {
        for (int i = 0; i < n; ++i) {
            double s = (i == c) ? 1.0 : 0.0;
            for (int k = 0; k < i; ++k) s -= L[(size_t)i * n + k] * y[k];
            y[i] = s / L[(size_t)i * n + i];
        }
        for (int i = n - 1; i >= 0; --i) {
            double s = y[i];
            for (int k = i + 1; k < n; ++k) s -= L[(size_t)k * n + i] * x[k];
            x[i] = s / L[(size_t)i * n + i];
            if (!isfinite(x[i])) { free(heap); return -1; }
        }
        for (int i = 0; i < n; ++i) A_inv[(size_t)i * n + c] = x[i];
    }
    free(heap);
    return 0;
}

static int inv_small_sym(int n, const double *A_in, double *A_inv) {
    if (n <= 0 || n > MAX_N_LIMIT) return -1;
    double ld = 0.0;
    int irc = inv_and_logdet_spd(n, A_in, A_inv, &ld);
    if (irc == 0) return 0;
    if (irc == -2) return -2;
    double e_st[MAX_N], col_st[MAX_N];
    double *heap = NULL;
    double *e = e_st, *col = col_st;
    if (n > MAX_N) {
        heap = (double *)malloc(2u * (size_t)n * sizeof(double));
        if (!heap) return -2;
        e = heap;
        col = heap + (size_t)n;
    }
    for (int j = 0; j < n; ++j) {
        memset(e, 0, (size_t)n * sizeof(double));
        e[j] = 1.0;
        int src_rc = solve_small_sym(n, A_in, e, col);
        if (src_rc != 0) { free(heap); return src_rc; }
        for (int i = 0; i < n; ++i) A_inv[(size_t)i * n + j] = col[i];
    }
    free(heap);
    return 0;
}

/*
 * Count connected components of an observed bipartite subgraph (K_sub x N_sub, N_sub <= 32)
 * for exact within-arm 2-way ANOVA degrees of freedom df_a = E_a - K_act - N_act + C_a,
 * optionally recording each column's component ID in out_col_comp[0..N_sub-1] (-1 if empty).
 * Uses checked size_t arithmetic and size_t queue cursors (closing Wave-3 #34 & Wave-4 #46 Low).
 */
static int count_bipartite_components(
    const unsigned char *obs_sub,
    int K_sub,
    int N_sub,
    int *out_col_comp
) {
    if (out_col_comp != NULL) {
        for (int c = 0; c < N_sub && c < MAX_N_LIMIT; ++c) out_col_comp[c] = -1;
    }
    if (K_sub <= 0 || N_sub <= 0 || N_sub > MAX_N_LIMIT) return 0;

    if ((size_t)K_sub > SIZE_MAX - (size_t)N_sub) return -1;
    size_t q_cap = (size_t)K_sub + (size_t)N_sub;
    size_t q_bytes = 0;
    if (checked_mul_size(q_cap, sizeof(int), &q_bytes) != 0) return -1;

    unsigned char *vis_r = (unsigned char *)calloc((size_t)K_sub, 1);
    int *q_node = (int *)malloc(q_bytes);
    unsigned char vis_c_st[MAX_N];
    unsigned char *vis_c_heap = (N_sub > MAX_N) ? (unsigned char *)calloc((size_t)N_sub, 1) : NULL;
    if (!vis_r || !q_node || (N_sub > MAX_N && !vis_c_heap)) {
        free(vis_r);
        free(q_node);
        free(vis_c_heap);
        return -1;
    }
    unsigned char *vis_c = (N_sub > MAX_N) ? vis_c_heap : vis_c_st;
    if (N_sub <= MAX_N) memset(vis_c_st, 0, sizeof(vis_c_st));
    int n_comp = 0;

    for (int r0 = 0; r0 < K_sub; ++r0) {
        if (vis_r[r0]) continue;
        int has_edge = 0;
        for (int c = 0; c < N_sub; ++c) {
            if (obs_sub[(size_t)r0 * (size_t)N_sub + (size_t)c]) { has_edge = 1; break; }
        }
        if (!has_edge) continue;

        int comp_id = n_comp++;
        size_t qh = 0, qt = 0;
        vis_r[r0] = 1;
        q_node[qt++] = r0;
        while (qh < qt) {
            int cur = q_node[qh++];
            if (cur >= 0) {
                int r = cur;
                for (int c = 0; c < N_sub; ++c) {
                    if (!vis_c[c] && obs_sub[(size_t)r * (size_t)N_sub + (size_t)c]) {
                        vis_c[c] = 1;
                        if (out_col_comp != NULL) out_col_comp[c] = comp_id;
                        q_node[qt++] = -(c + 1);
                    }
                }
            } else {
                int c = (-cur) - 1;
                for (int r = 0; r < K_sub; ++r) {
                    if (!vis_r[r] && obs_sub[(size_t)r * (size_t)N_sub + (size_t)c]) {
                        vis_r[r] = 1;
                        q_node[qt++] = r;
                    }
                }
            }
        }
    }
    free(vis_r);
    free(q_node);
    free(vis_c_heap);
    return n_comp;
}

/* For large panels store diag(d) - u0 u0' + sum_j uj uj' with
 * runs contiguous. Slot 1 is reserved for the gauge, even with a bridge.
 * Slots for optional arm factors are disjoint from the Schur factors. */
static double factor_entry(const double *v,int n,int stride,int i,int j) {
    double val = i == j ? v[i] : 0;
    for (int k=1; k<stride; k++) {
        const double *u = v+(size_t)k*n;
        val += (k==1 ? -u[i] : u[i])*u[j];
    }
    return val;
}

/* Fixed-weight Huber step uses a weighted centring constraint, different
 * from the mean projection used in the final technical covariance. */
static int solve_huber_dual(int n,int k,const double *w,const double *pi,
    double bridge,double mean,const double *diag,const double *anchor,
    double scale,double target,double *rhs,double *x,double *out) {
    ice_wb_Dual a={0};
    for(int i=0;i<n;i++) x[i]=diag[i]+1e-13*fmax(mean,1);
    int fail=ice_wb_base(&a,n,k+1,x,NULL,0);
    if(!fail && !bridge) {
        for(int i=0;i<n;i++){
            x[i]=sqrt(scale)*anchor[i];
            rhs[i]+=scale*target*anchor[i];
        }
        fail=ice_wb_update(&a,x,1);
    }
    for(int j=0;j<k&&!fail;j++){
        double total=bridge;
        for(int i=0;i<n;i++) total+=w[(size_t)j*n+i];
        if(total<=1e-15) continue;
        for(int i=0;i<n;i++) x[i]=w[(size_t)j*n+i]*pi[j]/sqrt(total);
        fail=ice_wb_update(&a,x,-1);
    }
    if(!fail) ice_wb_apply(&a,rhs,out);
    free(a.d);
    return fail;
}

static int solve_fixed_weight_schur_c(
    int Kc,
    int Nc,
    const double *Yc,
    const double *w,
    const double *pi_c,
    double shift0,
    double lam_alpha,
    double *eta_out,
    double *alpha_out
) {
    if (Nc <= 0 || Nc > MAX_N_LIMIT) return -1;
    int dual = !ice_wb_legacy_calibration(Nc);
    double L_eta_st[MAX_N * MAX_N], A_mat_st[MAX_N * MAX_N];
    double rhs_schur_st[MAX_N], d_e_st[MAX_N], c_anchor_st[MAX_N], b_vec_st[MAX_N], u_out_st[MAX_N];
    double *ws_heap = NULL;
    double *L_eta = L_eta_st, *A_mat = A_mat_st;
    double *rhs_schur = rhs_schur_st, *d_e = d_e_st, *c_anchor = c_anchor_st, *b_vec = b_vec_st, *u_out = u_out_st;
    if (Nc > MAX_N) {
        ws_heap = (double *)malloc(((dual ? 0u : 2u * (size_t)Nc * (size_t)Nc) + 5u * (size_t)Nc) * sizeof(double));
        if (!ws_heap) return -2;
        L_eta = ws_heap;
        A_mat = L_eta + (dual ? 0u : (size_t)Nc * (size_t)Nc);
        rhs_schur = A_mat + (dual ? 0u : (size_t)Nc * (size_t)Nc);
        d_e = rhs_schur + (size_t)Nc;
        c_anchor = d_e + (size_t)Nc;
        b_vec = c_anchor + (size_t)Nc;
        u_out = b_vec + (size_t)Nc;
    }
    if (!dual) memset(L_eta, 0, (size_t)Nc * (size_t)Nc * sizeof(double));
    memset(rhs_schur, 0, (size_t)Nc * sizeof(double));
    memset(d_e, 0, (size_t)Nc * sizeof(double));
    memset(c_anchor, 0, (size_t)Nc * sizeof(double));
    double val_anchor = 0.0;
    const int bridged = (lam_alpha > 0.0);

    for (int ki = 0; ki < Kc; ++ki) {
        double p_i = pi_c[ki];
        double p2 = p_i * p_i;
        double da = bridged ? lam_alpha : 0.0;
        double rhsa = 0.0;
        for (int ri = 0; ri < Nc; ++ri) {
            size_t cidx = (size_t)ki * (size_t)Nc + (size_t)ri;
            double wij = w[cidx];
            if (wij > 0.0) {
                double y_adj = bridged ? (Yc[cidx] - shift0) : (Yc[cidx] - (1.0 - p_i) * shift0);
                da += wij;
                rhsa += wij * y_adj;
                d_e[ri] += wij * p2;
                rhs_schur[ri] += wij * p_i * y_adj;
            }
        }
        if (da <= 1e-15) continue;
        double inv_da = 1.0 / da;
        val_anchor += inv_da * rhsa;
        for (int r1 = 0; r1 < Nc; ++r1) {
            double w1 = w[(size_t)ki * (size_t)Nc + (size_t)r1];
            if (w1 <= 0.0) continue;
            double w1p_inv = (w1 * p_i) * inv_da;
            c_anchor[r1] += w1p_inv;
            rhs_schur[r1] -= w1p_inv * rhsa;
            if (!dual) for (int r2 = 0; r2 < Nc; ++r2) {
                double w2 = w[(size_t)ki * (size_t)Nc + (size_t)r2];
                if (w2 > 0.0) L_eta[r1 * Nc + r2] -= w1p_inv * (w2 * p_i);
            }
        }
    }

    double mean_de = 0.0, c2 = 0.0;
    for (int ri = 0; ri < Nc; ++ri) {
        if (!dual) L_eta[ri * Nc + ri] += d_e[ri];
        mean_de += d_e[ri];
        c2 += c_anchor[ri] * c_anchor[ri];
    }
    if (!(mean_de > 1e-15)) { free(ws_heap); return -1; }
    mean_de /= (double)Nc;

    int rc = 0;
    if (dual) rc = solve_huber_dual(Nc,Kc,w,pi_c,bridged ? lam_alpha : 0,mean_de,
            d_e,c_anchor,fmax(mean_de,1)/fmax(c2,1e-12),val_anchor,rhs_schur,
            b_vec,bridged ? u_out : eta_out);
    if (rc) { free(ws_heap); return rc; }
    if (bridged) {
        if (!dual) for (int r1 = 0; r1 < Nc; ++r1) {
            b_vec[r1] = rhs_schur[r1];
            for (int r2 = 0; r2 < Nc; ++r2) A_mat[r1 * Nc + r2] = L_eta[r1 * Nc + r2];
            A_mat[r1 * Nc + r1] += 1e-13 * (mean_de > 1.0 ? mean_de : 1.0);
        }
        if (!dual && (rc = solve_small_sym(Nc, A_mat, b_vec, u_out)) != 0) { free(ws_heap); return rc; }
        for (int ri = 0; ri < Nc; ++ri) eta_out[ri] = u_out[ri] + shift0;
        for (int ki = 0; ki < Kc; ++ki) {
            double p_i = pi_c[ki];
            double da = lam_alpha, num = 0.0;
            for (int ri = 0; ri < Nc; ++ri) {
                size_t cidx = (size_t)ki * (size_t)Nc + (size_t)ri;
                double wij = w[cidx];
                if (wij > 0.0) {
                    da += wij;
                    num += wij * ((Yc[cidx] - shift0) - p_i * u_out[ri]);
                }
            }
            alpha_out[ki] = (da > 1e-15) ? (num / da) : 0.0;
        }
        free(ws_heap);
        return 0;
    }

    double sc = (mean_de > 1.0 ? mean_de : 1.0) / (c2 > 1e-12 ? c2 : 1e-12);
    if (!dual) for (int r1 = 0; r1 < Nc; ++r1) {
        b_vec[r1] = rhs_schur[r1] + sc * val_anchor * c_anchor[r1];
        for (int r2 = 0; r2 < Nc; ++r2) {
            A_mat[r1 * Nc + r2] = L_eta[r1 * Nc + r2] + sc * c_anchor[r1] * c_anchor[r2];
        }
        A_mat[r1 * Nc + r1] += 1e-13 * (mean_de > 1.0 ? mean_de : 1.0);
    }
    if (!dual && (rc = solve_small_sym(Nc, A_mat, b_vec, eta_out)) != 0) { free(ws_heap); return rc; }

    for (int ki = 0; ki < Kc; ++ki) {
        double p_i = pi_c[ki];
        double da = 0.0, num = 0.0;
        for (int ri = 0; ri < Nc; ++ri) {
            size_t cidx = (size_t)ki * (size_t)Nc + (size_t)ri;
            double wij = w[cidx];
            if (wij > 0.0) {
                double y_adj = Yc[cidx] - (1.0 - p_i) * shift0;
                da += wij;
                num += wij * (y_adj - p_i * eta_out[ri]);
            }
        }
        alpha_out[ki] = (da > 1e-15) ? (num / da) : 0.0;
    }
    free(ws_heap);
    return 0;
}

/*
 * 1. Preliminary Protein Profiles & 3-Iter Median-Polish Interaction Residuals
 */
static double consensus_median(double *x,int n);
static void consensus_sort(double *x,int n);

/* Finite, private scratch. Retain the exact sorted summation order. */
static double run_mean(double *x, int n) {
    consensus_sort(x, n);
    double sum = 0.;
    for (int i = 0; i < n; ++i) sum += x[i];
    return sum / n;
}


/* Plain, one row per protein. Keep the canonical run order without an
   intermediate gather, and the sorted mean used by the general fit. */
int ice_gather_rows(int m,int g,int n,const double *y,const int *rows,
                    const int *perm,double *out) {
    if(!y || !rows || !perm || !out || m<1 || g<1 || n<1) return -1;
    for(int j=0;j<n;j++) if(perm[j]<0 || perm[j]>=n) return -1;
    for(int i=0;i<g;i++) if(rows[i]<0 || rows[i]>=m) return -1;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for(int i=0;i<g;i++){
        const double *r=y+(size_t)rows[i]*n;
        for(int j=0;j<n;j++) out[(size_t)i*n+j]=r[perm[j]];
    }
    return 0;
}

int ice_single_fit(int g,int n,const double *y,double *eta,int *obs,int *keep) {
    if(!y || !eta || !obs || !keep || g<1 || n<1) return -1;
    int error=0;
#ifdef _OPENMP
    #pragma omp parallel reduction(|:error)
#endif
    {
        /* The radix sort uses the second n slots for temporary keys. */
        double *buf=malloc(2u*(size_t)n*sizeof(double));
        if(!buf) error=1;
#ifdef _OPENMP
        #pragma omp for schedule(dynamic,4)
#endif
        for(int i=0;i<g;i++){
            if(!buf) continue;
            const double *r=y+(size_t)i*n;
            double *e=eta+(size_t)i*n;
            int *mask=obs+(size_t)i*n;
            int m=0;
            for(int j=0;j<n;j++) if(isfinite(r[j])) buf[m++]=r[j];
            double shift=m>1024 ? run_mean(buf,m) : m ? sorted_mean_buf(buf,(size_t)m) : 0;
            keep[i]=(m!=0);
            for(int j=0;j<n;j++){
                mask[j]=isfinite(r[j])!=0;
                e[j]=mask[j] ? shift+(r[j]-shift) : NAN;
            }
        }
        free(buf);
    }
    if(error) return -2;
    return 0;
}

/* Preserve the order of the contiguous float64 reductions in the
   two-group front end. Keeping zeroes at excluded positions matters. */
static double ice_row_sum(const double *v,int n) {
    if(n>128){
        int m=(n/2)&~7;
        return ice_row_sum(v,m)+ice_row_sum(v+m,n-m);
    }
    double a[8]={0};
    int i=0;
    for(;i<=n-8;i+=8) for(int k=0;k<8;k++) a[k]+=v[i+k];
    double total=((a[0]+a[1])+(a[2]+a[3]))+((a[4]+a[5])+(a[6]+a[7]));
    for(;i<n;i++) total+=v[i];
    return total;
}
int ice_single_stats(int g,int n,const double *y,const double *grp,double *stats) {
    if(!y || !grp || !stats || g<1 || n<1 || (size_t)n>SIZE_MAX/sizeof(double)/3) return -1;
    int error=0;
#ifdef _OPENMP
    #pragma omp parallel reduction(|:error)
#endif
    {
    double *mem=malloc(3u*(size_t)n*sizeof(double));
    if(!mem) error=1;
#ifdef _OPENMP
    #pragma omp for
#endif
    for(int i=0;i<g;i++){
        if(!mem) continue;
        const double *v=y+(size_t)i*n;
        double *a=mem+n,*b=a+n;
        int na=0,nb=0;
        for(int j=0;j<n;j++){
            int ok=isfinite(v[j])!=0,arm=grp[j]>.5;
            mem[j]=ok?v[j]:0.;
            a[j]=arm?mem[j]:0.;
            b[j]=arm?0.:mem[j];
            na+=ok&arm; nb+=ok&!arm;
        }
        double ma=ice_row_sum(a,n)/(na?na:1),mb=ice_row_sum(b,n)/(nb?nb:1);
        for(int j=0;j<n;j++){
            int ok=isfinite(v[j])!=0,arm=grp[j]>.5;
            double r=ok?v[j]-(arm?ma:mb):0;
            a[j]=arm?r*r:0.;
            b[j]=arm?0.:r*r;
        }
        double *out=stats+5u*i;
        out[0]=na; out[1]=nb; out[2]=na+nb ? ice_row_sum(mem,n)/(na+nb) : NAN;
        out[3]=ice_row_sum(a,n); out[4]=ice_row_sum(b,n);
    }
    free(mem);
    }
    return error?-2:0;
}

/* Tile columns so every fetched cache line serves several medians. */
int ice_centre_runs(int m, int n, double *y) {
    enum { tile = 16 };
    if (m < 1 || n < 1 || !y || (size_t)m > SIZE_MAX / sizeof(double) / tile ||
        (size_t)m > SIZE_MAX / sizeof(double) / n) return -1;
    int error = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(|:error)
#endif
    {
        double *buf = malloc((size_t)m * tile * sizeof(double));
        if (!buf) error = 1;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int block = 0; block <= (n - 1) / tile; ++block) {
            if (!buf) continue;
            int j = block * tile, len = n-j < tile ? n-j : tile;
            int count[tile] = {0};
            double med[tile] = {0};
            for (int i = 0; i < m; ++i) {
                const double *row = y + (size_t)i*n+j;
                for (int k = 0; k < len; ++k)
                    if (isfinite(row[k])) buf[(size_t)k*m + count[k]++] = row[k];
            }
            for (int k = 0; k < len; ++k)
                if (count[k]) med[k] = consensus_median(buf + (size_t)k*m, count[k]);
            for (int i = 0; i < m; ++i)
                for (int k = 0; k < len; ++k) y[(size_t)i*n+j+k] -= med[k];
        }
        free(buf);
    }
    return error ? -2 : 0;
}

int prelim_profiles_c(
    const double *Y_ion,        /* M x N */
    const int *prot_starts,     /* G */
    const int *prot_ends,       /* G */
    int M,
    int G,
    int N,
    double *out_P0              /* G x N */
) {
    if (!Y_ion || !prot_starts || !prot_ends || !out_P0 ||
        M <= 0 || G <= 0 || N <= 0 || N > MAX_N_LIMIT) {
        return -1;
    }
    size_t GN = 0, MN = 0;
    if (checked_mul_size((size_t)G, (size_t)N, &GN) != 0 ||
        checked_mul_size((size_t)M, (size_t)N, &MN) != 0) {
        return -1;
    }
    int vrc = validate_disjoint_intervals_c(prot_starts, prot_ends, G, M);
    if (vrc != 0) return vrc;



    int alloc_err = 0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 64) reduction(|:alloc_err)
#endif
    for (int g = 0; g < G; ++g) {
        int s0 = prot_starts[g];
        int s1 = prot_ends[g];
        double *profile=out_P0+(size_t)g*N;
        if(s1-s0==1 && N>256){
            const double *row=Y_ion+(size_t)s0*N;
            int count=0;
            for(int j=0;j<N;j++) if(isfinite(row[j])) profile[count++]=row[j];
            double med=count>1?consensus_median(profile,count):NAN;
            for(int j=0;j<N;j++) profile[j]=isfinite(row[j])?row[j]-med:NAN;
            continue;
        }
        for(int j=0;j<N;j++) profile[j]=NAN;
        if (s1 <= s0) continue;
        int K = s1 - s0;

        size_t KN = 0, bytes = 0;
        if (checked_mul_size((size_t)K, (size_t)N, &KN) != 0 ||
            checked_mul_size(KN, sizeof(double), &bytes) != 0) {
            alloc_err = 1;
            continue;
        }
        double *Y_p = (double *)malloc(bytes);
        double *centered = (double *)malloc(bytes);
        if (!Y_p || !centered) {
            free(Y_p);
            free(centered);
            alloc_err = 1;
            continue;
        }
        int Ku = pool_protein_ions_sym_c(Y_ion, NULL, NULL, NULL, NULL, NULL, NULL, s0, K, N,
                                         Y_p, NULL, NULL, NULL, NULL, NULL, NULL, NULL);
        if (Ku < 0) {
            free(Y_p);
            free(centered);
            alloc_err = 1;
            continue;
        }

        double rbuf_st[MAX_N];
        double *rbuf_heap = (N > MAX_N) ? (double *)malloc((size_t)N * sizeof(double)) : NULL;
        if (N > MAX_N && !rbuf_heap) {
            free(Y_p);
            free(centered);
            alloc_err = 1;
            continue;
        }
        double *rbuf = (N > MAX_N) ? rbuf_heap : rbuf_st;
        int n_valid = 0;
        for (int u = 0; u < Ku; ++u) {
            int cnt = 0;
            for (int s = 0; s < N; ++s) {
                double y = Y_p[(size_t)u * (size_t)N + (size_t)s];
                if (isfinite(y)) rbuf[cnt++] = y;
            }
            if (cnt >= 2) {
                double rmed = N > 256 ? consensus_median(rbuf, cnt) : median_small(rbuf, cnt);
                for (int s = 0; s < N; ++s) {
                    double y = Y_p[(size_t)u * (size_t)N + (size_t)s];
                    centered[(size_t)n_valid * (size_t)N + (size_t)s] = isfinite(y) ? (y - rmed) : NAN;
                }
                n_valid++;
            }
        }
        if (n_valid > 0) {
            double *cbuf = (double *)malloc((size_t)n_valid * sizeof(double));
            if (!cbuf) {
                alloc_err = 1;
            } else {
                for (int s = 0; s < N; ++s) {
                    int cnt = 0;
                    for (int v = 0; v < n_valid; ++v) {
                        double val = centered[(size_t)v * (size_t)N + (size_t)s];
                        if (isfinite(val)) cbuf[cnt++] = val;
                    }
                    if (cnt > 0) out_P0[(size_t)g * (size_t)N + (size_t)s] = median_small(cbuf, cnt);
                }
                free(cbuf);
            }
        }
        free(rbuf_heap);
        free(Y_p);
        free(centered);
    }
    return alloc_err ? -2 : 0;
}

int ion_medpolish_resid_c(
    const double *Y_ion,        /* M x N */
    const int *prot_starts,     /* G */
    const int *prot_ends,       /* G */
    int M,
    int G,
    int N,
    double *out_ion_ss,         /* M */
    double *out_ion_df,         /* M */
    double *out_cell_resid,     /* M x N */
    double *out_cell_df_scale   /* M x N */
) {
    if (!Y_ion || !prot_starts || !prot_ends ||
        !out_ion_ss || !out_ion_df ||
        M <= 0 || G <= 0 || N <= 0 || N > MAX_N_LIMIT) {
        return -1;
    }
    size_t MN = 0;
    if (checked_mul_size((size_t)M, (size_t)N, &MN) != 0) return -1;
    int vrc = validate_disjoint_intervals_c(prot_starts, prot_ends, G, M);
    if (vrc != 0) return vrc;

    for (int i = 0; i < M; ++i) {
        out_ion_ss[i] = NAN;
        out_ion_df[i] = 0.0;
    }
    for (size_t idx = 0; idx < MN; ++idx) {
        if (out_cell_resid) out_cell_resid[idx] = NAN;
        if (out_cell_df_scale) out_cell_df_scale[idx] = 0.0;
    }

    int alloc_err = 0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 64) reduction(|:alloc_err)
#endif
    for (int g = 0; g < G; ++g) {
        int s0 = prot_starts[g];
        int s1 = prot_ends[g];
        int K = s1 - s0;
        if (K < 2) continue;

        size_t KN = 0, kbytes = 0;
        if (checked_mul_size((size_t)K, (size_t)N, &KN) != 0 ||
            checked_mul_size(KN, sizeof(double), &kbytes) != 0) {
            alloc_err = 1;
            continue;
        }
        double *Y_p = (double *)malloc(kbytes);
        int *rep_idx = (int *)malloc((size_t)K * sizeof(int));
        if (!Y_p || !rep_idx) {
            free(Y_p);
            free(rep_idx);
            alloc_err = 1;
            continue;
        }
        int Ku = pool_protein_ions_sym_c(Y_ion, NULL, NULL, NULL, NULL, NULL, NULL, s0, K, N,
                                         Y_p, NULL, NULL, NULL, NULL, NULL, rep_idx, NULL);
        if (Ku < 0) {
            free(Y_p);
            free(rep_idx);
            alloc_err = 1;
            continue;
        }
        double k_indep = (double)Ku;
        double rho_col_tmp = 0.0;
        if (compute_collinearity_rho_c(Y_p, NULL, NULL, Ku, N, &k_indep, &rho_col_tmp) != 0) {
            free(Y_p);
            free(rep_idx);
            alloc_err = 1;
            continue;
        }
        if (Ku < 2 || k_indep < 1.5) {
            free(Y_p);
            free(rep_idx);
            continue;
        }

        double *resid = (double *)malloc((size_t)Ku * (size_t)N * sizeof(double));
        double *cbuf = (double *)malloc((size_t)Ku * sizeof(double));
        double rbuf_st[MAX_N], abuf_st[MAX_N];
        double *rabuf_heap = (N > MAX_N) ? (double *)malloc(2u * (size_t)N * sizeof(double)) : NULL;
        if (!resid || !cbuf || (N > MAX_N && !rabuf_heap)) {
            free(Y_p);
            free(rep_idx);
            free(resid);
            free(cbuf);
            free(rabuf_heap);
            alloc_err = 1;
            continue;
        }
        double *rbuf = (N > MAX_N) ? rabuf_heap : rbuf_st;
        double *abuf = (N > MAX_N) ? (rabuf_heap + (size_t)N) : abuf_st;
        memcpy(resid, Y_p, (size_t)Ku * (size_t)N * sizeof(double));
        free(Y_p);

        for (int it = 0; it < 3; ++it) {
            for (int u = 0; u < Ku; ++u) {
                int cnt = 0;
                for (int s = 0; s < N; ++s) {
                    double v = resid[(size_t)u * (size_t)N + (size_t)s];
                    if (isfinite(v)) rbuf[cnt++] = v;
                }
                double rm = (cnt > 0) ? consensus_median(rbuf, cnt) : 0.0;
                for (int s = 0; s < N; ++s) {
                    if (isfinite(resid[(size_t)u * (size_t)N + (size_t)s])) {
                        resid[(size_t)u * (size_t)N + (size_t)s] -= rm;
                    }
                }
            }
            for (int s = 0; s < N; ++s) {
                int cnt = 0;
                for (int u = 0; u < Ku; ++u) {
                    double v = resid[(size_t)u * (size_t)N + (size_t)s];
                    if (isfinite(v)) cbuf[cnt++] = v;
                }
                double cm = (cnt > 0) ? median_small(cbuf, cnt) : 0.0;
                for (int u = 0; u < Ku; ++u) {
                    if (isfinite(resid[(size_t)u * (size_t)N + (size_t)s])) {
                        resid[(size_t)u * (size_t)N + (size_t)s] -= cm;
                    }
                }
            }
        }

        for (int u = 0; u < Ku; ++u) {
            int orig_k = rep_idx[u];
            int ni = 0;
            for (int s = 0; s < N; ++s) {
                double v = resid[(size_t)u * (size_t)N + (size_t)s];
                if (isfinite(v)) {
                    rbuf[ni] = v;
                    abuf[ni] = fabs(v);
                    ni++;
                }
            }
            if (ni >= 3) {
                double mad = consensus_median(abuf, ni) * 1.4826;
                double cap = (3.5 * mad > 1.5) ? (3.5 * mad) : 1.5;
                double ss = 0.0;
                for (int j = 0; j < ni; ++j) {
                    double rc = rbuf[j];
                    if (rc > cap) rc = cap;
                    if (rc < -cap) rc = -cap;
                    ss += rc * rc;
                }
                double df_i = (ni - 1.0) * (k_indep - 1.0) / k_indep;
                out_ion_ss[s0 + orig_k] = ss / (df_i > 0.5 ? df_i : 0.5);
                out_ion_df[s0 + orig_k] = df_i;
                double sc = ((double)(ni - 1) / (double)ni) * ((k_indep - 1.0) / k_indep);
                for (int s = 0; s < N; ++s) {
                    double v = resid[(size_t)u * (size_t)N + (size_t)s];
                    if (isfinite(v)) {
                        double rc = v;
                        if (rc > cap) rc = cap;
                        if (rc < -cap) rc = -cap;
                        if (out_cell_resid) out_cell_resid[(size_t)(s0 + orig_k) * (size_t)N + (size_t)s] = rc;
                        if (out_cell_df_scale) out_cell_df_scale[(size_t)(s0 + orig_k) * (size_t)N + (size_t)s] = sc;
                    }
                }
            }
        }
        free(rep_idx);
        free(resid);
        free(cbuf);
        free(rabuf_heap);
    }
    return alloc_err ? -2 : 0;
}

/*
 * 2. Strictly S_N x S_K-Invariant Within-Protein Sibling-Adjusted Additive-LOO DPC Event Extractor
 */
long long additive_loo_dpc_events_c(
    const double *Y_ion,        /* M x N */
    const int *prot_starts,     /* G */
    const int *prot_ends,       /* G */
    const int *anchor_mask,     /* G */
    int M,
    int G,
    int N,
    size_t out_cap,
    double *out_x_pred,         /* out_cap */
    double *out_r_obs,          /* out_cap */
    int *out_run_idx            /* out_cap */
) {
    if (!Y_ion || !prot_starts || !prot_ends || !anchor_mask ||
        !out_x_pred || !out_r_obs || !out_run_idx ||
        M <= 0 || G <= 0 || N <= 0 || N > MAX_N_LIMIT) {
        return -1;
    }
    size_t MN = 0, grid_bytes = 0;
    if (checked_mul_size((size_t)M, (size_t)N, &MN) != 0 ||
        checked_mul_size(MN, sizeof(double), &grid_bytes) != 0) {
        return -1;
    }
    int vrc = validate_disjoint_intervals_c(prot_starts, prot_ends, G, M);
    if (vrc != 0) return (long long)vrc;

    double *grid_x = (double *)malloc(grid_bytes);
    double *grid_r = (double *)malloc(grid_bytes);
    unsigned char *grid_ok = (unsigned char *)calloc(MN, 1);
    if (!grid_x || !grid_r || !grid_ok) {
        free(grid_x);
        free(grid_r);
        free(grid_ok);
        return -2;
    }

    int alloc_err = 0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 64) reduction(|:alloc_err)
#endif
    for (int g = 0; g < G; ++g) {
        if (!anchor_mask[g]) continue;
        int s0 = prot_starts[g];
        int s1 = prot_ends[g];
        int K = s1 - s0;
        if (K < 2) continue;

        size_t KN = 0, kbytes = 0;
        if (checked_mul_size((size_t)K, (size_t)N, &KN) != 0 ||
            checked_mul_size(KN, sizeof(double), &kbytes) != 0) {
            alloc_err = 1;
            continue;
        }
        double *Y_p = (double *)malloc(kbytes);
        if (!Y_p) {
            alloc_err = 1;
            continue;
        }
        int Ku = pool_protein_ions_sym_c(Y_ion, NULL, NULL, NULL, NULL, NULL, NULL, s0, K, N,
                                         Y_p, NULL, NULL, NULL, NULL, NULL, NULL, NULL);
        if (Ku < 0) {
            free(Y_p);
            alloc_err = 1;
            continue;
        }
        double k_indep = (double)Ku;
        double rho_col_tmp = 0.0;
        if (compute_collinearity_rho_c(Y_p, NULL, NULL, Ku, N, &k_indep, &rho_col_tmp) != 0) {
            free(Y_p);
            alloc_err = 1;
            continue;
        }
        if (Ku < 2 || k_indep < 1.5) {
            free(Y_p);
            continue;
        }

        double *dbuf = (double *)malloc((size_t)Ku * sizeof(double));
        if (!dbuf) {
            free(Y_p);
            alloc_err = 1;
            continue;
        }

        /* Store canonical pooled rows u = 0..Ku-1 into slots s0 + u (S_K-invariant event set!) */
        for (int i = 0; i < Ku; ++i) {
            int n_obs_i = 0;
            for (int r = 0; r < N; ++r) {
                if (isfinite(Y_p[(size_t)i * (size_t)N + (size_t)r])) n_obs_i++;
            }
            if (n_obs_i < 1) continue;

            for (int s = 0; s < N; ++s) {
                int has_sib_s = 0;
                for (int j = 0; j < Ku; ++j) {
                    if (j != i && isfinite(Y_p[(size_t)j * (size_t)N + (size_t)s])) {
                        has_sib_s = 1;
                        break;
                    }
                }
                if (!has_sib_s) continue;

                double w_sum = 0.0;
                double wx_sum = 0.0;
                for (int r = 0; r < N; ++r) {
                    if (r == s) continue;
                    double y_ir = Y_p[(size_t)i * (size_t)N + (size_t)r];
                    if (!isfinite(y_ir)) continue;

                    int cnt_jr = 0;
                    for (int j = 0; j < Ku; ++j) {
                        if (j == i) continue;
                        double y_js = Y_p[(size_t)j * (size_t)N + (size_t)s];
                        double y_jr = Y_p[(size_t)j * (size_t)N + (size_t)r];
                        if (isfinite(y_js) && isfinite(y_jr)) {
                            dbuf[cnt_jr++] = y_js - y_jr;
                        }
                    }
                    if (cnt_jr > 0) {
                        double shift_sr = median_small(dbuf, cnt_jr);
                        double wt = (double)cnt_jr;
                        wx_sum += wt * (y_ir + shift_sr);
                        w_sum += wt;
                    }
                }
                if (w_sum > 0.0) {
                    size_t idx = (size_t)(s0 + i) * (size_t)N + (size_t)s;
                    grid_x[idx] = wx_sum / w_sum;
                    grid_r[idx] = isfinite(Y_p[(size_t)i * (size_t)N + (size_t)s]) ? 1.0 : 0.0;
                    grid_ok[idx] = 1;
                }
            }
        }
        free(Y_p);
        free(dbuf);
    }

    if (alloc_err) {
        free(grid_x);
        free(grid_r);
        free(grid_ok);
        return -2;
    }

    size_t count = 0;
    for (int g = 0; g < G; ++g) {
        int s0 = prot_starts[g];
        int s1 = prot_ends[g];
        for (int row = s0; row < s1; ++row) {
            for (int s = 0; s < N; ++s) {
                size_t idx = (size_t)row * (size_t)N + (size_t)s;
                if (grid_ok[idx]) {
                    if (count >= out_cap || count >= (size_t)LLONG_MAX) {
                        free(grid_x);
                        free(grid_r);
                        free(grid_ok);
                        return -3;
                    }
                    out_x_pred[count] = grid_x[idx];
                    out_r_obs[count] = grid_r[idx];
                    out_run_idx[count] = s;
                    count++;
                }
            }
        }
    }
    free(grid_x);
    free(grid_r);
    free(grid_ok);
    return (long long)count;
}

/*
 * 3. Wave-6 Connected Bipartite Huber-IRLS (+ Optional t_nu Polish) + Weak-Prior Tie Schur Bridge + Direct Within-Arm ANOVA
 *    Exports huber_schur_v6_c + backwards-compatible huber_schur_v5_c / v4_c / unified_c / full_c.
 */
/* CSR buffers consist of G+1 exact integer row offsets (doubles for
   R interoperability), followed by N-wide rows. The diagonal and signed
   gauge precede K Schur and 2K arm factors. The two sets are disjoint. */
/* Eliminate the run means. Pin one ion in each connected component,
   including isolated ions without observations in this arm. */
static int solve_arm_rows(int k,int n,int nc,const int *cols,const int *rows,
                          const unsigned char *ok,const int *count,
                          const double *y,double *col) {
    if(k<2 || k>16 || n<128) return 0;
    int comp[16];
    double A[256]={0}, rhs[16]={0}, alpha[16]={0};
    for(int i=0;i<k;i++) comp[i]=i;
    for(int j=0;j<n;j++){
        if(!count[j]) continue;
        int id[16], len=0;
        double sum=0.;
        for(int r=0;r<k;r++) if(ok[(size_t)r*n+j]){
            id[len++]=r;
            sum+=y[(size_t)rows[r]*nc+cols[j]];
        }
        col[j]=sum/len;
        for(int a=0;a<len;a++){
            int r=id[a],old=comp[r];
            if(old!=comp[id[0]]) for(int h=0;h<k;h++)
                if(comp[h]==old) comp[h]=comp[id[0]];
            rhs[r]+=y[(size_t)rows[r]*nc+cols[j]]-col[j];
            A[r*k+r]+=1.;
            for(int b=0;b<len;b++) A[r*k+id[b]]-=1./len;
        }
    }
    for(int r=0;r<k;r++) if(comp[r]==r) A[r*k+r]+=1.;
    if(solve_small_sym(k,A,rhs,alpha)) return 0;
    for(int j=0;j<n;j++) if(count[j]){
        double sum=0.;
        for(int r=0;r<k;r++) if(ok[(size_t)r*n+j]) sum+=alpha[r];
        col[j]-=sum/count[j];
    }
    return 1;
}

#define ICE_CSR (-1)
#define ICE_SCHUR_ONLY (-3) /* 2+K rows, no arm factors or plex blocks */

/* Exact run dictionary. With ion-wise variances, runs with the same
   observed set and no clipped residuals often have identical columns.
   Hash collisions affect compression only. Compare all bits before reuse. */
int ice_factor_codes_c(int n,int rows,const double *v,int *codes) {
    if(n<=0 || rows<=0 || !v || !codes) return -1;
    int slots[2048]={0}, count=0;
    for(int j=0;j<n;j++){
        uint64_t key;
        memcpy(&key,v+j,sizeof key);
        size_t h=(key*UINT64_C(11400714819323198485))>>53;
        int prev=slots[h]-1;
        if(prev>=0){
            int k=0;
            for(;k<rows;k++){
                const double *r=v+(size_t)k*n;
                if(memcmp(r+j,r+prev,sizeof(double))) break;
            }
            if(k==rows){ codes[j]=codes[prev]; continue; }
        }
        slots[h]=j+1;
        codes[j]=count++;
    }
    return count;
}
static size_t factor_offset(const double *v,int g,int G,int N,int width) {
    return width<0 ? (size_t)G+1+(size_t)v[g]*N :
        (size_t)g*N*(width ? width : N);
}
static int factor_width(const double *v,int g,int width) {
    if(width>=0) return width;
    int rows=(int)(v[g+1]-v[g]);
    /* Normal proteins have 2+3K rows, blocked proteins 66+3K. */
    return width!=ICE_SCHUR_ONLY && rows%3==0 ? rows-ICE_EXTRA : rows;
}
static int factor_blocked(const double *v,int g,int width) {
    return width<0 && width!=ICE_SCHUR_ONLY && (int)(v[g+1]-v[g])%3==0;
}
/* Two unit-slope precursors without a bridge. Profiling out each run
   leaves one scalar intercept difference d. At the optimum the two Huber
   scores cancel. Their common magnitude is bounded by the smaller of the
   two caps. Unpaired observations fit exactly and provide no information
   about d. Initialise the IRLS weights at this solution so a nearly flat
   clipped tail does not require thousands of alternating sweeps. */
static void huber_pair_start(int n,const double *y,const double *s2,
                             const double *base,double cutoff,double *w,
                             double *alpha,double *eta,double *cap) {
    double lower=INFINITY,upper=-INFINITY;
    for(int j=0;j<n;j++){
        size_t t=(size_t)n+j;
        if(!base[j] || !base[t]) continue;
        double d=y[j]-y[t];
        lower=fmin(lower,d);
        upper=fmax(upper,d);
        cap[j]=cutoff/sqrt(fmax(s2[j],s2[t]));
    }
    if(!(lower<=upper)) return;
    for(int it=0;it<54;it++){
        double mid=.5*(lower+upper),score=0;
        if(mid==lower || mid==upper) break;
        for(int j=0;j<n;j++){
            size_t t=(size_t)n+j;
            if(!base[j] || !base[t]) continue;
            double f=(y[j]-y[t]-mid)/(s2[j]+s2[t]);
            score+=f>cap[j]?cap[j]:f< -cap[j]?-cap[j]:f;
        }
        if(score==0){lower=upper=mid;break;}
        if(score>0) lower=mid;
        else upper=mid;
    }
    alpha[0]=.25*(lower+upper);
    alpha[1]=-alpha[0];
    for(int j=0;j<n;j++){
        size_t t=(size_t)n+j;
        if(!base[j] || !base[t]){
            eta[j]=base[j]?y[j]-alpha[0]:y[t]-alpha[1];
            continue;
        }
        double left=y[j]-alpha[0],right=y[t]-alpha[1];
        double f=(left-right)/(s2[j]+s2[t]);
        double clipped=fmax(-cap[j],fmin(cap[j],f));
        if(s2[j]==s2[t]) eta[j]=.5*(left+right);
        else eta[j]=s2[j]<s2[t]?left-clipped*s2[j]:right+clipped*s2[t];
        double a=fabs(left-eta[j]),b=fabs(right-eta[j]);
        if(a>cutoff*sqrt(s2[j])) w[j]=cutoff/(sqrt(s2[j])*a);
        if(b>cutoff*sqrt(s2[t])) w[t]=cutoff/(sqrt(s2[t])*b);
    }
}

/* Compact positive-weight edges in the original ion / BFS run order.
   No reassociation of row sums or change to the two stopping criteria.
   Return zero to use the general sweep if the workspace is unavailable. */
static int huber_edges(int k, int n, const double *y, const double *base,
        const double *inv, double cutoff, double *weights, double *alpha,
        double *eta, double *den, double *next, double *a) {
    size_t cells = (size_t)k*n;
    if (cells > INT_MAX || cells > SIZE_MAX/(4*sizeof(double))) return 0;
    double *mem = malloc(4*cells*sizeof(double));
    int *col = malloc(cells*sizeof(int)), *offset = malloc(((size_t)k+1)*sizeof(int));
    int *tail = malloc((cells+(size_t)k+1)*sizeof(int));
    int *begin = tail ? tail+cells : NULL;
    int ok = 0;
    if (!mem || !col || !offset) goto done;
    double *v = mem, *bw = mem+cells, *sd = bw+cells, *w = sd+cells;
    int m = 0;
    for (int i = 0; i < k; ++i) {
        offset[i] = m;
        for (int j = 0; j < n; ++j) {
            size_t t = (size_t)i*n+j;
            if (base[t] <= 0) continue;
            col[m] = j;
            v[m] = y[t];
            bw[m] = base[t];
            sd[m] = inv[t];
            w[m++] = weights[t];
        }
    }
    offset[k] = m;
    /* A box around the current parameters certifies weights that
       stay at base. The maximum step bounds movement along each axis.
       Rebuild the list before leaving the box, never extrapolate. */
    int screened = 0;
    double travel = 0.;
    const double radius = .002;
    for (int it = 0; it < 1200; ++it) {
        memset(den, 0, (size_t)n*sizeof(double));
        memset(next, 0, (size_t)n*sizeof(double));
        for (int i = 0; i < k; ++i)
            for (int t = offset[i]; t < offset[i+1]; ++t) {
                den[col[t]] += w[t];
                next[col[t]] += w[t]*(v[t]-alpha[i]);
            }
        for (int j = 0; j < n; ++j) next[j] /= den[j];
        double centre = 0;
        for (int i = 0; i < k; ++i) {
            double sum = 0, total = 0;
            for (int t = offset[i]; t < offset[i+1]; ++t) {
                sum += w[t]*(v[t]-next[col[t]]);
                total += w[t];
            }
            a[i] = sum/total;
            centre += a[i];
        }
        centre /= k;
        double da = 0.;
        for (int i = 0; i < k; ++i) {
            double value = a[i]-centre, change = fabs(value-alpha[i]);
            if (!(change <= da)) da = change;
            alpha[i] = value;
        }
        double md = 0, mw = 0;
        for (int j = 0; j < n; ++j) {
            next[j] += centre;
            double d = fabs(next[j]-eta[j]);
            if (d > md) md = d;
            if (!isfinite(d)) screened = 0;
            eta[j] = next[j];
        }
        travel += md + da;
        if (!(travel < radius * .5)) screened = 0;
        if (!screened && tail && it>=12 && md+da < radius*.1) {
            int size = 0;
            for (int i = 0; i < k; ++i) {
                begin[i] = size;
                double lo = alpha[i]-radius, hi = alpha[i]+radius;
                for (int t=offset[i]; t<offset[i+1]; ++t) {
                    double y0=eta[col[t]];
                    double left=(v[t]-(lo+(y0-radius)))*sd[t];
                    double right=(v[t]-(hi+(y0+radius)))*sd[t];
                    /* Only omit an already constant weight. Require
                       both box endpoints to be inside the Huber core. */
                    if (!(w[t]==bw[t] && fabs(left)<=cutoff && fabs(right)<=cutoff))
                        tail[size++]=t;
                }
            }
            begin[k]=size;
            travel=0.;
            screened=1;
        }
        const int *bounds=screened ? begin : offset;
        for (int i = 0; i < k; ++i) {
            for (int ix = bounds[i]; ix < bounds[i+1]; ++ix) {
                int t=screened ? tail[ix] : ix;
                double r = fabs((v[t]-(alpha[i]+eta[col[t]]))*sd[t]);
                double target = r <= cutoff ? bw[t] : bw[t]*cutoff/r;
                if (target == w[t]) continue;
                double d = fabs(target-w[t])/bw[t];
                if (d > mw) mw = d;
                w[t] = target;
            }
        }
        if (md < 1e-9 && mw < 1e-8 && it >= 3) break;
    }
    for (int i = 0; i < k; ++i)
        for (int t = offset[i]; t < offset[i+1]; ++t)
            weights[(size_t)i*n+col[t]] = w[t];
    ok = 1;
done:
    free(tail); free(mem); free(offset); free(col);
    return ok;
}

#include "iceman_profile_v41.h"

int huber_schur_v6_c_packed(int width,
    const double *Y_ion,            /* M x N */
    const double *sigma2_cell,      /* M x N */
    const double *s0_prior_ion,     /* M (may be NULL -> row mean of sigma2_cell) */
    const double *pi_ion,           /* M (may be NULL -> 1.0) */
    const int *prot_starts,         /* G */
    const int *prot_ends,           /* G */
    const double *grp,              /* N in {0.0, 1.0} (may be NULL if 3-stratum not requested) */
    int M,
    int G,
    int N,
    double huber_k,
    double t_df_polish,             /* <= 0.0 disables Student-t polish; > 0.0 runs 3-step redescending t_nu polish */
    double bridge_sigma_alpha_sq,   /* <= 0.0 disables tie bridging; > 0.0 bridges best_ambiguous ties */
    double *out_eta_obs,            /* G x N */
    double *out_v_tech_diag,        /* G x N */
    double *out_V_tech_full,        /* G x N x N (may be NULL) */
    int *out_obs_runs,              /* G x N */
    double *out_alpha_ion,          /* M */
    int *out_keep_ion,              /* M (0 if rejected; comp_size >= 1 if retained, so 1/keep_ion sums to 1 per unique component) */
    int *out_k_eff,                 /* G */
    double *out_phi_int,            /* G (may be NULL) */
    double *out_df_int,             /* G (may be NULL) */
    double *out_U_xi,               /* G x N x N (may be NULL) */
    double *out_ms_pw_raw,          /* G (may be NULL) */
    double *out_df_pw,              /* G (may be NULL) */
    double *out_ms_pc_raw,          /* G (may be NULL) */
    double *out_df_pc,              /* G (may be NULL) */
    double *out_c_omega,            /* G (may be NULL) */
    double *out_phi_pw,             /* G (may be NULL) */
    int *out_huber_status,          /* G (may be NULL) */
    double *out_huber_score_err,    /* G (may be NULL) */
    int *out_is_bridged             /* G (may be NULL) */
) {
    if (width!=-2 && width!=ICE_CSR && width!=ICE_SCHUR_ONLY && width && width<5) return -1;
    if (width==ICE_SCHUR_ONLY && out_U_xi) return -1;
    if (!Y_ion || !sigma2_cell || !prot_starts || !prot_ends ||
        !out_eta_obs || !out_v_tech_diag || !out_obs_runs ||
        !out_alpha_ion || !out_keep_ion || !out_k_eff ||
        M <= 0 || G <= 0 || N <= 0 || N > MAX_N_LIMIT) {
        return -1;
    }
    if (!isfinite(bridge_sigma_alpha_sq) || !isfinite(t_df_polish)) return -1;

    size_t MN = 0, GN = 0, GNN = 0;
    if (checked_mul_size((size_t)M, (size_t)N, &MN) != 0 ||
        checked_mul_size((size_t)G, (size_t)N, &GN) != 0 ||
        (!width && checked_mul_size(GN, (size_t)N, &GNN) != 0)) {
        return -1;
    }
    int vrc = validate_disjoint_intervals_c(prot_starts, prot_ends, G, M);
    if (vrc != 0) return vrc;
    if (width) {
        if(!out_V_tech_full && (grp || width<0)) return -1;
        for(int g=0;g<G;g++){
            int k=prot_ends[g]-prot_starts[g];
            if(k>(INT_MAX-2-ICE_EXTRA)/3) return -1;
            if(width<0){
                if(g==0) out_V_tech_full[0]=0;
                out_V_tech_full[g+1]=out_V_tech_full[g]+2+(width==ICE_SCHUR_ONLY?1:3)*k+(width==-2?ICE_EXTRA:0);
                if(out_V_tech_full[g+1]>(SIZE_MAX/sizeof(double)-(size_t)G-1)/N) return -1;
            } else if(out_V_tech_full && k>(width-2)/3) return -1;
        }
    }
    if (grp != NULL) {
        for (int s = 0; s < N; ++s) {
            if (!isfinite(grp[s])) return -1;
        }
    }
    if (!(huber_k > 0.0 && isfinite(huber_k))) huber_k = 1.345;

    for (int i = 0; i < M; ++i) {
        out_alpha_ion[i] = 0.0;
        out_keep_ion[i] = 0;
    }
    int alloc_err = 0;
#ifdef _OPENMP
    #pragma omp parallel reduction(|:alloc_err)
#endif
    {
    ice_slot scratch[48]={{0}};
#ifdef _OPENMP
    #pragma omp for schedule(dynamic, 1)
#endif
    for (int g = 0; g < G; ++g) {
        int stride=factor_width(out_V_tech_full,g,width);
        size_t base=factor_offset(out_V_tech_full,g,G,N,width);
        if(width==-2) memset(out_V_tech_full+base+(size_t)stride*N,0,(size_t)ICE_EXTRA*N*sizeof(double));
        out_k_eff[g] = 0;
        if (out_phi_int) out_phi_int[g] = 1.0;
        if (out_df_int) out_df_int[g] = 0.0;
        if (out_ms_pw_raw) out_ms_pw_raw[g] = NAN;
        if (out_df_pw) out_df_pw[g] = 0.0;
        if (out_ms_pc_raw) out_ms_pc_raw[g] = NAN;
        if (out_df_pc) out_df_pc[g] = 0.0;
        if (out_c_omega) out_c_omega[g] = NAN;
        if (out_phi_pw) out_phi_pw[g] = NAN;
        if (out_huber_status) out_huber_status[g] = 1;
        if (out_huber_score_err) out_huber_score_err[g] = 0.0;
        if (out_is_bridged) out_is_bridged[g] = 0;
        for (int s = 0; s < N; ++s) {
            out_eta_obs[(size_t)g * (size_t)N + (size_t)s] = NAN;
            out_v_tech_diag[(size_t)g * (size_t)N + (size_t)s] = NAN;
            out_obs_runs[(size_t)g * (size_t)N + (size_t)s] = 0;
        }
        size_t bytes=(size_t)N*(stride?stride:N)*sizeof(double);
        if(out_V_tech_full) memset(out_V_tech_full+base,0,bytes);
        if(out_U_xi && out_U_xi!=out_V_tech_full) memset(out_U_xi+base,0,bytes);
        int s0 = prot_starts[g];
        int s1 = prot_ends[g];
        if (s1 <= s0) continue;
        int K = s1 - s0;

        size_t KN = 0, kbytes = 0;
        if (checked_mul_size((size_t)K, (size_t)N, &KN) != 0 ||
            checked_mul_size(KN, sizeof(double), &kbytes) != 0) {
            alloc_err = 1;
            continue;
        }
        double *Y_p = (double *)ice_reserve(&scratch[0],kbytes,0);
        double *sig2_p = (double *)ice_reserve(&scratch[1],kbytes,0);
        double *s0_p = (s0_prior_ion != NULL) ? (double *)ice_reserve(&scratch[2],(size_t)K * sizeof(double),0) : NULL;
        double *pi_p = (pi_ion != NULL) ? (double *)ice_reserve(&scratch[3],(size_t)K * sizeof(double),0) : NULL;
        int *rep_orig = (int *)ice_reserve(&scratch[4],(size_t)K * sizeof(int),0);
        int *row_comp = (int *)ice_reserve(&scratch[5],(size_t)K * sizeof(int),0);
        if (!Y_p || !sig2_p || !rep_orig || !row_comp || (s0_prior_ion && !s0_p) || (pi_ion && !pi_p)) {
            alloc_err = 1;
            continue;
        }

        int K_uniq = pool_protein_ions_sym_c(
            Y_ion, NULL, NULL, pi_ion, sigma2_cell, s0_prior_ion, NULL, s0, K, N,
            Y_p, NULL, NULL, pi_p, sig2_p, s0_p, rep_orig, row_comp
        );
        if (K_uniq <= 0) {
            if (K_uniq < 0) alloc_err = 1;
            continue;
        }

        if (K_uniq == 1) {
            int any_o = 0;
            double pi0 = (pi_p != NULL && isfinite(pi_p[0])) ? pi_p[0] : 1.0;
            if (pi0 < 0.20) pi0 = 0.20;
            if (pi0 > 1.00) pi0 = 1.00;
            double y_buf_st[MAX_N], inv_vt_sum = 0.0;
            double *y_buf_heap = (N > MAX_N) ? (double *)ice_reserve(&scratch[6],2u * (size_t)N * sizeof(double),0) : NULL;
            if (N > MAX_N && !y_buf_heap) {
                alloc_err = 1;
                continue;
            }
            double *y_buf = (N > MAX_N) ? y_buf_heap : y_buf_st;
            int y_cnt = 0;
            for (int s = 0; s < N; ++s) {
                double y = Y_p[s];
                if (isfinite(y)) y_buf[y_cnt++] = y;
            }
            double shift0 = y_cnt > 1024 ? run_mean(y_buf, y_cnt) :
                            y_cnt ? sorted_mean_buf(y_buf, (size_t)y_cnt) : 0.0;
            for (int s = 0; s < N; ++s) {
                double y = Y_p[s];
                if (isfinite(y)) {
                    double s2 = sig2_p[s];
                    if (!(isfinite(s2) && s2 >= 0.0)) s2 = 0.0;
                    double vt = (s2 > 1e-12) ? (s2 / (pi0 * pi0)) : 0.0;
                    out_eta_obs[(size_t)g * (size_t)N + (size_t)s] = shift0 + (y - shift0) / pi0;
                    out_v_tech_diag[(size_t)g * (size_t)N + (size_t)s] = vt;
                    if (stride && out_V_tech_full) out_V_tech_full[base+s] = vt;
                    else if (out_V_tech_full) {
                        out_V_tech_full[((size_t)g * (size_t)N + (size_t)s) * (size_t)N + (size_t)s] = vt;
                    }
                    out_obs_runs[(size_t)g * (size_t)N + (size_t)s] = 1;
                    if (vt > 1e-12) inv_vt_sum += 1.0 / vt;
                    any_o = 1;
                }
            }
            if (any_o && grp != NULL && out_U_xi != NULL && inv_vt_sum > 1e-15) {
                double vt_harm = (double)y_cnt / inv_vt_sum;
                double vt_u = (s0_p != NULL && isfinite(s0_p[0]) && s0_p[0] > 1e-12)
                              ? (s0_p[0] / (pi0 * pi0))
                              : vt_harm;
                for (int s = 0; s < N; ++s) {
                    if (!out_obs_runs[(size_t)g * (size_t)N + (size_t)s]) continue;
                    int arm_s = (grp[s] > 0.5) ? 1 : 0;
                    if (stride) {
                        out_U_xi[base+((size_t)K+2+arm_s)*N+s]=sqrt(vt_u);
                        continue;
                    }
                    for (int r = 0; r < N; ++r) {
                        if (!out_obs_runs[(size_t)g * (size_t)N + (size_t)r]) continue;
                        int arm_r = (grp[r] > 0.5) ? 1 : 0;
                        if (arm_s == arm_r) {
                            out_U_xi[((size_t)g * (size_t)N + (size_t)s) * (size_t)N + (size_t)r] = vt_u;
                        }
                    }
                }
            }
            if (any_o) {
                int comp0_sz = 0;
                for (int kl = 0; kl < K; ++kl) if (row_comp[kl] == 0) comp0_sz++;
                if (comp0_sz < 1) comp0_sz = 1;
                for (int kl = 0; kl < K; ++kl) {
                    if (row_comp[kl] == 0) {
                        out_alpha_ion[s0 + kl] = (1.0 - pi0) * shift0;
                        out_keep_ion[s0 + kl] = comp0_sz;
                    }
                }
                out_k_eff[g] = 1;
                if (out_huber_status) out_huber_status[g] = 0;
            }
            continue;
        }

        /* Step A: BFS Connected Components over canonically pooled rows 0..K_uniq-1 */
        unsigned char *vis_i = (unsigned char *)ice_reserve(&scratch[7],(size_t)K_uniq * 1,1);
        int *best_i = (int *)ice_reserve(&scratch[8],(size_t)K_uniq * sizeof(int),0);
        int *cur_i = (int *)ice_reserve(&scratch[9],(size_t)K_uniq * sizeof(int),0);
        if (!vis_i || !best_i || !cur_i) {
            alloc_err = 1;
            continue;
        }

        unsigned char vis_r_st[MAX_N];
        int best_r_st[MAX_N], cur_r_st[MAX_N], qr_st[MAX_N];
        unsigned char *vis_r_heap = NULL;
        int *bfs_r_heap = NULL;
        unsigned char *vis_r = vis_r_st;
        int *best_r = best_r_st, *cur_r = cur_r_st, *qr = qr_st;
        if (N > MAX_N) {
            vis_r_heap = (unsigned char *)ice_reserve(&scratch[10],(size_t)N * 1,1);
            bfs_r_heap = (int *)ice_reserve(&scratch[11],3u * (size_t)N * sizeof(int),0);
            if (!vis_r_heap || !bfs_r_heap) {
                alloc_err = 1;
                continue;
            }
            vis_r = vis_r_heap;
            best_r = bfs_r_heap;
            cur_r = best_r + N;
            qr = cur_r + N;
        } else {
            memset(vis_r_st, 0, sizeof(vis_r_st));
        }
        int has_best = 0, best_ambiguous = 0;
        int best_nr = 0, best_ni = 0;
        size_t best_edges = 0;
        int n_bipartite_comps = 0;

        for (int r0 = 0; r0 < N; ++r0) {
            if (vis_r[r0]) continue;
            int has_r0 = 0;
            for (int k = 0; k < K_uniq; ++k) {
                if (isfinite(Y_p[(size_t)k * (size_t)N + (size_t)r0])) {
                    has_r0 = 1;
                    break;
                }
            }
            if (!has_r0) continue;

            n_bipartite_comps++;
            int qh = 0, qt = 0, cnr = 0, cni = 0;
            size_t edges = 0;
            vis_r[r0] = 1;
            qr[qt++] = r0;
            cur_r[cnr++] = r0;

            while (qh < qt) {
                int r = qr[qh++];
                for (int k = 0; k < K_uniq; ++k) {
                    if (!vis_i[k] && isfinite(Y_p[(size_t)k * (size_t)N + (size_t)r])) {
                        vis_i[k] = 1;
                        cur_i[cni++] = k;
                        for (int r2 = 0; r2 < N; ++r2) {
                            if (isfinite(Y_p[(size_t)k * (size_t)N + (size_t)r2])) {
                                edges++;
                                if (!vis_r[r2]) {
                                    vis_r[r2] = 1;
                                    qr[qt++] = r2;
                                    cur_r[cnr++] = r2;
                                }
                            }
                        }
                    }
                }
            }
            int strictly_better = (!has_best) ||
                                  (cnr > best_nr) ||
                                  (cnr == best_nr && edges > best_edges) ||
                                  (cnr == best_nr && edges == best_edges && cni < best_ni);
            int exact_tie = has_best && (cnr == best_nr && edges == best_edges && cni == best_ni);
            if (strictly_better) {
                has_best = 1;
                best_ambiguous = 0;
                best_nr = cnr;
                best_ni = cni;
                best_edges = edges;
                memcpy(best_r, cur_r, (size_t)cnr * sizeof(int));
                memcpy(best_i, cur_i, (size_t)cni * sizeof(int));
            } else if (exact_tie) {
                best_ambiguous = 1;
            }
        }

        int use_bridge = 0;
        double lam_alpha = 0.0;
        if (!has_best || best_nr == 0 || best_ni == 0) {
            continue;
        }
        if (best_ambiguous) {
            if (bridge_sigma_alpha_sq > 1e-6) {
                use_bridge = 1;
                lam_alpha = 1.0 / bridge_sigma_alpha_sq;
                best_ni = K_uniq;
                for (int k = 0; k < K_uniq; ++k) best_i[k] = k;
                best_nr = 0;
                for (int r = 0; r < N; ++r) {
                    int any_r = 0;
                    for (int ki = 0; ki < best_ni; ++ki) {
                        if (isfinite(Y_p[(size_t)best_i[ki] * (size_t)N + (size_t)r])) {
                            any_r = 1;
                            break;
                        }
                    }
                    if (any_r) best_r[best_nr++] = r;
                }
            } else {
                continue;
            }
        }

        /* Restore canonical order by scanning the component masks. */
        memset(vis_r,0,(size_t)N);
        memset(vis_i,0,(size_t)K_uniq);
        for(int i=0;i<best_nr;i++) vis_r[best_r[i]]=1;
        for(int i=0;i<best_ni;i++) vis_i[best_i[i]]=1;
        for(int i=0,j=0;i<N;i++) if(vis_r[i]) best_r[j++]=i;
        for(int i=0,j=0;i<K_uniq;i++) if(vis_i[i]) best_i[j++]=i;

        int Kc = best_ni;
        int Nc = best_nr;
        size_t KcNc = 0, mat_bytes = 0, kcN_cnt = 0, kcN_bytes = 0;
        if (checked_mul_size((size_t)Kc, (size_t)Nc, &KcNc) != 0 ||
            checked_mul_size(KcNc, sizeof(double), &mat_bytes) != 0 ||
            checked_mul_size((size_t)Kc, (size_t)N, &kcN_cnt) != 0 ||
            checked_mul_size(kcN_cnt, sizeof(double), &kcN_bytes) != 0) {
            alloc_err = 1;
            continue;
        }
        double *alpha_c = (double *)ice_reserve(&scratch[12],(size_t)Kc * sizeof(double),1);
        double *alpha_new = (double *)ice_reserve(&scratch[13],(size_t)Kc * sizeof(double),1);
        double *base_w = (double *)ice_reserve(&scratch[14],mat_bytes,0);
        double *w = (double *)ice_reserve(&scratch[15],mat_bytes,0);
        double *Yc = (double *)ice_reserve(&scratch[16],mat_bytes,0);
        double *sig_c = (double *)ice_reserve(&scratch[17],mat_bytes,0);
        double *Yc_fullN = (double *)ice_reserve(&scratch[18],kcN_bytes,0);
        double *sig_fullN = (double *)ice_reserve(&scratch[19],kcN_bytes,0);
        double *s0_c = (double *)ice_reserve(&scratch[20],(size_t)Kc * sizeof(double),0);
        double *s2_bar_c = (double *)ice_reserve(&scratch[21],(size_t)Kc * sizeof(double),0);
        double *pi_c = (double *)ice_reserve(&scratch[22],(size_t)Kc * sizeof(double),0);
        double *y_all_obs = (double *)ice_reserve(&scratch[23],mat_bytes,0);

        double eta_c_st[MAX_N], eta_new_st[MAX_N];
        double L_reg_st[MAX_N * MAX_N], L_inv_st[MAX_N * MAX_N], L_pinv_st[MAX_N * MAX_N];
        double d_e_fin_st[MAX_N], score_eta_st[MAX_N];
        double U_loc_st[MAX_N * MAX_N], g_ia_st[MAX_N], v_ia_st[MAX_N];
        int arm_cols_st[2 * MAX_N], col_c_st[MAX_N], col_comp_st[MAX_N];
        double L_arm_st[MAX_N * MAX_N], A_arm_st[MAX_N * MAX_N], b_arm_st[MAX_N], col_b_st[MAX_N];

        double *nc_d_heap = NULL;
        int *nc_i_heap = NULL;
        if (Nc > MAX_N) {
            size_t nc2 = stride ? 0 : (size_t)Nc * Nc;
            nc_d_heap = (double *)ice_reserve(&scratch[24],(6u * nc2 + 8u * (size_t)Nc) * sizeof(double),0);
            nc_i_heap = (int *)ice_reserve(&scratch[25],(4u * (size_t)Nc) * sizeof(int),0);
        }

        if (!alpha_c || !alpha_new || !base_w || !w || !Yc || !sig_c || !Yc_fullN || !sig_fullN ||
            !s0_c || !s2_bar_c || !pi_c || !y_all_obs || (Nc > MAX_N && (!nc_d_heap || !nc_i_heap))) {
            alloc_err = 1;
            continue;
        }

        double *eta_c = eta_c_st, *eta_new = eta_new_st;
        double *L_reg = L_reg_st, *L_inv = L_inv_st, *L_pinv = L_pinv_st;
        double *d_e_fin = d_e_fin_st, *score_eta = score_eta_st;
        double *U_loc = U_loc_st, *g_ia = g_ia_st, *v_ia = v_ia_st;
        int *arm_cols_flat = arm_cols_st, *col_c = col_c_st, *col_comp = col_comp_st;
        double *L_arm = L_arm_st, *A_arm = A_arm_st, *b_arm = b_arm_st, *col_b = col_b_st;
        if (Nc > MAX_N) {
            size_t nc2 = stride ? 0 : (size_t)Nc * Nc;
            double *dp = nc_d_heap;
            L_reg = dp; dp += nc2;
            L_inv = dp; dp += nc2;
            L_pinv = dp; dp += nc2;
            U_loc = dp; dp += nc2;
            L_arm = dp; dp += nc2;
            A_arm = dp; dp += nc2;
            eta_c = dp; dp += Nc;
            eta_new = dp; dp += Nc;
            d_e_fin = dp; dp += Nc;
            score_eta = dp; dp += Nc;
            g_ia = dp; dp += Nc;
            v_ia = dp; dp += Nc;
            b_arm = dp; dp += Nc;
            col_b = dp; dp += Nc;
            arm_cols_flat = nc_i_heap;
            col_c = arm_cols_flat + 2 * Nc;
            col_comp = col_c + Nc;
        }
        double w_tot_sum = 0.0, w_alpha_sum = 0.0;
        size_t n_edges_obs = 0;
        for (int ki = 0; ki < Kc; ++ki) {
            int ui = best_i[ki];
            memcpy(&Yc_fullN[(size_t)ki * (size_t)N], &Y_p[(size_t)ui * (size_t)N], (size_t)N * sizeof(double));
            memcpy(&sig_fullN[(size_t)ki * (size_t)N], &sig2_p[(size_t)ui * (size_t)N], (size_t)N * sizeof(double));
            double p_val = (pi_p != NULL && isfinite(pi_p[ui])) ? pi_p[ui] : 1.0;
            if (p_val < 0.20) p_val = 0.20;
            if (p_val > 1.00) p_val = 1.00;
            pi_c[ki] = p_val;

            double rsum = 0.0; int rcnt = 0; double wrow = 0.0;
            double s2_row_sum = 0.0;
            for (int ri = 0; ri < Nc; ++ri) {
                size_t cidx = (size_t)ki * (size_t)Nc + (size_t)ri;
                double y = Y_p[(size_t)ui * (size_t)N + (size_t)best_r[ri]];
                double s2 = sig2_p[(size_t)ui * (size_t)N + (size_t)best_r[ri]];
                if (!(isfinite(s2) && s2 > 1e-12)) s2 = 1e-4;
                Yc[cidx] = y;
                sig_c[cidx] = s2;
                s2_row_sum += s2;
                if (isfinite(y)) {
                    double inv_s = 1.0 / s2;
                    base_w[cidx] = inv_s;
                    w[cidx] = inv_s;
                    rsum += y;
                    rcnt++;
                    y_all_obs[n_edges_obs++] = y;
                    wrow += inv_s;
                } else {
                    base_w[cidx] = 0.0;
                    w[cidx] = 0.0;
                }
            }
            double s0_val = (s0_p != NULL && isfinite(s0_p[ui]) && s0_p[ui] > 1e-12)
                            ? s0_p[ui]
                            : (s2_row_sum / (double)Nc);
            s0_c[ki] = s0_val;
            s2_bar_c[ki] = (rcnt > 0 && wrow > 1e-15) ? ((double)rcnt / wrow) : s0_val;

            alpha_c[ki] = (rcnt > 0) ? (rsum / (double)rcnt) : 0.0;
            w_tot_sum += wrow;
            w_alpha_sum += wrow * alpha_c[ki];
        }

        double k_indep_c = (double)Kc;
        double rho_col_c = 0.0;
        if (compute_collinearity_rho_c(Yc_fullN, NULL, sig_fullN, Kc, N, &k_indep_c, &rho_col_c) != 0) {
            alloc_err = 1;
            continue;
        }

        double shift0 = 0.0;
        if (use_bridge && n_edges_obs > 0) {
            shift0 = median_buf_size(y_all_obs, n_edges_obs);
        } else {
            shift0 = (w_tot_sum > 1e-12) ? (w_alpha_sum / w_tot_sum) : 0.0;
        }
        /* The scale is fixed throughout IRLS. Reuse the released median
           scratch and avoid an inverse square root per cell per sweep. */
        double *inv_scale=y_all_obs;
        if(stride) for(size_t i=0;i<KcNc;i++) inv_scale[i]=1./sqrt(sig_c[i]);
        for (int ki = 0; ki < Kc; ++ki) alpha_c[ki] -= shift0;
        for (int ri = 0; ri < Nc; ++ri) eta_c[ri] = shift0;

        /* Step B: Monotone Weiszfeld-MM Huber-IRLS Schur solver + Final Fixed-Weight Consistency Solve */
        int solve_rc = 0;
        if(stride && Kc==2 && !use_bridge && !pi_ion)
            huber_pair_start(Nc,Yc,sig_c,base_w,huber_k,w,alpha_c,eta_c,d_e_fin);
        int packed = stride && Nc > 128 &&
            ice_newton(Kc,Nc,Yc,base_w,inv_scale,pi_c,shift0,lam_alpha,huber_k,
                       alpha_c,eta_c,w,eta_new);
        int stationary=packed;
        if(!packed) packed = stride && Nc > 128 && !use_bridge && !pi_ion &&
            huber_edges(Kc,Nc,Yc,base_w,inv_scale,huber_k,w,alpha_c,eta_c,d_e_fin,eta_new,alpha_new);
        /* A sparse active graph can remain singular until the MM
           warm start changes face. Try the profile again from there. */
        if(packed && !stationary && Kc<=16)
            stationary=ice_newton(Kc,Nc,Yc,base_w,inv_scale,pi_c,shift0,lam_alpha,
                                  huber_k,alpha_c,eta_c,w,eta_new);
        for (int it = 0; !packed && it < 1200; ++it) {
            if (stride && !use_bridge && !pi_ion) {
                /* One alternating weighted least squares sweep decreases
                   the same MM surrogate. Re-centre on sum(alpha)=0, then
                   finish with the full Schur solve and score test below. */
                memset(d_e_fin,0,(size_t)Nc*sizeof(double));
                memset(eta_new,0,(size_t)Nc*sizeof(double));
                for(int i=0;i<Kc;i++) {
                    size_t row=(size_t)i*Nc;
                    for(int j=0;j<Nc;j++){
                        double wt=w[row+j];
                        if(wt>0){
                            d_e_fin[j]+=wt;
                            eta_new[j]+=wt*(Yc[row+j]-alpha_c[i]);
                        }
                    }
                }
                for(int j=0;j<Nc;j++) eta_new[j]/=d_e_fin[j];
                double centre=0;
                for(int i=0;i<Kc;i++) {
                    double a=0,b=0;
                    size_t row=(size_t)i*Nc;
                    for(int j=0;j<Nc;j++){
                        double wt=w[row+j];
                        if(wt>0){a+=wt*(Yc[row+j]-eta_new[j]);b+=wt;}
                    }
                    centre+=(alpha_new[i]=a/b);
                }
                centre/=Kc;
                for(int i=0;i<Kc;i++) alpha_new[i]-=centre;
                for(int j=0;j<Nc;j++) eta_new[j]+=centre;
            } else {
                solve_rc = solve_fixed_weight_schur_c(Kc, Nc, Yc, w, pi_c, shift0, lam_alpha, eta_new, alpha_new);
                if (solve_rc) break;
            }
            double max_d = 0.0;
            for (int ri = 0; ri < Nc; ++ri) {
                double df = fabs(eta_new[ri] - eta_c[ri]);
                if (df > max_d) max_d = df;
                eta_c[ri] = eta_new[ri];
            }
            memcpy(alpha_c, alpha_new, (size_t)Kc * sizeof(double));

            double max_rel_dw = 0.0;
            for (int ki = 0; ki < Kc; ++ki) {
                double p_i = pi_c[ki];
                for (int ri = 0; ri < Nc; ++ri) {
                    size_t cidx = (size_t)ki * (size_t)Nc + (size_t)ri;
                    double bw = base_w[cidx];
                    if (bw <= 0.0) { w[cidx] = 0.0; continue; }
                    double inv_sd = stride ? inv_scale[cidx] : 1.0 / sqrt(sig_c[cidx]);
                    double pred = alpha_c[ki] + (1.0 - p_i) * shift0 + p_i * eta_c[ri];
                    double ar = fabs((Yc[cidx] - pred) * inv_sd);
                    double w_targ = (ar <= huber_k) ? bw : (bw * huber_k / ar);
                    if (w_targ == w[cidx]) continue;
                    double rdw = fabs(w_targ - w[cidx]) / bw;
                    if (rdw > max_rel_dw) max_rel_dw = rdw;
                    w[cidx] = w_targ;
                }
            }
            if (max_d < (stride?1e-9:1e-13) && max_rel_dw < (stride?1e-8:1e-12) && it >= 3) break;
        }

        if (!solve_rc && t_df_polish > 0.0) {
            for (int pit = 0; pit < 3; ++pit) {
                solve_rc = solve_fixed_weight_schur_c(Kc, Nc, Yc, w, pi_c, shift0, lam_alpha, eta_c, alpha_c);
                if (solve_rc) break;
                for (int ki = 0; ki < Kc; ++ki) {
                    double p_i = pi_c[ki];
                    for (int ri = 0; ri < Nc; ++ri) {
                        size_t cidx = (size_t)ki * (size_t)Nc + (size_t)ri;
                        double bw = base_w[cidx];
                        if (bw <= 0.0) { w[cidx] = 0.0; continue; }
                        double resid = Yc[cidx] - (alpha_c[ki] + (1.0 - p_i) * shift0 + p_i * eta_c[ri]);
                        double r2 = (resid * resid) / sig_c[cidx];
                        double ar = sqrt(r2);
                        double w_hub = (ar <= huber_k) ? bw : (bw * huber_k / ar);
                        double w_stu = bw / (1.0 + r2 / t_df_polish);
                        w[cidx] = (w_stu < w_hub) ? w_stu : w_hub;
                    }
                }
            }
        }

        if (!solve_rc && (!stationary || t_df_polish > 0.0)) {
            solve_rc = solve_fixed_weight_schur_c(Kc, Nc, Yc, w, pi_c, shift0, lam_alpha, eta_c, alpha_c);
        }

        if (solve_rc) {
            if (solve_rc == -2) alloc_err = 1;
            if (out_huber_status) out_huber_status[g] = -2;
            continue;
        }
        if (!stride) memset(L_reg, 0, (size_t)Nc * (size_t)Nc * sizeof(double));
        memset(d_e_fin, 0, (size_t)Nc * sizeof(double));
        for (int ki = 0; ki < Kc; ++ki) {
            double p_i = pi_c[ki];
            double p2 = p_i * p_i;
            double da = use_bridge ? lam_alpha : 0.0;
            for (int ri = 0; ri < Nc; ++ri) {
                double wij = w[(size_t)ki * (size_t)Nc + (size_t)ri];
                if (wij > 0.0) {
                    da += wij;
                    d_e_fin[ri] += wij * p2;
                }
            }
            if (da <= 1e-15) continue;
            if (stride) continue;
            double inv_da = 1.0 / da;
            for (int r1 = 0; r1 < Nc; ++r1) {
                double w1 = w[(size_t)ki * (size_t)Nc + (size_t)r1];
                if (w1 <= 0.0) continue;
                for (int r2 = 0; r2 < Nc; ++r2) {
                    double w2 = w[(size_t)ki * (size_t)Nc + (size_t)r2];
                    if (w2 > 0.0) L_reg[r1 * Nc + r2] -= (w1 * p_i) * (w2 * p_i) * inv_da;
                }
            }
        }
        double sum_de = 0.0;
        for (int ri = 0; ri < Nc; ++ri) sum_de += d_e_fin[ri];
        if (!(sum_de > 1e-12)) {
            if (out_huber_status) out_huber_status[g] = -3;
            continue;
        }

        double mean_de_fin = sum_de / (double)Nc;
        double score_scale = (mean_de_fin > 1.0) ? mean_de_fin : 1.0;
        memset(score_eta, 0, (size_t)Nc * sizeof(double));
        double max_score_err = 0.0;
        for (int ki = 0; ki < Kc; ++ki) {
            double p_i = pi_c[ki];
            double s_alpha = use_bridge ? (-lam_alpha * alpha_c[ki]) : 0.0;
            for (int ri = 0; ri < Nc; ++ri) {
                size_t cidx = (size_t)ki * (size_t)Nc + (size_t)ri;
                double bw = base_w[cidx];
                if (bw <= 0.0) continue;
                double resid = Yc[cidx] - (alpha_c[ki] + (1.0 - p_i) * shift0 + p_i * eta_c[ri]);
                double w_true = w[cidx];
                if (!(t_df_polish > 0.0)) {
                    double inv_sd = 1.0 / sqrt(sig_c[cidx]);
                    double ar = fabs(resid * inv_sd);
                    w_true = (ar <= huber_k) ? bw : (bw * huber_k / ar);
                }
                double wr = w_true * resid;
                s_alpha += wr;
                score_eta[ri] += p_i * wr;
            }
            double ea = fabs(s_alpha) / score_scale;
            if (ea > max_score_err) max_score_err = ea;
        }
        for (int ri = 0; ri < Nc; ++ri) {
            double er = fabs(score_eta[ri]) / score_scale;
            if (er > max_score_err) max_score_err = er;
        }
        if (out_huber_score_err) out_huber_score_err[g] = max_score_err;
        if (!(isfinite(max_score_err) && max_score_err <= 1e-4)) {
            if (out_huber_status) out_huber_status[g] = -4;
            continue;
        }

        ice_wb_Dual schur = {0};
        int inv_rc;
        if (stride) {
            inv_rc = ice_wb_schur(&schur, Nc, Kc, w, pi_c, use_bridge ? lam_alpha : 0,
                                  d_e_fin, mean_de_fin, score_eta);
        } else {
            if (use_bridge) {
                for (int r1 = 0; r1 < Nc; ++r1) {
                    L_reg[r1 * Nc + r1] += d_e_fin[r1] + 1e-13 * mean_de_fin;
                }
            } else {
                double proj_w = mean_de_fin / (double)Nc;
                for (int r1 = 0; r1 < Nc; ++r1) {
                    L_reg[r1 * Nc + r1] += d_e_fin[r1] + 1e-13 * mean_de_fin;
                    for (int r2 = 0; r2 < Nc; ++r2) L_reg[r1 * Nc + r2] += proj_w;
                }
            }
            inv_rc = inv_small_sym(Nc, L_reg, L_inv);
        }
        if (inv_rc == -2) alloc_err = 1;
        /* Packed factors need the inverse even for a single observed run. */
        if (inv_rc && (stride || Nc >= 2 || use_bridge)) {
            free(schur.d);
            if (out_huber_status) out_huber_status[g] = -3;
            continue;
        }

        double df_i_val = (double)n_edges_obs - (double)Kc - (double)Nc + (double)(use_bridge ? n_bipartite_comps : 1);
        if (df_i_val >= 1.0 && k_indep_c >= 1.5) {
            double chi2_int = 0.0;
            for (int ki = 0; ki < Kc; ++ki) {
                double p_i = pi_c[ki];
                for (int ri = 0; ri < Nc; ++ri) {
                    size_t cidx = (size_t)ki * (size_t)Nc + (size_t)ri;
                    if (base_w[cidx] > 0.0) {
                        double pred = alpha_c[ki] + (1.0 - p_i) * shift0 + p_i * eta_c[ri];
                        double r_raw = Yc[cidx] - pred;
                        chi2_int += w[cidx] * r_raw * r_raw;
                    }
                }
            }
            if (out_df_int) out_df_int[g] = df_i_val;
            if (out_phi_int) out_phi_int[g] = chi2_int / df_i_val;
        }

        /* Kish collinearity variance inflation when near-collinear censored copies remain */
        const double vif_col = (Kc >= 2 && rho_col_c > 0.0)
                               ? (1.0 + ((double)(Kc - 1)) * rho_col_c)
                               : 1.0;

        if (stride) {
            double *v = out_V_tech_full ? out_V_tech_full+base : NULL;
            for(int i=0;i<Nc;i++) {
                int s=best_r[i];
                if(v) v[s]=vif_col*schur.d[i];
                if(v) for(int j=0;j<schur.r;j++)
                    v[(size_t)(j+1+use_bridge)*N+s]=sqrt(vif_col)*schur.z[(size_t)j*Nc+i];
                double diag=ice_wb_entry(&schur,i,i);
                if(!use_bridge && Nc>1) diag=(diag-1/sum_de)*Nc/(Nc-1.);
                out_v_tech_diag[(size_t)g*N+s]=vif_col*fmax(diag,1/fmax(d_e_fin[i],1e-12));
                out_eta_obs[(size_t)g*N+s]=eta_c[i];
                out_obs_runs[(size_t)g*N+s]=1;
            }
            if (out_is_bridged) out_is_bridged[g]=use_bridge;
        } else {
        memset(L_pinv, 0, (size_t)Nc * (size_t)Nc * sizeof(double));
        if (use_bridge) {
            for (int r1 = 0; r1 < Nc; ++r1) {
                int orig_r1 = best_r[r1];
                double v_diag = 1.0 / (d_e_fin[r1] > 1e-12 ? d_e_fin[r1] : 1e-12);
                double v_schur_d = (L_inv[r1 * Nc + r1] > v_diag) ? L_inv[r1 * Nc + r1] : v_diag;
                for (int r2 = 0; r2 < Nc; ++r2) {
                    int orig_r2 = best_r[r2];
                    L_pinv[r1 * Nc + r2] = L_inv[r1 * Nc + r2];
                    if (out_V_tech_full) {
                        out_V_tech_full[((size_t)g * (size_t)N + (size_t)orig_r1) * (size_t)N + (size_t)orig_r2] =
                            vif_col * L_inv[r1 * Nc + r2];
                    }
                }
                out_eta_obs[(size_t)g * (size_t)N + (size_t)orig_r1] = eta_c[r1];
                out_v_tech_diag[(size_t)g * (size_t)N + (size_t)orig_r1] = vif_col * v_schur_d;
                out_obs_runs[(size_t)g * (size_t)N + (size_t)orig_r1] = 1;
            }
            if (out_is_bridged) out_is_bridged[g] = 1;
        } else {
            double inv_proj_sub = 1.0 / (mean_de_fin * (double)Nc);
            double mean_level_var = 1.0 / sum_de;
            for (int r1 = 0; r1 < Nc; ++r1) {
                int orig_r1 = best_r[r1];
                double v_diag = 1.0 / (d_e_fin[r1] > 1e-12 ? d_e_fin[r1] : 1e-12);
                double v_schur_d = v_diag;
                if (Nc >= 2) {
                    double pinv_d = L_inv[r1 * Nc + r1] - inv_proj_sub;
                    double v_cand = pinv_d * ((double)Nc / (Nc - 1.0));
                    if (v_cand > v_schur_d) v_schur_d = v_cand;
                    for (int r2 = 0; r2 < Nc; ++r2) {
                        int orig_r2 = best_r[r2];
                        double pinv_ij = L_inv[r1 * Nc + r2] - inv_proj_sub;
                        L_pinv[r1 * Nc + r2] = pinv_ij;
                        if (out_V_tech_full) {
                            out_V_tech_full[((size_t)g * (size_t)N + (size_t)orig_r1) * (size_t)N + (size_t)orig_r2] =
                                vif_col * (pinv_ij + mean_level_var);
                        }
                    }
                } else if (out_V_tech_full) {
                    out_V_tech_full[((size_t)g * (size_t)N + (size_t)orig_r1) * (size_t)N + (size_t)orig_r1] = vif_col * v_diag;
                }
                out_eta_obs[(size_t)g * (size_t)N + (size_t)orig_r1] = eta_c[r1];
                out_v_tech_diag[(size_t)g * (size_t)N + (size_t)orig_r1] = vif_col * v_schur_d;
                out_obs_runs[(size_t)g * (size_t)N + (size_t)orig_r1] = 1;
            }
        }
        }
        for (int ki = 0; ki < Kc; ++ki) {
            int ui = best_i[ki];
            double alp_val = alpha_c[ki] + (1.0 - pi_c[ki]) * shift0;
            int comp_sz = 0;
            for (int kl = 0; kl < K; ++kl) if (row_comp[kl] == ui) comp_sz++;
            if (comp_sz < 1) comp_sz = 1;
            for (int kl = 0; kl < K; ++kl) {
                if (row_comp[kl] == ui) {
                    out_alpha_ion[s0 + kl] = alp_val;
                    out_keep_ion[s0 + kl] = comp_sz;
                }
            }
        }
        /* Report effective unique independent precursor count (rounded to >= 1) */
        int k_eff_out = (rho_col_c > 0.0) ? (int)floor(k_indep_c + 0.5) : Kc;
        if (k_eff_out < 1) k_eff_out = 1;
        out_k_eff[g] = k_eff_out;
        if (out_huber_status) out_huber_status[g] = 0;

        if (!grp || Nc < 2) free(schur.d);
        /* Step C: Exact 3-Stratum Unit-Rho Covariance U_xi & Direct-Schur 3-Way Nested ANOVA */
        if (grp != NULL && Nc >= 2) {
            if (out_U_xi != NULL) {
                if (!stride) memset(U_loc, 0, (size_t)Nc * (size_t)Nc * sizeof(double));
                for (int ki = 0; ki < Kc; ++ki) {
                    double s2_i = s2_bar_c[ki];
                    double p_i = pi_c[ki];
                    double Wi = (use_bridge ? lam_alpha : 0.0), WiA = 0.0, WiB = 0.0;
                    for (int ri = 0; ri < Nc; ++ri) {
                        double wij = w[(size_t)ki * (size_t)Nc + (size_t)ri];
                        if (wij > 0.0) {
                            Wi += wij;
                            if (grp[best_r[ri]] > 0.5) WiA += wij; else WiB += wij;
                        }
                    }
                    if (Wi <= 1e-15) continue;
                    for (int arm = 0; arm < 2; ++arm) {
                        double Wia = (arm == 0) ? WiA : WiB;
                        if (Wia <= 1e-15) continue;
                        double frac = Wia / Wi;
                        for (int ri = 0; ri < Nc; ++ri) {
                            double wij = w[(size_t)ki * (size_t)Nc + (size_t)ri];
                            int in_a = (arm == 0) ? (grp[best_r[ri]] > 0.5) : (grp[best_r[ri]] <= 0.5);
                            g_ia[ri] = (wij * p_i) * ((in_a ? 1.0 : 0.0) - frac);
                        }
                        if (stride) {
                            ice_wb_apply(&schur,g_ia,v_ia);
                            double sub=0;
                            if(!use_bridge) for(int i=0;i<Nc;i++) sub+=g_ia[i]/sum_de;
                            double *u=out_U_xi+base+((size_t)K+2+2*ki+arm)*N;
                            for(int i=0;i<Nc;i++) u[best_r[i]]=sqrt(vif_col*s2_i)*(v_ia[i]-sub);
                            continue;
                        }
                        for (int r1 = 0; r1 < Nc; ++r1) {
                            double acc = 0.0;
                            for (int r2 = 0; r2 < Nc; ++r2) acc += L_pinv[r1 * Nc + r2] * g_ia[r2];
                            v_ia[r1] = acc;
                        }
                        for (int r1 = 0; r1 < Nc; ++r1) {
                            double sv1 = s2_i * v_ia[r1];
                            for (int r2 = 0; r2 < Nc; ++r2) {
                                U_loc[r1 * Nc + r2] += sv1 * v_ia[r2];
                            }
                        }
                    }
                }
                if (!stride) for (int r1 = 0; r1 < Nc; ++r1) {
                    int orig_r1 = best_r[r1];
                    for (int r2 = 0; r2 < Nc; ++r2) {
                        int orig_r2 = best_r[r2];
                        out_U_xi[((size_t)g * (size_t)N + (size_t)orig_r1) * (size_t)N + (size_t)orig_r2] =
                            vif_col * U_loc[r1 * Nc + r2];
                    }
                }
            }

            free(schur.d);
            if (!use_bridge && out_ms_pw_raw && out_df_pw && out_ms_pc_raw && out_df_pc && out_c_omega && Kc >= 2 && k_indep_c >= 1.5) {
                int *elig_k = (int *)ice_reserve(&scratch[26],(size_t)Kc * sizeof(int),0);
                int *nA_e = (int *)ice_reserve(&scratch[27],(size_t)Kc * sizeof(int),0);
                int *nB_e = (int *)ice_reserve(&scratch[28],(size_t)Kc * sizeof(int),0);
                double *d_e_arr = (double *)ice_reserve(&scratch[29],(size_t)Kc * sizeof(double),0);
                double *w_e_arr = (double *)ice_reserve(&scratch[30],(size_t)Kc * sizeof(double),0);
                double *h_e_arr = (double *)ice_reserve(&scratch[31],(size_t)Kc * sizeof(double),0);
                if (!elig_k || !nA_e || !nB_e || !d_e_arr || !w_e_arr || !h_e_arr) {
                    alloc_err = 1;
                } else {
                    int Kp = 0;
                    for (int ki = 0; ki < Kc; ++ki) {
                        double p_i = pi_c[ki];
                        int cA = 0, cB = 0;
                        double sA = 0.0, sB = 0.0, hsum = 0.0;
                        for (int ri = 0; ri < Nc; ++ri) {
                            size_t cidx = (size_t)ki * (size_t)Nc + (size_t)ri;
                            double y = Yc[cidx];
                            if (isfinite(y)) {
                                double yd = y - ((1.0 - p_i) * shift0 + p_i * eta_c[ri]);
                                double h_cell = (base_w[cidx] > 0.0) ? (w[cidx] / base_w[cidx]) : 1.0;
                                if (h_cell > 1.0) h_cell = 1.0;
                                if (h_cell < 0.05) h_cell = 0.05;
                                hsum += h_cell;
                                if (grp[best_r[ri]] > 0.5) { cA++; sA += yd; }
                                else { cB++; sB += yd; }
                            }
                        }
                        if (cA >= 2 && cB >= 2) {
                            double hp = hsum / (double)(cA + cB);
                            elig_k[Kp] = ki;
                            nA_e[Kp] = cA;
                            nB_e[Kp] = cB;
                            h_e_arr[Kp] = hp;
                            d_e_arr[Kp] = (sA / (double)cA) - (sB / (double)cB);
                            w_e_arr[Kp] = hp / (s0_c[ki] * (1.0 / (double)cA + 1.0 / (double)cB));
                            Kp++;
                        }
                    }

                    if (Kp >= 2) {
                        int *arm_cols[2] = { arm_cols_flat, arm_cols_flat + Nc };
                        int arm_nc[2] = {0, 0};
                        for (int ri = 0; ri < Nc; ++ri) {
                            int a = (grp[best_r[ri]] > 0.5) ? 0 : 1;
                            arm_cols[a][arm_nc[a]++] = ri;
                        }
                        size_t max_cells = (size_t)Kp * (size_t)Nc;
                        double *res_raw_all = (double *)ice_reserve(&scratch[32],max_cells * sizeof(double),0);
                        double *res_std_all = (double *)ice_reserve(&scratch[33],max_cells * sizeof(double),0);
                        double *res_abs_buf = (double *)ice_reserve(&scratch[34],max_cells * sizeof(double),0);
                        double *row_a = (double *)ice_reserve(&scratch[35],(size_t)Kp * sizeof(double),0);
                        unsigned char *obs_arm = (unsigned char *)ice_reserve(&scratch[36],max_cells,0);
                        if (!res_raw_all || !res_std_all || !res_abs_buf || !row_a || !obs_arm) {
                            alloc_err = 1;
                        } else {
                            size_t n_res_tot = 0;
                            double df_pw_tot = 0.0;
                            double ss_pw_raw_unw = 0.0;
                            double ss_pw_std_unw = 0.0;
                            int arm_failed = 0;

                            for (int a = 0; a < 2; ++a) {
                                int Na = arm_nc[a];
                                if (Na < 2) continue;
                                size_t Ea = 0;
                                int Ka_act = 0, Na_act = 0;
                                memset(col_c, 0, (size_t)Na * sizeof(int));
                                for (int p = 0; p < Kp; ++p) {
                                    int ki = elig_k[p];
                                    int rc = 0;
                                    for (int j = 0; j < Na; ++j) {
                                        int ri = arm_cols[a][j];
                                        unsigned char ok = isfinite(Yc[(size_t)ki * (size_t)Nc + (size_t)ri]) ? 1 : 0;
                                        obs_arm[(size_t)p * (size_t)Na + (size_t)j] = ok;
                                        if (ok) { rc++; col_c[j]++; Ea++; }
                                    }
                                    if (rc > 0) Ka_act++;
                                }
                                for (int j = 0; j < Na; ++j) if (col_c[j] > 0) Na_act++;
                                int C_a = count_bipartite_components(obs_arm, Kp, Na, col_comp);
                                if (C_a < 0) { alloc_err = 1; break; }
                                double df_a = (double)Ea - (double)Ka_act - (double)Na_act + (double)C_a;
                                if (df_a < 1.0) continue;

                                if (stride && (width==ICE_SCHUR_ONLY || width==ICE_CSR) &&
                                    solve_arm_rows(Kp,Na,Nc,arm_cols[a],elig_k,obs_arm,col_c,Yc,col_b)) {
                                    /* col_b already contains the fitted run offsets. */
                                } else if (stride) {
                                    /* Eliminate row effects by alternating projections.
                                       Component offsets cancel from the residuals. */
                                    int converged = 0;
                                    memset(col_b,0,(size_t)Na*sizeof(double));
                                    for (int step=0; step<256; step++) {
                                        memset(b_arm,0,(size_t)Na*sizeof(double));
                                        for(int u=0;u<Kp;u++){
                                            const unsigned char *ok=obs_arm+(size_t)u*Na;
                                            const double *y=Yc+(size_t)elig_k[u]*Nc;
                                            double mean=0;
                                            int cnt=0;
                                            for(int j=0;j<Na;j++) if(ok[j]){
                                                mean+=y[arm_cols[a][j]]-col_b[j];
                                                cnt++;
                                            }
                                            if(!cnt) continue;
                                            mean/=cnt;
                                            for(int j=0;j<Na;j++) if(ok[j])
                                                b_arm[j]+=y[arm_cols[a][j]]-mean;
                                        }
                                        double err=0;
                                        for(int j=0;j<Na;j++) if(col_c[j]){
                                            double t=b_arm[j]/col_c[j];
                                            err=fmax(err,fabs(t-col_b[j]));
                                            col_b[j]=t;
                                        }
                                        if(err<1e-11) { converged=1; break; }
                                    }
                                    if(!converged){arm_failed=1;break;}
                                } else {
                                memset(L_arm, 0, (size_t)Na * (size_t)Na * sizeof(double));
                                memset(b_arm, 0, (size_t)Na * sizeof(double));
                                memset(col_b, 0, (size_t)Na * sizeof(double));

                                for (int p = 0; p < Kp; ++p) {
                                    int ki = elig_k[p];
                                    int cp = 0;
                                    double ysum_p = 0.0;
                                    for (int j = 0; j < Na; ++j) {
                                        if (obs_arm[(size_t)p * (size_t)Na + (size_t)j]) {
                                            ysum_p += Yc[(size_t)ki * (size_t)Nc + (size_t)arm_cols[a][j]];
                                            cp++;
                                        }
                                    }
                                    if (cp <= 0) {
                                        row_a[p] = 0.0;
                                        continue;
                                    }
                                    double ybar_p = ysum_p / (double)cp;
                                    double inv_cp = 1.0 / (double)cp;
                                    for (int j1 = 0; j1 < Na; ++j1) {
                                        if (!obs_arm[(size_t)p * (size_t)Na + (size_t)j1]) continue;
                                        double y_pj1 = Yc[(size_t)ki * (size_t)Nc + (size_t)arm_cols[a][j1]];
                                        b_arm[j1] += y_pj1 - ybar_p;
                                        L_arm[j1 * Na + j1] += 1.0;
                                        for (int j2 = 0; j2 < Na; ++j2) {
                                            if (obs_arm[(size_t)p * (size_t)Na + (size_t)j2]) {
                                                L_arm[j1 * Na + j2] -= inv_cp;
                                            }
                                        }
                                    }
                                }

                                memcpy(A_arm, L_arm, (size_t)Na * (size_t)Na * sizeof(double));
                                for (int j = 0; j < Na; ++j) {
                                    if (col_c[j] == 0 || col_comp[j] < 0) {
                                        A_arm[j * Na + j] = 1.0;
                                        b_arm[j] = 0.0;
                                    }
                                }
                                for (int cid = 0; cid < C_a; ++cid) {
                                    int n_cid = 0;
                                    double tr_cid = 0.0;
                                    for (int j = 0; j < Na; ++j) {
                                        if (col_comp[j] == cid) {
                                            n_cid++;
                                            tr_cid += L_arm[j * Na + j];
                                        }
                                    }
                                    if (n_cid > 0) {
                                        double pw_cid = ((tr_cid > (double)n_cid) ? (tr_cid / (double)n_cid) : 1.0) / (double)n_cid;
                                        for (int j1 = 0; j1 < Na; ++j1) {
                                            if (col_comp[j1] != cid) continue;
                                            for (int j2 = 0; j2 < Na; ++j2) {
                                                if (col_comp[j2] == cid) {
                                                    A_arm[j1 * Na + j2] += pw_cid;
                                                }
                                            }
                                        }
                                    }
                                }

                                if (solve_small_sym(Na, A_arm, b_arm, col_b) != 0) {
                                    arm_failed = 1;
                                    break;
                                }
                                double max_b_norm = 1.0;
                                for (int j = 0; j < Na; ++j) {
                                    if (fabs(b_arm[j]) > max_b_norm) max_b_norm = fabs(b_arm[j]);
                                }
                                double max_ne_err = 0.0;
                                for (int j1 = 0; j1 < Na; ++j1) {
                                    if (col_c[j1] == 0) continue;
                                    double lhs = 0.0;
                                    for (int j2 = 0; j2 < Na; ++j2) lhs += L_arm[j1 * Na + j2] * col_b[j2];
                                    double ne_err = fabs(lhs - b_arm[j1]) / max_b_norm;
                                    if (ne_err > max_ne_err) max_ne_err = ne_err;
                                }
                                if (!(isfinite(max_ne_err) && max_ne_err <= 1e-8)) {
                                    arm_failed = 1;
                                    break;
                                }

                                }
                                for (int p = 0; p < Kp; ++p) {
                                    int ki = elig_k[p];
                                    double sm = 0.0;
                                    int cnt = 0;
                                    for (int j = 0; j < Na; ++j) {
                                        if (obs_arm[(size_t)p * (size_t)Na + (size_t)j]) {
                                            sm += Yc[(size_t)ki * (size_t)Nc + (size_t)arm_cols[a][j]] - col_b[j];
                                            cnt++;
                                        }
                                    }
                                    row_a[p] = (cnt > 0) ? (sm / (double)cnt) : 0.0;
                                }

                                double scale_lev = sqrt((double)Ea / df_a);
                                for (int p = 0; p < Kp; ++p) {
                                    int ki = elig_k[p];
                                    double inv_s0_i = 1.0 / sqrt(s0_c[ki]);
                                    for (int j = 0; j < Na; ++j) {
                                        if (obs_arm[(size_t)p * (size_t)Na + (size_t)j]) {
                                            int ri = arm_cols[a][j];
                                            size_t cidx = (size_t)ki * (size_t)Nc + (size_t)ri;
                                            double inv_sd_cell = 1.0 / sqrt(sig_c[cidx]);
                                            double r = Yc[cidx] - row_a[p] - col_b[j];
                                            ss_pw_raw_unw += (r * inv_s0_i) * (r * inv_s0_i);
                                            ss_pw_std_unw += (r * inv_sd_cell) * (r * inv_sd_cell);
                                            double r_lev = r * scale_lev;
                                            res_raw_all[n_res_tot] = r_lev * inv_s0_i;
                                            res_std_all[n_res_tot] = r_lev * inv_sd_cell;
                                            res_abs_buf[n_res_tot] = fabs(res_raw_all[n_res_tot]);
                                            n_res_tot++;
                                        }
                                    }
                                }
                                df_pw_tot += df_a;
                            }

                            if (!alloc_err && !arm_failed && df_pw_tot >= 1.0 && n_res_tot >= 2) {
                                double ms_pw_val = ss_pw_raw_unw / df_pw_tot;
                                double phi_pw_val = ss_pw_std_unw / df_pw_tot;
                                if (n_res_tot >= 8) {
                                    double mad_w = 1.4826 * (n_res_tot > 256 && n_res_tot <= INT_MAX ?
                                        consensus_median(res_abs_buf, (int)n_res_tot) : median_buf_size(res_abs_buf, n_res_tot));
                                    if (mad_w > 1e-12) {
                                        double cap_w = 3.0 * mad_w;
                                        double sum_w2 = 0.0;
                                        for (size_t m = 0; m < n_res_tot; ++m) {
                                            double v = res_raw_all[m];
                                            if (v > cap_w) v = cap_w;
                                            else if (v < -cap_w) v = -cap_w;
                                            sum_w2 += v * v;
                                        }
                                        ms_pw_val = (sum_w2 / (double)n_res_tot) / 0.9912;
                                    }
                                    for (size_t m = 0; m < n_res_tot; ++m) res_abs_buf[m] = fabs(res_std_all[m]);
                                    double mad_s = 1.4826 * (n_res_tot > 256 && n_res_tot <= INT_MAX ?
                                        consensus_median(res_abs_buf, (int)n_res_tot) : median_buf_size(res_abs_buf, n_res_tot));
                                    if (mad_s > 1e-12) {
                                        double cap_s = 3.0 * mad_s;
                                        double sum_s2 = 0.0;
                                        for (size_t m = 0; m < n_res_tot; ++m) {
                                            double v = res_std_all[m];
                                            if (v > cap_s) v = cap_s;
                                            else if (v < -cap_s) v = -cap_s;
                                            sum_s2 += v * v;
                                        }
                                        phi_pw_val = (sum_s2 / (double)n_res_tot) / 0.9912;
                                    }
                                }

                                double sw = 0.0, swd = 0.0;
                                for (int p = 0; p < Kp; ++p) {
                                    sw += w_e_arr[p];
                                    swd += w_e_arr[p] * d_e_arr[p];
                                }
                                double d_bar = swd / sw;
                                double df_pc_val = (double)(Kp - 1);
                                double df_eff_h = 0.0, c_lam_num = 0.0;
                                for (int p = 0; p < Kp; ++p) {
                                    double one_minus_lev = 1.0 - w_e_arr[p] / sw;
                                    double inv_ap = 1.0 / (1.0 / (double)nA_e[p] + 1.0 / (double)nB_e[p]);
                                    df_eff_h += h_e_arr[p] * one_minus_lev;
                                    c_lam_num += h_e_arr[p] * inv_ap * one_minus_lev;
                                }
                                if (df_eff_h < 0.25) df_eff_h = 0.25;
                                double c_lam = (2.0 * c_lam_num) / df_eff_h;

                                double *u_pc = (double *)ice_reserve(&scratch[37],(size_t)Kp * sizeof(double),0);
                                double *u_abs = (double *)ice_reserve(&scratch[38],(size_t)Kp * sizeof(double),0);
                                if (!u_pc || !u_abs) {
                                    alloc_err = 1;
                                } else {
                                    double lev_pc = sqrt((double)Kp / df_eff_h);
                                    double ss_pc = 0.0;
                                    for (int p = 0; p < Kp; ++p) {
                                        double u = sqrt(w_e_arr[p]) * (d_e_arr[p] - d_bar) * lev_pc;
                                        u_pc[p] = u;
                                        u_abs[p] = fabs(u);
                                        ss_pc += u * u;
                                    }
                                    double ms_pc_std_val = ss_pc / (double)Kp;
                                    if (Kp >= 6) {
                                        double mad_pc = 1.4826 * median_buf_size(u_abs, (size_t)Kp);
                                        if (mad_pc > 1e-12) {
                                            double cap_pc = 3.0 * mad_pc;
                                            double sum_pc2 = 0.0;
                                            for (int p = 0; p < Kp; ++p) {
                                                double v = u_pc[p];
                                                if (v > cap_pc) v = cap_pc;
                                                else if (v < -cap_pc) v = -cap_pc;
                                                sum_pc2 += v * v;
                                            }
                                            ms_pc_std_val = (sum_pc2 / (double)Kp) / 0.9912;
                                        }
                                    }
                                    out_ms_pw_raw[g] = ms_pw_val;
                                    out_df_pw[g] = df_pw_tot;
                                    out_ms_pc_raw[g] = ms_pc_std_val;
                                    out_df_pc[g] = df_pc_val;
                                    out_c_omega[g] = c_lam;
                                    if (out_phi_pw) out_phi_pw[g] = phi_pw_val;
                                }
                            }
                        }
                    }
                }
            }
        }

    }
    for(size_t z=0;z<sizeof scratch/sizeof *scratch;z++) free(scratch[z].ptr);
    }
    return alloc_err ? -2 : 0;
}

int huber_schur_v6_c(
    const double *Y_ion,            /* M x N */
    const double *sigma2_cell,      /* M x N */
    const double *s0_prior_ion,     /* M (may be NULL -> row mean of sigma2_cell) */
    const double *pi_ion,           /* M (may be NULL -> 1.0) */
    const int *prot_starts,         /* G */
    const int *prot_ends,           /* G */
    const double *grp,              /* N in {0.0, 1.0} (may be NULL if 3-stratum not requested) */
    int M,
    int G,
    int N,
    double huber_k,
    double t_df_polish,             /* <= 0.0 disables Student-t polish; > 0.0 runs 3-step redescending t_nu polish */
    double bridge_sigma_alpha_sq,   /* <= 0.0 disables tie bridging; > 0.0 bridges best_ambiguous ties */
    double *out_eta_obs,            /* G x N */
    double *out_v_tech_diag,        /* G x N */
    double *out_V_tech_full,        /* G x N x N (may be NULL) */
    int *out_obs_runs,              /* G x N */
    double *out_alpha_ion,          /* M */
    int *out_keep_ion,              /* M (0 if rejected; comp_size >= 1 if retained, so 1/keep_ion sums to 1 per unique component) */
    int *out_k_eff,                 /* G */
    double *out_phi_int,            /* G (may be NULL) */
    double *out_df_int,             /* G (may be NULL) */
    double *out_U_xi,               /* G x N x N (may be NULL) */
    double *out_ms_pw_raw,          /* G (may be NULL) */
    double *out_df_pw,              /* G (may be NULL) */
    double *out_ms_pc_raw,          /* G (may be NULL) */
    double *out_df_pc,              /* G (may be NULL) */
    double *out_c_omega,            /* G (may be NULL) */
    double *out_phi_pw,             /* G (may be NULL) */
    int *out_huber_status,          /* G (may be NULL) */
    double *out_huber_score_err,    /* G (may be NULL) */
    int *out_is_bridged             /* G (may be NULL) */
) {
    return huber_schur_v6_c_packed(0,
        Y_ion, sigma2_cell, s0_prior_ion, pi_ion, prot_starts, prot_ends,
        grp, M, G, N, huber_k, t_df_polish,
        bridge_sigma_alpha_sq, out_eta_obs, out_v_tech_diag, out_V_tech_full, out_obs_runs, out_alpha_ion,
        out_keep_ion, out_k_eff, out_phi_int, out_df_int, out_U_xi, out_ms_pw_raw,
        out_df_pw, out_ms_pc_raw, out_df_pc, out_c_omega, out_phi_pw, out_huber_status,
        out_huber_score_err, out_is_bridged);
}


int huber_schur_v5_c(
    const double *Y_ion,
    const double *sigma2_cell,
    const double *s0_prior_ion,
    const double *pi_ion,
    const int *prot_starts,
    const int *prot_ends,
    const double *grp,
    int M,
    int G,
    int N,
    double huber_k,
    double t_df_polish,
    double bridge_sigma_alpha_sq,
    double *out_eta_obs,
    double *out_v_tech_diag,
    double *out_V_tech_full,
    int *out_obs_runs,
    double *out_alpha_ion,
    int *out_keep_ion,
    int *out_k_eff,
    double *out_phi_int,
    double *out_df_int,
    double *out_U_xi,
    double *out_ms_pw_raw,
    double *out_df_pw,
    double *out_ms_pc_raw,
    double *out_df_pc,
    double *out_c_omega,
    double *out_phi_pw,
    int *out_huber_status,
    double *out_huber_score_err,
    int *out_is_bridged
) {
    return huber_schur_v6_c(
        Y_ion, sigma2_cell, s0_prior_ion, pi_ion, prot_starts, prot_ends, grp,
        M, G, N, huber_k, t_df_polish, bridge_sigma_alpha_sq,
        out_eta_obs, out_v_tech_diag, out_V_tech_full,
        out_obs_runs, out_alpha_ion, out_keep_ion, out_k_eff,
        out_phi_int, out_df_int, out_U_xi, out_ms_pw_raw, out_df_pw,
        out_ms_pc_raw, out_df_pc, out_c_omega, out_phi_pw,
        out_huber_status, out_huber_score_err, out_is_bridged
    );
}

int huber_schur_v4_c(
    const double *Y_ion,
    const double *sigma2_cell,
    const double *s0_prior_ion,
    const double *pi_ion,
    const int *prot_starts,
    const int *prot_ends,
    const double *grp,
    int M,
    int G,
    int N,
    double huber_k,
    double bridge_sigma_alpha_sq,
    double *out_eta_obs,
    double *out_v_tech_diag,
    double *out_V_tech_full,
    int *out_obs_runs,
    double *out_alpha_ion,
    int *out_keep_ion,
    int *out_k_eff,
    double *out_phi_int,
    double *out_df_int,
    double *out_U_xi,
    double *out_ms_pw_raw,
    double *out_df_pw,
    double *out_ms_pc_raw,
    double *out_df_pc,
    double *out_c_omega,
    double *out_phi_pw,
    int *out_huber_status,
    double *out_huber_score_err,
    int *out_is_bridged
) {
    return huber_schur_v5_c(
        Y_ion, sigma2_cell, s0_prior_ion, pi_ion, prot_starts, prot_ends, grp,
        M, G, N, huber_k, 0.0, bridge_sigma_alpha_sq,
        out_eta_obs, out_v_tech_diag, out_V_tech_full,
        out_obs_runs, out_alpha_ion, out_keep_ion, out_k_eff,
        out_phi_int, out_df_int, out_U_xi, out_ms_pw_raw, out_df_pw,
        out_ms_pc_raw, out_df_pc, out_c_omega, out_phi_pw,
        out_huber_status, out_huber_score_err, out_is_bridged
    );
}

int huber_schur_unified_c(
    const double *Y_ion,
    const double *sigma2_cell,
    const double *s0_prior_ion,
    const double *pi_ion,
    const int *prot_starts,
    const int *prot_ends,
    const double *grp,
    int M,
    int G,
    int N,
    double huber_k,
    double *out_eta_obs,
    double *out_v_tech_diag,
    double *out_V_tech_full,
    int *out_obs_runs,
    double *out_alpha_ion,
    int *out_keep_ion,
    int *out_k_eff,
    double *out_phi_int,
    double *out_df_int,
    double *out_U_xi,
    double *out_ms_pw_raw,
    double *out_df_pw,
    double *out_ms_pc_raw,
    double *out_df_pc,
    double *out_c_omega,
    double *out_phi_pw,
    int *out_huber_status,
    double *out_huber_score_err
) {
    return huber_schur_v4_c(
        Y_ion, sigma2_cell, s0_prior_ion, pi_ion, prot_starts, prot_ends, grp,
        M, G, N, huber_k, 0.0, out_eta_obs, out_v_tech_diag, out_V_tech_full,
        out_obs_runs, out_alpha_ion, out_keep_ion, out_k_eff,
        out_phi_int, out_df_int, out_U_xi, out_ms_pw_raw, out_df_pw,
        out_ms_pc_raw, out_df_pc, out_c_omega, out_phi_pw,
        out_huber_status, out_huber_score_err, NULL
    );
}

int huber_schur_full_c(
    const double *Y_ion,
    const double *sigma2_cell,
    const double *pi_ion,
    const int *prot_starts,
    const int *prot_ends,
    int M,
    int G,
    int N,
    double huber_k,
    double *out_eta_obs,
    double *out_v_tech_diag,
    double *out_V_tech_full,
    int *out_obs_runs,
    double *out_alpha_ion,
    int *out_keep_ion,
    int *out_k_eff,
    double *out_phi_int,
    double *out_df_int
) {
    return huber_schur_v4_c(
        Y_ion, sigma2_cell, NULL, pi_ion, prot_starts, prot_ends, NULL,
        M, G, N, huber_k, 0.0, out_eta_obs, out_v_tech_diag, out_V_tech_full,
        out_obs_runs, out_alpha_ion, out_keep_ion, out_k_eff,
        out_phi_int, out_df_int, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
        NULL, NULL, NULL
    );
}

/* Probit survival and density together. Expand the density around the
   nearest grid point using phi' = -x phi, then integrate the polynomial
   for the survival function. For |h| <= 1/64 the degree-8 density
   remainder is below 3e-20 (Fourier bound on sup |phi^(9)|).
   Outside the grid use the ordinary tail routines. */
typedef struct { double s, d[9]; } ice_normal_piece;
typedef struct {
    ice_normal_piece grid[385];
    double weight[16];
    int normal_rule;
} ice_quad;

static void ice_normal_init(ice_quad *a) {
    for (int i=0; i<=384; ++i) {
        double x=(i-192)/32.;
        ice_normal_piece *b=a->grid+i;
        b->s=norm_cdf(-x);
        b->d[0]=norm_pdf(x);
        b->d[1]=-x*b->d[0];
        for (int j=2; j<=8; ++j)
            b->d[j]=(-x*b->d[j-1]-b->d[j-2])/j;
    }
}

static inline double ice_survival(const ice_quad *a, double z, double *pdf) {
    if (!(fabs(z)<=6.)) {
        *pdf=norm_pdf(z);
        return norm_cdf(-z);
    }
    int i=(int)(z*32.+192.5);
    const ice_normal_piece *b=a->grid+i;
    const double *d=b->d;
    double h=z-(i-192)/32.;
    double f=d[8], t=d[8]*(1./9);
    for (int j=7; j>=0; --j) {
        f=d[j]+h*f;
        t=d[j]*(1./(j+1))+h*t;
    }
    *pdf=f;
    return b->s-h*t;
}

/* Only identify the standard normal rule. Arbitrary user quadrature
   is evaluated as supplied. */
static int ice_standard16(const double *z, const double *lw) {
    const double x[8]={0x1.8c0af8ced8268p-2,0x1.29f0b43504447p+0,
        0x1.f3b4fbe349534p+0,0x1.614fb5b04289bp+1,0x1.cce96d4a6c431p+1,
        0x1.1f8c9465ada5bp+2,0x1.5e38f22ad8822p+2,0x1.a8604ef376e7bp+2};
    const double w[8]={-0x1.3ff16cd3e1c3fp+0,-0x1.d7d03856ea00fp+0,
        -0x1.8699c2ab52af1p+1,-0x1.3b29b3d214502p+2,-0x1.e3371974447a8p+2,
        -0x1.62ce132ca5efcp+3,-0x1.fb26ac11083bbp+3,-0x1.69f3126aa5309p+4};
    for (int i=0;i<8;++i)
        if (z[8+i]!=x[i] || z[7-i]!=-x[i] || lw[8+i]!=w[i] || lw[7-i]!=w[i]) return 0;
    return 1;
}

/* No soft evidence. At each node accumulate
   (product, first derivative, second derivative) by the product rule.
   The common denominator cancels before taking log derivatives. */
static int ice_product16(const ice_quad *a, double c, double vp,
        const double *alpha, const int *use, int m,
        const double *ta, const double *tb, double pi0, const double *nodes,
        double *ll, double *gc, double *hc, double rho) {
    double sd=sqrt(vp), sum=0., first=0., second=0.;
    /* A single probit integrated against a normal has variance
       inflation 1 + b^2 vp. Restrict the analytic shortcut to
       |tb|*sd <= 0.45 so it agrees with 16-node GH to < 1e-17
       and remains strictly consistent with generic quadrature. */
    if (m==1 && a->normal_rule && fabs(tb[use[0]])*sd <= 0.45) {
        int u=use[0];
        double scale=sqrt(1.+tb[u]*tb[u]*vp);
        double z=(ta[u]+tb[u]*(alpha[u]+c))/scale, pdf;
        double prob=pi0+(1.-pi0)*ice_survival(a,z,&pdf);
        double ratio=(1.-pi0)*pdf/prob, b=tb[u]/scale;
        *ll=log(prob);
        *gc=-b*ratio;
        *hc=b*b*ratio*(ratio-z);
        return 1;
    }
    double power=1./(1+(m-1)*rho);
    for (int q=0; q<16; ++q) {
        double x=c+sd*nodes[q], v=1., g=0., h=0.;
        for (int i=0; i<m; ++i) {
            int u=use[i];
            double z=ta[u]+tb[u]*(alpha[u]+x), pdf;
            double prob=pi0+(1.-pi0)*ice_survival(a,z,&pdf);
            double slope=-(1.-pi0)*pdf*tb[u];
            h=h*prob + slope*(2.*g-v*z*tb[u]);
            g=g*prob+v*slope;
            v*=prob;
        }
        /* Differentiate the frailty power before integrating. */
        if(power!=1){
            if(!(v>1e-50)) return 0;
            double u=pow(v,power),d=power*(u/v);
            h=d*(h+(power-1)*g*(g/v));
            g*=d; v=u;
        }
        sum+=a->weight[q]*v;
        first+=a->weight[q]*g;
        second+=a->weight[q]*h;
    }
    if (!(sum>1e-50 && isfinite(sum))) return 0;
    *ll=log(sum);
    *gc=first/sum;
    *hc=(*gc)*(*gc)-second/sum;
    return 1;
}

/*
 * Helper: Evaluate Term 2 on canonically pooled unique rows 0..Ku-1 for a single run s,
 * incorporating effective missingness frailty w_frail = 1 / (1 + (n_miss - 1)*rho_eff).
 */
static void eval_term2_pooled_c(
    const ice_quad *quad, double partial,
    double c_s,
    double v_post_s,
    int has_hard_obs_run,
    const double *Y_p,                  /* Ku x N */
    const double *Q_p,                  /* Ku x N (or NULL) */
    const double *alpha_p,              /* Ku */
    const double *pi_p,                 /* Ku (or NULL) */
    const double *sig2_p,               /* Ku x N */
    int Ku, int s, int N,
    double rho_eff,
    double dpc_a, double dpc_b, double pi0_s,
    double decoy_mu_s, double decoy_var_s,
    const double *gh_z, const double *gh_log_w, int Q,
    int exact_hess,
    double *out_ll2, double *out_gc, double *out_hc
) {
    double ta_cache[16], tb_cache[16], pi_cache[16];
    int use[16], used=0;
    int n_soft_ions = 0;
    int n_miss_ions = 0;
    for (int u = 0; u < Ku; ++u) {
        size_t idx = (size_t)u * (size_t)N + (size_t)s;
        double y = Y_p[idx];
        double q_pep = (Q_p != NULL) ? Q_p[idx] : 0.0;
        if (isfinite(y) && q_pep > 0.0) {
            n_soft_ions++;
        } else if (!has_hard_obs_run || !isfinite(y)) {
            n_miss_ions++;
        } else continue;
        if(Ku<=16) {
            double s2=sig2_p[idx];
            if(!(isfinite(s2) && s2>1e-12)) s2=1e-4;
            double den=sqrt(1.0+dpc_b*dpc_b*s2);
            ta_cache[u]=dpc_a/den;
            tb_cache[u]=dpc_b/den;
            double pi=pi_p && isfinite(pi_p[u]) ? pi_p[u] : 1.;
            pi_cache[u]=pi<.2 ? .2 : pi>1. ? 1. : pi;
            use[used++]=u;
        }
    }
    if (n_soft_ions + n_miss_ions == 0) {
        *out_ll2 = 0.0;
        *out_gc = 0.0;
        *out_hc = 0.0;
        return;
    }

    const double w_frail = (n_miss_ions >= 2 && rho_eff > 0.0)
                           ? (1.0 / (1.0 + ((double)(n_miss_ions - 1)) * rho_eff))
                           : 1.0;

    double vp_safe = (isfinite(v_post_s) && v_post_s > 1e-12) ? v_post_s : 1e-12;
    if (quad && exact_hess && w_frail == 1. && Ku <= 8 && pi0_s >= .001 && pi0_s <= 1. &&
        ice_product16(quad, c_s, vp_safe, alpha_p, use, used, ta_cache, tb_cache,
                      pi0_s, gh_z, out_ll2, out_gc, out_hc,0)) {
        (void)partial;
        return;
    }
    double sd_post = sqrt(vp_safe);
    double log_t[MAX_GH_Q], d1[MAX_GH_Q], d2[MAX_GH_Q];
    double max_lt = -1e300;
    int q_use = (Q <= MAX_GH_Q) ? Q : MAX_GH_Q;
    const double inv_decoy_var = 1.0 / decoy_var_s;
    const double log_decoy_norm = -0.5 * log(6.2831853071795864769 * decoy_var_s);

    for (int q = 0; q < q_use; ++q) {
        double uq = c_s + sd_post * gh_z[q];
        double gq = 0.0, d1q = 0.0, d2q = 0.0;
        double gq_m = 0.0, d1q_m = 0.0, d2q_m = 0.0;

        for (int i = 0; i < (Ku<=16 ? used : Ku); ++i) {
            int u=Ku<=16 ? use[i] : i;
            size_t idx = (size_t)u * N + s;
            double y=Y_p[idx], q_pep=Q_p ? Q_p[idx] : 0.;
            double sig2=sig2_p[idx], p_i, ta, tb;
            if (!(isfinite(sig2) && sig2 > 1e-12)) sig2 = 1e-4;
            if(Ku<=16) {
                ta=ta_cache[u]; tb=tb_cache[u]; p_i=pi_cache[u];
            } else {
                double den=sqrt(1.0+dpc_b*dpc_b*sig2);
                ta=dpc_a/den; tb=dpc_b/den;
                p_i=pi_p && isfinite(pi_p[u]) ? pi_p[u] : 1.;
                if(p_i<.2) p_i=.2;
                if(p_i>1.) p_i=1.;
            }
            double mu_ion = alpha_p[u] + p_i * uq;

            if (isfinite(y) && q_pep > 0.0) {
                if (q_pep > 0.999) q_pep = 0.999;
                double diff_s = y - mu_ion;
                double lp_sig = log(1.0 - q_pep) - 0.5 * (diff_s * diff_s / sig2 + log(6.2831853071795864769 * sig2));
                double z = ta + tb * mu_ion;
                double p_miss = 0.0, log_pm = 0.0, s1_dec = 0.0, s2_dec = 0.0;
                eval_pmiss_and_log(z, pi0_s, &p_miss, &log_pm);
                if (p_miss > 1e-300) {
                    double r = (1.0 - pi0_s) * norm_pdf(z) / p_miss;
                    double tb_p = tb * p_i;
                    s1_dec = -tb_p * r;
                    s2_dec = -tb_p * tb_p * r * (r - z);
                }
                double diff_d = y - decoy_mu_s;
                double lp_dec = log(q_pep) + log_pm + log_decoy_norm - 0.5 * diff_d * diff_d * inv_decoy_var;
                double m_lp = (lp_sig > lp_dec) ? lp_sig : lp_dec;
                double es = exp(lp_sig - m_lp);
                double ed = exp(lp_dec - m_lp);
                double l_mix = m_lp + log(es + ed);
                double gam = es / (es + ed);
                double s1_sig = (p_i / sig2) * diff_s;
                double s2_sig = -(p_i * p_i) / sig2;
                double ds1 = s1_sig - s1_dec;
                gq += l_mix;
                d1q += gam * s1_sig + (1.0 - gam) * s1_dec;
                d2q += gam * s2_sig + (1.0 - gam) * s2_dec + gam * (1.0 - gam) * ds1 * ds1;
            } else if (!has_hard_obs_run || !isfinite(y)) {
                double z = ta + tb * mu_ion;
                double p_miss = 0.0, log_pm = 0.0;
                eval_pmiss_and_log(z, pi0_s, &p_miss, &log_pm);
                gq_m += log_pm;
                if (p_miss > 1e-300) {
                    double r = (1.0 - pi0_s) * norm_pdf(z) / p_miss;
                    double tb_p = tb * p_i;
                    d1q_m -= tb_p * r;
                    d2q_m -= tb_p * tb_p * r * (r - z);
                }
            }
        }
        gq += w_frail * gq_m;
        d1q += w_frail * d1q_m;
        d2q += w_frail * d2q_m;

        double lt = gh_log_w[q] + gq;
        log_t[q] = lt;
        d1[q] = d1q;
        d2[q] = d2q;
        if (lt > max_lt) max_lt = lt;
    }

    double Z = 0.0;
    for (int q = 0; q < q_use; ++q) Z += (log_t[q]=exp(log_t[q] - max_lt));
    if (Z < 1e-300) Z = 1e-300;
    *out_ll2 = max_lt + log(Z);

    double mean_d1 = 0.0, mean_d2_d1sq = 0.0;
    for (int q = 0; q < q_use; ++q) {
        double om = log_t[q] / Z;
        mean_d1 += om * d1[q];
        mean_d2_d1sq += om * (d2[q] + d1[q] * d1[q]);
    }
    *out_gc = mean_d1;
    double h_c = -mean_d2_d1sq + mean_d1 * mean_d1;
    if (!exact_hess) {
        double h_cap = 1.0 / vp_safe;
        if (h_c < 0.0) h_c = 0.0;
        if (h_c > h_cap) h_c = h_cap;
    }
    *out_hc = h_c;
}

static double eval_protein_obj_grad_hess_pooled_c(
    int p,
    const double *b_vec,
    const double *X_des,
    int has_ridge,
    double ridge_prec,
    int n_obs,
    const int *obs_idx,
    const int *pos_in_obs,
    const int *active,
    const double *eta_obs_g,
    const double *Sigma_inv,
    double const_term1,
    double tau_sq,
    const double *J_c,
    const double *v_post_obs,
    const double *Y_p,
    const double *Q_p,
    const double *alpha_p,
    const double *pi_p,
    const double *sig2_p,
    int Ku,
    int N,
    int use_ascertainment,
    double rho_eff,
    const double *dpc_alpha,
    const double *dpc_beta,
    const double *dpc_pi0,
    const double *decoy_mu,
    const double *decoy_var,
    const double *gh_z,
    const double *gh_log_w,
    int Q,
    int exact_hess,
    double *out_g,
    double *out_H
) {
    double grad_st[MAX_N], *grad_work = grad_st;
    double mu_st[MAX_N], diff_o_st[MAX_N], Sinv_d_st[MAX_N], gs_st[MAX_N], ps_st[MAX_N];
    double *ws_heap = NULL;
    double *mu = mu_st, *diff_o = diff_o_st, *Sinv_d = Sinv_d_st, *gs_arr = gs_st, *ps_arr = ps_st;
    if (out_g) memset(out_g, 0, (size_t)p * sizeof(double));
    if (out_H) memset(out_H, 0, (size_t)p * (size_t)p * sizeof(double));
    if (N > MAX_N) {
        ws_heap = (double *)malloc(6u * (size_t)N * sizeof(double));
        if (!ws_heap) return NAN;
        mu = ws_heap;
        diff_o = mu + N;
        Sinv_d = diff_o + N;
        gs_arr = Sinv_d + N;
        ps_arr = gs_arr + N;
        grad_work = ps_arr + N;
    }
    for (int s = 0; s < N; ++s) {
        double ms = 0.0;
        for (int j = 0; j < p; ++j) ms += X_des[(size_t)s * p + j] * b_vec[j];
        mu[s] = ms;
    }
    for (int a = 0; a < n_obs; ++a) diff_o[a] = eta_obs_g[obs_idx[a]] - mu[obs_idx[a]];
    double quad1 = 0.0;
    for (int a = 0; a < n_obs; ++a) {
        double acc = 0.0;
        for (int bb = 0; bb < n_obs; ++bb) acc += Sigma_inv[(size_t)a * n_obs + bb] * diff_o[bb];
        Sinv_d[a] = acc;
        quad1 += diff_o[a] * acc;
    }
    double ll_tot = const_term1 - 0.5 * quad1;
    if (out_g) memset(out_g, 0, (size_t)p * sizeof(double));
    if (out_H) memset(out_H, 0, (size_t)p * (size_t)p * sizeof(double));

    if (out_g || out_H) {
        for (int a = 0; a < n_obs; ++a) {
            int sa = obs_idx[a];
            if (out_g) {
                for (int j = 0; j < p; ++j) out_g[j] += X_des[(size_t)sa * p + j] * Sinv_d[a];
            }
            if (out_H) {
                for (int bb = 0; bb < n_obs; ++bb) {
                    int sb = obs_idx[bb];
                    double w_ab = Sigma_inv[(size_t)a * n_obs + bb];
                    if (fabs(w_ab) > 0.0) {
                        for (int j = 0; j < p; ++j) {
                            double xaj = X_des[(size_t)sa * p + j] * w_ab;
                            for (int k = 0; k < p; ++k) out_H[(size_t)j * p + k] += xaj * X_des[(size_t)sb * p + k];
                        }
                    }
                }
            }
        }
    }

    for (int s = 0; s < N; ++s) {
        if (!active[s]) continue;
        int pos_o = pos_in_obs[s];
        int ho = (pos_o >= 0);
        double c_s = ho ? (mu[s] + tau_sq * Sinv_d[pos_o]) : mu[s];
        double vp_s = ho ? v_post_obs[pos_o] : tau_sq;
        double dm_s = (decoy_mu != NULL) ? decoy_mu[s] : 0.0;
        double dv_s = (decoy_var != NULL) ? decoy_var[s] : 1.0;

        double ll2, gc, hc;
        eval_term2_pooled_c(NULL, 0., c_s, vp_s, ho, Y_p, Q_p, alpha_p, pi_p, sig2_p, Ku, s, N,
                            rho_eff, dpc_alpha[s], dpc_beta[s], dpc_pi0[s], dm_s, dv_s,
                            gh_z, gh_log_w, Q, exact_hess, &ll2, &gc, &hc);
        ll_tot += ll2;
        if ((out_g || out_H) && (gc != 0.0 || hc != 0.0)) {
            double *dc_db = grad_work;
            if (ho) {
                for (int j = 0; j < p; ++j) {
                    double acc = 0.0;
                    for (int bb = 0; bb < n_obs; ++bb) acc += J_c[(size_t)pos_o * n_obs + bb] * X_des[obs_idx[bb] * p + j];
                    dc_db[j] = acc;
                }
            } else {
                for (int j = 0; j < p; ++j) dc_db[j] = X_des[(size_t)s * p + j];
            }
            if (out_g) {
                for (int j = 0; j < p; ++j) out_g[j] += gc * dc_db[j];
            }
            if (out_H) {
                for (int j = 0; j < p; ++j)
                    for (int k = 0; k < p; ++k)
                        out_H[(size_t)j * p + k] += hc * dc_db[j] * dc_db[k];
            }
        }
    }

    if (use_ascertainment && Ku > 0) {
        const double LOG_P00_CAP = -1e-12;
        const double w_frail_asc = (Ku >= 2 && rho_eff > 0.0)
                                   ? (1.0 / (1.0 + ((double)(Ku - 1)) * rho_eff))
                                   : 1.0;
        for (int u = 0; u < Ku; ++u) {
            double p_i = (pi_p != NULL && isfinite(pi_p[u])) ? pi_p[u] : 1.0;
            if (p_i < 0.20) p_i = 0.20;
            if (p_i > 1.00) p_i = 1.00;
            double log_p00 = 0.0;
            for (int s = 0; s < N; ++s) {
                gs_arr[s] = 0.0;
                ps_arr[s] = 0.0;
                if (!active[s]) continue;
                double sig2 = sig2_p[(size_t)u * (size_t)N + (size_t)s];
                if (!(isfinite(sig2) && sig2 > 1e-12)) sig2 = 1e-4;
                double v_m = sig2 + p_i * p_i * tau_sq;
                double denom = sqrt(1.0 + dpc_beta[s] * dpc_beta[s] * v_m);
                double tb = dpc_beta[s] / denom;
                double ta = dpc_alpha[s] / denom;
                double z = ta + tb * (alpha_p[u] + p_i * mu[s]);
                double pm = 0.0, log_pm = 0.0;
                eval_pmiss_and_log(z, dpc_pi0[s], &pm, &log_pm);
                log_p00 += log_pm;
                if (pm > 1e-300 && (out_g || out_H)) {
                    double r = (1.0 - dpc_pi0[s]) * norm_pdf(z) / pm;
                    double tbp = tb * p_i;
                    gs_arr[s] = -tbp * r;
                    ps_arr[s] = -tbp * tbp * r * (r - z);
                }
            }
            if (log_p00 >= LOG_P00_CAP) {
                ll_tot -= w_frail_asc * log(-expm1(LOG_P00_CAP));
            } else if (log_p00 > -700.0) {
                double one_minus_p00 = -expm1(log_p00);
                double p00 = exp(log_p00);
                ll_tot -= w_frail_asc * log(one_minus_p00);
                if (out_g || out_H) {
                    double eta_a = p00 / one_minus_p00;
                    double *g_beta = grad_work;
                    memset(g_beta, 0, (size_t)p * sizeof(double));
                    for (int s = 0; s < N; ++s) {
                        if (!active[s]) continue;
                        if (gs_arr[s] != 0.0) {
                            for (int j = 0; j < p; ++j) {
                                g_beta[j] += gs_arr[s] * X_des[(size_t)s * p + j];
                            }
                        }
                        if (out_H) {
                            double h_asc_d = -w_frail_asc * eta_a * ps_arr[s];
                            if (exact_hess || h_asc_d > 0.0) {
                                for (int j = 0; j < p; ++j)
                                    for (int k = 0; k < p; ++k)
                                        out_H[(size_t)j * p + k] += h_asc_d * X_des[(size_t)s * p + j] * X_des[(size_t)s * p + k];
                            }
                        }
                    }
                    if (out_g) {
                        for (int j = 0; j < p; ++j) out_g[j] += w_frail_asc * eta_a * g_beta[j];
                    }
                    if (out_H && exact_hess) {
                        double c_gg = w_frail_asc * eta_a * (1.0 + eta_a);
                        for (int j = 0; j < p; ++j)
                            for (int k = 0; k < p; ++k)
                                out_H[(size_t)j * p + k] -= c_gg * g_beta[j] * g_beta[k];
                    }
                }
            }
        }
    }

    if (has_ridge) {
        double dv = b_vec[p - 1];
        ll_tot -= 0.5 * ridge_prec * dv * dv;
        if (out_g) out_g[p - 1] -= ridge_prec * dv;
        if (out_H) out_H[(p - 1) * p + (p - 1)] += ridge_prec;
    }
    free(ws_heap);
    return ll_tot;
}

int ice_eval_single_obj_grad_hess_v5_c(
    int p,
    const double *b_vec,
    const double *X_des,
    int has_ridge,
    double ridge_prec,
    int N,
    const double *eta_obs_g,
    const int *obs_runs_g,
    const double *V_tech_g,
    double tau_sq,
    double gamma_scale,
    const double *Y_ion_g,
    const double *Q_sub_g,
    const double *alpha_ion_g,
    const double *pi_ion_g,
    const double *sigma2_cell_g,
    const int *keep_ion_g,
    int K,
    int use_ascertainment,
    double rho_miss,
    const double *dpc_alpha,
    const double *dpc_beta,
    const double *dpc_pi0,
    const double *decoy_mu,
    const double *decoy_var,
    const double *gh_z,
    const double *gh_log_w,
    int Q,
    int exact_hess,
    double *out_ll,
    double *out_g,
    double *out_H
) {
    if (!b_vec || !X_des || !eta_obs_g || !obs_runs_g || !V_tech_g || !Y_ion_g ||
        !alpha_ion_g || !sigma2_cell_g || !keep_ion_g || !dpc_alpha || !dpc_beta ||
        !dpc_pi0 || !gh_z || !gh_log_w || !out_ll ||
        p < 1 || p > N || N < 2 || N > MAX_N_LIMIT || K < 1 || Q < 1 || Q > MAX_GH_Q ||
        !(isfinite(tau_sq) && tau_sq > 1e-12) || !(isfinite(gamma_scale) && gamma_scale >= 0.0) ||
        !(isfinite(rho_miss) && rho_miss >= 0.0 && rho_miss <= 0.95) ||
        (has_ridge && !(isfinite(ridge_prec) && ridge_prec >= 0.0))) {
        return -1;
    }
    for (int j = 0; j < p; ++j) {
        if (!isfinite(b_vec[j])) return -1;
    }
    for (size_t idx = 0; idx < (size_t)N * p; ++idx) {
        if (!isfinite(X_des[idx])) return -1;
    }
    for (size_t idx = 0; idx < (size_t)N * N; ++idx) {
        if (!isfinite(V_tech_g[idx])) return -1;
    }
    for (int s = 0; s < N; ++s) {
        if (!(isfinite(dpc_alpha[s]) && isfinite(dpc_beta[s]) && isfinite(dpc_pi0[s]) &&
              dpc_pi0[s] >= 0.0 && dpc_pi0[s] < 1.0)) {
            return -1;
        }
    }
    if (Q_sub_g != NULL) {
        if (!decoy_mu || !decoy_var) return -1;
        for (int s = 0; s < N; ++s) {
            if (!(isfinite(decoy_mu[s]) && isfinite(decoy_var[s]) && decoy_var[s] > 1e-6)) return -1;
        }
    }

    int active_st[MAX_N], obs_idx_st[MAX_N], pos_in_obs_st[MAX_N];
    double Sigma_obs_st[MAX_N * MAX_N], Sigma_inv_st[MAX_N * MAX_N], J_c_st[MAX_N * MAX_N], v_post_obs_st[MAX_N];
    int *ws_i_heap = NULL;
    double *ws_d_heap = NULL;
    int *active = active_st, *obs_idx = obs_idx_st, *pos_in_obs = pos_in_obs_st;
    double *Sigma_obs = Sigma_obs_st, *Sigma_inv = Sigma_inv_st, *J_c = J_c_st, *v_post_obs = v_post_obs_st;
    if (N > MAX_N) {
        size_t nn = (size_t)N * (size_t)N;
        ws_i_heap = (int *)malloc(3u * (size_t)N * sizeof(int));
        ws_d_heap = (double *)malloc((3u * nn + (size_t)N) * sizeof(double));
        if (!ws_i_heap || !ws_d_heap) { free(ws_i_heap); free(ws_d_heap); return -2; }
        active = ws_i_heap; obs_idx = active + N; pos_in_obs = obs_idx + N;
        Sigma_obs = ws_d_heap; Sigma_inv = Sigma_obs + nn; J_c = Sigma_inv + nn; v_post_obs = J_c + nn;
    }
    int n_obs = 0;
    for (int s = 0; s < N; ++s) {
        pos_in_obs[s] = -1;
        active[s] = 1;
        if (obs_runs_g[s] && isfinite(eta_obs_g[s])) {
            pos_in_obs[s] = n_obs;
            obs_idx[n_obs++] = s;
        }
    }
    if (n_obs < 1) { free(ws_i_heap); free(ws_d_heap); return -1; }

    double logdet_Sigma = 0.0;
    for (int a = 0; a < n_obs; ++a) {
        int sa = obs_idx[a];
        for (int bb = 0; bb < n_obs; ++bb) {
            int sb = obs_idx[bb];
            double val = gamma_scale * V_tech_g[(size_t)sa * N + sb];
            if (a == bb) val += tau_sq;
            Sigma_obs[(size_t)a * n_obs + bb] = val;
        }
    }
    if (inv_and_logdet_spd(n_obs, Sigma_obs, Sigma_inv, &logdet_Sigma) != 0) {
        free(ws_i_heap); free(ws_d_heap);
        return -2;
    }

    size_t KN = 0, kbytes = 0;
    if (checked_mul_size((size_t)K, (size_t)N, &KN) != 0 ||
        checked_mul_size(KN, sizeof(double), &kbytes) != 0) {
        free(ws_i_heap); free(ws_d_heap);
        return -2;
    }
    double *Y_p = (double *)malloc(kbytes);
    double *Q_p = (Q_sub_g != NULL) ? (double *)malloc(kbytes) : NULL;
    double *sig2_p = (double *)malloc(kbytes);
    double *alpha_p = (double *)malloc((size_t)K * sizeof(double));
    double *pi_p = (pi_ion_g != NULL) ? (double *)malloc((size_t)K * sizeof(double)) : NULL;
    if (!Y_p || !sig2_p || !alpha_p || (Q_sub_g && !Q_p) || (pi_ion_g && !pi_p)) {
        free(ws_i_heap); free(ws_d_heap);
        free(Y_p); free(Q_p); free(sig2_p); free(alpha_p); free(pi_p);
        return -2;
    }
    int Ku = pool_protein_ions_sym_c(
        Y_ion_g, Q_sub_g, alpha_ion_g, pi_ion_g, sigma2_cell_g, NULL, keep_ion_g, 0, K, N,
        Y_p, Q_p, alpha_p, pi_p, sig2_p, NULL, NULL, NULL
    );
    if (Ku < 0) {
        free(ws_i_heap); free(ws_d_heap);
        free(Y_p); free(Q_p); free(sig2_p); free(alpha_p); free(pi_p);
        return -2;
    }
    double rho_col = 0.0;
    if (compute_collinearity_rho_c(Y_p, Q_p, sig2_p, Ku, N, NULL, &rho_col) != 0) {
        free(ws_i_heap); free(ws_d_heap);
        free(Y_p); free(Q_p); free(sig2_p); free(alpha_p); free(pi_p);
        return -2;
    }
    double rho_eff = (rho_col > rho_miss) ? rho_col : rho_miss;

    double const_term1 = -0.5 * ((double)n_obs * log(6.2831853071795864769) + logdet_Sigma);
    for (int a = 0; a < n_obs; ++a) {
        double vp = tau_sq - (tau_sq * tau_sq) * Sigma_inv[(size_t)a * n_obs + a];
        v_post_obs[a] = (vp > 1e-12) ? vp : 1e-12;
        for (int bb = 0; bb < n_obs; ++bb) {
            J_c[(size_t)a * n_obs + bb] = ((a == bb) ? 1.0 : 0.0) - tau_sq * Sigma_inv[(size_t)a * n_obs + bb];
        }
    }
    *out_ll = eval_protein_obj_grad_hess_pooled_c(
        p, b_vec, X_des, has_ridge, ridge_prec, n_obs, obs_idx, pos_in_obs, active,
        eta_obs_g, Sigma_inv, const_term1, tau_sq, J_c, v_post_obs,
        Y_p, Q_p, alpha_p, pi_p, sig2_p, Ku, N, use_ascertainment, rho_eff,
        dpc_alpha, dpc_beta, dpc_pi0, decoy_mu, decoy_var, gh_z, gh_log_w, Q,
        exact_hess, out_g, out_H
    );
    free(ws_i_heap); free(ws_d_heap);
    free(Y_p); free(Q_p); free(sig2_p); free(alpha_p); free(pi_p);
    return isfinite(*out_ll) ? 0 : -2;
}

int ice_eval_single_obj_grad_hess_v4_c(
    int p,
    const double *b_vec,
    const double *X_des,
    int has_ridge,
    double ridge_prec,
    int N,
    const double *eta_obs_g,
    const int *obs_runs_g,
    const double *V_tech_g,
    double tau_sq,
    double gamma_scale,
    const double *Y_ion_g,
    const double *Q_sub_g,
    const double *alpha_ion_g,
    const double *pi_ion_g,
    const double *sigma2_cell_g,
    const int *keep_ion_g,
    int K,
    int use_ascertainment,
    double rho_miss,
    const double *dpc_alpha,
    const double *dpc_beta,
    const double *dpc_pi0,
    const double *decoy_mu,
    const double *decoy_var,
    const double *gh_z,
    const double *gh_log_w,
    int Q,
    int exact_hess,
    double *out_ll,
    double *out_g,
    double *out_H
) {
    return ice_eval_single_obj_grad_hess_v5_c(
        p, b_vec, X_des, has_ridge, ridge_prec, N, eta_obs_g, obs_runs_g, V_tech_g,
        tau_sq, gamma_scale, Y_ion_g, Q_sub_g, alpha_ion_g, pi_ion_g, sigma2_cell_g,
        keep_ion_g, K, use_ascertainment, rho_miss, dpc_alpha, dpc_beta, dpc_pi0,
        decoy_mu, decoy_var, gh_z, gh_log_w, Q, exact_hess, out_ll, out_g, out_H
    );
}

int ice_eval_single_obj_grad_hess_c(
    int p,
    const double *b_vec,
    const double *X_des,
    int has_ridge,
    double ridge_prec,
    int N,
    const double *eta_obs_g,
    const int *obs_runs_g,
    const double *V_tech_g,
    double tau_sq,
    double gamma_scale,
    const double *Y_ion_g,
    const double *Q_sub_g,
    const double *alpha_ion_g,
    const double *pi_ion_g,
    const double *sigma2_cell_g,
    const int *keep_ion_g,
    int K,
    int use_ascertainment,
    const double *dpc_alpha,
    const double *dpc_beta,
    const double *dpc_pi0,
    const double *decoy_mu,
    const double *decoy_var,
    const double *gh_z,
    const double *gh_log_w,
    int Q,
    int exact_hess,
    double *out_ll,
    double *out_g,
    double *out_H
) {
    return ice_eval_single_obj_grad_hess_v4_c(
        p, b_vec, X_des, has_ridge, ridge_prec, N, eta_obs_g, obs_runs_g, V_tech_g,
        tau_sq, gamma_scale, Y_ion_g, Q_sub_g, alpha_ion_g, pi_ion_g, sigma2_cell_g,
        keep_ion_g, K, use_ascertainment, 0.0, dpc_alpha, dpc_beta, dpc_pi0,
        decoy_mu, decoy_var, gh_z, gh_log_w, Q, exact_hess, out_ll, out_g, out_H
    );
}

int ice_eval_single_obj_grad_hess_v6_c(
    int p,
    const double *b_vec,
    const double *X_des,
    int has_ridge,
    double ridge_prec,
    int N,
    const double *eta_obs_g,
    const int *obs_runs_g,
    const double *V_tech_g,
    double tau_sq,
    double gamma_scale,
    const double *Y_ion_g,
    const double *Q_sub_g,
    const double *alpha_ion_g,
    const double *pi_ion_g,
    const double *sigma2_cell_g,
    const int *keep_ion_g,
    int K,
    int use_ascertainment,
    double rho_miss,
    const double *dpc_alpha,
    const double *dpc_beta,
    const double *dpc_pi0,
    const double *decoy_mu,
    const double *decoy_var,
    const double *gh_z,
    const double *gh_log_w,
    int Q,
    int exact_hess,
    double *out_ll,
    double *out_g,
    double *out_H
) {
    return ice_eval_single_obj_grad_hess_v5_c(
        p, b_vec, X_des, has_ridge, ridge_prec, N, eta_obs_g, obs_runs_g, V_tech_g,
        tau_sq, gamma_scale, Y_ion_g, Q_sub_g, alpha_ion_g, pi_ion_g, sigma2_cell_g,
        keep_ion_g, K, use_ascertainment, rho_miss, dpc_alpha, dpc_beta, dpc_pi0,
        decoy_mu, decoy_var, gh_z, gh_log_w, Q, exact_hess, out_ll, out_g, out_H
    );
}

/*
 * 4. Wave-6 Universal X @ beta + Contrast c Canonical Orthogonal QR Reparameterisation
 *    & Multi-Factor Profiled ICE-LRT Engine
 *
 *    Maps arbitrary design matrix X_design (N x P, 1 <= rank(X) <= P, N - rank(X) >= 1)
 *    and target contrast c_contrast (P) onto:
 *      - out_v_contrast (N): unique GL(P)-invariant contrast direction w_c / ||w_c||^2
 *        where w_c in col(X) satisfies X^T w_c = c (returns -4 if c not in row(X) is non-estimable!),
 *      - out_X_null (N x p_null, p_null = rank(X) - 1): basis-independent canonical basis of
 *        the null subspace V_0 = {u in col(X) : w_c^T u = 0} constructed purely from the
 *        intrinsic orthogonal projector Pi_0 = P_X - u_c u_c^T and ambient basis {1_N, e_0..e_{N-1}}.
 *    Preserves exact 0.0-ULP parity with Wave 5 when X = [1, grp] and c = [0, 1].
 */
int canonical_glm_reparam_c(
    const double *X_design,     /* N x P row-major */
    const double *c_contrast,   /* P */
    int N,
    int P,
    double *out_X_null,         /* N x max(P - 1, 1) row-major */
    int *out_p_null,            /* scalar: r_eff - 1 below N */
    double *out_v_contrast      /* N */
) {
    if (!X_design || !c_contrast || !out_X_null || !out_p_null || !out_v_contrast ||
        N < 2 || N > MAX_N_LIMIT || P < 1 || P > MAX_N_LIMIT) {
        return -1;
    }

    double c_norm2 = 0.0;
    for (int j = 0; j < P; ++j) {
        if (!isfinite(c_contrast[j])) return -1;
        c_norm2 += c_contrast[j] * c_contrast[j];
    }
    if (!(c_norm2 > 1e-24)) return -1;
    const double c_norm = sqrt(c_norm2);

    double max_col_norm = 0.0;
    for (int j = 0; j < P; ++j) {
        double cn2 = 0.0;
        for (int s = 0; s < N; ++s) {
            double x = X_design[(size_t)s * P + j];
            if (!isfinite(x)) return -1;
            cn2 += x * x;
        }
        double cn = sqrt(cn2);
        if (cn > max_col_norm) max_col_norm = cn;
    }
    if (!(max_col_norm > 1e-12)) return -3;

    /* Exact 0.0-ULP Wave-5 baseline fast path when X = [1, grp], c = [0, 1] */
    if (P == 2 && c_contrast[0] == 0.0 && c_contrast[1] == 1.0) {
        int col0_is_ones = 1;
        double g_sum = 0.0;
        for (int s = 0; s < N; ++s) {
            if (X_design[s * 2 + 0] != 1.0) { col0_is_ones = 0; break; }
            g_sum += X_design[s * 2 + 1];
        }
        if (col0_is_ones) {
            double g_mean = g_sum / (double)N;
            double vc_n2 = 0.0;
            double vc_loc_st[MAX_N];
            double *vc_loc_heap = (N > MAX_N) ? (double *)malloc((size_t)N * sizeof(double)) : NULL;
            if (N > MAX_N && !vc_loc_heap) return -2;
            double *vc_loc = (N > MAX_N) ? vc_loc_heap : vc_loc_st;
            for (int s = 0; s < N; ++s) {
                double vc = X_design[s * 2 + 1] - g_mean;
                vc_loc[s] = vc;
                vc_n2 += vc * vc;
            }
            if (!(vc_n2 > 1e-20) || N < 3) { free(vc_loc_heap); return -3; }
            for (int s = 0; s < N; ++s) {
                out_v_contrast[s] = vc_loc[s];
                out_X_null[s] = 1.0;
            }
            free(vc_loc_heap);
            *out_p_null = 1;
            return 0;
        }
    }

    /* Step 1: Pivoted two-pass Modified Gram-Schmidt orthonormal basis Q_X (N x r) of col(X) */
    size_t np = (size_t)N * P, pp = (size_t)P * P;
    size_t proj=N>128 ? (size_t)N : (size_t)N*N;
    size_t size = proj + 3*np + 5u*N + 2*pp + 3u*P;
    double *glm_heap = calloc(size, sizeof(double));
    if (!glm_heap) return -2;
    double *Pi_rem = glm_heap, *W = Pi_rem + proj;
    double *Q_X = W + np, *Q_null = Q_X + np, *qv = Q_null + np;
    double *w_c = qv + N, *u_c = w_c + N, *v_c_loc = u_c + N, *rs_vec = v_c_loc + N;
    double *R_Q = rs_vec + N, *G_rr = R_Q + pp, *rhs_r = G_rr + pp;
    double *z_r = rhs_r + P, *used = z_r + P;
    for (int j = 0; j < P; ++j) {
        used[j] = 0;
        for (int s = 0; s < N; ++s) W[(size_t)j * N + s] = X_design[(size_t)s * P + j];
    }
    int r_eff = 0;
    const double rank_tol = 1e-10 * max_col_norm;

    for (int step = 0; step < P; ++step) {
        int best_j = -1;
        double best_n2 = -1.0;
        for (int j = 0; j < P; ++j) {
            if (used[j]) continue;
            double n2 = 0.0;
            for (int s = 0; s < N; ++s) n2 += W[(size_t)j * N + s] * W[(size_t)j * N + s];
            if (n2 > best_n2) { best_n2 = n2; best_j = j; }
        }
        if (best_j < 0 || sqrt(best_n2) <= rank_tol) break;
        used[best_j] = 1;

        for (int s = 0; s < N; ++s) qv[s] = W[(size_t)best_j * N + s];
        for (int pass = 0; pass < 2; ++pass) {
            for (int k = 0; k < r_eff; ++k) {
                double dot = 0.0;
                for (int s = 0; s < N; ++s) dot += Q_X[(size_t)k * N + s] * qv[s];
                for (int s = 0; s < N; ++s) qv[s] -= dot * Q_X[(size_t)k * N + s];
            }
        }
        double qn2 = 0.0;
        for (int s = 0; s < N; ++s) qn2 += qv[s] * qv[s];
        double qn = sqrt(qn2);
        if (qn <= rank_tol) continue;
        for (int s = 0; s < N; ++s) Q_X[(size_t)r_eff * N + s] = qv[s] / qn;

        for (int j = 0; j < P; ++j) {
            if (used[j]) continue;
            double dot = 0.0;
            for (int s = 0; s < N; ++s) dot += Q_X[(size_t)r_eff * N + s] * W[(size_t)j * N + s];
            for (int s = 0; s < N; ++s) W[(size_t)j * N + s] -= dot * Q_X[(size_t)r_eff * N + s];
        }
        r_eff++;
    }

    if (r_eff < 1 || (N - r_eff) < 1) {
        free(glm_heap);
        return -3; /* Zero design rank or saturated design (N - rank(X) < 1) */
    }

    /* Step 2: Unique Riesz representer w_c in col(X) satisfying X^T w_c = c */
    for (int k = 0; k < r_eff; ++k) {
        double acc_c = 0.0;
        for (int j = 0; j < P; ++j) {
            double dot = 0.0;
            for (int s = 0; s < N; ++s) dot += Q_X[(size_t)k * N + s] * X_design[(size_t)s * P + j];
            R_Q[(size_t)k * P + j] = dot;
            acc_c += dot * c_contrast[j];
        }
        rhs_r[k] = acc_c;
    }
    for (int a = 0; a < r_eff; ++a) {
        for (int b = 0; b < r_eff; ++b) {
            double acc = 0.0;
            for (int j = 0; j < P; ++j) acc += R_Q[(size_t)a * P + j] * R_Q[(size_t)b * P + j];
            G_rr[a * r_eff + b] = acc;
        }
    }
    if (solve_small_sym(r_eff, G_rr, rhs_r, z_r) != 0) { free(glm_heap); return -3; }

    double wc_n2 = 0.0;
    for (int s = 0; s < N; ++s) {
        double acc = 0.0;
        for (int k = 0; k < r_eff; ++k) acc += Q_X[(size_t)k * N + s] * z_r[k];
        w_c[s] = acc;
        wc_n2 += acc * acc;
    }
    if (!(wc_n2 > 1e-24)) { free(glm_heap); return -4; }

    /* Estimability check: ||X^T w_c - c||_2 <= 1e-8 * ||c||_2 */
    double err_c2 = 0.0;
    for (int j = 0; j < P; ++j) {
        double xtw = 0.0;
        for (int s = 0; s < N; ++s) xtw += X_design[(size_t)s * P + j] * w_c[s];
        double d = xtw - c_contrast[j];
        err_c2 += d * d;
    }
    if (sqrt(err_c2) > 1e-8 * c_norm) {
        free(glm_heap);
        return -4; /* Target contrast c not in row(X): non-estimable! */
    }

    const double wc_norm = sqrt(wc_n2);
    double u1_dot = 0.0;
    for (int s = 0; s < N; ++s) {
        v_c_loc[s] = w_c[s] / wc_n2;
        u_c[s] = w_c[s] / wc_norm;
        u1_dot += u_c[s];
    }

    const int p_null = r_eff - 1;
    if (p_null == 0) {
        for (int s = 0; s < N; ++s) {
            out_v_contrast[s] = v_c_loc[s];
            out_X_null[s] = 0.0;
        }
        *out_p_null = 0;
        free(glm_heap);
        return 0;
    }

    /* Step 3: Basis-independent canonical basis of Pi_0 = Q_X Q_X^T - u_c u_c^T */
    for (int r1 = 0; r1 < N; ++r1) {
        for (int r2 = r1; r2 < (N>128?r1+1:N); ++r2) {
            double acc = -u_c[r1] * u_c[r2];
            for (int k = 0; k < r_eff; ++k) acc += Q_X[(size_t)k * N + r1] * Q_X[(size_t)k * N + r2];
            if(N>128) Pi_rem[r1]=acc;
            else Pi_rem[(size_t)r1 * N +r2]=Pi_rem[(size_t)r2 * N +r1]=acc;
        }
    }

    int n_built = 0;

    /* Check if 1_N lies strictly in V_0 = col(Pi_0) (both u_c^T 1_N == 0 and ||Pi_0 1_N||^2 == N to machine precision) */
    double p1_n2 = 0.0;
    if(N>128) for(int k=0;k<r_eff;k++){
        z_r[k]=0;
        for(int i=0;i<N;i++) z_r[k]+=Q_X[(size_t)k*N+i];
    }
    for (int r1 = 0; r1 < N; ++r1) {
        double rs = 0.0;
        if(N>128){
            rs=-u1_dot*u_c[r1];
            for(int k=0;k<r_eff;k++) rs+=z_r[k]*Q_X[(size_t)k*N+r1];
        } else for (int r2 = 0; r2 < N; ++r2) rs += Pi_rem[(size_t)r1 * N + r2];
        rs_vec[r1] = rs;
        p1_n2 += rs * rs;
    }
    if (fabs(u1_dot) <= 1e-13 * sqrt((double)N) && fabs(p1_n2 - (double)N) <= 1e-11 * (double)N) {
        if (p_null == 1) {
            for (int s = 0; s < N; ++s) {
                out_v_contrast[s] = v_c_loc[s];
                out_X_null[s] = 1.0;
            }
            *out_p_null = 1;
            free(glm_heap);
            return 0;
        }
        double inv_p1 = 1.0 / sqrt(p1_n2);
        for (int s = 0; s < N; ++s) Q_null[0 * N + s] = rs_vec[s] * inv_p1;
        for (int r1 = 0; r1 < N; ++r1) {
            double q1 = Q_null[0 * N + r1];
            if(N>128) Pi_rem[r1]-=q1*q1;
            else for (int r2 = 0; r2 < N; ++r2) {
                Pi_rem[(size_t)r1 * N + r2] -= q1 * Q_null[0 * N + r2];
            }
        }
        n_built = 1;
    }

    while (n_built < p_null) {
        int best_s = -1;
        double best_diag = -1.0;
        for (int s = 0; s < N; ++s) {
            double dv = Pi_rem[N>128 ? s : s*N+s];
            if (dv > best_diag + 1e-8) {
                best_diag = dv;
                best_s = s;
            }
        }
        if (best_s < 0 || best_diag <= 1e-12) { free(glm_heap); return -3; }

        if(N>128) for(int i=0;i<N;i++){
            double v=-u_c[i]*u_c[best_s];
            for(int k=0;k<r_eff;k++) v+=Q_X[(size_t)k*N+i]*Q_X[(size_t)k*N+best_s];
            for(int k=0;k<n_built;k++) v-=Q_null[(size_t)k*N+i]*Q_null[(size_t)k*N+best_s];
            qv[i]=v;
        } else for (int s = 0; s < N; ++s) qv[s] = Pi_rem[(size_t)s * N + best_s];
        for (int pass = 0; pass < 2; ++pass) {
            for (int k = 0; k < n_built; ++k) {
                double dot = 0.0;
                for (int s = 0; s < N; ++s) dot += Q_null[(size_t)k * N + s] * qv[s];
                for (int s = 0; s < N; ++s) qv[s] -= dot * Q_null[(size_t)k * N + s];
            }
        }
        double qn2 = 0.0;
        for (int s = 0; s < N; ++s) qn2 += qv[s] * qv[s];
        double qn = sqrt(qn2);
        if (qn <= 1e-10) { free(glm_heap); return -3; }
        double sgn = (qv[best_s] >= 0.0) ? 1.0 : -1.0;
        for (int s = 0; s < N; ++s) Q_null[(size_t)n_built * N + s] = sgn * (qv[s] / qn);

        for (int r1 = 0; r1 < N; ++r1) {
            double q1 = Q_null[(size_t)n_built * N + r1];
            if(N>128) Pi_rem[r1]-=q1*q1;
            else for (int r2 = 0; r2 < N; ++r2) {
                Pi_rem[(size_t)r1 * N + r2] -= q1 * Q_null[(size_t)n_built * N + r2];
            }
        }
        n_built++;
    }

    for (int s = 0; s < N; ++s) {
        out_v_contrast[s] = v_c_loc[s];
        for (int k = 0; k < p_null; ++k) {
            out_X_null[(size_t)s * p_null + k] = Q_null[(size_t)k * N + s];
        }
    }
    *out_p_null = p_null;
    free(glm_heap);
    return 0;
}

/*
 * 5. Wave-6 Memory-Hardened Universal X @ beta GLM + Full Schur + Frailty ICE-LRT
 */
int ice_lrt_v6_perprot_c(
    const double *Y_ion,
    const double *Q_sub,
    const double *alpha_ion,
    const double *pi_ion,
    const double *sigma2_cell,
    const int *keep_ion,
    const int *prot_starts,
    const int *prot_ends,
    int M,
    const double *eta_obs,
    const double *v_tech_diag,
    const double *V_tech_full,
    int use_full_schur,
    int use_ascertainment,
    double rho_miss,
    const double *rho_miss_vec,
    const int *obs_runs,
    const double *tau_tilde_sq,
    double gamma_scale,
    const double *dpc_alpha,
    const double *dpc_beta,
    const double *dpc_pi0,
    const double *decoy_mu,
    const double *decoy_var,
    const double *X_null,
    int p_null,
    const double *v_contrast,
    double tau_delta,
    const double *gh_z,
    const double *gh_log_w,
    int Q,
    int G,
    int N,
    double *out_delta,
    double *out_se,
    double *out_lrt,
    int *out_status
) {
    if (!Y_ion || !alpha_ion || !sigma2_cell || !keep_ion || !prot_starts || !prot_ends ||
        !eta_obs || !v_tech_diag || !obs_runs || !tau_tilde_sq || !dpc_alpha || !dpc_beta ||
        !dpc_pi0 || !v_contrast || !gh_z || !gh_log_w ||
        !out_delta || !out_se || !out_lrt) {
        return -1;
    }
    if (M <= 0 || G <= 0 || N <= 1 || N > MAX_N_LIMIT || p_null < 0 || p_null >= N || (p_null > 0 && !X_null) || Q < 1 || Q > MAX_GH_Q) {
        return -1;
    }
    if (use_full_schur && V_tech_full == NULL) {
        return -1;
    }
    if (!(isfinite(tau_delta) && tau_delta > 0.0) || !(isfinite(gamma_scale) && gamma_scale >= 0.0) ||
        !(isfinite(rho_miss) && rho_miss >= 0.0 && rho_miss <= 0.95)) {
        return -1;
    }
    if (rho_miss_vec != NULL) {
        for (int g_chk = 0; g_chk < G; ++g_chk) {
            if (!(isfinite(rho_miss_vec[g_chk]) && rho_miss_vec[g_chk] >= 0.0 && rho_miss_vec[g_chk] <= 0.95)) {
                return -1;
            }
        }
    }
    if (Q_sub != NULL) {
        if (!decoy_mu || !decoy_var) return -1;
        for (int s = 0; s < N; ++s) {
            if (!(isfinite(decoy_mu[s]) && isfinite(decoy_var[s]) && decoy_var[s] > 1e-6)) return -1;
        }
    }

    size_t MN = 0, GN = 0, GNN = 0;
    if (checked_mul_size((size_t)M, (size_t)N, &MN) != 0 ||
        checked_mul_size((size_t)G, (size_t)N, &GN) != 0 ||
        checked_mul_size(GN, (size_t)N, &GNN) != 0) {
        return -1;
    }
    int vrc = validate_disjoint_intervals_c(prot_starts, prot_ends, G, M);
    if (vrc != 0) return vrc;

    for (int g = 0; g < G; ++g) {
        out_delta[g] = NAN;
        out_se[g] = NAN;
        out_lrt[g] = NAN;
        if (out_status) out_status[g] = -1;
    }

    const double ridge_prec = 1.0 / (tau_delta * tau_delta);
    int is_v5_unit_baseline = 0;
    double vc_tot_norm2 = 0.0;
    for (int s = 0; s < N; ++s) {
        if (!isfinite(v_contrast[s])) return -1;
        vc_tot_norm2 += v_contrast[s] * v_contrast[s];
    }
    if (!(vc_tot_norm2 > 1e-24)) return -1;
    const double vc_tot_norm = sqrt(vc_tot_norm2);
    if (p_null > 0) {
        for (size_t idx = 0; idx < (size_t)N * p_null; ++idx) {
            if (!isfinite(X_null[idx])) return -1;
        }
    }
    if (p_null == 1) {
        is_v5_unit_baseline = 1;
        for (int s = 0; s < N; ++s) {
            if (X_null[s] != 1.0) { is_v5_unit_baseline = 0; break; }
        }
    }
    int alloc_err = 0;

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 64) reduction(|:alloc_err)
#endif
    for (int g = 0; g < G; ++g) {
        int s0 = prot_starts[g];
        int s1 = prot_ends[g];
        if (s1 <= s0) continue;
        int K = s1 - s0;

        size_t KN = 0, kbytes = 0;
        if (checked_mul_size((size_t)K, (size_t)N, &KN) != 0 ||
            checked_mul_size(KN, sizeof(double), &kbytes) != 0) {
            alloc_err = 1;
            if (out_status) out_status[g] = -2;
            continue;
        }
        double *Y_p = (double *)malloc(kbytes);
        double *Q_p = (Q_sub != NULL) ? (double *)malloc(kbytes) : NULL;
        double *sig2_p = (double *)malloc(kbytes);
        double *alpha_p = (double *)malloc((size_t)K * sizeof(double));
        double *pi_p = (pi_ion != NULL) ? (double *)malloc((size_t)K * sizeof(double)) : NULL;
        if (!Y_p || !sig2_p || !alpha_p || (Q_sub && !Q_p) || (pi_ion && !pi_p)) {
            free(Y_p); free(Q_p); free(sig2_p); free(alpha_p); free(pi_p);
            alloc_err = 1;
            if (out_status) out_status[g] = -2;
            continue;
        }
        int Ku = pool_protein_ions_sym_c(
            Y_ion, Q_sub, alpha_ion, pi_ion, sigma2_cell, NULL, keep_ion, s0, K, N,
            Y_p, Q_p, alpha_p, pi_p, sig2_p, NULL, NULL, NULL
        );
        if (Ku < 0) {
            free(Y_p); free(Q_p); free(sig2_p); free(alpha_p); free(pi_p);
            alloc_err = 1;
            if (out_status) out_status[g] = -2;
            continue;
        }
        double rho_col_g = 0.0;
        if (compute_collinearity_rho_c(Y_p, Q_p, sig2_p, Ku, N, NULL, &rho_col_g) != 0) {
            free(Y_p); free(Q_p); free(sig2_p); free(alpha_p); free(pi_p);
            alloc_err = 1;
            if (out_status) out_status[g] = -2;
            continue;
        }
        double rho_base_g = (rho_miss_vec != NULL && rho_miss_vec[g] > rho_miss) ? rho_miss_vec[g] : rho_miss;
        double rho_eff_g = (rho_col_g > rho_base_g) ? rho_col_g : rho_base_g;

        const int wb_stride = (N <= MAX_N) ? MAX_N : N;
        size_t width = (size_t)p_null + 1, square = width*width;
        size_t nn = (size_t)N*N, np = width*wb_stride;
        int *lrt_i_heap = calloc(6u*N + 3*width, sizeof(int));
        double *lrt_d_heap = calloc(4*nn + 5*np + 8u*N + 19*width + 16*square, sizeof(double));
        if (!lrt_i_heap || !lrt_d_heap) {
            free(lrt_i_heap); free(lrt_d_heap);
            free(Y_p); free(Q_p); free(sig2_p); free(alpha_p); free(pi_p);
            alloc_err = 1;
            if (out_status) out_status[g] = -2;
            continue;
        }
        int *active = lrt_i_heap, *sig_run = active+N, *obs_idx = sig_run+N;
        int *pos_in_obs = obs_idx+N, *sig_idx = pos_in_obs+N, *miss_s = sig_idx+N;
        int *flags = miss_s+N;
        double *G_qq = lrt_d_heap, *Sigma_obs = G_qq+nn, *Sigma_inv = Sigma_obs+nn;
        double *J_c = Sigma_inv+nn, *Z_red = J_c+nn, *B_miss = Z_red+np;
        double *W_B = B_miss+np, *Q_B = W_B+np, *X_full = Q_B+np;
        double *qv = X_full+np, *u_nn = qv+N, *ray_v = u_nn+N, *rc_vec = ray_v+N;
        double *d_lat_g = rc_vec+N, *v_post_obs = d_lat_g+N, *si_eta = v_post_obs+N, *z_X = si_eta+N;
        double *vectors = z_X+N, *matrices = vectors + 19*width;
        int n_act = 0, n_obs = 0, n_any_signal_runs = 0;
        double y_sum = 0.0;

        for (int s = 0; s < N; ++s) {
            pos_in_obs[s] = -1;
            sig_run[s] = 0;
            int raw_hard_o = 0;
            int any_soft_o = 0;
            for (int i = s0; i < s1; ++i) {
                double y = Y_ion[(size_t)i * (size_t)N + (size_t)s];
                double qp = (Q_sub != NULL) ? Q_sub[(size_t)i * (size_t)N + (size_t)s] : 0.0;
                if (isfinite(y) && !(qp > 0.0)) {
                    raw_hard_o = 1;
                    break;
                }
            }
            for (int u = 0; u < Ku; ++u) {
                double y = Y_p[(size_t)u * (size_t)N + (size_t)s];
                double qp = (Q_p != NULL) ? Q_p[(size_t)u * (size_t)N + (size_t)s] : 0.0;
                if (isfinite(y) && qp > 0.0) {
                    any_soft_o = 1;
                    break;
                }
            }
            int ho = obs_runs[(size_t)g * (size_t)N + (size_t)s] &&
                     isfinite(eta_obs[(size_t)g * (size_t)N + (size_t)s]);
            if (raw_hard_o && !ho) {
                active[s] = 0;
            } else {
                active[s] = 1;
                n_act++;
                if (ho || any_soft_o) {
                    sig_run[s] = 1;
                    n_any_signal_runs++;
                }
            }
            if (ho && active[s]) {
                pos_in_obs[s] = n_obs;
                obs_idx[n_obs++] = s;
                y_sum += eta_obs[(size_t)g * (size_t)N + (size_t)s];
            }
        }
        if (n_any_signal_runs < 2 || n_obs < 1 || n_act < 2) {
            free(lrt_i_heap); free(lrt_d_heap);
            free(Y_p); free(Q_p); free(sig2_p); free(alpha_p); free(pi_p);
            continue;
        }

        /* Per-protein unanchored-nuisance subspace reduction & contrast estimability verification */
        int p0_loc = p_null;
        int r0_anc = p_null;
        const double *X0_use = X_null;

        if (!is_v5_unit_baseline) {
            int n_sig = 0;
            for (int s = 0; s < N; ++s) {
                if (active[s] && sig_run[s]) sig_idx[n_sig++] = s;
            }
            if (p_null > 0) {
                /* Orthonormal row-space basis U_S (p_null x r0) of X_null restricted to signal runs */
                double *U_S = matrices;
                int r0 = 0;
                double *G_sig = matrices + 1 * square;
                memset(G_sig, 0, square * sizeof(*G_sig));
                double max_diag_sig = 0.0;
                for (int j1 = 0; j1 < p_null; ++j1) {
                    for (int j2 = j1; j2 < p_null; ++j2) {
                        double acc = 0.0;
                        for (int si = 0; si < n_sig; ++si) {
                            int s = sig_idx[si];
                            acc += X_null[(size_t)s * p_null + j1] * X_null[(size_t)s * p_null + j2];
                        }
                        G_sig[(size_t)j1 * p_null + j2] = acc;
                        G_sig[(size_t)j2 * p_null + j1] = acc;
                    }
                    if (G_sig[(size_t)j1 * p_null + j1] > max_diag_sig) max_diag_sig = G_sig[(size_t)j1 * p_null + j1];
                }
                const double u_tol = 1e-9 * sqrt(max_diag_sig > 1e-24 ? max_diag_sig : 1.0);
                int *u_used = flags;
                memset(u_used, 0, width * sizeof(*u_used));
                for (int step = 0; step < p_null; ++step) {
                    int best_j = -1;
                    double best_v = -1.0;
                    for (int j = 0; j < p_null; ++j) {
                        if (!u_used[j] && G_sig[(size_t)j * p_null + j] > best_v + 1e-8) {
                            best_v = G_sig[(size_t)j * p_null + j];
                            best_j = j;
                        }
                    }
                    if (best_j < 0 || best_v <= u_tol * u_tol) break;
                    u_used[best_j] = 1;

                    /* Project e_{best_j} onto row-space via column best_j of residual Gram G_sig */
                    double *uv = vectors;
                    for (int j = 0; j < p_null; ++j) uv[j] = G_sig[(size_t)j * p_null + best_j];
                    for (int pass = 0; pass < 2; ++pass) {
                        for (int k = 0; k < r0; ++k) {
                            double dot = 0.0;
                            for (int j = 0; j < p_null; ++j) dot += U_S[(size_t)k * p_null + j] * uv[j];
                            for (int j = 0; j < p_null; ++j) uv[j] -= dot * U_S[(size_t)k * p_null + j];
                        }
                    }
                    double un2 = 0.0;
                    for (int j = 0; j < p_null; ++j) un2 += uv[j] * uv[j];
                    double un = sqrt(un2);
                    if (un <= u_tol * u_tol) continue;
                    double sgn_u = (uv[best_j] >= 0.0) ? 1.0 : -1.0;
                    for (int j = 0; j < p_null; ++j) U_S[(size_t)r0 * p_null + j] = sgn_u * (uv[j] / un);

                    /* Verify actual signal-run norm ||X_null_{sig} u||_2 > u_tol & deflate G_sig */
                    double xun2 = 0.0;
                    for (int si = 0; si < n_sig; ++si) {
                        int s = sig_idx[si];
                        double acc = 0.0;
                        for (int j = 0; j < p_null; ++j) acc += X_null[(size_t)s * p_null + j] * U_S[(size_t)r0 * p_null + j];
                        xun2 += acc * acc;
                    }
                    if (sqrt(xun2) <= u_tol) continue;
                    double *gu = vectors + 1 * width;
                    for (int j = 0; j < p_null; ++j) {
                        double acc = 0.0;
                        for (int k = 0; k < p_null; ++k) acc += G_sig[(size_t)j * p_null + k] * U_S[(size_t)r0 * p_null + k];
                        gu[j] = acc;
                    }
                    double u_gu = 0.0;
                    for (int j = 0; j < p_null; ++j) u_gu += U_S[(size_t)r0 * p_null + j] * gu[j];
                    for (int j1 = 0; j1 < p_null; ++j1) {
                        double u1 = U_S[(size_t)r0 * p_null + j1];
                        for (int j2 = 0; j2 < p_null; ++j2) {
                            double u2 = U_S[(size_t)r0 * p_null + j2];
                            G_sig[(size_t)j1 * p_null + j2] -= (u1 * gu[j2] + gu[j1] * u2 - u_gu * u1 * u2);
                        }
                    }
                    r0++;
                }

                /* Multi-factor nuisance saturation guard: in models with nuisance covariates (p_null >= 2),
                 * require n_obs > r0 so nuisance parameters leave >= 1 observed degree of freedom and cannot
                 * interpolate eta_obs (e.g. F4b 2-obs protein with [intercept, cov], or 1-obs-per-donor)! */
                if (p_null >= 2 && n_obs <= r0) {
                    free(lrt_i_heap); free(lrt_d_heap); free(Y_p); free(Q_p); free(sig2_p); free(alpha_p); free(pi_p);
                    continue;
                }

                /* Exact Farkas recession-ray peeling on unanchored missing-run nuisance directions:
                 * Missing runs may ONLY be deactivated (profiled to mu_s -> -inf, P_miss -> 1) along directions
                 * d in span(U_S)^perp satisfying (X_null d)_r <= 0 on ALL remaining active missing runs r with
                 * strict inequality < 0 on the deactivated subset (e.g. missing paired donors, batches, TMT plexes).
                 * Any coupled mixed-sign unanchored nuisance direction (e.g. z = [0,..,0, +1, -1]) admitting no
                 * non-positive recession ray is retained explicitly inside Z_red for exact profile optimisation. */
                const int q_unanc = p_null - r0;
                int r_rem = 0;
                double *U_rem = matrices + 2 * square;
                if (q_unanc > 0) {
                    /* Construct orthonormal basis U_perp (q_unanc x p_null) of span(U_S)^perp */
                    double *U_perp = matrices + 3 * square;
                    int n_up = 0;
                    int *up_used = flags + 1 * width;
                    memset(up_used, 0, width * sizeof(*up_used));
                    for (int step = 0; step < p_null && n_up < q_unanc; ++step) {
                        int best_j = -1;
                        double best_rem2 = -1.0;
                        for (int j = 0; j < p_null; ++j) {
                            if (up_used[j]) continue;
                            double proj2 = 0.0;
                            for (int k = 0; k < r0; ++k) proj2 += U_S[(size_t)k * p_null + j] * U_S[(size_t)k * p_null + j];
                            for (int l = 0; l < n_up; ++l) proj2 += U_perp[(size_t)l * p_null + j] * U_perp[(size_t)l * p_null + j];
                            double rem2 = 1.0 - proj2;
                            if (rem2 > best_rem2 + 1e-10) { best_rem2 = rem2; best_j = j; }
                        }
                        if (best_j < 0 || best_rem2 <= 1e-14) break;
                        up_used[best_j] = 1;
                        double *uv = vectors;
                        for (int j = 0; j < p_null; ++j) uv[j] = (j == best_j) ? 1.0 : 0.0;
                        for (int pass = 0; pass < 2; ++pass) {
                            for (int k = 0; k < r0; ++k) {
                                double dot = 0.0;
                                for (int j = 0; j < p_null; ++j) dot += U_S[(size_t)k * p_null + j] * uv[j];
                                for (int j = 0; j < p_null; ++j) uv[j] -= dot * U_S[(size_t)k * p_null + j];
                            }
                            for (int l = 0; l < n_up; ++l) {
                                double dot = 0.0;
                                for (int j = 0; j < p_null; ++j) dot += U_perp[(size_t)l * p_null + j] * uv[j];
                                for (int j = 0; j < p_null; ++j) uv[j] -= dot * U_perp[(size_t)l * p_null + j];
                            }
                        }
                        double un2 = 0.0;
                        for (int j = 0; j < p_null; ++j) un2 += uv[j] * uv[j];
                        if (un2 <= 1e-16) continue;
                        double inv_un = 1.0 / sqrt(un2);
                        double sgn = (uv[best_j] >= 0.0) ? 1.0 : -1.0;
                        for (int j = 0; j < p_null; ++j) U_perp[(size_t)n_up * p_null + j] = sgn * uv[j] * inv_un;
                        n_up++;
                    }

                    for (int peel_it = 0; peel_it <= n_up && n_up > 0; ++peel_it) {
                        int m_unanc = 0;
                        for (int s = 0; s < N; ++s) {
                            if (!active[s] || sig_run[s]) continue;
                            double row2 = 0.0;
                            for (int j = 0; j < p_null; ++j) {
                                double xv = X_null[(size_t)s * p_null + j];
                                row2 += xv * xv;
                            }
                            double *b_row = vectors + 2 * width;
                            double b_n2 = 0.0;
                            for (int l = 0; l < n_up; ++l) {
                                double dot = 0.0;
                                for (int j = 0; j < p_null; ++j) dot += X_null[(size_t)s * p_null + j] * U_perp[(size_t)l * p_null + j];
                                b_row[l] = dot;
                                b_n2 += dot * dot;
                            }
                            if (sqrt(b_n2) > 1e-9 * (1.0 + sqrt(row2))) {
                                miss_s[m_unanc] = s;
                                for (int l = 0; l < n_up; ++l) B_miss[m_unanc * n_up + l] = b_row[l];
                                m_unanc++;
                            }
                        }
                        r_rem = 0;
                        if (m_unanc == 0) break;

                        int *b_used = flags + 2 * width;
                        double max_bcol = 0.0;
                        for (int l = 0; l < n_up; ++l) {
                            b_used[l] = 0;
                            double cn2 = 0.0;
                            for (int i = 0; i < m_unanc; ++i) {
                                double v = B_miss[i * n_up + l];
                                W_B[(size_t)l * wb_stride + i] = v;
                                cn2 += v * v;
                            }
                            if (sqrt(cn2) > max_bcol) max_bcol = sqrt(cn2);
                        }
                        const double b_tol = 1e-10 * (max_bcol > 1e-24 ? max_bcol : 1.0);
                        double *V_B = matrices + 4 * square;
                        int r_B = 0;
                        for (int step = 0; step < n_up; ++step) {
                            int best_l = -1;
                            double best_cn2 = -1.0;
                            for (int l = 0; l < n_up; ++l) {
                                if (b_used[l]) continue;
                                double cn2 = 0.0;
                                for (int i = 0; i < m_unanc; ++i) {
                                    double v = W_B[(size_t)l * wb_stride + i];
                                    cn2 += v * v;
                                }
                                if (cn2 > best_cn2 + 1e-12) { best_cn2 = cn2; best_l = l; }
                            }
                            if (best_l < 0 || sqrt(best_cn2) <= b_tol) break;
                            b_used[best_l] = 1;
                            for (int i = 0; i < m_unanc; ++i) qv[i] = W_B[(size_t)best_l * wb_stride + i];
                            for (int pass = 0; pass < 2; ++pass) {
                                for (int c = 0; c < r_B; ++c) {
                                    double dot = 0.0;
                                    for (int i = 0; i < m_unanc; ++i) dot += Q_B[(size_t)c * m_unanc + i] * qv[i];
                                    for (int i = 0; i < m_unanc; ++i) qv[i] -= dot * Q_B[(size_t)c * m_unanc + i];
                                }
                            }
                            double qn2 = 0.0;
                            for (int i = 0; i < m_unanc; ++i) qn2 += qv[i] * qv[i];
                            double qn = sqrt(qn2);
                            if (qn <= b_tol) continue;
                            for (int i = 0; i < m_unanc; ++i) Q_B[(size_t)r_B * m_unanc + i] = qv[i] / qn;
                            for (int l = 0; l < n_up; ++l) {
                                if (b_used[l]) continue;
                                double dot = 0.0;
                                for (int i = 0; i < m_unanc; ++i) dot += Q_B[(size_t)r_B * m_unanc + i] * W_B[(size_t)l * wb_stride + i];
                                for (int i = 0; i < m_unanc; ++i) W_B[(size_t)l * wb_stride + i] -= dot * Q_B[(size_t)r_B * m_unanc + i];
                            }

                            double *vr = vectors + 3 * width;
                            for (int l = 0; l < n_up; ++l) {
                                double dot = 0.0;
                                for (int i = 0; i < m_unanc; ++i) dot += B_miss[i * n_up + l] * Q_B[(size_t)r_B * m_unanc + i];
                                vr[l] = dot;
                            }
                            for (int pass = 0; pass < 2; ++pass) {
                                for (int c = 0; c < r_B; ++c) {
                                    double dot = 0.0;
                                    for (int l = 0; l < n_up; ++l) dot += V_B[c * n_up + l] * vr[l];
                                    for (int l = 0; l < n_up; ++l) vr[l] -= dot * V_B[c * n_up + l];
                                }
                            }
                            double vn2 = 0.0;
                            for (int l = 0; l < n_up; ++l) vn2 += vr[l] * vr[l];
                            if (sqrt(vn2) <= b_tol) continue;
                            double inv_vn = 1.0 / sqrt(vn2);
                            for (int l = 0; l < n_up; ++l) V_B[r_B * n_up + l] = vr[l] * inv_vn;
                            r_B++;
                        }
                        if (r_B == 0) break;

                        int deactivated_any = 0;
                        if (r_B == 1) {
                            double qmin = 1e300, qmax = -1e300;
                            for (int i = 0; i < m_unanc; ++i) {
                                double v = Q_B[i];
                                if (v < qmin) qmin = v;
                                if (v > qmax) qmax = v;
                            }
                            if (qmax <= 1e-11 || qmin >= -1e-11) {
                                for (int i = 0; i < m_unanc; ++i) {
                                    if (fabs(Q_B[i]) > 1e-9) {
                                        active[miss_s[i]] = 0;
                                        n_act--;
                                        deactivated_any = 1;
                                    }
                                }
                            }
                        } else {
                            for (int i = 0; i < m_unanc; ++i) {
                                double acc = 0;
                                for (int c=0;c<r_B;c++) {
                                    double v=Q_B[(size_t)c*m_unanc+i];
                                    acc+=v*v;
                                }
                                G_qq[i]=acc;
                            }
                            for (int k_t = 0; k_t < m_unanc; ++k_t) {
                                if (G_qq[k_t] <= 1e-16) continue;
                                double *g_dual = vectors + 4 * width;
                                for (int i = 0; i < m_unanc; ++i) u_nn[i] = (i == k_t) ? 1.0 : 0.0;
                                for (int c = 0; c < r_B; ++c) g_dual[c] = Q_B[(size_t)c * m_unanc + k_t];
                                for (int sw = 0; sw < 300; ++sw) {
                                    double max_du = 0.0;
                                    for (int i = 0; i < m_unanc; ++i) {
                                        if (i == k_t) continue;
                                        double gii = G_qq[i];
                                        if (gii <= 1e-18) continue;
                                        double qig = 0.0;
                                        for (int c = 0; c < r_B; ++c) qig += Q_B[(size_t)c * m_unanc + i] * g_dual[c];
                                        double u_new = u_nn[i] - qig / gii;
                                        if (u_new < 0.0) u_new = 0.0;
                                        double du = u_new - u_nn[i];
                                        if (fabs(du) > 0.0) {
                                            u_nn[i] = u_new;
                                            for (int c = 0; c < r_B; ++c) g_dual[c] += du * Q_B[(size_t)c * m_unanc + i];
                                            if (fabs(du) > max_du) max_du = fabs(du);
                                        }
                                    }
                                    if (max_du < 1e-14) break;
                                }
                                double gn2 = 0.0;
                                for (int c = 0; c < r_B; ++c) gn2 += g_dual[c] * g_dual[c];
                                double gn = sqrt(gn2);
                                if (gn > 1e-6) {
                                    double max_pos = -1e300;
                                    double val_kt = 0.0;
                                    for (int i = 0; i < m_unanc; ++i) {
                                        double rv = 0.0;
                                        for (int c = 0; c < r_B; ++c) rv -= Q_B[(size_t)c * m_unanc + i] * (g_dual[c] / gn);
                                        ray_v[i] = rv;
                                        if (rv > max_pos) max_pos = rv;
                                        if (i == k_t) val_kt = rv;
                                    }
                                    if (max_pos <= 1e-9 && val_kt < -1e-6) {
                                        for (int i = 0; i < m_unanc; ++i) {
                                            if (ray_v[i] < -1e-7) {
                                                active[miss_s[i]] = 0;
                                                n_act--;
                                                deactivated_any = 1;
                                            }
                                        }
                                        if (deactivated_any) break;
                                    }
                                }
                            }
                        }
                        if (!deactivated_any) {
                            r_rem = r_B;
                            for (int c = 0; c < r_B; ++c) {
                                for (int j = 0; j < p_null; ++j) {
                                    double acc = 0.0;
                                    for (int l = 0; l < n_up; ++l) acc += V_B[c * n_up + l] * U_perp[(size_t)l * p_null + j];
                                    U_rem[(size_t)c * p_null + j] = acc;
                                }
                            }
                            break;
                        }
                    }
                }
                if (n_act < 2) {
                    free(lrt_i_heap); free(lrt_d_heap); free(Y_p); free(Q_p); free(sig2_p); free(alpha_p); free(pi_p);
                    continue;
                }

                const int p0_tot = r0 + r_rem;
                const int z_stride = (p0_tot > 0) ? p0_tot : 1;
                for (int s = 0; s < N; ++s) {
                    for (int k = 0; k < r0; ++k) {
                        double acc = 0.0;
                        for (int j = 0; j < p_null; ++j) acc += X_null[(size_t)s * p_null + j] * U_S[(size_t)k * p_null + j];
                        Z_red[s * z_stride + k] = acc;
                    }
                    for (int c = 0; c < r_rem; ++c) {
                        double acc = 0.0;
                        for (int j = 0; j < p_null; ++j) acc += X_null[(size_t)s * p_null + j] * U_rem[(size_t)c * p_null + j];
                        Z_red[s * z_stride + (r0 + c)] = acc;
                    }
                }
                p0_loc = p0_tot;
                r0_anc = r0;
                X0_use = Z_red;
            }

            /* Contrast estimability check on anchored active runs: ||(I - P_{Z_red, A}) v_contrast_A||_2 > 1e-7 * ||v_c|| */
            for (int s = 0; s < N; ++s) rc_vec[s] = active[s] ? v_contrast[s] : 0.0;
            if (p0_loc > 0) {
                double *G_A = matrices + 5 * square, *rhs_A = vectors + 5 * width, *th_A = vectors + 6 * width;
                for (int a = 0; a < p0_loc; ++a) {
                    double acc_r = 0.0;
                    for (int s = 0; s < N; ++s) {
                        if (!active[s]) continue;
                        acc_r += X0_use[s * p0_loc + a] * v_contrast[s];
                    }
                    rhs_A[a] = acc_r;
                    for (int b = 0; b < p0_loc; ++b) {
                        double acc_g = 0.0;
                        for (int s = 0; s < N; ++s) {
                            if (!active[s]) continue;
                            acc_g += X0_use[s * p0_loc + a] * X0_use[s * p0_loc + b];
                        }
                        G_A[a * p0_loc + b] = acc_g;
                    }
                }
                if (solve_small_sym(p0_loc, G_A, rhs_A, th_A) != 0) {
                    free(lrt_i_heap); free(lrt_d_heap); free(Y_p); free(Q_p); free(sig2_p); free(alpha_p); free(pi_p);
                    continue;
                }
                for (int s = 0; s < N; ++s) {
                    if (!active[s]) continue;
                    double proj = 0.0;
                    for (int a = 0; a < p0_loc; ++a) proj += X0_use[s * p0_loc + a] * th_A[a];
                    rc_vec[s] -= proj;
                }
            }
            double rc_n2 = 0.0;
            for (int s = 0; s < N; ++s) if (active[s]) rc_n2 += rc_vec[s] * rc_vec[s];
            if (!(sqrt(rc_n2) > 1e-7 * vc_tot_norm)) {
                free(lrt_i_heap); free(lrt_d_heap); free(Y_p); free(Q_p); free(sig2_p); free(alpha_p); free(pi_p);
                continue;
            }
        }

        double tau_sq = tau_tilde_sq[g];
        if (!(isfinite(tau_sq) && tau_sq > 1e-12)) {
            if (out_status) out_status[g] = -2;
            free(lrt_i_heap); free(lrt_d_heap); free(Y_p); free(Q_p); free(sig2_p); free(alpha_p); free(pi_p);
            continue;
        }

        double logdet_Sigma = 0.0;
        int bad_sigma_entry = 0;
        for (int a = 0; a < n_obs; ++a) {
            int sa = obs_idx[a];
            for (int bb = 0; bb < n_obs; ++bb) {
                int sb = obs_idx[bb];
                double val = 0.0;
                if (use_full_schur) {
                    val = gamma_scale * V_tech_full[((size_t)g * (size_t)N + (size_t)sa) * (size_t)N + (size_t)sb];
                } else if (a == bb) {
                    val = gamma_scale * v_tech_diag[(size_t)g * (size_t)N + (size_t)sa];
                }
                if (!isfinite(val)) { bad_sigma_entry = 1; break; }
                if (a == bb) val += tau_sq;
                Sigma_obs[(size_t)a * n_obs + bb] = val;
            }
            if (bad_sigma_entry) break;
        }
        if (bad_sigma_entry || inv_and_logdet_spd(n_obs, Sigma_obs, Sigma_inv, &logdet_Sigma) != 0) {
            if (out_status) out_status[g] = -2;
            free(lrt_i_heap); free(lrt_d_heap); free(Y_p); free(Q_p); free(sig2_p); free(alpha_p); free(pi_p);
            continue;
        }
        const double const_term1 = -0.5 * ((double)n_obs * log(6.2831853071795864769) + logdet_Sigma);

        for (int a = 0; a < n_obs; ++a) {
            double vp = tau_sq - (tau_sq * tau_sq) * Sigma_inv[(size_t)a * n_obs + a];
            v_post_obs[a] = (vp > 1e-12) ? vp : 1e-12;
            for (int bb = 0; bb < n_obs; ++bb) {
                J_c[(size_t)a * n_obs + bb] = ((a == bb) ? 1.0 : 0.0) - tau_sq * Sigma_inv[(size_t)a * n_obs + bb];
            }
        }

        const int p1_loc = p0_loc + 1;
        for (int s = 0; s < N; ++s) {
            for (int j = 0; j < p0_loc; ++j) X_full[s * p1_loc + j] = X0_use[s * p0_loc + j];
            X_full[s * p1_loc + p0_loc] = v_contrast[s];
        }

        double *b0 = vectors + 7 * width, *b1 = vectors + 8 * width;
        memset(b0, 0, width * sizeof(*b0));
        const double *eta_obs_g = &eta_obs[(size_t)g * (size_t)N];
        if (is_v5_unit_baseline) {
            b0[0] = y_sum / (double)n_obs;
        } else if (p0_loc > 0) {
            /* Exact observed-run GLS warm start: (Z_obs^T Sigma_inv Z_obs) b0 = Z_obs^T Sigma_inv eta_obs */
            double *A_gls = matrices + 6 * square, *u_gls = vectors + 9 * width;
            for (int a = 0; a < n_obs; ++a) {
                double acc = 0.0;
                for (int bb = 0; bb < n_obs; ++bb) acc += Sigma_inv[(size_t)a * n_obs + bb] * eta_obs_g[obs_idx[bb]];
                si_eta[a] = acc;
            }
            for (int j1 = 0; j1 < p0_loc; ++j1) {
                double ur = 0.0;
                for (int a = 0; a < n_obs; ++a) ur += X0_use[obs_idx[a] * p0_loc + j1] * si_eta[a];
                u_gls[j1] = ur;
                for (int j2 = 0; j2 < p0_loc; ++j2) {
                    double ar = 0.0;
                    for (int a = 0; a < n_obs; ++a) {
                        double xa = X0_use[obs_idx[a] * p0_loc + j1];
                        for (int bb = 0; bb < n_obs; ++bb) {
                            ar += xa * Sigma_inv[(size_t)a * n_obs + bb] * X0_use[obs_idx[bb] * p0_loc + j2];
                        }
                    }
                    if (j1 == j2) ar += 1e-10;
                    A_gls[j1 * p0_loc + j2] = ar;
                }
            }
            if (solve_small_sym(p0_loc, A_gls, u_gls, b0) != 0) {
                memset(b0, 0, width * sizeof(*b0));
            }
        }
        double ll0 = NAN, ll1 = NAN;
        int opt_ok[2] = {0, 0};

        for (int mode = 0; mode < 2; ++mode) {
            int p = (mode == 0) ? p0_loc : p1_loc;
            double *b_vec = (mode == 0) ? b0 : b1;
            const double *X_des = (mode == 0) ? X0_use : X_full;
            if (mode == 0 && p == 0) {
                double z_b[1] = {0.0};
                memset(z_X, 0, (size_t)N * sizeof(double));
                ll0 = eval_protein_obj_grad_hess_pooled_c(
                    1, z_b, z_X, 0, ridge_prec, n_obs, obs_idx, pos_in_obs, active,
                    eta_obs_g, Sigma_inv, const_term1, tau_sq, J_c, v_post_obs,
                    Y_p, Q_p, alpha_p, pi_p, sig2_p, Ku, N, use_ascertainment, rho_eff_g,
                    dpc_alpha, dpc_beta, dpc_pi0, decoy_mu, decoy_var, gh_z, gh_log_w, Q,
                    0, NULL, NULL
                );
                opt_ok[0] = isfinite(ll0) ? 1 : 0;
                continue;
            }
            if (mode == 1) {
                for (int j = 0; j < p0_loc; ++j) b1[j] = b0[j];
                b1[p0_loc] = 0.0;
            }

            double *g_cur = vectors + 10 * width, *H_cur = matrices + 7 * square;
            double ll_cur = eval_protein_obj_grad_hess_pooled_c(
                p, b_vec, X_des, mode == 1, ridge_prec, n_obs, obs_idx, pos_in_obs, active,
                eta_obs_g, Sigma_inv, const_term1, tau_sq, J_c, v_post_obs,
                Y_p, Q_p, alpha_p, pi_p, sig2_p, Ku, N, use_ascertainment, rho_eff_g,
                dpc_alpha, dpc_beta, dpc_pi0, decoy_mu, decoy_var, gh_z, gh_log_w, Q,
                1, g_cur, H_cur
            );
            if (!isfinite(ll_cur)) break;

            double *b_hist1 = vectors + 11 * width, *b_hist2 = vectors + 12 * width, *b_before = vectors + 13 * width;
            int has_h1 = 0, has_h2 = 0;
            for (int it = 0; it < 80; ++it) {
                memcpy(b_before, b_vec, (size_t)p * sizeof(double));
                int cycle2_hit = 0;
                double max_g = 0.0;
                for (int j = 0; j < p; ++j) {
                    if (!isfinite(g_cur[j])) { max_g = NAN; break; }
                    if (fabs(g_cur[j]) > max_g) max_g = fabs(g_cur[j]);
                }
                if (!isfinite(max_g)) break;
                if (max_g < (is_v5_unit_baseline ? 1e-10 : 1e-12)) { opt_ok[mode] = 1; break; }

                double *H_inv_tmp = matrices + 8 * square, *step = vectors + 14 * width;
                int step_ok = 0;
                int exact_spd = 0;
                double gdot = 0.0;
                if (inv_and_logdet_spd(p, H_cur, H_inv_tmp, NULL) == 0) {
                    for (int j = 0; j < p; ++j) {
                        double acc = 0.0;
                        for (int k = 0; k < p; ++k) acc += H_inv_tmp[(size_t)j * p + k] * g_cur[k];
                        step[j] = acc;
                        gdot += g_cur[j] * acc;
                    }
                    if (isfinite(gdot) && gdot >= 0.0) {
                        step_ok = 1;
                        exact_spd = 1;
                    }
                }
                if (!step_ok) {
                    double *H_opt = matrices + 9 * square;
                    (void)eval_protein_obj_grad_hess_pooled_c(
                        p, b_vec, X_des, mode == 1, ridge_prec, n_obs, obs_idx, pos_in_obs, active,
                        eta_obs_g, Sigma_inv, const_term1, tau_sq, J_c, v_post_obs,
                        Y_p, Q_p, alpha_p, pi_p, sig2_p, Ku, N, use_ascertainment, rho_eff_g,
                        dpc_alpha, dpc_beta, dpc_pi0, decoy_mu, decoy_var, gh_z, gh_log_w, Q,
                        0, NULL, H_opt
                    );
                    for (int j = 0; j < p; ++j) H_opt[(size_t)j * p + j] += 1e-10;
                    if (solve_small_sym(p, H_opt, g_cur, step) == 0) {
                        gdot = 0.0;
                        for (int j = 0; j < p; ++j) gdot += g_cur[j] * step[j];
                        if (isfinite(gdot) && gdot > 0.0) step_ok = 1;
                    }
                    if (!step_ok) {
                        gdot = 0.0;
                        for (int j = 0; j < p; ++j) {
                            step[j] = g_cur[j];
                            gdot += g_cur[j] * g_cur[j];
                        }
                    }
                }

                double max_s = 0.0;
                for (int j = 0; j < p; ++j) if (fabs(step[j]) > max_s) max_s = fabs(step[j]);
                if (exact_spd && (gdot < (is_v5_unit_baseline ? 1e-13 : 1e-22) || max_s < (is_v5_unit_baseline ? 1e-10 : 1e-12))) {
                    opt_ok[mode] = 1;
                    break;
                }
                if (max_s > 4.0) {
                    double sc_s = 4.0 / max_s;
                    for (int j = 0; j < p; ++j) step[j] *= sc_s;
                    gdot *= sc_s;
                    max_s = 4.0;
                }

                double als = 1.0;
                int improved = 0;
                double *b_try = vectors + 15 * width, *g_try = vectors + 16 * width, *H_try = matrices + 10 * square;
                for (int ls = 0; ls < 24; ++ls) {
                    for (int j = 0; j < p; ++j) b_try[j] = b_vec[j] + als * step[j];
                    if (ls == 0) {
                        double ll_try = eval_protein_obj_grad_hess_pooled_c(
                            p, b_try, X_des, mode == 1, ridge_prec, n_obs, obs_idx, pos_in_obs, active,
                            eta_obs_g, Sigma_inv, const_term1, tau_sq, J_c, v_post_obs,
                            Y_p, Q_p, alpha_p, pi_p, sig2_p, Ku, N, use_ascertainment, rho_eff_g,
                            dpc_alpha, dpc_beta, dpc_pi0, decoy_mu, decoy_var, gh_z, gh_log_w, Q,
                            1, g_try, H_try
                        );
                        double try_max_g = 0.0;
                        for (int j = 0; j < p; ++j) {
                            if (!isfinite(g_try[j])) { try_max_g = NAN; break; }
                            if (fabs(g_try[j]) > try_max_g) try_max_g = fabs(g_try[j]);
                        }
                        double ulp_tol = 1e-13 * (1.0 + fabs(ll_cur));
                        if (isfinite(ll_try) && isfinite(try_max_g) &&
                            (ll_try >= ll_cur || (exact_spd && gdot < 1e-9 && ll_try >= ll_cur - ulp_tol && try_max_g < max_g))) {
                            memcpy(b_vec, b_try, (size_t)p * sizeof(double));
                            memcpy(g_cur, g_try, (size_t)p * sizeof(double));
                            memcpy(H_cur, H_try, (size_t)p * (size_t)p * sizeof(double));
                            ll_cur = ll_try;
                            improved = 2;
                            break;
                        }
                    } else {
                        int b_moved = 0;
                        for (int j = 0; j < p; ++j) {
                            if (b_try[j] != b_vec[j]) { b_moved = 1; break; }
                        }
                        if (!b_moved) break;
                        double ll_try = eval_protein_obj_grad_hess_pooled_c(
                            p, b_try, X_des, mode == 1, ridge_prec, n_obs, obs_idx, pos_in_obs, active,
                            eta_obs_g, Sigma_inv, const_term1, tau_sq, J_c, v_post_obs,
                            Y_p, Q_p, alpha_p, pi_p, sig2_p, Ku, N, use_ascertainment, rho_eff_g,
                            dpc_alpha, dpc_beta, dpc_pi0, decoy_mu, decoy_var, gh_z, gh_log_w, Q,
                            0, NULL, NULL
                        );
                        if (isfinite(ll_try) && ll_try >= ll_cur) {
                            memcpy(b_vec, b_try, (size_t)p * sizeof(double));
                            ll_cur = ll_try;
                            improved = 1;
                            break;
                        }
                    }
                    als *= 0.5;
                }

                if (improved == 1) {
                    ll_cur = eval_protein_obj_grad_hess_pooled_c(
                        p, b_vec, X_des, mode == 1, ridge_prec, n_obs, obs_idx, pos_in_obs, active,
                        eta_obs_g, Sigma_inv, const_term1, tau_sq, J_c, v_post_obs,
                        Y_p, Q_p, alpha_p, pi_p, sig2_p, Ku, N, use_ascertainment, rho_eff_g,
                        dpc_alpha, dpc_beta, dpc_pi0, decoy_mu, decoy_var, gh_z, gh_log_w, Q,
                        1, g_cur, H_cur
                    );
                    if (!isfinite(ll_cur)) break;
                }
                if (improved > 0) {
                    if (has_h1) {
                        int same2 = 1;
                        for (int j = 0; j < p; ++j) if (b_vec[j] != b_hist1[j]) { same2 = 0; break; }
                        if (same2) cycle2_hit = 1;
                    }
                    if (!cycle2_hit && has_h2) {
                        int same3 = 1;
                        for (int j = 0; j < p; ++j) if (b_vec[j] != b_hist2[j]) { same3 = 0; break; }
                        if (same3) cycle2_hit = 1;
                    }
                    if (has_h1) {
                        memcpy(b_hist2, b_hist1, (size_t)p * sizeof(double));
                        has_h2 = 1;
                    }
                    memcpy(b_hist1, b_before, (size_t)p * sizeof(double));
                    has_h1 = 1;
                }

                double post_max_g = 0.0;
                for (int j = 0; j < p; ++j) {
                    if (!isfinite(g_cur[j])) { post_max_g = NAN; break; }
                    if (fabs(g_cur[j]) > post_max_g) post_max_g = fabs(g_cur[j]);
                }
                const double post_g_tol = is_v5_unit_baseline ? 1e-10 : 1e-12;
                const double post_gdot_tol = is_v5_unit_baseline ? 1e-10 : 1e-22;
                const double post_step_tol = is_v5_unit_baseline ? 1e-11 : 1e-12;
                if (isfinite(post_max_g) && (post_max_g < post_g_tol || (exact_spd && (!improved || als * max_s < post_step_tol) && gdot < post_gdot_tol))) {
                    opt_ok[mode] = 1;
                    break;
                }
                if (!improved || cycle2_hit || it == 79) {
                    /* ISS-06: Terminal sub-ULP damped exact-Newton polish + curvature-scaled IEEE-754 stationarity check */
                    double cur_max_g = post_max_g;
                    for (int pol_it = 0; pol_it < 4 && isfinite(cur_max_g); ++pol_it) {
                        double *H_inv_p = matrices + 11 * square, *step_p = vectors + 17 * width;
                        double gdot_p = 0.0;
                        if (inv_and_logdet_spd(p, H_cur, H_inv_p, NULL) != 0) break;
                        for (int j = 0; j < p; ++j) {
                            double acc = 0.0;
                            for (int k = 0; k < p; ++k) acc += H_inv_p[(size_t)j * p + k] * g_cur[k];
                            step_p[j] = acc;
                            gdot_p += g_cur[j] * acc;
                        }
                        if (!(isfinite(gdot_p) && gdot_p >= 0.0 && gdot_p < 1e-6)) break;
                        double als_p = 1.0;
                        double pol_tol = 1e-12 * fmin(1.0 + fabs(ll_cur), 1e3);
                        int pol_ok = 0;
                        for (int ps = 0; ps < 6; ++ps, als_p *= 0.5) {
                            int b_moved = 0;
                            for (int j = 0; j < p; ++j) {
                                b_try[j] = b_vec[j] + als_p * step_p[j];
                                if (b_try[j] != b_vec[j]) b_moved = 1;
                            }
                            if (!b_moved) break;
                            double ll_try = eval_protein_obj_grad_hess_pooled_c(
                                p, b_try, X_des, mode == 1, ridge_prec, n_obs, obs_idx, pos_in_obs, active,
                                eta_obs_g, Sigma_inv, const_term1, tau_sq, J_c, v_post_obs,
                                Y_p, Q_p, alpha_p, pi_p, sig2_p, Ku, N, use_ascertainment, rho_eff_g,
                                dpc_alpha, dpc_beta, dpc_pi0, decoy_mu, decoy_var, gh_z, gh_log_w, Q,
                                1, g_try, H_try
                            );
                            double try_max_g = 0.0;
                            for (int j = 0; j < p; ++j) {
                                if (!isfinite(g_try[j])) { try_max_g = NAN; break; }
                                if (fabs(g_try[j]) > try_max_g) try_max_g = fabs(g_try[j]);
                            }
                            if (isfinite(ll_try) && isfinite(try_max_g) &&
                                ll_try >= ll_cur - pol_tol && try_max_g <= 0.90 * cur_max_g) {
                                memcpy(b_vec, b_try, (size_t)p * sizeof(double));
                                memcpy(g_cur, g_try, (size_t)p * sizeof(double));
                                memcpy(H_cur, H_try, (size_t)p * (size_t)p * sizeof(double));
                                ll_cur = ll_try;
                                cur_max_g = try_max_g;
                                pol_ok = 1;
                                break;
                            }
                        }
                        if (!pol_ok || cur_max_g < post_g_tol) break;
                    }
                    double *H_inv_f = matrices + 12 * square;
                    double gdot_f = 0.0, max_s_f = 0.0, max_b = 0.0;
                    for (int j = 0; j < p; ++j) if (fabs(b_vec[j]) > max_b) max_b = fabs(b_vec[j]);
                    if (isfinite(cur_max_g) && inv_and_logdet_spd(p, H_cur, H_inv_f, NULL) == 0) {
                        for (int j = 0; j < p; ++j) {
                            double acc = 0.0;
                            for (int k = 0; k < p; ++k) acc += H_inv_f[(size_t)j * p + k] * g_cur[k];
                            gdot_f += g_cur[j] * acc;
                            if (fabs(acc) > max_s_f) max_s_f = fabs(acc);
                        }
                        if (isfinite(gdot_f) && gdot_f >= 0.0 &&
                            (cur_max_g < post_g_tol ||
                             (cur_max_g <= 1e-6 && gdot_f <= 1e-14 &&
                              max_s_f <= 1e-9 * (1.0 + fmin(max_b, 1e3))))) {
                            opt_ok[mode] = 1;
                        }
                    }
                    break;
                }
            }
            if (mode == 0) ll0 = ll_cur;
            else ll1 = ll_cur;
        }

        if (!opt_ok[0] || !opt_ok[1] || !isfinite(ll0) || !isfinite(ll1)) {
            if (out_status) out_status[g] = -3;
            free(lrt_i_heap); free(lrt_d_heap); free(Y_p); free(Q_p); free(sig2_p); free(alpha_p); free(pi_p);
            continue;
        }

        double *g1_fin = vectors + 18 * width, *H1_exact = matrices + 13 * square, *H1_inv = matrices + 14 * square;
        double ll1_chk = eval_protein_obj_grad_hess_pooled_c(
            p1_loc, b1, X_full, 1, ridge_prec, n_obs, obs_idx, pos_in_obs, active,
            eta_obs_g, Sigma_inv, const_term1, tau_sq, J_c, v_post_obs,
            Y_p, Q_p, alpha_p, pi_p, sig2_p, Ku, N, use_ascertainment, rho_eff_g,
            dpc_alpha, dpc_beta, dpc_pi0, decoy_mu, decoy_var, gh_z, gh_log_w, Q,
            1, g1_fin, H1_exact
        );
        int h1_spd_ok = isfinite(ll1_chk) && (inv_and_logdet_spd(p1_loc, H1_exact, H1_inv, NULL) == 0);
        if (!h1_spd_ok && isfinite(ll1_chk) && p0_loc > r0_anc) {
            /* Guard flat-pi0 tail shoulder on retained coupled missing-run nuisance directions */
            double *H1_opt = matrices + 15 * square;
            (void)eval_protein_obj_grad_hess_pooled_c(
                p1_loc, b1, X_full, 1, ridge_prec, n_obs, obs_idx, pos_in_obs, active,
                eta_obs_g, Sigma_inv, const_term1, tau_sq, J_c, v_post_obs,
                Y_p, Q_p, alpha_p, pi_p, sig2_p, Ku, N, use_ascertainment, rho_eff_g,
                dpc_alpha, dpc_beta, dpc_pi0, decoy_mu, decoy_var, gh_z, gh_log_w, Q,
                0, NULL, H1_opt
            );
            for (int k = r0_anc; k < p0_loc; ++k) H1_opt[k * p1_loc + k] += 1e-10;
            h1_spd_ok = (inv_and_logdet_spd(p1_loc, H1_opt, H1_inv, NULL) == 0);
        }
        double estimate = b1[p1_loc-1], v_se = h1_spd_ok ? H1_inv[p1_loc*p1_loc-1] : NAN;
        free(lrt_i_heap); free(lrt_d_heap); free(Y_p); free(Q_p); free(sig2_p); free(alpha_p); free(pi_p);

        if (!h1_spd_ok) {
            if (out_status) out_status[g] = -4;
            continue;
        }

        if (!(isfinite(v_se) && v_se > 0.0)) {
            if (out_status) out_status[g] = -4;
            continue;
        }

        double raw_lrt = 2.0 * (ll1_chk - ll0);
        if (!isfinite(raw_lrt) || raw_lrt < -1e-6 || !isfinite(estimate)) {
            if (out_status) out_status[g] = -4;
            continue;
        }

        out_delta[g] = estimate;
        out_se[g] = sqrt(v_se);
        out_lrt[g] = (raw_lrt > 0.0) ? raw_lrt : 0.0;
        if (out_status) out_status[g] = 0;
    }

    return alloc_err ? -2 : 0;
}

int ice_lrt_v6_c(
    const double *Y_ion,
    const double *Q_sub,
    const double *alpha_ion,
    const double *pi_ion,
    const double *sigma2_cell,
    const int *keep_ion,
    const int *prot_starts,
    const int *prot_ends,
    int M,
    const double *eta_obs,
    const double *v_tech_diag,
    const double *V_tech_full,
    int use_full_schur,
    int use_ascertainment,
    double rho_miss,
    const int *obs_runs,
    const double *tau_tilde_sq,
    double gamma_scale,
    const double *dpc_alpha,
    const double *dpc_beta,
    const double *dpc_pi0,
    const double *decoy_mu,
    const double *decoy_var,
    const double *X_null,
    int p_null,
    const double *v_contrast,
    double tau_delta,
    const double *gh_z,
    const double *gh_log_w,
    int Q,
    int G,
    int N,
    double *out_delta,
    double *out_se,
    double *out_lrt,
    int *out_status
) {
    return ice_lrt_v6_perprot_c(
        Y_ion, Q_sub, alpha_ion, pi_ion, sigma2_cell, keep_ion, prot_starts, prot_ends, M,
        eta_obs, v_tech_diag, V_tech_full, use_full_schur, use_ascertainment, rho_miss, NULL,
        obs_runs, tau_tilde_sq, gamma_scale, dpc_alpha, dpc_beta, dpc_pi0,
        decoy_mu, decoy_var, X_null, p_null, v_contrast, tau_delta,
        gh_z, gh_log_w, Q, G, N, out_delta, out_se, out_lrt, out_status
    );
}

int ice_lrt_glm_v6_c(
    const double *Y_ion,
    const double *Q_sub,
    const double *alpha_ion,
    const double *pi_ion,
    const double *sigma2_cell,
    const int *keep_ion,
    const int *prot_starts,
    const int *prot_ends,
    int M,
    const double *eta_obs,
    const double *v_tech_diag,
    const double *V_tech_full,
    int use_full_schur,
    int use_ascertainment,
    double rho_miss,
    const int *obs_runs,
    const double *tau_tilde_sq,
    double gamma_scale,
    const double *dpc_alpha,
    const double *dpc_beta,
    const double *dpc_pi0,
    const double *decoy_mu,
    const double *decoy_var,
    const double *X_design,
    int P_design,
    const double *c_contrast,
    double tau_delta,
    const double *gh_z,
    const double *gh_log_w,
    int Q,
    int G,
    int N,
    double *out_delta,
    double *out_se,
    double *out_lrt,
    int *out_status
) {
    if (!X_design || !c_contrast || N <= 1 || N > MAX_N_LIMIT || P_design < 1 || P_design > MAX_N_LIMIT) {
        return -1;
    }
    double *glm_heap = calloc((size_t)N * (P_design+1), sizeof(double));
    if (!glm_heap) return -2;
    double *X_null_buf = glm_heap, *v_contrast_buf = glm_heap + (size_t)N*P_design;
    int p_null_out = 0;
    int rrc = canonical_glm_reparam_c(X_design, c_contrast, N, P_design, X_null_buf, &p_null_out, v_contrast_buf);
    if (rrc != 0) { free(glm_heap); return rrc; }
    int lrc = ice_lrt_v6_c(
        Y_ion, Q_sub, alpha_ion, pi_ion, sigma2_cell, keep_ion, prot_starts, prot_ends, M,
        eta_obs, v_tech_diag, V_tech_full, use_full_schur, use_ascertainment, rho_miss,
        obs_runs, tau_tilde_sq, gamma_scale, dpc_alpha, dpc_beta, dpc_pi0,
        decoy_mu, decoy_var, (p_null_out > 0) ? X_null_buf : NULL, p_null_out, v_contrast_buf, tau_delta,
        gh_z, gh_log_w, Q, G, N, out_delta, out_se, out_lrt, out_status
    );
    free(glm_heap);
    return lrc;
}

int ice_lrt_v5_c(
    const double *Y_ion,
    const double *Q_sub,
    const double *alpha_ion,
    const double *pi_ion,
    const double *sigma2_cell,
    const int *keep_ion,
    const int *prot_starts,
    const int *prot_ends,
    int M,
    const double *eta_obs,
    const double *v_tech_diag,
    const double *V_tech_full,
    int use_full_schur,
    int use_ascertainment,
    double rho_miss,
    const int *obs_runs,
    const double *tau_tilde_sq,
    double gamma_scale,
    const double *dpc_alpha,
    const double *dpc_beta,
    const double *dpc_pi0,
    const double *decoy_mu,
    const double *decoy_var,
    const double *X_null,
    int p_null,
    const double *v_contrast,
    double tau_delta,
    const double *gh_z,
    const double *gh_log_w,
    int Q,
    int G,
    int N,
    double *out_delta,
    double *out_se,
    double *out_lrt,
    int *out_status
) {
    if (p_null < 1 || !X_null) return -1;
    return ice_lrt_v6_c(
        Y_ion, Q_sub, alpha_ion, pi_ion, sigma2_cell, keep_ion, prot_starts, prot_ends, M,
        eta_obs, v_tech_diag, V_tech_full, use_full_schur, use_ascertainment, rho_miss,
        obs_runs, tau_tilde_sq, gamma_scale, dpc_alpha, dpc_beta, dpc_pi0,
        decoy_mu, decoy_var, X_null, p_null, v_contrast, tau_delta,
        gh_z, gh_log_w, Q, G, N, out_delta, out_se, out_lrt, out_status
    );
}

int ice_lrt_v4_c(
    const double *Y_ion,
    const double *Q_sub,
    const double *alpha_ion,
    const double *pi_ion,
    const double *sigma2_cell,
    const int *keep_ion,
    const int *prot_starts,
    const int *prot_ends,
    int M,
    const double *eta_obs,
    const double *v_tech_diag,
    const double *V_tech_full,
    int use_full_schur,
    int use_ascertainment,
    double rho_miss,
    const int *obs_runs,
    const double *tau_tilde_sq,
    double gamma_scale,
    const double *dpc_alpha,
    const double *dpc_beta,
    const double *dpc_pi0,
    const double *decoy_mu,
    const double *decoy_var,
    const double *X_null,
    int p_null,
    const double *v_contrast,
    double tau_delta,
    const double *gh_z,
    const double *gh_log_w,
    int Q,
    int G,
    int N,
    double *out_delta,
    double *out_se,
    double *out_lrt,
    int *out_status
) {
    return ice_lrt_v5_c(
        Y_ion, Q_sub, alpha_ion, pi_ion, sigma2_cell, keep_ion, prot_starts, prot_ends, M,
        eta_obs, v_tech_diag, V_tech_full, use_full_schur, use_ascertainment, rho_miss,
        obs_runs, tau_tilde_sq, gamma_scale, dpc_alpha, dpc_beta, dpc_pi0,
        decoy_mu, decoy_var, X_null, p_null, v_contrast, tau_delta,
        gh_z, gh_log_w, Q, G, N, out_delta, out_se, out_lrt, out_status
    );
}

int ice_lrt_full_schur_c(
    const double *Y_ion,
    const double *Q_sub,
    const double *alpha_ion,
    const double *pi_ion,
    const double *sigma2_cell,
    const int *keep_ion,
    const int *prot_starts,
    const int *prot_ends,
    int M,
    const double *eta_obs,
    const double *v_tech_diag,
    const double *V_tech_full,
    int use_full_schur,
    int use_ascertainment,
    const int *obs_runs,
    const double *tau_tilde_sq,
    double gamma_scale,
    const double *dpc_alpha,
    const double *dpc_beta,
    const double *dpc_pi0,
    const double *decoy_mu,
    const double *decoy_var,
    const double *X_null,
    int p_null,
    const double *v_contrast,
    double tau_delta,
    const double *gh_z,
    const double *gh_log_w,
    int Q,
    int G,
    int N,
    double *out_delta,
    double *out_se,
    double *out_lrt,
    int *out_status
) {
    return ice_lrt_v4_c(
        Y_ion, Q_sub, alpha_ion, pi_ion, sigma2_cell, keep_ion, prot_starts, prot_ends, M,
        eta_obs, v_tech_diag, V_tech_full, use_full_schur, use_ascertainment, 0.0,
        obs_runs, tau_tilde_sq, gamma_scale, dpc_alpha, dpc_beta, dpc_pi0,
        decoy_mu, decoy_var, X_null, p_null, v_contrast, tau_delta,
        gh_z, gh_log_w, Q, G, N, out_delta, out_se, out_lrt, out_status
    );
}


/* ============================================================================
 * 6. Wave-7 Pure ISO C99 Special Functions, Quantiles, Dense Solvers & Box Opt
 *    Zero external dependencies beyond ISO C99 <math.h> (-lm).
 * ============================================================================ */

double norm_cdf_c(double z) {
    if (isnan(z)) return NAN;
    return 0.5 * erfc(-z * 0.707106781186547524400844362104849039);
}

double norm_sf_c(double z) {
    if (isnan(z)) return NAN;
    return 0.5 * erfc(z * 0.707106781186547524400844362104849039);
}

double expit_c(double x) {
    if (isnan(x)) return NAN;
    if (x >= 0.0) {
        if (x > 710.0) return 1.0;
        return 1.0 / (1.0 + exp(-x));
    } else {
        if (x < -745.0) return 0.0;
        double ex = exp(x);
        return ex / (1.0 + ex);
    }
}

/* Wichura (1988, AS 241) double-precision normal quantile + Halley polish */
double norm_ppf_c(double p) {
    if (isnan(p) || p < 0.0 || p > 1.0) return NAN;
    if (p == 0.0) return -INFINITY;
    if (p == 1.0) return INFINITY;
    if (p == 0.5) return 0.0;

    double q = p - 0.5;
    double x = 0.0;
    if (fabs(q) <= 0.425) {
        double r = 0.180625 - q * q;
        double num = (((((((2.5090809287301226727e3 * r + 3.3430575583588128105e4) * r
                         + 6.7265770927008700853e4) * r + 4.5921953931549871457e4) * r
                         + 1.3731693765509461125e4) * r + 1.9715909503065514427e3) * r
                         + 1.3314166789178437745e2) * r + 3.3871328727963666080e0) * q;
        double den = (((((((5.2264952788528545610e3 * r + 2.8729085735721942674e4) * r
                         + 3.9307895800092710610e4) * r + 2.1213794301586595867e4) * r
                         + 5.3941960214247511077e3) * r + 6.8718700749205790830e2) * r
                         + 4.2313330701600911252e1) * r + 1.0);
        x = num / den;
    } else {
        double tail = (q < 0.0) ? p : (1.0 - p);
        double r = sqrt(-log(tail));
        if (r <= 5.0) {
            r -= 1.6;
            double num = (((((((7.74545014278341407640e-4 * r + 2.27238449892691845833e-2) * r
                             + 2.41780725177450611770e-1) * r + 1.27045825245236838258e0) * r
                             + 3.64784832476320460504e0) * r + 5.76949722146069140550e0) * r
                             + 4.63033784615654529590e0) * r + 1.42343711074968357734e0);
            double den = (((((((1.05075007164441684324e-9 * r + 5.47593808499534494600e-4) * r
                             + 1.51986665636164571966e-2) * r + 1.48103976427480074590e-1) * r
                             + 6.89767334985100004550e-1) * r + 1.67638483018380384940e0) * r
                             + 2.05319162663775882187e0) * r + 1.0);
            x = num / den;
        } else {
            r -= 5.0;
            double num = (((((((2.01033439929228813265e-7 * r + 2.71155556874348757815e-5) * r
                             + 1.24266094738807843860e-3) * r + 2.65321895265761230930e-2) * r
                             + 2.96560571828504891230e-1) * r + 1.78482653991729133580e0) * r
                             + 5.46378491116411436990e0) * r + 6.65790464350110377720e0);
            double den = (((((((2.04426310338993978564e-15 * r + 1.42151175831644588870e-7) * r
                             + 1.84631831751005468180e-5) * r + 7.86869131145613259100e-4) * r
                             + 1.48753612908506148525e-2) * r + 1.36929880922735805310e-1) * r
                             + 5.99832206555887937690e-1) * r + 1.0);
            x = num / den;
        }
        if (q < 0.0) x = -x;
    }

    /* One Halley refinement step for full IEEE-754 precision across deep tails */
    if (fabs(x) < 37.0) {
        double err = (p <= 0.5) ? (norm_cdf_c(x) - p) : ((1.0 - p) - norm_sf_c(x));
        double pdf = 0.39894228040143267794 * exp(-0.5 * x * x);
        if (pdf > 1e-305) {
            double u_step = err / pdf;
            double denom = 1.0 - 0.5 * x * u_step;
            if (fabs(denom) > 0.1) x -= u_step / denom;
        }
    }
    return x;
}

double digamma_c(double z) {
    if (isnan(z) || z <= 0.0) return NAN;
    if (isinf(z)) return INFINITY;
    if (z < 1e-6) {
        return -1.0 / z - 0.5772156649015328606065 + 1.6449340668482264364724 * z;
    }
    if (z >= 1.25 && z <= 1.75) {
        /* Exact 21-term Taylor series around the positive root z0 = 1.46163214496836234126 */
        static const double X0_HI = 1.4616321449683622;
        static const double X0_LO = 9.549995429965697e-17;
        static const double C[21] = {
            0.9676722454476212, -0.4427631689835921, 0.2584997609556510,
            -0.16394270544240652, 0.10782405069126237, -0.07219956125645471,
            0.04880428816414311, -0.03316112647484736, 0.022597648232218104,
            -0.01542476590494896, 0.010538791616612175, -0.007204534386356869,
            0.004926781395729853, -0.003369801655439328, 0.002305126326734928,
            -0.0015769367714301972, 0.0010788252019162967, -0.0007380709389960052,
            0.000504953265834602, -0.0003454680251063077, 0.00023635601564027053
        };
        double dx = (z - X0_HI) - X0_LO;
        double pv = 0.0;
        for (int k = 20; k >= 0; --k) pv = pv * dx + C[k];
        return pv * dx;
    }
    double x = z;
    double acc = 0.0;
    while (x < 12.0) {
        acc -= 1.0 / x;
        x += 1.0;
    }
    double inv = 1.0 / x;
    double inv2 = inv * inv;
    double asym = log(x) - 0.5 * inv
        - inv2 * ((1.0 / 12.0)
        - inv2 * ((1.0 / 120.0)
        - inv2 * ((1.0 / 252.0)
        - inv2 * ((1.0 / 240.0)
        - inv2 * ((1.0 / 132.0)
        - inv2 * ((691.0 / 32760.0) - inv2 * (1.0 / 12.0)))))));
    return acc + asym;
}

double trigamma_c(double z) {
    if (isnan(z) || z <= 0.0) return NAN;
    if (isinf(z)) return 0.0;
    if (z < 1e-6) {
        return 1.0 / (z * z) + 1.6449340668482264364724 - 2.4041138063191885707995 * z;
    }
    double x = z;
    double acc = 0.0;
    while (x < 12.0) {
        acc += 1.0 / (x * x);
        x += 1.0;
    }
    double inv = 1.0 / x;
    double inv2 = inv * inv;
    double asym = inv * (1.0 + 0.5 * inv
        + inv2 * ((1.0 / 6.0)
        + inv2 * ((-1.0 / 30.0)
        + inv2 * ((1.0 / 42.0)
        + inv2 * ((-1.0 / 30.0)
        + inv2 * ((5.0 / 66.0)
        + inv2 * ((-691.0 / 2730.0) + inv2 * (7.0 / 6.0))))))));
    return acc + asym;
}

/* DiDonato & Morris (1992, ACM TOMS 708) cancellation-free Incomplete Beta & Gamma helpers
 * with pure ISO C99 thread-safe lgamma_pos_c (zero glibc global __signgam state under OpenMP) */
static inline double stirling_corr_c(double u) {
    double inv = 1.0 / u;
    double inv2 = inv * inv;
    return inv * ((1.0 / 12.0)
        + inv2 * ((-1.0 / 360.0)
        + inv2 * ((1.0 / 1260.0)
        + inv2 * ((-1.0 / 1680.0)
        + inv2 * ((1.0 / 1188.0)
        + inv2 * ((-691.0 / 360360.0)
        + inv2 * ((1.0 / 156.0) - inv2 * (3617.0 / 122400.0))))))));
}

static inline double lgamma_1p_tiny_c(double d) {
    static const double C1[17] = {
         8.22467033424113203033e-01, -4.00685634386531430717e-01,
         2.70580808427784536008e-01, -2.07385551028674008922e-01,
         1.69557176997408215469e-01, -1.44049896768846136252e-01,
         1.25509669524743044944e-01, -1.11334265869564685847e-01,
         1.00099457512781792046e-01, -9.09540171458290414019e-02,
         8.33538405461090037285e-02, -7.69325164113521947629e-02,
         7.14329462953613436582e-02, -6.66687058824204648033e-02,
         6.25009551412130381909e-02, -5.88239786586845780914e-02,
         5.55557676274036141284e-02
    };
    double acc = 0.0;
    for (int i = 16; i >= 0; --i) acc = acc * d + C1[i];
    return d * (-0.577215664901532860606512090082402431 + d * acc);
}

static inline double lgamma_2p_tiny_c(double d) {
    static const double C2[17] = {
         3.22467033424113203033e-01, -6.73523010531980742543e-02,
         2.05808084277845360077e-02, -7.38555102867399781985e-03,
         2.89051033074153940552e-03, -1.19275391170327511349e-03,
         5.09669524743044943804e-04, -2.23154758453568570877e-04,
         9.94575127817975940909e-05, -4.49262367381297877955e-05,
         2.05072127756703962993e-05, -9.43948827527061763557e-06,
         4.37486678991508690697e-06, -2.03921575379813645306e-06,
         9.55141213038190883822e-07, -4.49246919873841669022e-07,
         2.12071848057801845201e-07
    };
    double acc = 0.0;
    for (int i = 16; i >= 0; --i) acc = acc * d + C2[i];
    return d * (0.422784335098467139393487909917597569 + d * acc);
}

static double lgamma_pos_c(double z) {
    if (isnan(z) || z <= 0.0) return NAN;
    if (isinf(z)) return INFINITY;
    if (z < 0.05) return -log(z) + lgamma_1p_tiny_c(z);
    if (fabs(z - 1.0) <= 0.05) return lgamma_1p_tiny_c(z - 1.0);
    if (fabs(z - 2.0) <= 0.05) return lgamma_2p_tiny_c(z - 2.0);
    double w = z;
    double prod = 1.0;
    while (w < 12.0) {
        prod *= w;
        w += 1.0;
    }
    return (w - 0.5) * log(w) - w + 0.91893853320467274178032973640562 + stirling_corr_c(w) - log(prod);
}

static inline double log1p_minus_x_c(double t) {
    if (fabs(t) < 0.15) {
        double total = 0.0;
        double pow_t = -t * t;
        for (int k = 2; k < 28; ++k) {
            double term = pow_t / (double)k;
            total += term;
            if (fabs(term) <= fabs(total) * 1e-16) break;
            pow_t *= -t;
        }
        return total;
    }
    return log1p(t) - t;
}

static double log_beta_inv_c(double a, double b) {
    if (a < 10.0 && b < 10.0) {
        return lgamma_pos_c(a + b) - lgamma_pos_c(a) - lgamma_pos_c(b);
    }
    if (a >= 10.0 && b >= 10.0) {
        double ab = a + b;
        double p = a / ab;
        double q = b / ab;
        double pref = 0.5 * log((a * b) / (6.2831853071795864769253 * ab));
        double corr = stirling_corr_c(ab) - stirling_corr_c(a) - stirling_corr_c(b);
        return pref + corr - a * log(p) - b * log(q);
    }
    if (a >= 10.0) {
        double r = b / a;
        double lg_diff = (b - 0.5) * log1p(r) + a * log1p_minus_x_c(r)
                       + stirling_corr_c(a + b) - stirling_corr_c(a);
        return lg_diff - lgamma_pos_c(b) + b * log(a);
    }
    double r = a / b;
    double lg_diff = (a - 0.5) * log1p(r) + b * log1p_minus_x_c(r)
                   + stirling_corr_c(a + b) - stirling_corr_c(b);
    return lg_diff - lgamma_pos_c(a) + a * log(b);
}

static double log_beta_term_c(double a, double b, double z, double w) {
    double log_z = (z < 0.5) ? log(z) : log1p(-w);
    double log_w = (w < 0.5) ? log(w) : log1p(-z);

    if (a < 10.0 && b < 10.0) {
        return lgamma_pos_c(a + b) - lgamma_pos_c(a) - lgamma_pos_c(b) + a * log_z + b * log_w;
    }
    if (a >= 10.0 && b >= 10.0) {
        double ab = a + b;
        double p = a / ab;
        double q = b / ab;
        double delta = (z < 0.5) ? (z - p) : (q - w);
        double tp = delta / p;
        double tq = -delta / q;
        double term_a = (fabs(tp) < 0.15) ? (a * log1p_minus_x_c(tp)) : (a * (log_z - log(p) - tp));
        double term_b = (fabs(tq) < 0.15) ? (b * log1p_minus_x_c(tq)) : (b * (log_w - log(q) - tq));
        double pref = 0.5 * log((a * b) / (6.2831853071795864769253 * ab));
        double corr = stirling_corr_c(ab) - stirling_corr_c(a) - stirling_corr_c(b);
        return pref + corr + term_a + term_b;
    }
    if (a >= 10.0) {
        double r = b / a;
        double lg_diff = (b - 0.5) * log1p(r) + a * log1p_minus_x_c(r)
                       + stirling_corr_c(a + b) - stirling_corr_c(a);
        double aw = a * w;
        double log_aw = (aw > 0.0 && isfinite(aw)) ? log(aw) : (log(a) + log_w);
        return lg_diff - lgamma_pos_c(b) + a * log_z + b * log_aw;
    }
    double r = a / b;
    double lg_diff = (a - 0.5) * log1p(r) + b * log1p_minus_x_c(r)
                   + stirling_corr_c(a + b) - stirling_corr_c(b);
    double bz = b * z;
    double log_bz = (bz > 0.0 && isfinite(bz)) ? log(bz) : (log(b) + log_z);
    return lg_diff - lgamma_pos_c(a) + b * log_w + a * log_bz;
}

static double beta_basym_c(double a, double b, double z, double w, double lam) {
    double ab = a + b;
    double p = a / ab;
    double q = b / ab;
    double r0_kl = -lam / a;
    double r1_kl = lam / b;
    double log_z = (z < 0.5) ? log(z) : log1p(-w);
    double log_w = (w < 0.5) ? log(w) : log1p(-z);
    double t_a = (fabs(r0_kl) < 0.15) ? (a * log1p_minus_x_c(r0_kl)) : (a * (log_z - log(p) - r0_kl));
    double t_b = (fabs(r1_kl) < 0.15) ? (b * log1p_minus_x_c(r1_kl)) : (b * (log_w - log(q) - r1_kl));
    double f = -(t_a + t_b);
    if (f < 0.0) f = 0.0;
    if (f > 750.0) return 0.0;

    double h, r0, r1, w0;
    if (a <= b) {
        h = a / b;
        r0 = 1.0 / (1.0 + h);
        r1 = (b - a) / b;
        w0 = sqrt(2.0 / (a * (1.0 + h)));
    } else {
        h = b / a;
        r0 = 1.0 / (1.0 + h);
        r1 = (b - a) / a;
        w0 = sqrt(2.0 / (b * (1.0 + h)));
    }

    double z0 = sqrt(f);
    double bcorr = stirling_corr_c(a) + stirling_corr_c(b) - stirling_corr_c(ab);
    double j0;
    if (z0 < 26.0) {
        j0 = 0.5 * 1.77245385090551602730 * erfc(z0) * exp(f);
    } else {
        double inv2 = 0.5 / f;
        j0 = (0.5 / z0) * (1.0 - inv2 * (1.0 - 3.0 * inv2 * (1.0 - 5.0 * inv2 * (1.0 - 7.0 * inv2))));
    }
    double j1 = 0.5;

    double a_c[22], b_c[22], c_c[22], d_c[22];
    memset(a_c, 0, sizeof(a_c));
    memset(b_c, 0, sizeof(b_c));
    memset(c_c, 0, sizeof(c_c));
    memset(d_c, 0, sizeof(d_c));

    a_c[0] = (2.0 / 3.0) * r1;
    c_c[0] = -0.5 * a_c[0];
    d_c[0] = -c_c[0];

    double total = j0 + d_c[0] * w0 * j1;
    double s = 1.0;
    double h2 = h * h;
    double hn = 1.0;
    double w_pow = w0;
    double z_pow = z0;

    for (int n = 2; n < 21; n += 2) {
        hn *= h2;
        a_c[n - 1] = 2.0 * r0 * (1.0 + h * hn) / ((double)n + 2.0);
        s += hn;
        a_c[n] = 2.0 * r1 * s / ((double)n + 3.0);

        for (int i = n; i < n + 2; ++i) {
            double r = -0.5 * ((double)i + 1.0);
            b_c[0] = r * a_c[0];
            for (int m = 2; m <= i; ++m) {
                double bsum = 0.0;
                for (int j = 1; j < m; ++j) {
                    int mmj = m - j;
                    bsum += ((double)j * r - (double)mmj) * a_c[j - 1] * b_c[mmj - 1];
                }
                b_c[m - 1] = r * a_c[m - 1] + bsum / (double)m;
            }
            c_c[i - 1] = b_c[i - 1] / ((double)i + 1.0);
            double dsum = 0.0;
            for (int j = 1; j < i; ++j) dsum += d_c[i - j - 1] * c_c[j - 1];
            d_c[i - 1] = -(dsum + c_c[i - 1]);
        }

        j0 = 0.5 * ((double)(n - 1)) * j0 + 0.5 * z_pow;
        z_pow *= z0;
        j1 = 0.5 * ((double)n) * j1 + 0.5 * z_pow;
        z_pow *= z0;

        w_pow *= w0;
        double t0 = d_c[n - 1] * w_pow * j0;
        w_pow *= w0;
        double t1 = d_c[n] * w_pow * j1;
        total += t0 + t1;
        if (fabs(t0) + fabs(t1) <= 1e-16 * fabs(total)) break;
    }

    if (total <= 0.0) return 0.0;
    double log_val = -f - bcorr + log(total) - 0.57236494292470008707;
    if (log_val <= -745.0) return 0.0;
    double res = exp(log_val);
    return (res > 1.0) ? 1.0 : ((res < 0.0) ? 0.0 : res);
}

static double bfrac_c(double a, double b, double x, double y, double lam) {
    double c = 1.0 + lam;
    double c0 = b / a;
    double c1 = 1.0 + 1.0 / a;
    double yp1 = y + 1.0;

    double n = 0.0;
    double p = 1.0;
    double s = a + 1.0;
    double an = 0.0;
    double bn = 1.0;
    double anp1 = 1.0;
    double bnp1 = c / c1;
    double r = c1 / c;

    for (int it = 0; it < 2000; ++it) {
        n += 1.0;
        double t = n / a;
        double w = n * (b - n) * x;
        double e1 = a / s;
        double alpha = (p * (p + c0) * e1 * e1) * (w * x);
        double e2 = (1.0 + t) / (c1 + t + t);
        double beta = n + w / s + e2 * (c + n * yp1);
        p = 1.0 + t;
        s += 2.0;

        double an_next = beta * anp1 + alpha * an;
        double bn_next = beta * bnp1 + alpha * bn;
        an = anp1; anp1 = an_next;
        bn = bnp1; bnp1 = bn_next;

        if (fabs(bnp1) > 1e100 || (bnp1 != 0.0 && fabs(bnp1) < 1e-100)) {
            double sc = 1.0 / bnp1;
            an *= sc; bn *= sc; anp1 *= sc; bnp1 = 1.0;
        }
        if (bnp1 == 0.0) break;
        double r0 = r;
        r = anp1 / bnp1;
        if (fabs(r - r0) <= 1e-15 * fabs(r)) break;
    }
    return r;
}

static void gammainc_p_q_c(double a, double x, double *out_p, double *out_q);

/* DiDonato & Morris TOMS 708 BGRAT dual-tail uniform incomplete-gamma expansion for A >= 100, B << A */
static void bgrat_coeffs(double B,double *p_c) {
    double a_s[16];
    a_s[0] = 1.0;
    p_c[0] = 1.0;
    double fact = 1.0, pow4 = 1.0;
    for (int k = 1; k <= 15; ++k) {
        fact *= (double)(2 * k) * (double)(2 * k + 1);
        pow4 *= 4.0;
        a_s[k] = 1.0 / (pow4 * fact);
    }
    for (int n = 1; n <= 15; ++n) {
        double s_acc = 0.0;
        for (int k = 1; k <= n; ++k) {
            s_acc += (B * (double)k - (double)n) * a_s[k] * p_c[n - k];
        }
        p_c[n] = s_acc / (double)n;
    }

}

static void beta_bgrat_pq_c(double A, double B, double Z, double W, double *out_iz, double *out_iw,
                             const double *p_c) {
    double T = A + 0.5 * (B - 1.0);
    double log_Z = (Z < 0.5) ? log(Z) : log1p(-W);
    double u = -T * log_Z;
    if (!(u > 0.0)) {
        *out_iz = 1.0;
        *out_iw = 0.0;
        return;
    }
    double p_g = 0.0, q_g = 1.0;
    gammainc_p_q_c(B, u, &p_g, &q_g);

    double r = B / A;
    double lg_diff = (B - 0.5) * log1p(r) + A * log1p_minus_x_c(r)
                   + stirling_corr_c(A + B) - stirling_corr_c(A);
    double log_C = lg_diff + B * log(A / T);

    double local[16];
    if(!p_c) { bgrat_coeffs(B,local); p_c=local; }
    double inv_T2 = 1.0 / (T * T);
    double u_over_T = u / T;
    double u_T2 = u_over_T * u_over_T;
    double log_S0 = B * log(u) - u - lgamma_pos_c(B);
    double S_cur = (log_S0 > -745.0) ? exp(log_S0) : 0.0;
    double Kq = q_g;
    double Kp = p_g;
    double tot_q = p_c[0] * Kq;
    double tot_p = p_c[0] * Kp;
    for (int n = 1; n <= 15; ++n) {
        double c = B + 2.0 * (double)n - 2.0;
        double m1 = (c + 1.0) * c * inv_T2;
        double m2 = (u + c + 1.0) * inv_T2 * S_cur;
        Kq = m1 * Kq + m2;
        Kp = m1 * Kp - m2;
        S_cur *= u_T2;
        tot_q += p_c[n] * Kq;
        tot_p += p_c[n] * Kp;
    }
    double C = exp(log_C);
    if (tot_q <= tot_p) {
        double iz = C * tot_q;
        if (iz < 0.0) iz = 0.0;
        if (iz > 1.0) iz = 1.0;
        *out_iz = iz;
        *out_iw = 1.0 - iz;
    } else {
        double iw = C * tot_p;
        if (iw < 0.0) iw = 0.0;
        if (iw > 1.0) iw = 1.0;
        *out_iw = iw;
        *out_iz = 1.0 - iw;
    }
}

static double betainc_zw_c(double a, double b, double z, double w, int has_lam, double lam_in) {
    if (z <= 0.0) return 0.0;
    if (w <= 0.0) return 1.0;
    if (a >= 100.0 && (b <= 15.0 || b <= 0.10 * a)) {
        double iz = 0.0, iw = 1.0;
        beta_bgrat_pq_c(a, b, z, w, &iz, &iw, NULL);
        return iz;
    }
    if (b >= 100.0 && (a <= 15.0 || a <= 0.10 * b)) {
        double iz = 1.0, iw = 0.0;
        beta_bgrat_pq_c(b, a, w, z, &iz, &iw, NULL);
        return iw;
    }
    double lam = (has_lam && isfinite(lam_in)) ? lam_in : (a * w - b * z);
    int use_basym = 0;
    if (a >= 100.0 && b >= 100.0) {
        if (lam >= 0.0) use_basym = (lam <= 0.5 * a) && (lam <= 0.5 * b);
        else use_basym = (-lam <= 0.5 * b) && (-lam <= 0.5 * a);
    }
    if (use_basym) {
        return (lam >= 0.0) ? beta_basym_c(a, b, z, w, lam) : (1.0 - beta_basym_c(b, a, w, z, -lam));
    }
    double log_bt = log_beta_term_c(a, b, z, w);
    if (lam >= 0.0) {
        double r = bfrac_c(a, b, z, w, lam);
        if (!(r > 0.0)) return 0.0;
        double log_res = log_bt + log(r);
        if (log_res <= -745.0) return 0.0;
        double v = exp(log_res);
        return (v > 1.0) ? 1.0 : ((v < 0.0) ? 0.0 : v);
    }
    double r = bfrac_c(b, a, w, z, -lam);
    if (!(r > 0.0)) return 1.0;
    double log_comp = log_bt + log(r);
    if (log_comp <= -745.0) return 1.0;
    double v = 1.0 - exp(log_comp);
    return (v > 1.0) ? 1.0 : ((v < 0.0) ? 0.0 : v);
}

double betainc_reg_c(double a, double b, double x) {
    if (isnan(a) || isnan(b) || isnan(x) || a <= 0.0 || b <= 0.0 || x < 0.0 || x > 1.0 || (isinf(a) && isinf(b))) {
        return NAN;
    }
    if (x == 0.0) return 0.0;
    if (x == 1.0) return 1.0;
    if (isinf(a)) return 0.0;
    if (isinf(b)) return 1.0;
    return betainc_zw_c(a, b, x, 1.0 - x, 0, 0.0);
}

static void gammainc_p_q_c(double a, double x, double *out_p, double *out_q) {
    if (isnan(a) || isnan(x) || a <= 0.0) {
        *out_p = NAN; *out_q = NAN;
        return;
    }
    if (x <= 0.0) { *out_p = 0.0; *out_q = 1.0; return; }
    if (isinf(x)) { *out_p = 1.0; *out_q = 0.0; return; }

    double mu = (x - a) / a;
    double log_pref;
    if (a >= 10.0 && 0.5 * a <= x && x <= 1.5 * a) {
        double f_kl = -a * log1p_minus_x_c(mu);
        if (f_kl < 0.0) f_kl = 0.0;
        log_pref = -f_kl + 0.5 * log(a / 6.2831853071795864769253) - stirling_corr_c(a);
    } else {
        log_pref = -x + a * log(x) - lgamma_pos_c(a);
    }

    if (a >= 100.0 && fabs(mu) <= 0.5) {
        double f = -a * log1p_minus_x_c(mu);
        if (f < 0.0) f = 0.0;
        if (f > 750.0) {
            if (mu < 0.0) { *out_p = 0.0; *out_q = 1.0; }
            else { *out_p = 1.0; *out_q = 0.0; }
            return;
        }
        double sgn = (mu <= 0.0) ? 1.0 : -1.0;
        double w0 = sqrt(2.0 / a);
        double z0 = sqrt(f);
        double bcorr = stirling_corr_c(a);
        double j0;
        if (z0 < 26.0) {
            j0 = 0.5 * 1.77245385090551602730 * erfc(z0) * exp(f);
        } else {
            double inv2 = 0.5 / f;
            j0 = (0.5 / z0) * (1.0 - inv2 * (1.0 - 3.0 * inv2 * (1.0 - 5.0 * inv2 * (1.0 - 7.0 * inv2))));
        }
        double j1 = 0.5;
        double a_c[22], b_c[22], c_c[22], d_c[22];
        memset(a_c, 0, sizeof(a_c));
        memset(b_c, 0, sizeof(b_c));
        memset(c_c, 0, sizeof(c_c));
        memset(d_c, 0, sizeof(d_c));
        a_c[0] = (2.0 / 3.0) * sgn;
        c_c[0] = -0.5 * a_c[0];
        d_c[0] = -c_c[0];
        double total = j0 + d_c[0] * w0 * j1;
        double w_pow = w0, z_pow = z0;
        for (int n = 2; n < 21; n += 2) {
            a_c[n - 1] = 2.0 / ((double)n + 2.0);
            a_c[n] = 2.0 * sgn / ((double)n + 3.0);
            for (int i = n; i < n + 2; ++i) {
                double r = -0.5 * ((double)i + 1.0);
                b_c[0] = r * a_c[0];
                for (int m = 2; m <= i; ++m) {
                    double bsum = 0.0;
                    for (int j = 1; j < m; ++j) {
                        int mmj = m - j;
                        bsum += ((double)j * r - (double)mmj) * a_c[j - 1] * b_c[mmj - 1];
                    }
                    b_c[m - 1] = r * a_c[m - 1] + bsum / (double)m;
                }
                c_c[i - 1] = b_c[i - 1] / ((double)i + 1.0);
                double dsum = 0.0;
                for (int j = 1; j < i; ++j) dsum += d_c[i - j - 1] * c_c[j - 1];
                d_c[i - 1] = -(dsum + c_c[i - 1]);
            }
            j0 = 0.5 * ((double)(n - 1)) * j0 + 0.5 * z_pow;
            z_pow *= z0;
            j1 = 0.5 * ((double)n) * j1 + 0.5 * z_pow;
            z_pow *= z0;
            w_pow *= w0;
            double t0 = d_c[n - 1] * w_pow * j0;
            w_pow *= w0;
            double t1 = d_c[n] * w_pow * j1;
            total += t0 + t1;
            if (fabs(t0) + fabs(t1) <= 1e-16 * fabs(total)) break;
        }
        double val = 0.0;
        if (total > 0.0) {
            double log_val = -f - bcorr + log(total) - 0.57236494292470008707;
            if (log_val > -745.0) {
                val = exp(log_val);
                if (val > 1.0) val = 1.0;
                if (val < 0.0) val = 0.0;
            }
        }
        if (mu <= 0.0) { *out_p = val; *out_q = 1.0 - val; }
        else { *out_p = 1.0 - val; *out_q = val; }
        return;
    }

    if (x < a + 1.0) {
        double ap = a;
        double term = 1.0 / a;
        double total = term;
        for (int it = 0; it < 1500; ++it) {
            ap += 1.0;
            term *= x / ap;
            total += term;
            if (fabs(term) <= fabs(total) * 1e-15) break;
        }
        double log_p = log_pref + log(total);
        double pv = (log_p > -745.0) ? exp(log_p) : 0.0;
        if (pv > 1.0) pv = 1.0;
        if (pv < 0.0) pv = 0.0;
        *out_p = pv;
        *out_q = 1.0 - pv;
        return;
    }

    const double fpmin = 1e-300;
    double b_cf = x + 1.0 - a;
    double c_cf = 1.0 / fpmin;
    double d_cf = (fabs(b_cf) >= fpmin) ? (1.0 / b_cf) : (1.0 / fpmin);
    double h_cf = d_cf;
    for (int i = 1; i <= 1500; ++i) {
        double an = -(double)i * ((double)i - a);
        b_cf += 2.0;
        d_cf = an * d_cf + b_cf;
        if (fabs(d_cf) < fpmin) d_cf = fpmin;
        c_cf = b_cf + an / c_cf;
        if (fabs(c_cf) < fpmin) c_cf = fpmin;
        d_cf = 1.0 / d_cf;
        double delta = d_cf * c_cf;
        h_cf *= delta;
        if (fabs(delta - 1.0) < 1e-15) break;
    }
    if (h_cf < fpmin) h_cf = fpmin;
    double log_q = log_pref + log(h_cf);
    double qv = (log_q > -745.0) ? exp(log_q) : 0.0;
    if (qv > 1.0) qv = 1.0;
    if (qv < 0.0) qv = 0.0;
    *out_p = 1.0 - qv;
    *out_q = qv;
}

double f_sf_c(double x, double df1, double df2) {
    if (isnan(x) || isnan(df1) || isnan(df2) || df1 <= 0.0 || df2 <= 0.0) return NAN;
    if (x <= 0.0) return 1.0;
    if (isinf(x)) return 0.0;
    if (isinf(df2)) {
        if (isinf(df1)) return (x > 1.0) ? 0.0 : ((x < 1.0) ? 1.0 : 0.5);
        double p_g, q_g;
        gammainc_p_q_c(0.5 * df1, 0.5 * df1 * x, &p_g, &q_g);
        return q_g;
    }
    if (isinf(df1)) {
        double p_g, q_g;
        gammainc_p_q_c(0.5 * df2, 0.5 * df2 / x, &p_g, &q_g);
        return p_g;
    }

    double a = 0.5 * df2;
    double b = 0.5 * df1;
    double log_r = log(df1) - log(df2) + log(x);
    if (log_r > 690.0) {
        double log_p = log_beta_inv_c(a, b) - a * log_r - log(a);
        if (log_p >= 0.0) return 1.0;
        if (log_p <= -745.0) return 0.0;
        double v = exp(log_p);
        return (v > 1.0) ? 1.0 : v;
    }
    if (log_r < -690.0) {
        double log_q = log_beta_inv_c(b, a) + b * log_r - log(b);
        if (log_q <= -54.0) return 1.0;
        double v = 1.0 - exp(log_q);
        return (v < 0.0) ? 0.0 : ((v > 1.0) ? 1.0 : v);
    }

    double z, w;
    if (x < 1e150 && df1 < 1e150 && df2 < 1e150) {
        double num_w = df1 * x;
        double denom = df2 + num_w;
        z = df2 / denom;
        w = num_w / denom;
    } else if (log_r >= 0.0) {
        double inv_r = exp(-log_r);
        z = inv_r / (1.0 + inv_r);
        w = 1.0 / (1.0 + inv_r);
    } else {
        double r = exp(log_r);
        w = r / (1.0 + r);
        z = 1.0 / (1.0 + r);
    }
    double lam_exact = (x >= 0.5 && x <= 2.0) ? (z * b * (x - 1.0)) : (a * w - b * z);
    return betainc_zw_c(a, b, z, w, 1, lam_exact);
}

double t_sf_two_sided_c(double t_stat, double df) {
    if (isnan(t_stat) || isnan(df) || df <= 0.0) return NAN;
    double at = fabs(t_stat);
    if (at == 0.0) return 1.0;
    if (isinf(at)) return 0.0;
    if (isinf(df)) return erfc(at * 0.707106781186547524400844362104849039);
    if (at > 1e150) {
        double log_ratio = log(df) - 2.0 * log(at);
        if (log_ratio > 40.0) return 0.0;
        if (log_ratio < -40.0) {
            double a = 0.5 * df;
            double log_p = log_beta_inv_c(a, 0.5) + a * log_ratio - log(a);
            if (log_p >= 0.0) return 1.0;
            return (log_p > -745.0) ? exp(log_p) : 0.0;
        }
        double z, w;
        if (log_ratio >= 0.0) {
            double en = exp(-log_ratio);
            z = 1.0 / (1.0 + en); w = en / (1.0 + en);
        } else {
            double ep = exp(log_ratio);
            z = ep / (1.0 + ep); w = 1.0 / (1.0 + ep);
        }
        return betainc_zw_c(0.5 * df, 0.5, z, w, 0, 0.0);
    }
    return f_sf_c(at * at, 1.0, df);
}

double t_sf_one_sided_c(double t_stat, double df) {
    if (isnan(t_stat) || isnan(df) || df <= 0.0) return NAN;
    if (t_stat == 0.0) return 0.5;
    double p2 = t_sf_two_sided_c(t_stat, df);
    if (t_stat > 0.0) return 0.5 * p2;
    return 1.0 - 0.5 * p2;
}

/* Brent (1973) safeguarded inverse-quadratic / secant / bisection root-finder */
double brentq_c(
    double (*fn)(double, void *),
    void *ctx,
    double a_in,
    double b_in,
    double xtol,
    double rtol,
    int max_iter,
    int *out_rc
) {
    if (!fn || !isfinite(a_in) || !isfinite(b_in)) {
        if (out_rc) *out_rc = -1;
        return NAN;
    }
    double xpre = a_in, xcur = b_in;
    double fpre = fn(xpre, ctx);
    double fcur = fn(xcur, ctx);
    if (!isfinite(fpre) || !isfinite(fcur) || (fpre > 0.0 && fcur > 0.0) || (fpre < 0.0 && fcur < 0.0)) {
        if (out_rc) *out_rc = -2;
        return NAN;
    }
    if (fpre == 0.0) { if (out_rc) *out_rc = 0; return xpre; }
    if (fcur == 0.0) { if (out_rc) *out_rc = 0; return xcur; }

    double xblk = xpre, fblk = fpre, spre = 0.0, scur = 0.0;
    const double xt = (xtol > 0.0) ? xtol : 2e-14;
    const double rt = (rtol > 0.0) ? rtol : 8.8817841970012523e-16;
    const int mit = (max_iter > 0) ? max_iter : 150;

    for (int it = 0; it < mit; ++it) {
        if ((fblk > 0.0 && fcur > 0.0) || (fblk < 0.0 && fcur < 0.0)) {
            xblk = xpre;
            fblk = fpre;
            spre = scur = xcur - xpre;
        }
        if (fabs(fblk) < fabs(fcur)) {
            xpre = xcur; xcur = xblk; xblk = xpre;
            fpre = fcur; fcur = fblk; fblk = fpre;
        }
        double delta = 0.5 * (xt + rt * fabs(xcur));
        double sbis = 0.5 * (xblk - xcur);
        if (fcur == 0.0 || fabs(sbis) < delta) {
            if (out_rc) *out_rc = 0;
            return xcur;
        }
        if (fabs(spre) > delta && fabs(fcur) < fabs(fpre)) {
            double stry;
            if (xpre == xblk) {
                stry = -fcur * (xcur - xpre) / (fcur - fpre);
            } else {
                double dpre = (fpre - fcur) / (xpre - xcur);
                double dblk = (fblk - fcur) / (xblk - xcur);
                stry = -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre));
            }
            if (2.0 * fabs(stry) < fmin(fabs(spre), 3.0 * fabs(sbis) - delta)) {
                spre = scur;
                scur = stry;
            } else {
                spre = sbis;
                scur = sbis;
            }
        } else {
            spre = sbis;
            scur = sbis;
        }
        xpre = xcur;
        fpre = fcur;
        if (fabs(scur) > delta) xcur += scur;
        else xcur += (sbis > 0.0) ? delta : -delta;
        fcur = fn(xcur, ctx);
        if (!isfinite(fcur)) {
            if (out_rc) *out_rc = -3;
            return NAN;
        }
    }
    if (fcur == 0.0 || fabs(0.5 * (xblk - xcur)) < 0.5 * (xt + rt * fabs(xcur))) {
        if (out_rc) *out_rc = 0;
        return xcur;
    }
    if (out_rc) *out_rc = 1;
    return NAN;
}

typedef struct {
    double (*cb)(double);
} brent_cb_wrap_t;

static double brentq_cb_trampoline(double x, void *ctx) {
    const brent_cb_wrap_t *w = (const brent_cb_wrap_t *)ctx;
    return w->cb(x);
}

double brentq_cb_c(double (*cb)(double), double a, double b, double xtol) {
    if (!cb) return NAN;
    brent_cb_wrap_t w;
    w.cb = cb;
    int rc = 0;
    double r = brentq_c(brentq_cb_trampoline, (void *)&w, a, b, xtol, 1e-15, 150, &rc);
    return (rc == 0 && isfinite(r)) ? r : NAN;
}

/* Inverse Chi-Square quantile chi2_ppf_c(u, df): P(chi2_df <= x) = u */
double chi2_ppf_c(double u, double df) {
    if (isnan(u) || isnan(df) || df <= 0.0 || u < 0.0 || u > 1.0) return NAN;
    if (u == 0.0) return 0.0;
    if (u == 1.0) return INFINITY;
    if (isinf(df)) return INFINITY;

    const double a = 0.5 * df;
    const double q_tgt = 1.0 - u;
    const double lg_ap1 = lgamma_pos_c(a + 1.0);
    if (u <= 0.5) {
        /* For t = e^y < 4.25e-18 (y < -40), P(a, t) = t^a / Gamma(a+1) * (1 + O(t)),
         * so y = y_asym has truncation error < 4.25e-18 (< 1 ULP in float64) and cleanly
         * underflows to subnormals or 0.0 when 2*exp(y_asym) < 5e-324! */
        double y_asym = (log(u) + lg_ap1) / a;
        if (y_asym < -40.0) {
            return (y_asym < -746.0) ? 0.0 : (2.0 * exp(y_asym));
        }
    }

    double y0;
    if (a < 1.0 && u < 0.05) {
        y0 = (log(u) + lg_ap1) / a;
    } else {
        double z = norm_ppf_c(u);
        double c = 2.0 / (9.0 * df);
        double wh = 1.0 - c + z * sqrt(c);
        if (wh > 0.15) {
            y0 = log(0.5 * df) + 3.0 * log(wh);
        } else {
            y0 = (log(u) + lg_ap1) / a;
        }
    }
    if (!isfinite(y0)) y0 = log(a > 1e-12 ? a : 1.0);
    if (y0 < -45.0) y0 = -45.0;
    if (y0 > 700.0) y0 = 700.0;

    /* Safeguarded bracketed Halley's method in y = log(x / 2), solving P(a, e^y) = u */
    double y_lo = y0 - 4.0;
    double y_hi = y0 + 4.0;
    double step_ex = 8.0;
    for (int ex = 0; ex < 60; ++ex) {
        double pl, ql;
        gammainc_p_q_c(a, exp(y_lo), &pl, &ql);
        double fl = (u <= 0.5) ? (pl - u) : (q_tgt - ql);
        if (fl <= 0.0 || y_lo <= -700.0) break;
        y_hi = y_lo;
        y_lo -= step_ex;
        step_ex *= 2.0;
        if (y_lo < -700.0) y_lo = -700.0;
    }
    step_ex = 8.0;
    for (int ex = 0; ex < 60; ++ex) {
        double ph, qh;
        gammainc_p_q_c(a, exp(y_hi), &ph, &qh);
        double fh = (u <= 0.5) ? (ph - u) : (q_tgt - qh);
        if (fh >= 0.0 || y_hi >= 708.0) break;
        y_lo = y_hi;
        y_hi += step_ex;
        step_ex *= 2.0;
        if (y_hi > 708.0) y_hi = 708.0;
    }

    double y = (y0 >= y_lo && y0 <= y_hi) ? y0 : 0.5 * (y_lo + y_hi);
    const double lg_a = lgamma_pos_c(a);
    double prev_abs_f = INFINITY;
    for (int it = 0; it < 120; ++it) {
        double t = exp(y);
        double pv, qv;
        gammainc_p_q_c(a, t, &pv, &qv);
        double f = (u <= 0.5) ? (pv - u) : (q_tgt - qv);
        double abs_f = fabs(f);
        if (abs_f <= 1e-15 * fmin(u, q_tgt) || (y_hi - y_lo) <= 1e-15 * (1.0 + fabs(y))) break;
        if (f < 0.0) y_lo = y;
        else y_hi = y;

        double log_fp = -t + a * y - lg_a;
        double y_next;
        if (log_fp > -720.0 && abs_f <= 0.5 * prev_abs_f) {
            double fp = exp(log_fp);
            double d = f / fp;
            double ratio2 = a - t;
            double denom = 1.0 - 0.5 * d * ratio2;
            double step = (fabs(denom) > 0.1) ? (d / denom) : d;
            y_next = y - step;
            if (!(y_next > y_lo && y_next < y_hi) || 2.0 * fabs(step) > (y_hi - y_lo)) {
                y_next = 0.5 * (y_lo + y_hi);
            }
            if (fabs(y_next - y) <= 1e-15 * (1.0 + fabs(y))) {
                y = y_next;
                break;
            }
        } else {
            y_next = 0.5 * (y_lo + y_hi);
        }
        prev_abs_f = abs_f;
        y = y_next;
    }
    return (y > 709.09) ? INFINITY : (2.0 * exp(y));
}

static double log_beta_term_eta_c(double a, double b, double eta) {
    if (fabs(eta) <= 35.0) {
        return log_beta_term_c(a, b, expit_c(eta), expit_c(-eta));
    }
    double log_w, log_z;
    if (eta >= 0.0) {
        double l1p = (eta < 45.0) ? log1p(exp(-eta)) : 0.0;
        log_w = -l1p;
        log_z = -eta - l1p;
    } else {
        double l1p = (eta > -45.0) ? log1p(exp(eta)) : 0.0;
        log_w = eta - l1p;
        log_z = -l1p;
    }
    return log_beta_inv_c(a, b) + a * log_w + b * log_z;
}

static double eval_betainc_logodds_resid_c(double u, double q_tgt, double a, double b, double lbi_ab, double eta, const double *pc) {
    if (eta < -700.0) {
        double log_iw = lbi_ab + a * eta - log(a);
        if (u <= 0.5) {
            return (log_iw <= -745.0) ? (-u) : (exp(log_iw) - u);
        }
        return (log_iw <= -745.0) ? (q_tgt - 1.0) : (q_tgt - (1.0 - exp(log_iw)));
    }
    if (eta > 700.0) {
        double log_iz = lbi_ab - b * eta - log(b);
        if (u <= 0.5) {
            return (log_iz <= -745.0) ? (1.0 - u) : ((1.0 - exp(log_iz)) - u);
        }
        return (log_iz <= -745.0) ? q_tgt : (q_tgt - exp(log_iz));
    }
    double w = expit_c(eta);
    double z = expit_c(-eta);
    if(pc && w>0. && z>0.) {
        double iw,iz;
        beta_bgrat_pq_c(a,b,w,z,&iw,&iz,pc);
        return u<=.5 ? iw-u : q_tgt-iz;
    }
    if (u <= 0.5) return betainc_zw_c(a, b, w, z, 0, 0.0) - u;
    return q_tgt - betainc_zw_c(b, a, z, w, 0, 0.0);
}

/* Core safeguarded Halley solver in log-odds eta = log(w / z) for I_w(a, b) = u (w = expit(eta), z = expit(-eta)) */
static double betainc_inv_impl(double u, double a, double b, const double *pc) {
    const double q_tgt = 1.0 - u;
    const double lbi_ab = log_beta_inv_c(a, b);
    /* Exact log-space asymptotic inversion when z or w < 1e-44 (avoids IEEE-754 subnormal mantissa loss!) */
    if (u <= 0.5) {
        double eta_asym = (log(u) + log(a) - lbi_ab) / a;
        if (eta_asym < -100.0 && (1.0 + fabs(b - 1.0)) * exp(eta_asym > -745.0 ? eta_asym : -745.0) < 1e-16) {
            return eta_asym;
        }
    } else {
        double eta_asym_hi = -(log(q_tgt) + log(b) - lbi_ab) / b;
        if (eta_asym_hi > 100.0 && (1.0 + fabs(a - 1.0)) * exp(-eta_asym_hi > -745.0 ? -eta_asym_hi : -745.0) < 1e-16) {
            return eta_asym_hi;
        }
    }
    /* Carter (1947) / Abramowitz & Stegun 26.6.16 or pure log-space initial log-odds approximation */
    double z_n = norm_ppf_c(u);
    double eta0;
    if (a >= 1.0 && b >= 1.0 && isfinite(z_n)) {
        double la = 1.0 / (2.0 * a - 1.0);
        double lb = 1.0 / (2.0 * b - 1.0);
        double h = 2.0 / (la + lb);
        double lam_c = (z_n * z_n - 3.0) / 6.0;
        double w_approx = (z_n * sqrt(h + lam_c) / h) - (la - lb) * (lam_c + 5.0 / 6.0 - 2.0 / (3.0 * h));
        eta0 = log(a / b) + 2.0 * w_approx;
    } else {
        double log_w0 = (log(u) + log(a) - lbi_ab) / a;
        double log_z0 = (log(q_tgt) + log(b) - lbi_ab) / b;
        if (log_w0 < -2.0 && log_z0 >= -2.0) eta0 = log_w0;
        else if (log_z0 < -2.0 && log_w0 >= -2.0) eta0 = -log_z0;
        else eta0 = log_w0 - log_z0;
    }
    if (!isfinite(eta0)) eta0 = log(a / b);
    if (eta0 < -1e6) eta0 = -1e6;
    if (eta0 > 1e6) eta0 = 1e6;

    double lo = eta0 - 4.0;
    double hi = eta0 + 4.0;
    double step_ex = 8.0;
    for (int ex = 0; ex < 60; ++ex) {
        double fl = eval_betainc_logodds_resid_c(u, q_tgt, a, b, lbi_ab, lo, pc);
        if (fl <= 0.0) break;
        hi = lo;
        lo -= step_ex;
        step_ex *= 2.0;
    }
    step_ex = 8.0;
    for (int ex = 0; ex < 60; ++ex) {
        double fh = eval_betainc_logodds_resid_c(u, q_tgt, a, b, lbi_ab, hi, pc);
        if (fh >= 0.0) break;
        lo = hi;
        hi += step_ex;
        step_ex *= 2.0;
    }

    double eta = (eta0 >= lo && eta0 <= hi) ? eta0 : 0.5 * (lo + hi);
    double prev_abs_f = INFINITY;
    for (int it = 0; it < 120; ++it) {
        double f = eval_betainc_logodds_resid_c(u, q_tgt, a, b, lbi_ab, eta, pc);
        double abs_f = fabs(f);
        if (abs_f <= 1e-15 * fmin(u, q_tgt) || (hi - lo) <= 1e-15 * (1.0 + fabs(eta))) break;
        if (f < 0.0) lo = eta;
        else hi = eta;

        double log_fp = log_beta_term_eta_c(a, b, eta);
        double eta_next;
        if (log_fp > -720.0 && abs_f <= 0.5 * prev_abs_f) {
            double fp = exp(log_fp);
            double d = f / fp;
            double w = expit_c(eta);
            double z = expit_c(-eta);
            double ratio2 = a * z - b * w;
            double denom = 1.0 - 0.5 * d * ratio2;
            double step = (fabs(denom) > 0.1) ? (d / denom) : d;
            eta_next = eta - step;
            if (!(eta_next > lo && eta_next < hi) || 2.0 * fabs(step) > (hi - lo)) {
                eta_next = 0.5 * (lo + hi);
            }
            if (fabs(eta_next - eta) <= 1e-15 * (1.0 + fabs(eta))) {
                eta = eta_next;
                break;
            }
        } else {
            eta_next = 0.5 * (lo + hi);
        }
        prev_abs_f = abs_f;
        eta = eta_next;
    }
    return eta;
}

static double betainc_inv_logodds_c(double u,double a,double b) {
    return betainc_inv_impl(u,a,b,NULL);
}

static double f_ppf_impl(double u, double df1, double df2, const double *pc) {
    if (isnan(u) || isnan(df1) || isnan(df2) || df1 <= 0.0 || df2 <= 0.0 || u < 0.0 || u > 1.0) return NAN;
    if (u == 0.0) return 0.0;
    if (u == 1.0) return INFINITY;
    if (isinf(df2)) {
        if (isinf(df1)) return 1.0;
        return chi2_ppf_c(u, df1) / df1;
    }
    if (isinf(df1)) {
        double c = chi2_ppf_c(1.0 - u, df2);
        return (c > 0.0) ? (df2 / c) : INFINITY;
    }
    double eta = betainc_inv_impl(u, 0.5 * df1, 0.5 * df2, pc);
    double lr = log(df2) - log(df1) + eta;
    if (lr < -746.0) return 0.0;
    if (lr > 709.78271289338397) return INFINITY;
    return exp(lr);
}

double f_ppf_c(double u,double df1,double df2) {
    return f_ppf_impl(u,df1,df2,NULL);
}

double t_isf_c(double p, double df) {
    if (isnan(p) || isnan(df) || df <= 0.0 || p < 0.0 || p > 1.0) return NAN;
    if (p == 0.0) return INFINITY;
    if (p == 1.0) return -INFINITY;
    if (p == 0.5) return 0.0;
    if (isinf(df)) return -norm_ppf_c(p);
    double sgn = (p < 0.5) ? 1.0 : -1.0;
    double p_tail = (p < 0.5) ? p : (1.0 - p);
    /* P(T_df >= t) = p_tail <=> I_z(df/2, 1/2) = 2*p_tail where z = df/(df+t^2), w = t^2/(df+t^2),
     * so solving I_z(df/2, 1/2) = 2*p_tail for log(z/w) = eta_z gives t = sqrt(df) * exp(-0.5 * eta_z)
     * with ZERO (1 - 2*p_tail) subtraction cancellation even for p_tail = 1e-300! */
    double eta_z = betainc_inv_logodds_c(2.0 * p_tail, 0.5 * df, 0.5);
    double lt = 0.5 * log(df) - 0.5 * eta_z;
    if (lt < -746.0) return 0.0;
    if (lt > 709.78271289338397) return sgn * INFINITY;
    return sgn * exp(lt);
}

int f_sf_vec_v7_c(const double *x, double df1, const double *df2, int n, double *out_p) {
    if (!x || !df2 || !out_p || n < 0 || !(isfinite(df1) && df1 > 0.0)) return -1;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n >= 1024)
#endif
    for (int i = 0; i < n; ++i) {
        if (!isfinite(x[i]) || !isfinite(df2[i]) || df2[i] <= 0.0) {
            out_p[i] = NAN;
        } else {
            double xv = (x[i] > 0.0) ? x[i] : 0.0;
            out_p[i] = f_sf_c(xv, df1, df2[i]);
        }
    }
    return 0;
}

/* General partial-pivoting Gaussian elimination for dense n x n systems (n <= MAX_N_LIMIT) */
static int solve_general_dense_c(int n, const double *A_in, const double *b_in, double *x_out) {
    if (n <= 0 || n > MAX_N_LIMIT) return -1;
    double A_st[MAX_N * MAX_N];
    double b_st[MAX_N];
    double *heap = NULL;
    double *A = A_st, *b = b_st;
    if (n > MAX_N) {
        heap = (double *)malloc(((size_t)n * (size_t)n + (size_t)n) * sizeof(double));
        if (!heap) return -2;
        A = heap;
        b = heap + (size_t)n * (size_t)n;
    }
    memcpy(A, A_in, (size_t)n * (size_t)n * sizeof(double));
    memcpy(b, b_in, (size_t)n * sizeof(double));

    for (int k = 0; k < n; ++k) {
        int piv = k;
        double max_v = fabs(A[(size_t)k * n + k]);
        for (int i = k + 1; i < n; ++i) {
            double v = fabs(A[(size_t)i * n + k]);
            if (v > max_v) { max_v = v; piv = i; }
        }
        if (!(max_v > 1e-24)) { free(heap); return -1; }
        if (piv != k) {
            for (int j = k; j < n; ++j) {
                double tmp = A[(size_t)k * n + j];
                A[(size_t)k * n + j] = A[(size_t)piv * n + j];
                A[(size_t)piv * n + j] = tmp;
            }
            double tb = b[k]; b[k] = b[piv]; b[piv] = tb;
        }
        double inv_p = 1.0 / A[(size_t)k * n + k];
        for (int i = k + 1; i < n; ++i) {
            double f = A[(size_t)i * n + k] * inv_p;
            A[(size_t)i * n + k] = 0.0;
            for (int j = k + 1; j < n; ++j) A[(size_t)i * n + j] -= f * A[(size_t)k * n + j];
            b[i] -= f * b[k];
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double acc = b[i];
        for (int j = i + 1; j < n; ++j) acc -= A[(size_t)i * n + j] * x_out[j];
        x_out[i] = acc / A[(size_t)i * n + i];
    }
    free(heap);
    return 0;
}

/* Cyclic Jacobi eigensolver for symmetric n x n matrices (n <= MAX_N_LIMIT), returning descending eigenvalues */
static int jacobi_sym_eig_desc_c(int n, const double *A_in, double *evals_desc) {
    if (n <= 0 || n > MAX_N_LIMIT) return -1;
    if (n == 1) { evals_desc[0] = A_in[0]; return 0; }
    double A_st[MAX_N * MAX_N];
    double *heap = NULL;
    double *A = A_st;
    if (n > MAX_N) {
        heap = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
        if (!heap) return -2;
        A = heap;
    }
    memcpy(A, A_in, (size_t)n * (size_t)n * sizeof(double));
    for (int sw = 0; sw < 50; ++sw) {
        double off2 = 0.0;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q)
                off2 += A[(size_t)p * n + q] * A[(size_t)p * n + q];
        if (sqrt(off2) <= 1e-15) break;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double apq = A[(size_t)p * n + q];
                if (fabs(apq) <= 1e-18) continue;
                double app = A[(size_t)p * n + p];
                double aqq = A[(size_t)q * n + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                A[(size_t)p * n + p] = app - t * apq;
                A[(size_t)q * n + q] = aqq + t * apq;
                A[(size_t)p * n + q] = A[(size_t)q * n + p] = 0.0;
                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[(size_t)r * n + p];
                    double arq = A[(size_t)r * n + q];
                    A[(size_t)r * n + p] = A[(size_t)p * n + r] = c * arp - s * arq;
                    A[(size_t)r * n + q] = A[(size_t)q * n + r] = s * arp + c * arq;
                }
            }
        }
    }
    for (int i = 0; i < n; ++i) evals_desc[i] = A[(size_t)i * n + i];
    free(heap);
    sort_double_buf(evals_desc, (size_t)n);
    for (int i = 0; i < n / 2; ++i) {
        double tmp = evals_desc[i];
        evals_desc[i] = evals_desc[n - 1 - i];
        evals_desc[n - 1 - i] = tmp;
    }
    return 0;
}

/* Box-constrained projected damped Newton + active-set polish for d <= 4 smooth objectives */
static double box_minimize_smooth_c(
    int d,
    void (*fg_hess)(const double *x, void *ctx, double *out_f, double *out_g, double *out_H),
    void *ctx,
    const double *x_init,
    const double *lo,
    const double *hi,
    double gtol,
    int max_iter,
    double *x_out
) {
    double x[4];
    for (int j = 0; j < d; ++j) {
        double v = x_init[j];
        if (v < lo[j]) v = lo[j];
        if (v > hi[j]) v = hi[j];
        x[j] = v;
    }
    double f_cur = 0.0, g_cur[4], H_cur[16];
    fg_hess(x, ctx, &f_cur, g_cur, H_cur);

    for (int it = 0; it < max_iter; ++it) {
        int free_idx[4];
        int nf = 0;
        double max_pg = 0.0;
        for (int j = 0; j < d; ++j) {
            int active_lo = (x[j] <= lo[j] + 1e-12) && (g_cur[j] >= 0.0);
            int active_hi = (x[j] >= hi[j] - 1e-12) && (g_cur[j] <= 0.0);
            if (!active_lo && !active_hi) {
                free_idx[nf++] = j;
                /* Projected gradient magnitude along box [lo, hi] */
                double x_pg = x[j] - g_cur[j];
                if (x_pg < lo[j]) x_pg = lo[j];
                if (x_pg > hi[j]) x_pg = hi[j];
                double pg = fabs(x[j] - x_pg);
                if (fabs(g_cur[j]) < pg) pg = fabs(g_cur[j]);
                if (pg > max_pg) max_pg = pg;
            }
        }
        if (nf == 0 || max_pg <= gtol) break;

        /* Solve reduced free-subspace damped Newton system (H_ff + lam I) s_f = -g_f */
        double Hf[16], gf[4], sf[4];
        for (int a = 0; a < nf; ++a) {
            gf[a] = -g_cur[free_idx[a]];
            for (int b = 0; b < nf; ++b) {
                Hf[a * nf + b] = H_cur[free_idx[a] * d + free_idx[b]];
            }
        }
        int step_ok = 0;
        double lam_try[6] = {0.0, 1e-10, 1e-6, 1e-3, 1e-1, 10.0};
        for (int li = 0; li < 6; ++li) {
            double H_reg[16], H_inv[16];
            memcpy(H_reg, Hf, (size_t)(nf * nf) * sizeof(double));
            for (int a = 0; a < nf; ++a) H_reg[a * nf + a] += lam_try[li];
            if (inv_and_logdet_spd(nf, H_reg, H_inv, NULL) == 0) {
                double gdot = 0.0;
                for (int a = 0; a < nf; ++a) {
                    double acc = 0.0;
                    for (int b = 0; b < nf; ++b) acc += H_inv[a * nf + b] * gf[b];
                    sf[a] = acc;
                    gdot += g_cur[free_idx[a]] * acc;
                }
                if (isfinite(gdot) && gdot < 0.0) {
                    step_ok = 1;
                    break;
                }
            }
        }
        if (!step_ok) {
            for (int a = 0; a < nf; ++a) sf[a] = -g_cur[free_idx[a]];
        }
        double max_sf = 0.0;
        for (int a = 0; a < nf; ++a) if (fabs(sf[a]) > max_sf) max_sf = fabs(sf[a]);
        if (max_sf > 5.0) {
            double sc = 5.0 / max_sf;
            for (int a = 0; a < nf; ++a) sf[a] *= sc;
        }

        double als = 1.0;
        int accepted = 0;
        for (int ls = 0; ls < 32; ++ls) {
            double x_try[4];
            memcpy(x_try, x, (size_t)d * sizeof(double));
            double dir_deriv = 0.0;
            for (int a = 0; a < nf; ++a) {
                int j = free_idx[a];
                double xn = x[j] + als * sf[a];
                if (xn < lo[j]) xn = lo[j];
                if (xn > hi[j]) xn = hi[j];
                x_try[j] = xn;
                dir_deriv += g_cur[j] * (xn - x[j]);
            }
            double f_try = 0.0, g_try[4], H_try[16];
            fg_hess(x_try, ctx, &f_try, g_try, H_try);
            double try_max_g = 0.0;
            for (int a = 0; a < nf; ++a) {
                int j = free_idx[a];
                int alo = (x_try[j] <= lo[j] + 1e-12) && (g_try[j] >= 0.0);
                int ahi = (x_try[j] >= hi[j] - 1e-12) && (g_try[j] <= 0.0);
                if (!alo && !ahi && fabs(g_try[j]) > try_max_g) try_max_g = fabs(g_try[j]);
            }
            if (isfinite(f_try) &&
                (f_try <= f_cur + 1e-4 * dir_deriv ||
                 (ls == 0 && f_try <= f_cur + 1e-12 * (1.0 + fabs(f_cur)) && try_max_g < max_pg))) {
                memcpy(x, x_try, (size_t)d * sizeof(double));
                f_cur = f_try;
                memcpy(g_cur, g_try, (size_t)d * sizeof(double));
                memcpy(H_cur, H_try, (size_t)(d * d) * sizeof(double));
                accepted = 1;
                break;
            }
            als *= 0.5;
        }
        if (!accepted) break;
    }

    memcpy(x_out, x, (size_t)d * sizeof(double));
    return f_cur;
}


/* ============================================================================
 * 7A. Wave-7 Pure-C99 Quantiles, Splines, Normalisation, Pooling, OOF Cell Var,
 *     and 2-Group / General GLM Residual & Technical Variance Projectors
 * ============================================================================ */

static double quantile_sorted_c(const double *vs, size_t n, double q) {
    if (n == 0) return NAN;
    if (n == 1 || q <= 0.0) return vs[0];
    if (q >= 1.0) return vs[n - 1];
    double pos = q * (double)(n - 1);
    size_t lo = (size_t)floor(pos);
    if (lo >= n - 1) return vs[n - 1];
    double frac = pos - (double)lo;
    return vs[lo] + frac * (vs[lo + 1] - vs[lo]);
}

static int unique_sorted_tol_c(const double *in_s, int n, double *out_u) {
    if (n <= 0) return 0;
    int m = 1;
    out_u[0] = in_s[0];
    for (int i = 1; i < n; ++i) {
        if (in_s[i] > out_u[m - 1]) {
            out_u[m++] = in_s[i];
        }
    }
    return m;
}

static double interp_1d_clamped_c(double x, const double *xp, const double *fp, int n) {
    if (n <= 0) return 0.0;
    if (n == 1 || x <= xp[0]) return fp[0];
    if (x >= xp[n - 1]) return fp[n - 1];
    int lo = 0, hi = n - 1;
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        if (xp[mid] <= x) lo = mid;
        else hi = mid;
    }
    double dx = xp[hi] - xp[lo];
    if (dx <= 0.0) return fp[lo];
    return fp[lo] + ((x - xp[lo]) / dx) * (fp[hi] - fp[lo]);
}

/* Pure-C99 piecewise-linear quantile-knot spline fit (exact mirror of _fit_smooth_trend_1d) */
int fit_smooth_trend_1d_v7_c(
    const double *x,
    const double *y,
    const double *w,
    int n,
    int n_knots,
    double *out_grid64,
    double *out_pred64
) {
    if (!x || !y || !out_grid64 || !out_pred64 || n <= 0 || n_knots < 2 || n_knots > 16) return -1;

    double *xv = (double *)malloc((size_t)n * sizeof(double));
    double *yv = (double *)malloc((size_t)n * sizeof(double));
    double *wv = (double *)malloc((size_t)n * sizeof(double));
    double *xs = (double *)malloc((size_t)n * sizeof(double));
    if (!xv || !yv || !wv || !xs) {
        free(xv); free(yv); free(wv); free(xs);
        return -2;
    }

    int m = 0;
    for (int i = 0; i < n; ++i) {
        if (!isfinite(x[i]) || !isfinite(y[i])) continue;
        double wi = 1.0;
        if (w != NULL) {
            if (!isfinite(w[i]) || w[i] <= 0.0) continue;
            wi = w[i];
        }
        xv[m] = x[i];
        yv[m] = y[i];
        wv[m] = wi;
        xs[m] = x[i];
        m++;
    }

    if (m < 20) {
        double med = (m > 0) ? median_buf_size(yv, (size_t)m) : 0.0;
        for (int g = 0; g < 64; ++g) {
            out_grid64[g] = (double)g / 63.0;
            out_pred64[g] = med;
        }
        free(xv); free(yv); free(wv); free(xs);
        return 0;
    }

    sort_double_buf(xs, (size_t)m);
    double raw_knots[16], knots[16];
    for (int k = 0; k < n_knots; ++k) {
        double q = 0.05 + 0.90 * ((double)k / (double)(n_knots - 1));
        raw_knots[k] = quantile_sorted_c(xs, (size_t)m, q);
    }
    int uk = unique_sorted_tol_c(raw_knots, n_knots, knots);
    if (uk < 2) {
        double med = median_buf_size(yv, (size_t)m);
        double x0 = xs[0], x1 = xs[m - 1];
        for (int g = 0; g < 64; ++g) {
            out_grid64[g] = x0 + (x1 - x0) * ((double)g / 63.0);
            out_pred64[g] = med;
        }
        free(xv); free(yv); free(wv); free(xs);
        return 0;
    }

    /* Basis columns: [1, x, max(0, x - knots[1]), ..., max(0, x - knots[uk - 2])] => P = uk */
    int P = uk;
    double G_mat[16 * 16], rhs[16], coef[16];
    memset(G_mat, 0, sizeof(G_mat));
    memset(rhs, 0, sizeof(rhs));

    /* Center/scale x around median for rock-solid normal-equation conditioning, then map directly */
    double x_mid = xs[m >> 1];
    double x_span = xs[m - 1] - xs[0];
    double inv_sc = (x_span > 1e-12) ? (1.0 / x_span) : 1.0;

    for (int i = 0; i < m; ++i) {
        double b_row[16];
        b_row[0] = 1.0;
        b_row[1] = (xv[i] - x_mid) * inv_sc;
        for (int k = 1; k < uk - 1; ++k) {
            double d = xv[i] - knots[k];
            b_row[1 + k] = (d > 0.0) ? (d * inv_sc) : 0.0;
        }
        double wi = wv[i];
        double wy = wi * yv[i];
        for (int a = 0; a < P; ++a) {
            rhs[a] += b_row[a] * wy;
            double wba = wi * b_row[a];
            for (int bb = a; bb < P; ++bb) {
                G_mat[(size_t)a * P + bb] += wba * b_row[bb];
            }
        }
    }
    double max_d = 0.0;
    for (int a = 0; a < P; ++a) {
        if (G_mat[(size_t)a * P + a] > max_d) max_d = G_mat[(size_t)a * P + a];
        for (int bb = a + 1; bb < P; ++bb) G_mat[(size_t)bb * P + a] = G_mat[(size_t)a * P + bb];
    }
    for (int a = 0; a < P; ++a) G_mat[(size_t)a * P + a] += 1e-14 * (max_d > 1.0 ? max_d : 1.0);
    if (solve_small_sym(P, G_mat, rhs, coef) != 0) {
        if (solve_general_dense_c(P, G_mat, rhs, coef) != 0) {
            memset(coef, 0, sizeof(coef));
            coef[0] = median_buf_size(yv, (size_t)m);
        }
    }

    double g0 = quantile_sorted_c(xs, (size_t)m, 0.01);
    double g1 = quantile_sorted_c(xs, (size_t)m, 0.99);
    for (int g = 0; g < 64; ++g) {
        double xg = g0 + (g1 - g0) * ((double)g / 63.0);
        out_grid64[g] = xg;
        double val = coef[0] + coef[1] * ((xg - x_mid) * inv_sc);
        for (int k = 1; k < uk - 1; ++k) {
            double d = xg - knots[k];
            if (d > 0.0) val += coef[1 + k] * (d * inv_sc);
        }
        out_pred64[g] = val;
    }

    free(xv); free(yv); free(wv); free(xs);
    return 0;
}

/* Sign-antisymmetric Half-Sample Mode & 35%-Shorth in pure ISO C99 */
static double hsm_lower_sorted_c(const double *v_in, size_t n_in) {
    if (n_in == 0) return 0.0;
    const double *v = v_in;
    size_t n = n_in;
    while (n > 3) {
        size_t h = (n + 1u) >> 1;
        size_t nw = n - h + 1u;
        double min_w = v[h - 1u] - v[0];
        for (size_t i = 1; i < nw; ++i) {
            double wi = v[i + h - 1u] - v[i];
            if (wi < min_w) min_w = wi;
        }
        double scale = v[n - 1u] - v[0];
        if (scale < 1.0) scale = 1.0;
        double tol = min_w + 1e-15 * scale;
        size_t cnt_tie = 0;
        for (size_t i = 0; i < nw; ++i) {
            if (v[i + h - 1u] - v[i] <= tol) cnt_tie++;
        }
        size_t target = (cnt_tie > 0) ? ((cnt_tie - 1u) >> 1) : 0;
        size_t j_pick = 0, seen = 0;
        for (size_t i = 0; i < nw; ++i) {
            if (v[i + h - 1u] - v[i] <= tol) {
                if (seen == target) { j_pick = i; break; }
                seen++;
            }
        }
        v += j_pick;
        n = h;
    }
    if (n == 1) return v[0];
    if (n == 2) return 0.5 * (v[0] + v[1]);
    double d1 = v[1] - v[0];
    double d2 = v[2] - v[1];
    double sp = v[2] - v[0];
    double tol = 1e-15 * (sp > 1.0 ? sp : 1.0);
    if (d1 < d2 - tol) return 0.5 * (v[0] + v[1]);
    if (d2 < d1 - tol) return 0.5 * (v[1] + v[2]);
    return v[1];
}

static int half_sample_mode_sym_rc_c(const double *x, int n, double *out_val) {
    if (!out_val) return -1;
    if (!x || n <= 0) { *out_val = 0.0; return 0; }
    double *vs = (double *)malloc((size_t)n * sizeof(double));
    double *vn = (double *)malloc((size_t)n * sizeof(double));
    if (!vs || !vn) { free(vs); free(vn); return -2; }
    size_t m = 0;
    for (int i = 0; i < n; ++i) {
        if (isfinite(x[i])) vs[m++] = x[i];
    }
    if (m == 0) { free(vs); free(vn); *out_val = 0.0; return 0; }
    sort_double_buf(vs, m);
    for (size_t i = 0; i < m; ++i) vn[i] = -vs[m - 1u - i];
    *out_val = 0.5 * (hsm_lower_sorted_c(vs, m) - hsm_lower_sorted_c(vn, m));
    free(vs); free(vn);
    return 0;
}

double half_sample_mode_sym_c(const double *x, int n) {
    if (!x || n <= 0) return 0.0;
    double res = 0.0;
    if (half_sample_mode_sym_rc_c(x, n, &res) != 0) return NAN;
    return res;
}

static double shorth_lower_sorted_c(const double *vs, size_t n, double frac) {
    if (n == 0) return 0.0;
    if (n < 5) {
        if (n & 1u) return vs[n >> 1];
        return 0.5 * (vs[(n >> 1) - 1u] + vs[n >> 1]);
    }
    size_t m = (size_t)ceil(frac * (double)n);
    if (m < 3u) m = 3u;
    if (m >= n) {
        double acc = 0.0;
        for (size_t i = 0; i < n; ++i) acc += vs[i];
        return acc / (double)n;
    }
    size_t nw = n - m + 1u;
    size_t best_j = 0;
    double best_w = vs[m - 1u] - vs[0];
    for (size_t j = 1; j < nw; ++j) {
        double w = vs[j + m - 1u] - vs[j];
        if (w < best_w) {
            best_w = w;
            best_j = j;
        }
    }
    double acc = 0.0;
    for (size_t i = best_j; i < best_j + m; ++i) acc += vs[i];
    return acc / (double)m;
}

static int shorth_location_sym_rc_c(const double *x, int n, double frac, double *out_val) {
    if (!out_val || !(isfinite(frac) && frac > 0.0 && frac <= 1.0)) return -1;
    if (!x || n <= 0) { *out_val = 0.0; return 0; }
    double *vs = (double *)malloc((size_t)n * sizeof(double));
    double *vn = (double *)malloc((size_t)n * sizeof(double));
    if (!vs || !vn) { free(vs); free(vn); return -2; }
    size_t m = 0;
    for (int i = 0; i < n; ++i) {
        if (isfinite(x[i])) vs[m++] = x[i];
    }
    if (m == 0) { free(vs); free(vn); *out_val = 0.0; return 0; }
    sort_double_buf(vs, m);
    for (size_t i = 0; i < m; ++i) vn[i] = -vs[m - 1u - i];
    *out_val = 0.5 * (shorth_lower_sorted_c(vs, m, frac) - shorth_lower_sorted_c(vn, m, frac));
    free(vs); free(vn);
    return 0;
}

double shorth_location_sym_c(const double *x, int n, double frac) {
    if (!(isfinite(frac) && frac > 0.0 && frac <= 1.0)) return NAN;
    if (!x || n <= 0) return 0.0;
    double res = 0.0;
    if (shorth_location_sym_rc_c(x, n, frac, &res) != 0) return NAN;
    return res;
}

/* Use a bounded three-way selection for the consensus reference. The
   fallback keeps a worst-case bound on monotone and tied assay profiles. */
static double consensus_median(double *x,int n) {
    int l=0,h=n,mid=n/2;
    for(int depth=0;depth<32 && h-l>24;depth++){
        double a=x[l],b=x[l+(h-l)/2],c=x[h-1];
        double pivot=fmax(fmin(a,b),fmin(fmax(a,b),c));
        int lo=l,hi=h,i=l;
        while(i<hi){
            double t=x[i];
            if(t<pivot){x[i++]=x[lo];x[lo++]=t;}
            else if(t>pivot){x[i]=x[--hi];x[hi]=t;}
            else i++;
        }
        if(mid<lo) h=lo;
        else if(mid>=hi) l=hi;
        else {l=lo;h=hi;break;}
    }
    sort_double_buf(x+l,h-l);
    if(n%2) return x[mid];
    double left=x[0];
    for(int i=1;i<mid;i++) if(x[i]>left) left=x[i];
    return .5*(left+x[mid]);
}

/* Finite binary64 values only. Flipping the sign bit of positive numbers
   and complementing negatives produces unsigned keys in numeric order. */
static void consensus_sort(double *x,int n) {
    if(n<1024 || sizeof(double)!=sizeof(uint64_t) || DBL_MANT_DIG!=53){
        sort_double_buf(x,n);
        return;
    }
    double *src=x,*dst=x+n;
    for(int shift=0;shift<64;shift+=11){
        int count[2048]={0};
        for(int i=0;i<n;i++){
            uint64_t v;
            memcpy(&v,src+i,sizeof(v));
            v^=(v>>63)?UINT64_MAX:UINT64_C(1)<<63;
            count[(v>>shift)&2047]++;
        }
        int base=0;
        for(int i=0;i<2048;i++){
            int next=base+count[i];
            count[i]=base;
            base=next;
        }
        for(int i=0;i<n;i++){
            uint64_t v;
            memcpy(&v,src+i,sizeof(v));
            v^=(v>>63)?UINT64_MAX:UINT64_C(1)<<63;
            dst[count[(v>>shift)&2047]++]=src[i];
        }
        double *t=src;src=dst;dst=t;
    }
}

/* Canonical consensus. All cross-run reductions use sorted values.
   Reversing and negating the sorted array avoids a second sort. */
static int consensus_shorth(const double *y,const int *subset,const int *counts,int g,int n,
                            int min_k,int overlap,double frac,double *out) {
    int good=0,fail=0;
    if(counts) for(int i=0;i<g;i++) good+=counts[i]>=min_k;
    double *ref=malloc((size_t)g*sizeof(double));
    if(!ref) return -2;
#ifdef _OPENMP
#pragma omp parallel reduction(|:fail)
#endif
    {
        double *x=malloc(((size_t)n+2u*(size_t)g)*sizeof(double));
        if(!x) fail=1;
#ifdef _OPENMP
#pragma omp for
#endif
        for(int i=0;i<g;i++){
            if(!x) { ref[i]=NAN; continue; }
            int m=0;
            for(int j=0;j<n;j++) {
                double v=y[(size_t)(subset?subset[i]:i)*n+j];
                if(isfinite(v)) x[m++]=v;
            }
            ref[i]=m ? consensus_median(x,m) : NAN;
        }
#ifdef _OPENMP
#pragma omp for
#endif
        for(int j=0;j<n;j++){
            if(!x) continue;
            int m=0;
            for(int restrict_k=counts && good>=overlap;restrict_k>=0;restrict_k--){
                m=0;
                for(int i=0;i<g;i++){
                    if(restrict_k && counts[i]<min_k) continue;
                    double d=y[(size_t)(subset?subset[i]:i)*n+j]-ref[i];
                    if(isfinite(d)) x[m++]=d;
                }
                if(m>=10) break;
            }
            out[j]=0;
            if(m>=5){
                consensus_sort(x,m);
                for(int i=0;i<m;i++) x[m+i]=-x[m-1-i];
                out[j]=.5*(shorth_lower_sorted_c(x,m,frac)-shorth_lower_sorted_c(x+m,m,frac));
            }
        }
        free(x);
    }
    free(ref);
    if(fail) return -2;
    double *tmp=malloc((size_t)n*sizeof(double));
    if(!tmp) return -2;
    memcpy(tmp,out,(size_t)n*sizeof(double));
    double mean=sorted_mean_buf(tmp,n);
    for(int i=0;i<n;i++) out[i]-=mean;
    free(tmp);
    return 0;
}

static int pairwise_mode_sync_v7_c_impl(int compat,
    const double *P0,
    const int *k_per_prot,
    int G,
    int N,
    int min_k,
    int min_overlap,
    double *out_shifts
) {
    if (!P0 || !out_shifts || G <= 0 || N < 1 || N > MAX_N_LIMIT) return -1;
    if (N == 1) { out_shifts[0] = 0.0; return 0; }

    if(N>(compat ? 128 : 64)) return consensus_shorth(P0,NULL,k_per_prot,G,N,min_k,min_overlap,.35,out_shifts);
    int use_hi_mask = 0;
    if (k_per_prot != NULL) {
        int n_hi = 0;
        for (int g = 0; g < G; ++g) if (k_per_prot[g] >= min_k) n_hi++;
        if (n_hi >= min_overlap) use_hi_mask = 1;
    }

    int npairs = (N * (N - 1)) / 2;
    double M_mat_st[MAX_N * MAX_N], W_mat_st[MAX_N * MAX_N], A_st[MAX_N * MAX_N], deg_st[MAX_N], b_st[MAX_N];
    int pair_s_st[MAX_N * MAX_N], pair_r_st[MAX_N * MAX_N];
    double *pw_d_heap = NULL;
    int *pw_i_heap = NULL;
    double *M_mat = M_mat_st, *W_mat = W_mat_st, *A = A_st, *deg = deg_st, *b = b_st;
    int *pair_s = pair_s_st, *pair_r = pair_r_st;
    if (N > MAX_N) {
        size_t nn = (size_t)N * (size_t)N;
        pw_d_heap = (double *)calloc(3u * nn + 2u * (size_t)N, sizeof(double));
        pw_i_heap = (int *)malloc(2u * (size_t)npairs * sizeof(int));
        if (!pw_d_heap || !pw_i_heap) { free(pw_d_heap); free(pw_i_heap); return -2; }
        M_mat = pw_d_heap; W_mat = M_mat + nn; A = W_mat + nn; deg = A + nn; b = deg + N;
        pair_s = pw_i_heap; pair_r = pair_s + npairs;
    } else {
        memset(M_mat_st, 0, sizeof(M_mat_st));
        memset(W_mat_st, 0, sizeof(W_mat_st));
    }
    int pidx = 0;
    for (int s = 0; s < N; ++s) {
        for (int r = s + 1; r < N; ++r) {
            pair_s[pidx] = s;
            pair_r[pidx] = r;
            pidx++;
        }
    }

    int alloc_err = 0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) reduction(|:alloc_err)
#endif
    for (int p = 0; p < npairs; ++p) {
        int s = pair_s[p];
        int r = pair_r[p];
        double *diffs = (double *)malloc((size_t)G * sizeof(double));
        if (!diffs) { alloc_err = 1; continue; }
        int cnt = 0;
        if (use_hi_mask) {
            for (int g = 0; g < G; ++g) {
                if (k_per_prot[g] < min_k) continue;
                double ys = P0[(size_t)g * (size_t)N + (size_t)s];
                double yr = P0[(size_t)g * (size_t)N + (size_t)r];
                if (isfinite(ys) && isfinite(yr)) diffs[cnt++] = ys - yr;
            }
        }
        if (!use_hi_mask || cnt < 10) {
            cnt = 0;
            for (int g = 0; g < G; ++g) {
                double ys = P0[(size_t)g * (size_t)N + (size_t)s];
                double yr = P0[(size_t)g * (size_t)N + (size_t)r];
                if (isfinite(ys) && isfinite(yr)) diffs[cnt++] = ys - yr;
            }
        }
        if (cnt >= 5) {
            double m_sr = 0.0;
            if (half_sample_mode_sym_rc_c(diffs, cnt, &m_sr) != 0) {
                alloc_err = 1;
            } else {
                M_mat[(size_t)s * N + r] = m_sr;
                M_mat[(size_t)r * N + s] = -m_sr;
                W_mat[(size_t)s * N + r] = (double)cnt;
                W_mat[(size_t)r * N + s] = (double)cnt;
            }
        }
        free(diffs);
    }
    if (alloc_err) { free(pw_d_heap); free(pw_i_heap); return -2; }
    double deg_sum = 0.0;
    for (int s = 0; s < N; ++s) {
        double ds = 0.0, bs = 0.0;
        for (int r = 0; r < N; ++r) {
            ds += W_mat[(size_t)s * N + r];
            bs += W_mat[(size_t)s * N + r] * M_mat[(size_t)s * N + r];
        }
        deg[s] = ds;
        b[s] = bs;
        deg_sum += ds;
    }
    double scale = deg_sum / (double)N;
    if (scale < 1.0) scale = 1.0;
    double c_add = scale / (double)N;
    for (int s = 0; s < N; ++s) {
        for (int r = 0; r < N; ++r) {
            A[(size_t)s * N + r] = ((s == r) ? deg[s] : 0.0) - W_mat[(size_t)s * N + r] + c_add;
        }
    }
    int s_rc1 = solve_general_dense_c(N, A, b, out_shifts);
    if (s_rc1 == -2) { free(pw_d_heap); free(pw_i_heap); return -2; }
    if (s_rc1 != 0) {
        for (int s = 0; s < N; ++s) A[(size_t)s * N + s] += 1e-6;
        int s_rc2 = solve_general_dense_c(N, A, b, out_shifts);
        if (s_rc2 == -2) { free(pw_d_heap); free(pw_i_heap); return -2; }
        if (s_rc2 != 0) {
            for (int s = 0; s < N; ++s) out_shifts[s] = 0.0;
            free(pw_d_heap); free(pw_i_heap);
            return 0;
        }
    }
    double m_sh = 0.0;
    for (int s = 0; s < N; ++s) m_sh += out_shifts[s];
    m_sh /= (double)N;
    for (int s = 0; s < N; ++s) out_shifts[s] -= m_sh;
    free(pw_d_heap); free(pw_i_heap);
    return 0;
}
int pairwise_mode_sync_v7_c(
    const double *P0,
    const int *k_per_prot,
    int G,
    int N,
    int min_k,
    int min_overlap,
    double *out_shifts
) {
    return pairwise_mode_sync_v7_c_impl(0,P0,k_per_prot,G,N,min_k,min_overlap,out_shifts);
}

static void smooth_bin_shifts_c(const double *S_in, const double *w, int nb, int N, double lam, double *S_out) {
    if (nb < 3) {
        memcpy(S_out, S_in, ((size_t)nb * N) * sizeof(double));
        return;
    }
    double w_pos_sum = 0.0;
    int n_pos = 0;
    for (int b = 0; b < nb; ++b) {
        if (w[b] > 0.0) { w_pos_sum += w[b]; n_pos++; }
    }
    double w_mean = (n_pos > 0 && (w_pos_sum / (double)n_pos) > 1e-12) ? (w_pos_sum / (double)n_pos) : 1.0;
    double wn[32];
    for (int b = 0; b < nb; ++b) wn[b] = w[b] / w_mean;

    double A[32 * 32];
    memset(A, 0, sizeof(A));
    for (int b = 0; b < nb; ++b) A[b * nb + b] = wn[b] + 1e-3;
    for (int k = 0; k < nb - 2; ++k) {
        int idx[3] = {k, k + 1, k + 2};
        double cf[3] = {1.0, -2.0, 1.0};
        for (int a = 0; a < 3; ++a)
            for (int bb = 0; bb < 3; ++bb)
                A[idx[a] * nb + idx[bb]] += lam * cf[a] * cf[bb];
    }

    for (int s = 0; s < N; ++s) {
        double rhs[32], col[32];
        for (int b = 0; b < nb; ++b) rhs[b] = wn[b] * S_in[(size_t)b * N + s];
        if (solve_general_dense_c(nb, A, rhs, col) != 0) {
            for (int b = 0; b < nb; ++b) col[b] = S_in[(size_t)b * N + s];
        }
        for (int b = 0; b < nb; ++b) S_out[(size_t)b * N + s] = col[b];
    }
    for (int b = 0; b < nb; ++b) {
        double rm = 0.0;
        for (int s = 0; s < N; ++s) rm += S_out[(size_t)b * N + s];
        rm /= (double)N;
        for (int s = 0; s < N; ++s) S_out[(size_t)b * N + s] -= rm;
    }
}

static int fit_shorth_bins_block_c(
    const double *Y_cur,
    const double *ion_mean,
    const int *ion_nobs,
    const int *ion_to_prot,
    const unsigned char *p_mask,
    const unsigned char *use_all,
    const double *edges,
    int nb,
    int M,
    int N,
    int min_nobs,
    int min_bin_sz,
    int min_pair_sz,
    double shorth_frac,
    double smooth_lambda,
    double *out_bc,
    double *out_bs_sm,
    double *out_bs_raw,
    double *out_bw
) {
    memset(out_bc, 0, (size_t)nb * sizeof(double));
    memset(out_bs_sm, 0, ((size_t)nb * N) * sizeof(double));
    if (out_bs_raw) memset(out_bs_raw, 0, ((size_t)nb * N) * sizeof(double));
    memset(out_bw, 0, (size_t)nb * sizeof(double));

    int *idx_u = (int *)malloc((size_t)M * sizeof(int));
    if (!idx_u) return -2;
    int nu = 0;
    if (p_mask != NULL) {
        for (int i = 0; i < M; ++i) {
            int pg = ion_to_prot[i];
            if (pg >= 0 && isfinite(ion_mean[i]) && ion_nobs[i] >= min_nobs && p_mask[pg]) {
                idx_u[nu++] = i;
            }
        }
        if (nu < 80) { free(idx_u); return 0; }
    } else {
        for (int i = 0; i < M; ++i) {
            if (use_all[i]) idx_u[nu++] = i;
        }
    }

    int *mb = (int *)malloc((size_t)(nu > 0 ? nu : 1) * sizeof(int));
    double *tmp_im = (double *)malloc((size_t)(nu > 0 ? nu : 1) * sizeof(double));
    double *bs_loc = (double *)calloc(((size_t)nb * N), sizeof(double));
    if (!mb || !tmp_im || !bs_loc) {
        free(idx_u); free(mb); free(tmp_im); free(bs_loc);
        return -2;
    }

    int n_pos_bins = 0;
    for (int b = 0; b < nb; ++b) {
        int nb_cnt = 0;
        double e_lo = edges[b], e_hi = edges[b + 1];
        for (int k = 0; k < nu; ++k) {
            int r = idx_u[k];
            double im = ion_mean[r];
            int in_b = (b < nb - 1) ? (im >= e_lo && im < e_hi) : (im >= e_lo && im <= e_hi);
            if (in_b) {
                mb[nb_cnt] = r;
                tmp_im[nb_cnt] = im;
                nb_cnt++;
            }
        }
        out_bc[b] = (nb_cnt > 0) ? median_buf_size(tmp_im, (size_t)nb_cnt) : (0.5 * (e_lo + e_hi));
        if (nb_cnt < min_bin_sz) continue;
        if(N>128){
            int rc=consensus_shorth(Y_cur,mb,NULL,nb_cnt,N,1,min_pair_sz,
                                    shorth_frac,bs_loc+(size_t)b*N);
            if(rc){
                free(idx_u); free(mb); free(tmp_im); free(bs_loc);
                return rc;
            }
            out_bw[b]=(double)nb_cnt;
            n_pos_bins++;
            continue;
        }

        int npairs = (N * (N - 1)) / 2;
        double Mm_st[MAX_N * MAX_N], Wm_st[MAX_N * MAX_N], A_st[MAX_N * MAX_N];
        double deg_st[MAX_N], rhs_st[MAX_N], sh_st[MAX_N];
        int ps_st[MAX_N * MAX_N], pr_st[MAX_N * MAX_N];
        double *sb_d_heap = NULL;
        int *sb_i_heap = NULL;
        double *Mm = Mm_st, *Wm = Wm_st, *A = A_st, *deg = deg_st, *rhs = rhs_st, *sh = sh_st;
        int *ps_arr = ps_st, *pr_arr = pr_st;
        if (N > MAX_N) {
            size_t nn = (size_t)N * (size_t)N;
            sb_d_heap = (double *)calloc(3u * nn + 3u * (size_t)N, sizeof(double));
            sb_i_heap = (int *)malloc(2u * (size_t)npairs * sizeof(int));
            if (!sb_d_heap || !sb_i_heap) {
                free(sb_d_heap); free(sb_i_heap);
                free(idx_u); free(mb); free(tmp_im); free(bs_loc);
                return -2;
            }
            Mm = sb_d_heap; Wm = Mm + nn; A = Wm + nn; deg = A + nn; rhs = deg + N; sh = rhs + N;
            ps_arr = sb_i_heap; pr_arr = ps_arr + npairs;
        } else {
            memset(Mm_st, 0, sizeof(Mm_st));
            memset(Wm_st, 0, sizeof(Wm_st));
        }
        int pidx = 0;
        for (int s = 0; s < N; ++s)
            for (int r = s + 1; r < N; ++r) { ps_arr[pidx] = s; pr_arr[pidx] = r; pidx++; }

        int a_err = 0;
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1) reduction(|:a_err)
#endif
        for (int p = 0; p < npairs; ++p) {
            int s = ps_arr[p], r = pr_arr[p];
            double *df_buf = (double *)malloc((size_t)nb_cnt * sizeof(double));
            if (!df_buf) { a_err = 1; continue; }
            int c_ok = 0;
            for (int k = 0; k < nb_cnt; ++k) {
                int row = mb[k];
                double ys = Y_cur[(size_t)row * (size_t)N + (size_t)s];
                double yr = Y_cur[(size_t)row * (size_t)N + (size_t)r];
                if (isfinite(ys) && isfinite(yr)) df_buf[c_ok++] = ys - yr;
            }
            if (c_ok >= min_pair_sz) {
                double m_sr = 0.0;
                if (shorth_location_sym_rc_c(df_buf, c_ok, shorth_frac, &m_sr) != 0) {
                    a_err = 1;
                } else {
                    Mm[(size_t)s * N + r] = m_sr;
                    Mm[(size_t)r * N + s] = -m_sr;
                    Wm[(size_t)s * N + r] = Wm[(size_t)r * N + s] = (double)c_ok;
                }
            }
            free(df_buf);
        }
        if (a_err) {
            free(sb_d_heap); free(sb_i_heap);
            free(idx_u); free(mb); free(tmp_im); free(bs_loc);
            return -2;
        }

        double min_deg = 1e300, sum_deg = 0.0;
        for (int s = 0; s < N; ++s) {
            double ds = 0.0, rs = 0.0;
            for (int r = 0; r < N; ++r) {
                ds += Wm[(size_t)s * N + r];
                rs += Wm[(size_t)s * N + r] * Mm[(size_t)s * N + r];
            }
            deg[s] = ds;
            rhs[s] = rs;
            sum_deg += ds;
            if (ds < min_deg) min_deg = ds;
        }
        if (min_deg <= 0.0) { free(sb_d_heap); free(sb_i_heap); continue; }
        double sc = sum_deg / (double)N;
        if (sc < 1.0) sc = 1.0;
        double c_add = sc / (double)N;
        for (int s = 0; s < N; ++s)
            for (int r = 0; r < N; ++r)
                A[(size_t)s * N + r] = ((s == r) ? deg[s] : 0.0) - Wm[(size_t)s * N + r] + c_add;

        int sb_rc = solve_general_dense_c(N, A, rhs, sh);
        if (sb_rc == -2) {
            free(sb_d_heap); free(sb_i_heap);
            free(idx_u); free(mb); free(tmp_im); free(bs_loc);
            return -2;
        }
        if (sb_rc != 0) { free(sb_d_heap); free(sb_i_heap); continue; }
        double m_sh = 0.0;
        for (int s = 0; s < N; ++s) m_sh += sh[s];
        m_sh /= (double)N;
        for (int s = 0; s < N; ++s) bs_loc[(size_t)b * N + s] = sh[s] - m_sh;
        out_bw[b] = (double)nb_cnt;
        n_pos_bins++;
        free(sb_d_heap); free(sb_i_heap);
    }

    if (out_bs_raw) memcpy(out_bs_raw, bs_loc, ((size_t)nb * N) * sizeof(double));
    if (n_pos_bins < 4) {
        free(idx_u); free(mb); free(tmp_im); free(bs_loc);
        return 0;
    }
    smooth_bin_shifts_c(bs_loc, out_bw, nb, N, smooth_lambda, out_bs_sm);
    free(idx_u); free(mb); free(tmp_im); free(bs_loc);
    return 1;
}

static int oof_shorth_one_side_c(
    const double *Y,
    const int *starts,
    const int *ends,
    int M,
    int G,
    int N,
    int n_bins,
    int n_iter,
    double shorth_frac,
    double smooth_lambda,
    double r_cross_gate,
    double rms_gate,
    double sv2_ratio_gate,
    int force_apply,
    double *out_cell_shifts,
    double *out_diag7 /* rms_init, r_cross_init, w_oof_init, sv2_ratio_init, rms_final, applied, med_p_sd_init */
) {
    if (M <= 0 || G <= 0 || N < 2 || N > MAX_N_LIMIT) return -1;
    for (int k = 0; k < 7; ++k) out_diag7[k] = 0.0;
    size_t MN = 0, GN = 0, mn_bytes = 0, gn_bytes = 0, max_mg_bytes = 0;
    if (checked_mul_size((size_t)M, (size_t)N, &MN) != 0 ||
        checked_mul_size((size_t)G, (size_t)N, &GN) != 0 ||
        checked_mul_size(MN, sizeof(double), &mn_bytes) != 0 ||
        checked_mul_size(GN, sizeof(double), &gn_bytes) != 0 ||
        checked_mul_size((size_t)(M > G ? M : G), sizeof(double), &max_mg_bytes) != 0) {
        return -2;
    }

    int *counts = (int *)malloc((size_t)G * sizeof(int));
    int *ion_to_prot = (int *)malloc((size_t)M * sizeof(int));
    double *P_cur = (double *)malloc(gn_bytes);
    double *Y_cur = (double *)malloc(mn_bytes);
    double *p_sd = (double *)malloc((size_t)G * sizeof(double));
    double *p_mean = (double *)malloc((size_t)G * sizeof(double));
    int *p_nobs = (int *)malloc((size_t)G * sizeof(int));
    double *ion_mean = (double *)malloc((size_t)M * sizeof(double));
    int *ion_nobs = (int *)malloc((size_t)M * sizeof(int));
    unsigned char *p_good = (unsigned char *)malloc((size_t)G);
    unsigned char *p_anc = (unsigned char *)malloc((size_t)G);
    unsigned char *even_anc = (unsigned char *)malloc((size_t)G);
    unsigned char *odd_anc = (unsigned char *)malloc((size_t)G);
    unsigned char *use_all = (unsigned char *)malloc((size_t)M);
    double *tmp_vec = (double *)malloc(max_mg_bytes);

    if (!counts || !ion_to_prot || !P_cur || !Y_cur || !p_sd || !p_mean || !p_nobs ||
        !ion_mean || !ion_nobs || !p_good || !p_anc || !even_anc || !odd_anc || !use_all || !tmp_vec) {
        free(counts); free(ion_to_prot); free(P_cur); free(Y_cur); free(p_sd); free(p_mean); free(p_nobs);
        free(ion_mean); free(ion_nobs); free(p_good); free(p_anc); free(even_anc); free(odd_anc); free(use_all); free(tmp_vec);
        return -2;
    }

    for (int r = 0; r < M; ++r) ion_to_prot[r] = -1;
    for (int g = 0; g < G; ++g) {
        counts[g] = ends[g] - starts[g];
        for (int r = starts[g]; r < ends[g]; ++r) ion_to_prot[r] = g;
    }

    int rc = prelim_profiles_c(Y, starts, ends, M, G, N, P_cur);
    if (rc != 0) {
        free(counts); free(ion_to_prot); free(P_cur); free(Y_cur); free(p_sd); free(p_mean); free(p_nobs);
        free(ion_mean); free(ion_nobs); free(p_good); free(p_anc); free(even_anc); free(odd_anc); free(use_all); free(tmp_vec);
        return rc;
    }
    double gsh_st[MAX_N], bs_sm_st[25 * MAX_N], s_even_st[25 * MAX_N], s_odd_st[25 * MAX_N], me_st[MAX_N], mo_st[MAX_N];
    double *oof_heap = NULL;
    double *gsh = gsh_st, *bs_sm = bs_sm_st, *s_even = s_even_st, *s_odd = s_odd_st, *me = me_st, *mo = mo_st;
    if (N > MAX_N) {
        oof_heap = (double *)malloc(78u * (size_t)N * sizeof(double));
        if (!oof_heap) {
            free(counts); free(ion_to_prot); free(P_cur); free(Y_cur); free(p_sd); free(p_mean); free(p_nobs);
            free(ion_mean); free(ion_nobs); free(p_good); free(p_anc); free(even_anc); free(odd_anc); free(use_all); free(tmp_vec);
            return -2;
        }
        gsh = oof_heap; bs_sm = gsh + N; s_even = bs_sm + 25 * N; s_odd = s_even + 25 * N; me = s_odd + 25 * N; mo = me + N;
    }
    rc = pairwise_mode_sync_v7_c(P_cur, counts, G, N, 3, 50, gsh);
    if (rc != 0) {
        free(oof_heap);
        free(counts); free(ion_to_prot); free(P_cur); free(Y_cur); free(p_sd); free(p_mean); free(p_nobs);
        free(ion_mean); free(ion_nobs); free(p_good); free(p_anc); free(even_anc); free(odd_anc); free(use_all); free(tmp_vec);
        return rc;
    }

    for (int i = 0; i < M; ++i) {
        for (int s = 0; s < N; ++s) {
            size_t idx = (size_t)i * (size_t)N + (size_t)s;
            out_cell_shifts[idx] = gsh[s];
            Y_cur[idx] = Y[idx] - gsh[s];
        }
    }

    int min_nobs = (N - 1 > 2) ? (N - 1) : 2;
    double w_oof_saved = 0.0;

    for (int it = 0; it < n_iter; ++it) {
        int prc = prelim_profiles_c(Y_cur, starts, ends, M, G, N, P_cur);
        if (prc != 0) { rc = prc; break; }

        int n_pgood = 0;
        for (int g = 0; g < G; ++g) {
            int no = 0;
            double sm = 0.0;
            for (int s = 0; s < N; ++s) {
                double v = P_cur[(size_t)g * (size_t)N + (size_t)s];
                if (isfinite(v)) { sm += v; no++; }
            }
            p_nobs[g] = no;
            if (no >= 1) {
                double mu = sm / (double)no;
                p_mean[g] = mu;
                double ss = 0.0;
                for (int s = 0; s < N; ++s) {
                    double v = P_cur[(size_t)g * (size_t)N + (size_t)s];
                    if (isfinite(v)) { double d = v - mu; ss += d * d; }
                }
                p_sd[g] = sqrt(ss / (double)no);
            } else {
                p_mean[g] = NAN;
                p_sd[g] = NAN;
            }
            p_good[g] = (unsigned char)(isfinite(p_sd[g]) && isfinite(p_mean[g]) && no >= min_nobs);
            if (p_good[g]) n_pgood++;
        }

        for (int i = 0; i < M; ++i) {
            int no = 0;
            double sm = 0.0;
            for (int s = 0; s < N; ++s) {
                double v = Y_cur[(size_t)i * (size_t)N + (size_t)s];
                if (isfinite(v)) { sm += v; no++; }
            }
            ion_nobs[i] = no;
            ion_mean[i] = (no > 0) ? (sm / (double)no) : NAN;
        }

        memset(p_anc, 0, (size_t)G);
        if (n_pgood >= 100) {
            int c_g = 0;
            for (int g = 0; g < G; ++g) if (p_good[g]) tmp_vec[c_g++] = p_mean[g];
            sort_double_buf(tmp_vec, (size_t)c_g);
            double q_edges[5];
            for (int q = 0; q < 5; ++q) q_edges[q] = quantile_sorted_c(tmp_vec, (size_t)c_g, 0.25 * (double)q);
            for (int q = 0; q < 4; ++q) {
                double hi_b = q_edges[q + 1] + ((q == 3) ? 1e-9 : -1e-12);
                int n_qm = 0;
                for (int g = 0; g < G; ++g) {
                    if (p_good[g] && p_mean[g] >= q_edges[q] && p_mean[g] <= hi_b) {
                        tmp_vec[n_qm++] = p_sd[g];
                    }
                }
                if (n_qm >= 20) {
                    sort_double_buf(tmp_vec, (size_t)n_qm);
                    double thr = quantile_sorted_c(tmp_vec, (size_t)n_qm, 0.55);
                    for (int g = 0; g < G; ++g) {
                        if (p_good[g] && p_mean[g] >= q_edges[q] && p_mean[g] <= hi_b && p_sd[g] <= thr) {
                            p_anc[g] = 1;
                        }
                    }
                }
            }
        }
        int n_anc = 0;
        for (int g = 0; g < G; ++g) if (p_anc[g]) n_anc++;
        if (n_anc < 100) {
            memcpy(p_anc, p_good, (size_t)G);
            n_anc = n_pgood;
        }
        if (!force_apply && n_anc < 80) break;

        memset(even_anc, 0, (size_t)G);
        memset(odd_anc, 0, (size_t)G);
        int n_ev = 0, n_od = 0, seen_a = 0;
        for (int g = 0; g < G; ++g) {
            if (!p_anc[g]) continue;
            if ((seen_a & 1) == 0) { even_anc[g] = 1; n_ev++; }
            else { odd_anc[g] = 1; n_od++; }
            seen_a++;
        }
        if (!force_apply && (n_ev < 40 || n_od < 40)) break;

        int n_uall = 0;
        for (int i = 0; i < M; ++i) {
            int pg = ion_to_prot[i];
            unsigned char u = (unsigned char)(pg >= 0 && pg < G && isfinite(ion_mean[i]) && ion_nobs[i] >= min_nobs && p_anc[pg]);
            use_all[i] = u;
            if (u) n_uall++;
        }
        if (n_uall < 200) {
            n_uall = 0;
            for (int i = 0; i < M; ++i) {
                unsigned char u = (unsigned char)(isfinite(ion_mean[i]) && ion_nobs[i] >= min_nobs);
                use_all[i] = u;
                if (u) n_uall++;
            }
        }
        if (n_uall < 120) break;

        int c_u = 0;
        for (int i = 0; i < M; ++i) if (use_all[i]) tmp_vec[c_u++] = ion_mean[i];
        sort_double_buf(tmp_vec, (size_t)c_u);
        int nb_req = (n_bins > 24) ? 24 : (n_bins < 4 ? 4 : n_bins);
        double raw_edges[26], edges[26];
        for (int b = 0; b <= nb_req; ++b) {
            raw_edges[b] = quantile_sorted_c(tmp_vec, (size_t)c_u, (double)b / (double)nb_req);
        }
        int n_ed = unique_sorted_tol_c(raw_edges, nb_req + 1, edges);
        int nb = n_ed - 1;
        if (nb < 4) break;

        double bc_f[25], bw_f[25];
        int ok_f = fit_shorth_bins_block_c(Y_cur, ion_mean, ion_nobs, ion_to_prot, NULL, use_all,
                                           edges, nb, M, N, min_nobs, 30, 15, shorth_frac, smooth_lambda,
                                           bc_f, bs_sm, NULL, bw_f);
        if (ok_f < 0) { rc = ok_f; break; }
        if (!ok_f) break;

        double ss_sm = 0.0;
        for (int idx = 0; idx < nb * N; ++idx) ss_sm += bs_sm[idx] * bs_sm[idx];
        double rms = sqrt(ss_sm / (double)(nb * N));

        double ev0 = 0.0, ev1 = 0.0;
        if (N <= MAX_N) {
            double gram_sm[MAX_N * MAX_N], evals_sm[MAX_N];
            for (int s1 = 0; s1 < N; ++s1) {
                for (int s2 = s1; s2 < N; ++s2) {
                    double acc = 0.0;
                    for (int b = 0; b < nb; ++b) acc += bs_sm[(size_t)b * N + s1] * bs_sm[(size_t)b * N + s2];
                    gram_sm[(size_t)s1 * N + s2] = gram_sm[(size_t)s2 * N + s1] = acc;
                }
            }
            (void)jacobi_sym_eig_desc_c(N, gram_sm, evals_sm);
            ev0 = (evals_sm[0] > 0.0) ? evals_sm[0] : 0.0;
            ev1 = (N >= 2 && evals_sm[1] > 0.0) ? evals_sm[1] : 0.0;
        } else {
            /* Dual nb x nb Gram B B^T has exact identical non-zero singular values squared in O(nb^2 N) */
            double gram_bb[25 * 25], evals_bb[25];
            for (int b1 = 0; b1 < nb; ++b1) {
                for (int b2 = b1; b2 < nb; ++b2) {
                    double acc = 0.0;
                    for (int s = 0; s < N; ++s) acc += bs_sm[(size_t)b1 * N + s] * bs_sm[(size_t)b2 * N + s];
                    gram_bb[b1 * nb + b2] = gram_bb[b2 * nb + b1] = acc;
                }
            }
            (void)jacobi_sym_eig_desc_c(nb, gram_bb, evals_bb);
            ev0 = (evals_bb[0] > 0.0) ? evals_bb[0] : 0.0;
            ev1 = (nb >= 2 && evals_bb[1] > 0.0) ? evals_bb[1] : 0.0;
        }
        double sv2_ratio = (N >= 2) ? (sqrt(ev1) / (sqrt(ev0) > 1e-12 ? sqrt(ev0) : 1e-12)) : 1.0;

        double bc_e[25], bw_e[25];
        double bc_o[25], bw_o[25];
        int ok_e = fit_shorth_bins_block_c(Y_cur, ion_mean, ion_nobs, ion_to_prot, even_anc, use_all,
                                           edges, nb, M, N, min_nobs, 15, 10, shorth_frac, smooth_lambda,
                                           bc_e, s_even, NULL, bw_e);
        int ok_o = fit_shorth_bins_block_c(Y_cur, ion_mean, ion_nobs, ion_to_prot, odd_anc, use_all,
                                           edges, nb, M, N, min_nobs, 15, 10, shorth_frac, smooth_lambda,
                                           bc_o, s_odd, NULL, bw_o);
        if (ok_e < 0 || ok_o < 0) { rc = -2; break; }
        if (!force_apply && !(ok_e && ok_o)) {
            if (it == 0) {
                out_diag7[0] = rms;
                out_diag7[1] = 0.0;
                out_diag7[2] = 0.0;
                out_diag7[3] = sv2_ratio;
                out_diag7[4] = rms;
                out_diag7[5] = 0.0;
            }
            break;
        }

        double r_cross = 0.0;
        if (ok_e && ok_o) {
            for (int s = 0; s < N; ++s) {
                double ae = 0.0, ao = 0.0;
                for (int b = 0; b < nb; ++b) { ae += s_even[(size_t)b * N + s]; ao += s_odd[(size_t)b * N + s]; }
                me[s] = ae / (double)nb;
                mo[s] = ao / (double)nb;
            }
            double ne = 0.0, no = 0.0, dot = 0.0;
            for (int b = 0; b < nb; ++b) {
                for (int s = 0; s < N; ++s) {
                    double ce = s_even[(size_t)b * N + s] - me[s];
                    double co = s_odd[(size_t)b * N + s] - mo[s];
                    ne += ce * ce;
                    no += co * co;
                    dot += ce * co;
                }
            }
            if (ne > 1e-12 && no > 1e-12) r_cross = dot / sqrt(ne * no);
        }

        double w_oof;
        if (it == 0) {
            double med_p_sd = 0.0;
            if (n_pgood >= 50) {
                int c_sd = 0;
                for (int g = 0; g < G; ++g) if (p_good[g]) tmp_vec[c_sd++] = p_sd[g];
                med_p_sd = median_buf_size(tmp_vec, (size_t)c_sd);
            }
            out_diag7[0] = rms;
            out_diag7[1] = r_cross;
            out_diag7[3] = sv2_ratio;
            out_diag7[6] = med_p_sd;

            double t_cs = (med_p_sd - 0.28) / 0.10;
            if (t_cs < 0.0) t_cs = 0.0;
            if (t_cs > 1.0) t_cs = 1.0;
            double w_cs = t_cs * t_cs * (3.0 - 2.0 * t_cs);
            double r_gate_eff = r_cross_gate + w_cs * (0.88 - r_cross_gate);
            double rms_gate_eff = rms_gate + w_cs * (0.060 - rms_gate);
            int pass_rank = (N < 4) || (sv2_ratio >= sv2_ratio_gate);

            if (force_apply) {
                w_oof = 1.0;
            } else if (r_cross >= r_gate_eff && rms >= rms_gate_eff && pass_rank) {
                double ramp = (r_cross - 0.60) / 0.25;
                if (ramp > 1.0) ramp = 1.0;
                double w_sb = (2.0 * r_cross) / (1.0 + r_cross);
                w_oof = (r_cross >= 0.85) ? ((ramp > w_sb) ? ramp : w_sb) : (ramp * w_sb);
                if (w_oof < 0.0) w_oof = 0.0;
                if (w_oof > 1.0) w_oof = 1.0;
            } else {
                w_oof = 0.0;
            }
            /* Match Wave-6 4-decimal w_oof rounding for iteration 2 consistency */
            w_oof_saved = floor(w_oof * 10000.0 + 0.5) / 10000.0;
            out_diag7[2] = w_oof;
            if (w_oof <= 0.0) {
                out_diag7[4] = rms;
                out_diag7[5] = 0.0;
                break;
            }
            out_diag7[5] = 1.0;
        } else {
            w_oof = w_oof_saved;
        }

        out_diag7[4] = rms;
        int n_im_fin = 0;
        for (int i = 0; i < M; ++i) if (isfinite(ion_mean[i])) tmp_vec[n_im_fin++] = ion_mean[i];
        double med_im = (n_im_fin > 0) ? median_buf_size(tmp_vec, (size_t)n_im_fin) : 0.0;

        double bs_col[25];
        for (int s = 0; s < N; ++s) {
            for (int b = 0; b < nb; ++b) bs_col[b] = bs_sm[(size_t)b * N + s];
            for (int i = 0; i < M; ++i) {
                double im = isfinite(ion_mean[i]) ? ion_mean[i] : med_im;
                double step_v = w_oof * interp_1d_clamped_c(im, bc_f, bs_col, nb);
                size_t idx = (size_t)i * (size_t)N + (size_t)s;
                out_cell_shifts[idx] += step_v;
                Y_cur[idx] -= step_v;
            }
        }
    }

    free(oof_heap);
    free(counts); free(ion_to_prot); free(P_cur); free(Y_cur); free(p_sd); free(p_mean); free(p_nobs);
    free(ion_mean); free(ion_nobs); free(p_good); free(p_anc); free(even_anc); free(odd_anc); free(use_all); free(tmp_vec);
    return rc;
}

int oof_shorth_sync_v7_c(
    const double *Y_in,
    const int *starts,
    const int *ends,
    int M,
    int G,
    int N,
    int n_bins,
    int n_iter,
    double shorth_frac,
    double smooth_lambda,
    double r_cross_gate,
    double rms_gate,
    double sv2_ratio_gate,
    int force_apply,
    double *out_Y_norm,
    double *out_cell_shifts,
    double *out_diag6 /* rms_init, r_cross_init, w_oof_init, sv2_ratio_init, rms_final, applied */
) {
    if (!Y_in || !starts || !ends || !out_Y_norm || !out_cell_shifts || !out_diag6 ||
        M <= 0 || G <= 0 || N < 2 || N > MAX_N_LIMIT ||
        !(isfinite(shorth_frac) && shorth_frac > 0.0 && shorth_frac <= 1.0)) {
        return -1;
    }
    int vrc = validate_complete_partition_c(starts, ends, G, M);
    if (vrc != 0) return vrc;

    size_t MN = 0, mn_bytes = 0;
    if (checked_mul_size((size_t)M, (size_t)N, &MN) != 0 ||
        checked_mul_size(MN, sizeof(double), &mn_bytes) != 0) return -1;

    double *Y_neg = (double *)malloc(mn_bytes);
    double *sh_pos = (double *)malloc(mn_bytes);
    double *sh_neg = (double *)malloc(mn_bytes);
    if (!Y_neg || !sh_pos || !sh_neg) {
        free(Y_neg); free(sh_pos); free(sh_neg);
        return -2;
    }
    for (size_t idx = 0; idx < MN; ++idx) Y_neg[idx] = -Y_in[idx];

    double d_pos[7], d_neg[7];
    int rc1 = oof_shorth_one_side_c(Y_in, starts, ends, M, G, N, n_bins, n_iter, shorth_frac,
                                    smooth_lambda, r_cross_gate, rms_gate, sv2_ratio_gate,
                                    force_apply, sh_pos, d_pos);
    int rc2 = (rc1 == 0) ? oof_shorth_one_side_c(Y_neg, starts, ends, M, G, N, n_bins, n_iter, shorth_frac,
                                                 smooth_lambda, r_cross_gate, rms_gate, sv2_ratio_gate,
                                                 force_apply, sh_neg, d_neg) : rc1;
    if (rc1 != 0 || rc2 != 0) {
        free(Y_neg); free(sh_pos); free(sh_neg);
        return (rc1 != 0) ? rc1 : rc2;
    }

    for (size_t idx = 0; idx < MN; ++idx) {
        double cs = 0.5 * (sh_pos[idx] - sh_neg[idx]);
        out_cell_shifts[idx] = cs;
        out_Y_norm[idx] = Y_in[idx] - cs;
    }
    for (int k = 0; k < 5; ++k) out_diag6[k] = 0.5 * (d_pos[k] + d_neg[k]);
    out_diag6[5] = (d_pos[5] > 0.5 || d_neg[5] > 0.5) ? 1.0 : 0.0;

    free(Y_neg); free(sh_pos); free(sh_neg);
    return 0;
}

/* Smooth trend-gated 35%-Shorth ion mode sync (normalize_mode = 'shorth_ion' / 'shorth_ion_force') */
int smooth_shorth_sync_v7_c(
    const double *Y_in,
    const int *starts,
    const int *ends,
    int M,
    int G,
    int N,
    int n_bins,
    int n_iter,
    double shorth_frac,
    double smooth_lambda,
    double rms_gate,
    double f_poly_gate,
    double lag1_gate,
    double sv2_ratio_gate,
    int force_apply,
    double *out_Y_norm,
    double *out_cell_shifts,
    double *out_diag6 /* rms_init, f_poly_init, lag1_init, sv2_ratio_init, rms_final, applied */
) {
    if (!Y_in || !starts || !ends || !out_Y_norm || !out_cell_shifts || !out_diag6 ||
        M <= 0 || G <= 0 || N < 2 || N > MAX_N_LIMIT ||
        !(isfinite(shorth_frac) && shorth_frac > 0.0 && shorth_frac <= 1.0)) return -1;
    int vrc = validate_complete_partition_c(starts, ends, G, M);
    if (vrc != 0) return vrc;
    size_t MN_chk = 0, GN = 0;
    if (checked_mul_size((size_t)M, (size_t)N, &MN_chk) != 0 ||
        checked_mul_size((size_t)G, (size_t)N, &GN) != 0) return -1;

    int *counts = (int *)malloc((size_t)G * sizeof(int));
    int *ion_to_prot = (int *)malloc((size_t)M * sizeof(int));
    double *P_cur = (double *)malloc(GN * sizeof(double));
    double *p_sd = (double *)malloc((size_t)G * sizeof(double));
    double *p_mean = (double *)malloc((size_t)G * sizeof(double));
    double *ion_mean = (double *)malloc((size_t)M * sizeof(double));
    int *ion_nobs = (int *)malloc((size_t)M * sizeof(int));
    unsigned char *p_good = (unsigned char *)malloc((size_t)G);
    unsigned char *p_anc = (unsigned char *)malloc((size_t)G);
    unsigned char *use_ion = (unsigned char *)malloc((size_t)M);
    double *tmp_vec = (double *)malloc((size_t)(M > G ? M : G) * sizeof(double));
    if (!counts || !ion_to_prot || !P_cur || !p_sd || !p_mean || !ion_mean || !ion_nobs ||
        !p_good || !p_anc || !use_ion || !tmp_vec) {
        free(counts); free(ion_to_prot); free(P_cur); free(p_sd); free(p_mean);
        free(ion_mean); free(ion_nobs); free(p_good); free(p_anc); free(use_ion); free(tmp_vec);
        return -2;
    }

    for (int r = 0; r < M; ++r) ion_to_prot[r] = -1;
    for (int g = 0; g < G; ++g) {
        counts[g] = ends[g] - starts[g];
        for (int r = starts[g]; r < ends[g]; ++r) ion_to_prot[r] = g;
    }
    int rc_s = prelim_profiles_c(Y_in, starts, ends, M, G, N, P_cur);
    if (rc_s != 0) {
        free(counts); free(ion_to_prot); free(P_cur); free(p_sd); free(p_mean);
        free(ion_mean); free(ion_nobs); free(p_good); free(p_anc); free(use_ion); free(tmp_vec);
        return rc_s;
    }
    double gsh_st[MAX_N], bs_sm_st[25 * MAX_N], bs_raw_st[25 * MAX_N], bs_c_st[25 * MAX_N];
    double *sm_heap = NULL;
    double *gsh = gsh_st, *bs_sm = bs_sm_st, *bs_raw = bs_raw_st, *bs_c = bs_c_st;
    if (N > MAX_N) {
        sm_heap = (double *)malloc(76u * (size_t)N * sizeof(double));
        if (!sm_heap) {
            free(counts); free(ion_to_prot); free(P_cur); free(p_sd); free(p_mean);
            free(ion_mean); free(ion_nobs); free(p_good); free(p_anc); free(use_ion); free(tmp_vec);
            return -2;
        }
        gsh = sm_heap; bs_sm = gsh + N; bs_raw = bs_sm + 25 * N; bs_c = bs_raw + 25 * N;
    }
    rc_s = pairwise_mode_sync_v7_c(P_cur, counts, G, N, 3, 50, gsh);
    if (rc_s != 0) {
        free(sm_heap);
        free(counts); free(ion_to_prot); free(P_cur); free(p_sd); free(p_mean);
        free(ion_mean); free(ion_nobs); free(p_good); free(p_anc); free(use_ion); free(tmp_vec);
        return rc_s;
    }
    for (int k = 0; k < 6; ++k) out_diag6[k] = 0.0;
    for (int i = 0; i < M; ++i) {
        for (int s = 0; s < N; ++s) {
            size_t idx = (size_t)i * (size_t)N + (size_t)s;
            out_cell_shifts[idx] = gsh[s];
            out_Y_norm[idx] = Y_in[idx] - gsh[s];
        }
    }

    int min_nobs = (N - 1 > 2) ? (N - 1) : 2;
    for (int it = 0; it < n_iter; ++it) {
        rc_s = prelim_profiles_c(out_Y_norm, starts, ends, M, G, N, P_cur);
        if (rc_s != 0) break;
        int n_pgood = 0;
        for (int g = 0; g < G; ++g) {
            int no = 0; double sm = 0.0;
            for (int s = 0; s < N; ++s) {
                double v = P_cur[(size_t)g * (size_t)N + (size_t)s];
                if (isfinite(v)) { sm += v; no++; }
            }
            if (no >= 1) {
                double mu = sm / (double)no; p_mean[g] = mu;
                double ss = 0.0;
                for (int s = 0; s < N; ++s) {
                    double v = P_cur[(size_t)g * (size_t)N + (size_t)s];
                    if (isfinite(v)) { double d = v - mu; ss += d * d; }
                }
                p_sd[g] = sqrt(ss / (double)no);
            } else { p_mean[g] = NAN; p_sd[g] = NAN; }
            p_good[g] = (unsigned char)(isfinite(p_sd[g]) && isfinite(p_mean[g]) && no >= min_nobs);
            if (p_good[g]) n_pgood++;
        }
        for (int i = 0; i < M; ++i) {
            int no = 0; double sm = 0.0;
            for (int s = 0; s < N; ++s) {
                double v = out_Y_norm[(size_t)i * (size_t)N + (size_t)s];
                if (isfinite(v)) { sm += v; no++; }
            }
            ion_nobs[i] = no;
            ion_mean[i] = (no > 0) ? (sm / (double)no) : NAN;
        }
        memset(p_anc, 0, (size_t)G);
        if (n_pgood >= 100) {
            int cg = 0;
            for (int g = 0; g < G; ++g) if (p_good[g]) tmp_vec[cg++] = p_mean[g];
            sort_double_buf(tmp_vec, (size_t)cg);
            double q_edges[5];
            for (int q = 0; q < 5; ++q) q_edges[q] = quantile_sorted_c(tmp_vec, (size_t)cg, 0.25 * (double)q);
            for (int q = 0; q < 4; ++q) {
                double hi_b = q_edges[q + 1] + ((q == 3) ? 1e-9 : -1e-12);
                int nq = 0;
                for (int g = 0; g < G; ++g)
                    if (p_good[g] && p_mean[g] >= q_edges[q] && p_mean[g] <= hi_b) tmp_vec[nq++] = p_sd[g];
                if (nq >= 20) {
                    sort_double_buf(tmp_vec, (size_t)nq);
                    double thr = quantile_sorted_c(tmp_vec, (size_t)nq, 0.55);
                    for (int g = 0; g < G; ++g)
                        if (p_good[g] && p_mean[g] >= q_edges[q] && p_mean[g] <= hi_b && p_sd[g] <= thr) p_anc[g] = 1;
                }
            }
        }
        int n_anc = 0;
        for (int g = 0; g < G; ++g) if (p_anc[g]) n_anc++;
        if (n_anc < 80) memcpy(p_anc, p_good, (size_t)G);

        int nu = 0;
        for (int i = 0; i < M; ++i) {
            int pg = ion_to_prot[i];
            use_ion[i] = (unsigned char)(pg >= 0 && pg < G && isfinite(ion_mean[i]) && ion_nobs[i] >= min_nobs && p_anc[pg]);
            if (use_ion[i]) nu++;
        }
        if (nu < 200) {
            nu = 0;
            for (int i = 0; i < M; ++i) {
                use_ion[i] = (unsigned char)(isfinite(ion_mean[i]) && ion_nobs[i] >= min_nobs);
                if (use_ion[i]) nu++;
            }
        }
        if (nu < 120) break;

        int cu = 0;
        for (int i = 0; i < M; ++i) if (use_ion[i]) tmp_vec[cu++] = ion_mean[i];
        sort_double_buf(tmp_vec, (size_t)cu);
        int nb_req = (n_bins > 24) ? 24 : (n_bins < 4 ? 4 : n_bins);
        double raw_edges[26], edges[26];
        for (int b = 0; b <= nb_req; ++b) raw_edges[b] = quantile_sorted_c(tmp_vec, (size_t)cu, (double)b / (double)nb_req);
        int n_ed = unique_sorted_tol_c(raw_edges, nb_req + 1, edges);
        int nb = n_ed - 1;
        if (nb < 4) break;

        double bc[25], bw[25];
        int ok = fit_shorth_bins_block_c(out_Y_norm, ion_mean, ion_nobs, ion_to_prot, NULL, use_ion,
                                         edges, nb, M, N, min_nobs, 30, 15, shorth_frac, smooth_lambda,
                                         bc, bs_sm, bs_raw, bw);
        if (ok < 0) { rc_s = ok; break; }
        if (ok == 0) break;

        double ss_sm = 0.0;
        for (int idx = 0; idx < nb * N; ++idx) ss_sm += bs_sm[idx] * bs_sm[idx];
        double rms = sqrt(ss_sm / (double)(nb * N));

        /* Quadratic polynomial F-stat & lag-1 autocorrelation on bs_raw */
        double bc_mu = 0.0;
        for (int b = 0; b < nb; ++b) bc_mu += bc[b];
        bc_mu /= (double)nb;
        double bc_v = 0.0;
        for (int b = 0; b < nb; ++b) { double d = bc[b] - bc_mu; bc_v += d * d; }
        double bc_sd = sqrt(bc_v / (double)nb);
        if (bc_sd < 1e-6) bc_sd = 1e-6;
        double tb[25], tb2_mu = 0.0;
        for (int b = 0; b < nb; ++b) { tb[b] = (bc[b] - bc_mu) / bc_sd; tb2_mu += tb[b] * tb[b]; }
        tb2_mu /= (double)nb;

        double Xp[25 * 3], Gp[9];
        memset(Gp, 0, sizeof(Gp));
        for (int b = 0; b < nb; ++b) {
            Xp[b * 3 + 0] = 1.0; Xp[b * 3 + 1] = tb[b]; Xp[b * 3 + 2] = tb[b] * tb[b] - tb2_mu;
            for (int a = 0; a < 3; ++a)
                for (int bb = 0; bb < 3; ++bb) Gp[a * 3 + bb] += Xp[b * 3 + a] * Xp[b * 3 + bb];
        }
        for (int a = 0; a < 3; ++a) Gp[a * 3 + a] += 1e-12;
        for (int s = 0; s < N; ++s) {
            double cm = 0.0;
            for (int b = 0; b < nb; ++b) cm += bs_raw[(size_t)b * N + s];
            cm /= (double)nb;
            for (int b = 0; b < nb; ++b) bs_c[(size_t)b * N + s] = bs_raw[(size_t)b * N + s] - cm;
        }
        double ss_poly = 0.0, ss_err = 0.0;
        for (int s = 0; s < N; ++s) {
            double rp[3] = {0.0, 0.0, 0.0}, cp[3] = {0.0, 0.0, 0.0};
            for (int b = 0; b < nb; ++b)
                for (int a = 0; a < 3; ++a) rp[a] += Xp[b * 3 + a] * bs_c[(size_t)b * N + s];
            solve_general_dense_c(3, Gp, rp, cp);
            for (int b = 0; b < nb; ++b) {
                double pr = Xp[b * 3 + 0] * cp[0] + Xp[b * 3 + 1] * cp[1] + Xp[b * 3 + 2] * cp[2];
                ss_poly += pr * pr;
                double er = bs_c[(size_t)b * N + s] - pr;
                ss_err += er * er;
            }
        }
        double df1 = 2.0 * (double)(N - 1 > 1 ? N - 1 : 1);
        double df2 = (double)(nb - 3 > 1 ? nb - 3 : 1) * (double)(N - 1 > 1 ? N - 1 : 1);
        double den_f = ss_err / df2;
        if (den_f < 1e-12) den_f = 1e-12;
        double f_poly = (ss_poly / df1) / den_f;

        double num_ac = 0.0, s0_ac = 0.0, s1_ac = 0.0;
        for (int b = 0; b < nb - 1; ++b) {
            for (int s = 0; s < N; ++s) {
                double v0 = bs_c[(size_t)b * N + s], v1 = bs_c[(b + 1) * N + s];
                num_ac += v0 * v1; s0_ac += v0 * v0; s1_ac += v1 * v1;
            }
        }
        double den_ac = sqrt(s0_ac * s1_ac);
        double lag1 = num_ac / (den_ac > 1e-12 ? den_ac : 1e-12);

        double ev0 = 0.0, ev1 = 0.0;
        if (N <= MAX_N) {
            double gram_sm[MAX_N * MAX_N], evals_sm[MAX_N];
            for (int s1 = 0; s1 < N; ++s1) {
                for (int s2 = s1; s2 < N; ++s2) {
                    double acc = 0.0;
                    for (int b = 0; b < nb; ++b) acc += bs_sm[(size_t)b * N + s1] * bs_sm[(size_t)b * N + s2];
                    gram_sm[(size_t)s1 * N + s2] = gram_sm[(size_t)s2 * N + s1] = acc;
                }
            }
            (void)jacobi_sym_eig_desc_c(N, gram_sm, evals_sm);
            ev0 = (evals_sm[0] > 0.0) ? evals_sm[0] : 0.0;
            ev1 = (N >= 2 && evals_sm[1] > 0.0) ? evals_sm[1] : 0.0;
        } else {
            double gram_bb[25 * 25], evals_bb[25];
            for (int b1 = 0; b1 < nb; ++b1) {
                for (int b2 = b1; b2 < nb; ++b2) {
                    double acc = 0.0;
                    for (int s = 0; s < N; ++s) acc += bs_sm[(size_t)b1 * N + s] * bs_sm[(size_t)b2 * N + s];
                    gram_bb[b1 * nb + b2] = gram_bb[b2 * nb + b1] = acc;
                }
            }
            (void)jacobi_sym_eig_desc_c(nb, gram_bb, evals_bb);
            ev0 = (evals_bb[0] > 0.0) ? evals_bb[0] : 0.0;
            ev1 = (nb >= 2 && evals_bb[1] > 0.0) ? evals_bb[1] : 0.0;
        }
        double sv2_ratio = (N >= 2) ? (sqrt(ev1) / (sqrt(ev0) > 1e-12 ? sqrt(ev0) : 1e-12)) : 1.0;

        if (it == 0) {
            out_diag6[0] = rms; out_diag6[1] = f_poly; out_diag6[2] = lag1; out_diag6[3] = sv2_ratio;
            int pass_rank = (N < 4) || (sv2_ratio >= sv2_ratio_gate);
            int pass_gate = force_apply || (rms >= rms_gate && f_poly >= f_poly_gate && lag1 >= lag1_gate && pass_rank);
            if (!pass_gate) {
                out_diag6[4] = rms; out_diag6[5] = 0.0;
                break;
            }
            out_diag6[5] = 1.0;
        }
        out_diag6[4] = rms;
        int n_im_fin = 0;
        for (int i = 0; i < M; ++i) if (isfinite(ion_mean[i])) tmp_vec[n_im_fin++] = ion_mean[i];
        double med_im = (n_im_fin > 0) ? median_buf_size(tmp_vec, (size_t)n_im_fin) : 0.0;
        double bs_col[25];
        for (int s = 0; s < N; ++s) {
            for (int b = 0; b < nb; ++b) bs_col[b] = bs_sm[(size_t)b * N + s];
            for (int i = 0; i < M; ++i) {
                double im = isfinite(ion_mean[i]) ? ion_mean[i] : med_im;
                double step_v = interp_1d_clamped_c(im, bc, bs_col, nb);
                size_t idx = (size_t)i * (size_t)N + (size_t)s;
                out_cell_shifts[idx] += step_v;
                out_Y_norm[idx] -= step_v;
            }
        }
    }

    free(sm_heap);
    free(counts); free(ion_to_prot); free(P_cur); free(p_sd); free(p_mean);
    free(ion_mean); free(ion_nobs); free(p_good); free(p_anc); free(use_ion); free(tmp_vec);
    return rc_s;
}

/* Pure-C99 Within-Protein Duplicate Pooling + Canonical Row Ordering (exact mirror of pool_within_protein_duplicates_sym) */
typedef struct {
    run_mask_t f_mask;
    run_mask_t h_mask;
    run_mask_t q_mask;
    int N;
    int n_mask_words;
    int orig_row;
    const double *Y_row;
    const double *Qs_row;
    double qc_val;
    double cs_val;
    int has_qs;
    int has_qc;
    int has_cs;
} canon_row_key_t;

static int cmp_canon_row_key(const void *a, const void *b) {
    const canon_row_key_t *ka = (const canon_row_key_t *)a;
    const canon_row_key_t *kb = (const canon_row_key_t *)b;
    int cf = run_mask_cmp(&ka->f_mask, &kb->f_mask, ka->n_mask_words);
    if (cf != 0) return cf;
    int ch = run_mask_cmp(&ka->h_mask, &kb->h_mask, ka->n_mask_words);
    if (ch != 0) return ch;
    int cq = run_mask_cmp(&ka->q_mask, &kb->q_mask, ka->n_mask_words);
    if (cq != 0) return cq;
    for (int s = 0; s < ka->N; ++s) {
        double ya = isfinite(ka->Y_row[s]) ? ka->Y_row[s] : -1e300;
        double yb = isfinite(kb->Y_row[s]) ? kb->Y_row[s] : -1e300;
        if (ya != yb) return (ya > yb) - (ya < yb);
    }
    if (ka->has_qs) {
        for (int s = 0; s < ka->N; ++s) {
            double qa = ka->Qs_row[s], qb = kb->Qs_row[s];
            if (qa != qb) return (qa > qb) - (qa < qb);
        }
    }
    if (ka->has_qc) {
        double qa = isfinite(ka->qc_val) ? ka->qc_val : -1e300;
        double qb = isfinite(kb->qc_val) ? kb->qc_val : -1e300;
        if (qa != qb) return (qa > qb) - (qa < qb);
    }
    if (ka->has_cs) {
        double ca = isfinite(ka->cs_val) ? ka->cs_val : -1e300;
        double cb = isfinite(kb->cs_val) ? kb->cs_val : -1e300;
        if (ca != cb) return (ca > cb) - (ca < cb);
    }
    return (ka->orig_row > kb->orig_row) - (ka->orig_row < kb->orig_row);
}

static double pooled_mean(double *buf, size_t n) {
    sort_double_buf(buf, n);
    while (n > 1 && n % 2 == 0) {
        size_t j = 0;
        while (j < n && buf[j] == buf[j+1]) j += 2;
        if (j != n) break;
        n /= 2;
        for (j=0; j<n; ++j) buf[j] = buf[2*j];
    }
    return sorted_mean_buf(buf, n);
}

int pool_and_collinearity_v7_c(
    const double *Y_in,
    const double *Y_hard_in,
    const int *starts_in,
    const int *ends_in,
    const double *qc_in,        /* M or NULL */
    const double *cf_in,        /* M x N x D or NULL */
    int D_cf,
    const double *cs_in,        /* M or NULL */
    const double *qsub_in,      /* M x N or NULL */
    int M,
    int G,
    int N,
    double *out_Y,
    double *out_Y_hard,
    int *out_starts,
    int *out_ends,
    double *out_qc,             /* M or NULL */
    double *out_cf,             /* M x N x D or NULL */
    double *out_cs,             /* M or NULL */
    double *out_qsub,           /* M x N or NULL */
    int *out_M_new,
    int *out_n_collapsed
) {
    if (!Y_in || !Y_hard_in || !starts_in || !ends_in || !out_Y || !out_Y_hard ||
        !out_starts || !out_ends || !out_M_new || !out_n_collapsed ||
        M <= 0 || G <= 0 || N < 1 || N > MAX_N_LIMIT || D_cf < 0 || D_cf > 64) {
        return -1;
    }
    int vrc = validate_complete_partition_c(starts_in, ends_in, G, M);
    if (vrc != 0) return vrc;

    size_t MN = 0;
    if (checked_mul_size((size_t)M, (size_t)N, &MN) != 0) return -1;

    double *Y_work = (double *)malloc(MN * sizeof(double));
    double *Yh_work = (double *)malloc(MN * sizeof(double));
    double *qc_work = (qc_in != NULL) ? (double *)malloc((size_t)M * sizeof(double)) : NULL;
    double *cs_work = (cs_in != NULL) ? (double *)malloc((size_t)M * sizeof(double)) : NULL;
    double *qs_work = (qsub_in != NULL) ? (double *)malloc(MN * sizeof(double)) : NULL;
    size_t MND = (cf_in != NULL && D_cf > 0) ? (MN * (size_t)D_cf) : 0;
    double *cf_work = (MND > 0) ? (double *)malloc(MND * sizeof(double)) : NULL;
    int *kept_per_g = (int *)calloc((size_t)G, sizeof(int));
    int *perm_rows = (int *)malloc((size_t)M * sizeof(int));

    if (!Y_work || !Yh_work || (qc_in && !qc_work) || (cs_in && !cs_work) ||
        (qsub_in && !qs_work) || (MND > 0 && !cf_work) || !kept_per_g || !perm_rows) {
        free(Y_work); free(Yh_work); free(qc_work); free(cs_work); free(qs_work); free(cf_work);
        free(kept_per_g); free(perm_rows);
        return -2;
    }

    memcpy(Y_work, Y_in, MN * sizeof(double));
    memcpy(Yh_work, Y_hard_in, MN * sizeof(double));
    if (qc_work) memcpy(qc_work, qc_in, (size_t)M * sizeof(double));
    if (cs_work) memcpy(cs_work, cs_in, (size_t)M * sizeof(double));
    if (qs_work) memcpy(qs_work, qsub_in, MN * sizeof(double));
    if (cf_work) memcpy(cf_work, cf_in, MND * sizeof(double));

    int alloc_err = 0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 64) reduction(|:alloc_err)
#endif
    for (int g = 0; g < G; ++g) {
        int s0 = starts_in[g], s1 = ends_in[g];
        int K = s1 - s0;
        if (K <= 0) { kept_per_g[g] = 0; continue; }
        if (K == 1) {
            kept_per_g[g] = 1;
            perm_rows[s0] = s0;
            continue;
        }

        const int n_mask_words = ((size_t)N + 63) >> 6;
        run_mask_t *f_m = (run_mask_t *)malloc((size_t)K * sizeof(run_mask_t));
        run_mask_t *h_m = (run_mask_t *)malloc((size_t)K * sizeof(run_mask_t));
        run_mask_t *q_m = (run_mask_t *)malloc((size_t)K * sizeof(run_mask_t));
        int *comp_of = (int *)malloc((size_t)K * sizeof(int));
        int *bfs_q = (int *)malloc((size_t)K * sizeof(int));
        int *rep_rows = (int *)malloc((size_t)K * sizeof(int));
        double *tmp_b = (double *)malloc((size_t)K * sizeof(double));
        canon_row_key_t *ckeys = (canon_row_key_t *)malloc((size_t)K * sizeof(canon_row_key_t));
        uint64_t *bits = calloc((size_t)K * 3 * n_mask_words, sizeof(*bits));
        if (!bits || !f_m || !h_m || !q_m || !comp_of || !bfs_q || !rep_rows || !tmp_b || !ckeys) {
            free(bits); free(f_m); free(h_m); free(q_m); free(comp_of); free(bfs_q); free(rep_rows); free(tmp_b); free(ckeys);
            alloc_err = 1;
            continue;
        }

        for (int i = 0; i < K; ++i) {
            comp_of[i] = -1;
            int r = s0 + i;
            uint64_t *base = bits + (size_t)i * 3 * n_mask_words;
            run_mask_t fm = {base}, hm = {base + n_mask_words}, qm = {base + 2*n_mask_words};
            for (int s = 0; s < N; ++s) {
                size_t idx = (size_t)r * (size_t)N + (size_t)s;
                if (isfinite(Y_in[idx])) run_mask_set(&fm, s);
                if (isfinite(Y_hard_in[idx])) run_mask_set(&hm, s);
                if (qsub_in != NULL && qsub_in[idx] > 0.0) run_mask_set(&qm, s);
            }
            f_m[i] = fm; h_m[i] = hm; q_m[i] = qm;
        }

        int n_comps = 0;
        for (int i0 = 0; i0 < K; ++i0) {
            if (comp_of[i0] >= 0) continue;
            int cid = n_comps++;
            comp_of[i0] = cid;
            int qh = 0, qt = 0;
            bfs_q[qt++] = i0;
            int min_m = i0;
            while (qh < qt) {
                int i = bfs_q[qh++];
                if (i < min_m) min_m = i;
                int ri = s0 + i;
                for (int j = 0; j < K; ++j) {
                    if (comp_of[j] >= 0) continue;
                    if (!run_mask_eq(&f_m[i], &f_m[j], n_mask_words) ||
                        !run_mask_eq(&h_m[i], &h_m[j], n_mask_words) ||
                        !run_mask_eq(&q_m[i], &q_m[j], n_mask_words)) continue;
                    int rj = s0 + j;
                    int close_ok = 1;
                    for (int s = 0; s < N; ++s) {
                        if (run_mask_test(&f_m[i], s)) {
                            double yi = Y_in[(size_t)ri * (size_t)N + (size_t)s];
                            double yj = Y_in[(size_t)rj * (size_t)N + (size_t)s];
                            double tol = NEAR_DUP_ABS_TOL + 1e-8 * 0.5 * (fabs(yi) + fabs(yj));
                            if (fabs(yi - yj) > tol) { close_ok = 0; break; }
                        }
                        if (qsub_in != NULL) {
                            double qi = qsub_in[(size_t)ri * (size_t)N + (size_t)s];
                            double qj = qsub_in[(size_t)rj * (size_t)N + (size_t)s];
                            if (fabs(qi - qj) > NEAR_DUP_ABS_TOL) { close_ok = 0; break; }
                        }
                    }
                    if (!close_ok) continue;
                    comp_of[j] = cid;
                    bfs_q[qt++] = j;
                }
            }
            int rep = s0 + min_m;
            rep_rows[cid] = rep;
            if (qt > 1) {
                for (int s = 0; s < N; ++s) {
                    if (run_mask_test(&f_m[min_m], s)) {
                        for (int m = 0; m < qt; ++m) tmp_b[m] = Y_in[(size_t)(s0 + bfs_q[m]) * (size_t)N + (size_t)s];
                        Y_work[(size_t)rep * (size_t)N + (size_t)s] = pooled_mean(tmp_b, (size_t)qt);
                    }
                    if (run_mask_test(&h_m[min_m], s)) {
                        for (int m = 0; m < qt; ++m) tmp_b[m] = Y_hard_in[(size_t)(s0 + bfs_q[m]) * (size_t)N + (size_t)s];
                        Yh_work[(size_t)rep * (size_t)N + (size_t)s] = pooled_mean(tmp_b, (size_t)qt);
                    }
                    if (qs_work != NULL) {
                        for (int m = 0; m < qt; ++m) tmp_b[m] = qsub_in[(size_t)(s0 + bfs_q[m]) * (size_t)N + (size_t)s];
                        qs_work[(size_t)rep * (size_t)N + (size_t)s] = pooled_mean(tmp_b, (size_t)qt);
                    }
                }
                if (qc_work != NULL) {
                    size_t cq = 0;
                    for (int m = 0; m < qt; ++m) {
                        double v = qc_in[s0 + bfs_q[m]];
                        if (isfinite(v)) tmp_b[cq++] = v;
                    }
                    qc_work[rep] = (cq > 0) ? pooled_mean(tmp_b, cq) : NAN;
                }
                if (cs_work != NULL) {
                    size_t cc = 0;
                    for (int m = 0; m < qt; ++m) {
                        double v = cs_in[s0 + bfs_q[m]];
                        if (isfinite(v)) tmp_b[cc++] = v;
                    }
                    cs_work[rep] = (cc > 0) ? pooled_mean(tmp_b, cc) : NAN;
                }
                if (cf_work != NULL && D_cf > 0) {
                    for (int s = 0; s < N; ++s) {
                        for (int d = 0; d < D_cf; ++d) {
                            size_t cf_cnt = 0;
                            for (int m = 0; m < qt; ++m) {
                                size_t cidx = ((size_t)(s0 + bfs_q[m]) * (size_t)N + (size_t)s) * (size_t)D_cf + (size_t)d;
                                if (isfinite(cf_in[cidx])) tmp_b[cf_cnt++] = cf_in[cidx];
                            }
                            size_t ridx = ((size_t)rep * (size_t)N + (size_t)s) * (size_t)D_cf + (size_t)d;
                            cf_work[ridx] = (cf_cnt > 0) ? pooled_mean(tmp_b, cf_cnt) : NAN;
                        }
                    }
                }
            }
        }

        for (int c = 0; c < n_comps; ++c) {
            int rep = rep_rows[c];
            int loc = rep - s0;
            ckeys[c].f_mask = f_m[loc];
            ckeys[c].h_mask = h_m[loc];
            ckeys[c].q_mask = q_m[loc];
            ckeys[c].N = N;
            ckeys[c].n_mask_words = n_mask_words;
            ckeys[c].orig_row = rep;
            ckeys[c].Y_row = &Y_work[(size_t)rep * (size_t)N];
            ckeys[c].Qs_row = (qs_work != NULL) ? &qs_work[(size_t)rep * (size_t)N] : NULL;
            ckeys[c].qc_val = (qc_work != NULL) ? qc_work[rep] : 0.0;
            ckeys[c].cs_val = (cs_work != NULL) ? cs_work[rep] : 0.0;
            ckeys[c].has_qs = (qs_work != NULL);
            ckeys[c].has_qc = (qc_work != NULL);
            ckeys[c].has_cs = (cs_work != NULL);
        }
        qsort(ckeys, (size_t)n_comps, sizeof(canon_row_key_t), cmp_canon_row_key);
        kept_per_g[g] = n_comps;
        for (int c = 0; c < n_comps; ++c) perm_rows[s0 + c] = ckeys[c].orig_row;

        free(bits); free(f_m); free(h_m); free(q_m); free(comp_of); free(bfs_q); free(rep_rows); free(tmp_b); free(ckeys);
    }

    if (alloc_err) {
        free(Y_work); free(Yh_work); free(qc_work); free(cs_work); free(qs_work); free(cf_work);
        free(kept_per_g); free(perm_rows);
        return -2;
    }

    int cur = 0;
    for (int g = 0; g < G; ++g) {
        out_starts[g] = cur;
        int s0 = starts_in[g];
        int kc = kept_per_g[g];
        for (int c = 0; c < kc; ++c) {
            int src = perm_rows[s0 + c];
            memcpy(&out_Y[(size_t)cur * (size_t)N], &Y_work[(size_t)src * (size_t)N], (size_t)N * sizeof(double));
            memcpy(&out_Y_hard[(size_t)cur * (size_t)N], &Yh_work[(size_t)src * (size_t)N], (size_t)N * sizeof(double));
            if (qc_work && out_qc) out_qc[cur] = qc_work[src];
            if (cs_work && out_cs) out_cs[cur] = cs_work[src];
            if (qs_work && out_qsub) memcpy(&out_qsub[(size_t)cur * (size_t)N], &qs_work[(size_t)src * (size_t)N], (size_t)N * sizeof(double));
            if (cf_work && out_cf && D_cf > 0) {
                size_t row_cf = (size_t)N * (size_t)D_cf;
                memcpy(&out_cf[(size_t)cur * row_cf], &cf_work[(size_t)src * row_cf], row_cf * sizeof(double));
            }
            cur++;
        }
        out_ends[g] = cur;
    }
    *out_M_new = cur;
    *out_n_collapsed = M - cur;

    free(Y_work); free(Yh_work); free(qc_work); free(cs_work); free(qs_work); free(cf_work);
    free(kept_per_g); free(perm_rows);
    return 0;
}

int compute_collinearity_all_v7_c(
    const double *Yn_hard,
    const double *sig2_cell,
    const int *starts,
    const int *ends,
    int M,
    int G,
    int N,
    double *out_k_indep,
    double *out_rho_col
) {
    if (!Yn_hard || !starts || !ends || !out_k_indep || !out_rho_col || M <= 0 || G <= 0 || N < 1 || N > MAX_N_LIMIT) {
        return -1;
    }
    int vrc = validate_disjoint_intervals_c(starts, ends, G, M);
    if (vrc != 0) return vrc;

    int alloc_err = 0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 64) reduction(|:alloc_err)
#endif
    for (int g = 0; g < G; ++g) {
        int s0 = starts[g], s1 = ends[g];
        int K = s1 - s0;
        out_k_indep[g] = (double)(K > 0 ? K : 0);
        out_rho_col[g] = 0.0;
        if (K < 2 || N < 2) continue;
        const double *Yg = &Yn_hard[(size_t)s0 * (size_t)N];
        const double *Sg = (sig2_cell != NULL) ? &sig2_cell[(size_t)s0 * (size_t)N] : NULL;
        if (compute_collinearity_rho_c(Yg, NULL, Sg, K, N, &out_k_indep[g], &out_rho_col[g]) != 0) {
            alloc_err = 1;
        }
    }
    return alloc_err ? -2 : 0;
}

/* Pure-C99 5-Fold Out-of-Fold Cross-Fitted Cell Variance Surface (D <= 31) */
int fit_cell_var_oof_v7_c(
    const double *Yn_hard,
    const double *im_safe,
    const double *sig2_base,
    const double *cell_resid,
    const double *cell_sc,
    const double *cf_sorted,   /* M x N x D */
    const int *starts,
    const int *ends,
    int M,
    int G,
    int N,
    int D,
    int cross_fit,
    double *out_sig2_cell,
    int *out_applied,
    int *out_min_fold_cells
) {
    if (!Yn_hard || !im_safe || !sig2_base || !cell_resid || !cell_sc || !cf_sorted ||
        !starts || !ends || !out_sig2_cell || !out_applied || !out_min_fold_cells ||
        M <= 0 || G <= 0 || N < 1 || N > MAX_N_LIMIT || D < 1 || D > 31) {
        return -1;
    }
    int vrc = validate_complete_partition_c(starts, ends, G, M);
    if (vrc != 0) return vrc;

    size_t MN = 0, MND = 0;
    if (checked_mul_size((size_t)M, (size_t)N, &MN) != 0 ||
        checked_mul_size(MN, (size_t)D, &MND) != 0) return -1;

    unsigned char *c_ok = (unsigned char *)calloc(MN, 1);
    double *y_full = (double *)calloc(MN, sizeof(double));
    int *row_fold = (int *)malloc((size_t)M * sizeof(int));
    double *lm = (double *)calloc(MN, sizeof(double));
    if (!c_ok || !y_full || !row_fold || !lm) {
        free(c_ok); free(y_full); free(row_fold); free(lm);
        return -2;
    }

    memcpy(out_sig2_cell, sig2_base, MN * sizeof(double));
    *out_applied = 0;
    *out_min_fold_cells = 0;

    for (int r = 0; r < M; ++r) row_fold[r] = -1;
    for (int g = 0; g < G; ++g) {
        int fg = g % 5;
        for (int r = starts[g]; r < ends[g]; ++r) row_fold[r] = fg;
    }

    const double E_LOG_CHI2_1 = -1.2703628454614782;
    size_t n_ok_tot = 0;
    size_t fold_ok_cnt[5] = {0, 0, 0, 0, 0};
    int fold_has_row[5] = {0, 0, 0, 0, 0};
    for (int r = 0; r < M; ++r) {
        int rf = row_fold[r];
        if (rf < 0 || rf >= 5) continue;
        fold_has_row[rf] = 1;
        double im = im_safe[r];
        for (int s = 0; s < N; ++s) {
            size_t idx = (size_t)r * (size_t)N + (size_t)s;
            double y = Yn_hard[idx];
            double cr = cell_resid[idx];
            double cs = cell_sc[idx];
            if (!isfinite(y) || !isfinite(cr) || !(cs > 0.1) || !(sig2_base[idx] > 0.0)) continue;
            int all_fin = isfinite(y - im);
            for (int d = 1; d < D && all_fin; ++d) {
                if (!isfinite(cf_sorted[idx * (size_t)D + (size_t)d])) all_fin = 0;
            }
            if (all_fin) {
                c_ok[idx] = 1;
                double cr2 = cr * cr;
                if (cr2 < 1e-10) cr2 = 1e-10;
                double yv = log(cr2 / cs) - E_LOG_CHI2_1 - log(sig2_base[idx]);
                if (yv < -4.0) yv = -4.0;
                if (yv > 4.0) yv = 4.0;
                y_full[idx] = yv;
                n_ok_tot++;
                fold_ok_cnt[rf]++;
            }
        }
    }

    if (n_ok_tot < 500u || G < 10 || (cross_fit && G < 25)) {
        *out_min_fold_cells = (n_ok_tot > (size_t)INT_MAX) ? INT_MAX : (int)n_ok_tot;
        free(c_ok); free(y_full); free(row_fold); free(lm);
        return 0;
    }

    size_t min_tr = n_ok_tot;
    if (cross_fit) {
        for (int f = 0; f < 5; ++f) {
            if (!fold_has_row[f]) continue;
            size_t tr_c = n_ok_tot - fold_ok_cnt[f];
            if (tr_c < min_tr) min_tr = tr_c;
        }
        if (min_tr < 200u) {
            *out_min_fold_cells = (int)min_tr;
            free(c_ok); free(y_full); free(row_fold); free(lm);
            return 0;
        }
    }

    int n_passes = cross_fit ? 5 : 1;
    int P = D + 1;
    for (int f = 0; f < n_passes; ++f) {
        if (cross_fit && !fold_has_row[f]) continue;
        double fm[32], fs[32];
        memset(fm, 0, sizeof(fm));
        memset(fs, 0, sizeof(fs));
        size_t n_tr = 0;
        for (int r = 0; r < M; ++r) {
            if (cross_fit && row_fold[r] == f) continue;
            double im = im_safe[r];
            for (int s = 0; s < N; ++s) {
                size_t idx = (size_t)r * (size_t)N + (size_t)s;
                if (!c_ok[idx]) continue;
                fm[0] += (Yn_hard[idx] - im);
                for (int d = 1; d < D; ++d) fm[d] += cf_sorted[idx * (size_t)D + (size_t)d];
                n_tr++;
            }
        }
        if (n_tr == 0u) continue;
        for (int d = 0; d < D; ++d) fm[d] /= (double)n_tr;

        for (int r = 0; r < M; ++r) {
            if (cross_fit && row_fold[r] == f) continue;
            double im = im_safe[r];
            for (int s = 0; s < N; ++s) {
                size_t idx = (size_t)r * (size_t)N + (size_t)s;
                if (!c_ok[idx]) continue;
                double v0 = (Yn_hard[idx] - im) - fm[0];
                fs[0] += v0 * v0;
                for (int d = 1; d < D; ++d) {
                    double vd = cf_sorted[idx * (size_t)D + (size_t)d] - fm[d];
                    fs[d] += vd * vd;
                }
            }
        }
        for (int d = 0; d < D; ++d) {
            fs[d] = sqrt(fs[d] / (double)n_tr);
            if (fs[d] < 1e-6) fs[d] = 1e-6;
        }

        double G_mat[32 * 32], rhs[32], bc[32];
        memset(G_mat, 0, sizeof(G_mat));
        memset(rhs, 0, sizeof(rhs));
        for (int r = 0; r < M; ++r) {
            if (cross_fit && row_fold[r] == f) continue;
            double im = im_safe[r];
            for (int s = 0; s < N; ++s) {
                size_t idx = (size_t)r * (size_t)N + (size_t)s;
                if (!c_ok[idx]) continue;
                double z[32];
                z[0] = 1.0;
                z[1] = ((Yn_hard[idx] - im) - fm[0]) / fs[0];
                for (int d = 1; d < D; ++d) z[d + 1] = (cf_sorted[idx * (size_t)D + (size_t)d] - fm[d]) / fs[d];
                double yv = y_full[idx];
                for (int a = 0; a < P; ++a) {
                    rhs[a] += z[a] * yv;
                    for (int bb = a; bb < P; ++bb) G_mat[(size_t)a * P + bb] += z[a] * z[bb];
                }
            }
        }
        for (int a = 0; a < P; ++a) {
            if (a >= 1) G_mat[(size_t)a * P + a] += 25.0;
            for (int bb = a + 1; bb < P; ++bb) G_mat[(size_t)bb * P + a] = G_mat[(size_t)a * P + bb];
        }
        if (solve_general_dense_c(P, G_mat, rhs, bc) != 0) memset(bc, 0, sizeof(bc));

        for (int r = 0; r < M; ++r) {
            if (cross_fit && row_fold[r] != f) continue;
            double im = im_safe[r];
            for (int s = 0; s < N; ++s) {
                size_t idx = (size_t)r * (size_t)N + (size_t)s;
                double acc = bc[0];
                double f0 = isfinite(Yn_hard[idx] - im) ? (Yn_hard[idx] - im) : fm[0];
                double z0 = (f0 - fm[0]) / fs[0];
                if (z0 < -4.0) z0 = -4.0;
                if (z0 > 4.0) z0 = 4.0;
                acc += bc[1] * z0;
                for (int d = 1; d < D; ++d) {
                    double fv = cf_sorted[idx * (size_t)D + (size_t)d];
                    if (!isfinite(fv)) fv = fm[d];
                    double zd = (fv - fm[d]) / fs[d];
                    if (zd < -4.0) zd = -4.0;
                    if (zd > 4.0) zd = 4.0;
                    acc += bc[d + 1] * zd;
                }
                if (acc < -1.2) acc = -1.2;
                if (acc > 1.5) acc = 1.5;
                lm[idx] = acc;
            }
        }
    }

    double sum_mult = 0.0;
    size_t n_oh = 0;
    for (size_t idx = 0; idx < MN; ++idx) {
        if (isfinite(Yn_hard[idx])) {
            sum_mult += exp(lm[idx]);
            n_oh++;
        }
    }
    double mean_mult = (n_oh > 0) ? (sum_mult / (double)n_oh) : 1.0;
    double inv_mm = (mean_mult > 1e-8) ? (1.0 / mean_mult) : 1.0;

    for (size_t idx = 0; idx < MN; ++idx) {
        double v = sig2_base[idx] * exp(lm[idx]) * inv_mm;
        if (v < 1e-4) v = 1e-4;
        if (v > 6.0) v = 6.0;
        out_sig2_cell[idx] = v;
    }
    *out_applied = 1;
    *out_min_fold_cells = (min_tr > (size_t)INT_MAX) ? INT_MAX : (int)min_tr;

    free(c_ok); free(y_full); free(row_fold); free(lm);
    return 0;
}

/* Pure-C99 2-Group & General X @ beta GLM Residual / Technical Variance Projectors */
int compute_2group_resid_tech_var_v7_c_packed(int width,
    const double *W_full,       /* G x N x N */
    const double *w_diag,       /* G x N */
    const int *obs_runs,        /* G x N */
    const int *is_A,            /* N (1 for arm A, 0 for arm B) */
    int G,
    int N,
    double *out_v_tech_rep,     /* G */
    double *out_v_tech_sym,     /* G */
    double *out_v_tech_hc2      /* G */
) {
    if (width!=ICE_CSR && width!=ICE_SCHUR_ONLY && width && width!=1 && width<5) return -1;
    if (!W_full || !w_diag || !obs_runs || !is_A || !out_v_tech_rep || !out_v_tech_sym || !out_v_tech_hc2 ||
        G <= 0 || N < 2 || N > MAX_N_LIMIT) return -1;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(G >= 256)
#endif
    for (int g = 0; g < G; ++g) {
        int stride=factor_width(W_full,g,width);
        const double *Wg=W_full+factor_offset(W_full,g,G,N,width);
        const double *rows=factor_blocked(W_full,g,width)?Wg+(size_t)stride*N:NULL;
        const double *wd = &w_diag[(size_t)g * (size_t)N];
        const int *og = &obs_runs[(size_t)g * (size_t)N];

        int nA = 0, nB = 0;
        double diag_A = 0.0, diag_B = 0.0, diag_O = 0.0;
        double quad_A = 0.0, quad_B = 0.0, quad_O = 0.0;
        double wd_sum = 0.0;
        int wd_cnt = 0;

        for (int s = 0; s < N; ++s) {
            if (isfinite(wd[s])) { wd_sum += wd[s]; wd_cnt++; }
            if (!og[s]) continue;
            double wss = stride ? Wg[s] : Wg[(size_t)s * N + s];
            diag_O += wss;
            if (is_A[s]) { nA++; diag_A += wss; }
            else { nB++; diag_B += wss; }
            if (stride) {
                quad_O+=wss;
                if(rows){
                    const double *r=rows+(size_t)s*ICE_EXTRA;
                    for(int j=0;j<ICE_PLEX && r[2*j];j++){
                        int t=(int)r[2*j]-1;
                        if(!og[t]) continue;
                        quad_O+=r[2*j+1];
                        if(is_A[s] && is_A[t]) quad_A+=r[2*j+1];
                        else if(!is_A[s] && !is_A[t]) quad_B+=r[2*j+1];
                    }
                }
                if(is_A[s]) quad_A+=wss; else quad_B+=wss;
                continue;
            }
            for (int r = 0; r < N; ++r) {
                if (!og[r]) continue;
                double wsr = Wg[(size_t)s * N + r];
                quad_O += wsr;
                if (is_A[s] && is_A[r]) quad_A += wsr;
                else if (!is_A[s] && !is_A[r]) quad_B += wsr;
            }
        }
        for(int j=1;j<stride;j++){
            const double *u=Wg+(size_t)j*N;
            double a=0,b=0,sign=j==1?-1:1;
            for(int i=0;i<N;i++) if(og[i]){
                double d=sign*u[i]*u[i];
                diag_O+=d;
                if(is_A[i]) {diag_A+=d; a+=u[i];}
                else {diag_B+=d; b+=u[i];}
            }
            quad_A+=sign*a*a; quad_B+=sign*b*b; quad_O+=sign*(a+b)*(a+b);
        }
        int nT = nA + nB;
        int df_rep = (nA >= 2 ? nA - 1 : 0) + (nB >= 2 ? nB - 1 : 0);
        double tr_RA = (nA >= 2) ? fmax(diag_A - quad_A / (double)nA, 0.0) : 0.0;
        double tr_RB = (nB >= 2) ? fmax(diag_B - quad_B / (double)nB, 0.0) : 0.0;
        double v_rep = (df_rep >= 1) ? ((tr_RA + tr_RB) / (double)df_rep) : NAN;
        out_v_tech_rep[g] = v_rep;

        if (nT >= 2) {
            double tr_RO = fmax(diag_O - quad_O / (double)nT, 0.0);
            out_v_tech_sym[g] = tr_RO / (double)(nT - 1);
        } else if (nT == 1) {
            out_v_tech_sym[g] = (wd_cnt > 0) ? (wd_sum / (double)wd_cnt) : NAN;
        } else {
            out_v_tech_sym[g] = NAN;
        }

        if (nA >= 2 && nB >= 2) {
            double vt_A = tr_RA / ((double)nA * (nA - 1));
            double vt_B = tr_RB / ((double)nB * (nB - 1));
            double vols = 1.0 / (double)nA + 1.0 / (double)nB;
            out_v_tech_hc2[g] = (vt_A + vt_B) / fmax(vols, 1e-12);
        } else {
            out_v_tech_hc2[g] = v_rep;
        }
    }
    return 0;
}

int compute_2group_resid_tech_var_v7_c(
    const double *W_full,       /* G x N x N */
    const double *w_diag,       /* G x N */
    const int *obs_runs,        /* G x N */
    const int *is_A,            /* N (1 for arm A, 0 for arm B) */
    int G,
    int N,
    double *out_v_tech_rep,     /* G */
    double *out_v_tech_sym,     /* G */
    double *out_v_tech_hc2      /* G */
) {
    return compute_2group_resid_tech_var_v7_c_packed(0,
        W_full, w_diag, obs_runs, is_A, G, N,
        out_v_tech_rep, out_v_tech_sym, out_v_tech_hc2);
}


static int orthonormal_col_space_mgs_c(const double *X_in, int nrows, int ncols, int q_stride, double *Q_out) {
    if (nrows <= 0 || ncols <= 0) return 0;
    double *mgs_heap = calloc((size_t)q_stride*(ncols+1)+ncols, sizeof(double));
    if (!mgs_heap) return -1;
    double *W = mgs_heap, *qv = W + (size_t)ncols*q_stride, *used = qv + q_stride;
    double max_cn = 0.0;
    for (int j = 0; j < ncols; ++j) {
        used[j] = 0;
        double cn2 = 0.0;
        for (int i = 0; i < nrows; ++i) {
            double v = X_in[i * ncols + j];
            W[(size_t)j * q_stride + i] = v;
            cn2 += v * v;
        }
        if (sqrt(cn2) > max_cn) max_cn = sqrt(cn2);
    }
    if (!(max_cn > 1e-12)) { free(mgs_heap); return 0; }
    const double tol = 1e-10 * max_cn;
    int r = 0;
    for (int step = 0; step < ncols; ++step) {
        int best_j = -1;
        double best_n2 = -1.0;
        for (int j = 0; j < ncols; ++j) {
            if (used[j]) continue;
            double n2 = 0.0;
            for (int i = 0; i < nrows; ++i) { double v = W[(size_t)j * q_stride + i]; n2 += v * v; }
            if (n2 > best_n2 + 1e-14) { best_n2 = n2; best_j = j; }
        }
        if (best_j < 0 || sqrt(best_n2) <= tol) break;
        used[best_j] = 1;
        for (int i = 0; i < nrows; ++i) qv[i] = W[(size_t)best_j * q_stride + i];
        for (int pass = 0; pass < 2; ++pass) {
            for (int k = 0; k < r; ++k) {
                double dot = 0.0;
                for (int i = 0; i < nrows; ++i) dot += Q_out[(size_t)k * q_stride + i] * qv[i];
                for (int i = 0; i < nrows; ++i) qv[i] -= dot * Q_out[(size_t)k * q_stride + i];
            }
        }
        double qn2 = 0.0;
        for (int i = 0; i < nrows; ++i) qn2 += qv[i] * qv[i];
        double qn = sqrt(qn2);
        if (qn <= tol) continue;
        for (int i = 0; i < nrows; ++i) Q_out[(size_t)r * q_stride + i] = qv[i] / qn;
        for (int j = 0; j < ncols; ++j) {
            if (used[j]) continue;
            double dot = 0.0;
            for (int i = 0; i < nrows; ++i) dot += Q_out[(size_t)r * q_stride + i] * W[(size_t)j * q_stride + i];
            for (int i = 0; i < nrows; ++i) W[(size_t)j * q_stride + i] -= dot * Q_out[(size_t)r * q_stride + i];
        }
        r++;
    }
    free(mgs_heap);
    return r;
}

int compute_glm_resid_tech_var_v2_c_packed(int width,
    const double *eta_obs,      /* G x N */
    const double *W_full,       /* G x N x N */
    const double *w_diag,       /* G x N */
    const int *obs_runs,        /* G x N */
    const double *Xn,           /* N x max(p_null, 1) */
    int p_null,
    const double *vc,           /* N */
    int G,
    int N,
    double *out_df_rep,         /* G */
    double *out_s2_rep,         /* G */
    double *out_v_tech_rep,     /* G */
    double *out_v_tech_sym,     /* G */
    double *out_v_tech_hc2,     /* G */
    int *out_is_obs_estimable,  /* G */
    double *out_norm2_vc_perp,  /* G */
    int *out_b2_hc2,            /* G */
    double *out_vhc2,           /* G */
    double *out_vols            /* G */,
    double *out_bf
) {
    if (width!=ICE_CSR && width!=ICE_SCHUR_ONLY && width && width!=1 && width<5) return -1;
    if (!eta_obs || !W_full || !w_diag || !obs_runs || !vc ||
        !out_df_rep || !out_s2_rep || !out_v_tech_rep || !out_v_tech_sym || !out_v_tech_hc2 ||
        !out_is_obs_estimable || !out_norm2_vc_perp || !out_b2_hc2 || !out_vhc2 || !out_vols ||
        G <= 0 || N < 2 || N > MAX_N_LIMIT || p_null < 0 || p_null >= N || (p_null > 0 && !Xn)) {
        return -1;
    }

    double vc_n2 = 0.0;
    for (int s = 0; s < N; ++s) vc_n2 += vc[s] * vc[s];
    double vc_norm = sqrt(vc_n2);
    double estim_thresh2 = (1e-7 * (vc_norm > 1e-12 ? vc_norm : 1e-12));
    estim_thresh2 *= estim_thresh2;

    const int q_stride = (N <= MAX_N) ? MAX_N : N;
    int alloc_err = 0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 32) reduction(|:alloc_err)
#endif
    for (int g = 0; g < G; ++g) {
        const double *eg = &eta_obs[(size_t)g * (size_t)N];
        int stride=factor_width(W_full,g,width);
        const double *Wg=W_full+factor_offset(W_full,g,G,N,width);
        const double *rows=factor_blocked(W_full,g,width)?Wg+(size_t)stride*N:NULL;
        const double *wd = &w_diag[(size_t)g * (size_t)N];
        const int *og = &obs_runs[(size_t)g * (size_t)N];

        if(out_bf) out_bf[g] = 0;
        out_df_rep[g] = 0.0;
        out_s2_rep[g] = NAN;
        out_v_tech_rep[g] = NAN;
        out_v_tech_hc2[g] = NAN;
        out_is_obs_estimable[g] = 0;
        out_norm2_vc_perp[g] = 0.0;
        out_b2_hc2[g] = 0;
        out_vhc2[g] = 0.0;
        out_vols[g] = 1.0;

        /* stride 1 denotes a diagonal-only covariance. Keep the small
           projection order identical to multiplying a dense diagonal. */
        const int thin = stride && N > 128;
        size_t nr = thin ? (size_t)N : (size_t)N*N;
        size_t np = (size_t)(p_null+1)*q_stride;
        int *gr_i_heap = calloc((rows?2u:1u)*(size_t)N, sizeof(int));
        double *gr_d_heap = calloc(nr + 4*np + 4u*N, sizeof(double));
        if (!gr_i_heap || !gr_d_heap) {
            free(gr_i_heap); free(gr_d_heap);
            alloc_err = 1;
            continue;
        }
        int *obs_cols = gr_i_heap;
        double *R_O = gr_d_heap, *Xf_sub = R_O + nr, *X0_sub = Xf_sub + np;
        double *Q0 = X0_sub + np, *Qf = Q0 + np, *vc_sub = Qf + np;
        double *vc_perp = vc_sub + N, *E_sub = vc_perp + N, *a_O = E_sub + N;
        int nm = 0;
        double diag_O = 0.0, quad_O = 0.0, wd_sum = 0.0;
        int wd_cnt = 0;
        for (int s = 0; s < N; ++s) {
            if (isfinite(wd[s])) { wd_sum += wd[s]; wd_cnt++; }
            if (og[s]) {
                obs_cols[nm++] = s;
                diag_O += stride ? Wg[s] : Wg[(size_t)s * N + s];
                if(!stride) for (int r = 0; r < N; ++r) if (og[r]) quad_O += Wg[(size_t)s * N + r];
            }
        }
        if (stride) {
            quad_O=diag_O;
            if(rows) for(int i=0;i<nm;i++){
                gr_i_heap[(size_t)N+obs_cols[i]]=i;
                const double *r=rows+(size_t)obs_cols[i]*ICE_EXTRA;
                for(int j=0;j<ICE_PLEX && r[2*j];j++)
                    if(og[(int)r[2*j]-1]) quad_O+=r[2*j+1];
            }
            for(int j=1;j<stride;j++){
                double sum=0,sign=j==1?-1:1;
                for(int i=0;i<nm;i++){
                    double u=Wg[(size_t)j*N+obs_cols[i]];
                    sum+=u;diag_O+=sign*u*u;
                }
                quad_O+=sign*sum*sum;
            }
        }
        if (nm >= 2) {
            out_v_tech_sym[g] = fmax(diag_O - quad_O / (double)nm, 0.0) / (double)(nm - 1);
        } else if (nm == 1) {
            out_v_tech_sym[g] = (wd_cnt > 0) ? (wd_sum / (double)wd_cnt) : NAN;
        } else {
            out_v_tech_sym[g] = NAN;
            free(gr_i_heap); free(gr_d_heap);
            continue;
        }

        for (int a = 0; a < nm; ++a) vc_sub[a] = vc[obs_cols[a]];

        int r0 = 0;
        if (p_null > 0) {
            for (int a = 0; a < nm; ++a) {
                int s = obs_cols[a];
                for (int k = 0; k < p_null; ++k) {
                    double v = Xn[(size_t)s * p_null + k];
                    X0_sub[(size_t)a * p_null + k] = v;
                    Xf_sub[a * (p_null + 1) + k] = v;
                }
                Xf_sub[a * (p_null + 1) + p_null] = vc_sub[a];
            }
            r0 = orthonormal_col_space_mgs_c(X0_sub, nm, p_null, q_stride, Q0);
            if (r0 < 0) { alloc_err = 1; free(gr_i_heap); free(gr_d_heap); continue; }
            for (int a = 0; a < nm; ++a) vc_perp[a] = vc_sub[a];
            for (int k = 0; k < r0; ++k) {
                double dot = 0.0;
                for (int a = 0; a < nm; ++a) dot += Q0[(size_t)k * q_stride + a] * vc_perp[a];
                for (int a = 0; a < nm; ++a) vc_perp[a] -= dot * Q0[(size_t)k * q_stride + a];
            }
        } else {
            for (int a = 0; a < nm; ++a) {
                vc_perp[a] = vc_sub[a];
                Xf_sub[a] = vc_sub[a];
            }
        }

        double n2_vc = 0.0;
        for (int a = 0; a < nm; ++a) n2_vc += vc_perp[a] * vc_perp[a];
        int estim = (n2_vc > estim_thresh2) && ((p_null >= 2) ? (nm > r0) : 1);
        if (estim) {
            out_is_obs_estimable[g] = 1;
            out_norm2_vc_perp[g] = n2_vc;
        }

        int rf = orthonormal_col_space_mgs_c(Xf_sub, nm, p_null + 1, q_stride, Qf);
        if (rf < 0) { alloc_err = 1; free(gr_i_heap); free(gr_d_heap); continue; }
        int dm = (nm - rf > 0) ? (nm - rf) : 0;
        out_df_rep[g] = (double)dm;
        if (dm < 1) { free(gr_i_heap); free(gr_d_heap); continue; }

        for (int a = 0; a < nm; ++a) {
            for (int bb = a; bb < (thin ? a+1 : nm); ++bb) {
                double acc = (a == bb) ? 1.0 : 0.0;
                for (int k = 0; k < rf; ++k) acc -= Qf[(size_t)k * q_stride + a] * Qf[(size_t)k * q_stride + bb];
                if(thin) R_O[a]=acc; else R_O[(size_t)a * nm + bb] = R_O[(size_t)bb * nm + a] = acc;
            }
        }
        /* Only the diagonal of R W R is needed for HC2 and its trace.
           Compute each rank-one projection once. */
        if (stride) {
            /* diag((I-QQ')D(I-QQ')) = D(1-2h) + diag(Q(Q'DQ)Q'). */
            if(thin) {
                for(int i=0;i<nm;i++) vc_sub[i]=(2*R_O[i]-1)*Wg[obs_cols[i]];
                for(int k=0;k<rf;k++) for(int l=0;l<=k;l++){
                    const double *u=Qf+(size_t)k*q_stride, *v=Qf+(size_t)l*q_stride;
                    double a=0;
                    for(int i=0;i<nm;i++){
                        a+=u[i]*v[i]*Wg[obs_cols[i]];
                        if(rows){
                            const double *r=rows+(size_t)obs_cols[i]*ICE_EXTRA;
                            for(int j=0;j<ICE_PLEX && r[2*j];j++){
                                int t=(int)r[2*j]-1;
                                if(!og[t]) continue;
                                double term=u[i]*r[2*j+1]*v[gr_i_heap[(size_t)N+t]];
                                a+=term;
                                if(k==l) vc_sub[i]-=2*term;
                            }
                        }
                    }
                    if(k!=l) a*=2;
                    for(int i=0;i<nm;i++) vc_sub[i]+=a*u[i]*v[i];
                }
                for(int i=0;i<nm;i++) E_sub[i]=eg[obs_cols[i]];
                for(int k=0;k<rf;k++){
                    const double *q=Qf+(size_t)k*q_stride;
                    double a=ice_wb_dot(nm,q,E_sub);
                    for(int i=0;i<nm;i++) E_sub[i]-=a*q[i];
                }
            } else for(int i=0;i<nm;i++) {
                double v=0;
                for(int j=0;j<nm;j++){
                    double r=R_O[(size_t)i * nm +j];
                    v+=r*Wg[obs_cols[j]]*r;
                }
                vc_sub[i]=v;
            }
            for(int j=1;j<stride;j++){
                const double *u=Wg+(size_t)j*N;
                for(int i=0;i<nm;i++) a_O[i]=u[obs_cols[i]];
                for(int k=0;k<rf;k++){
                    double d=ice_wb_dot(nm,Qf+(size_t)k*q_stride,a_O);
                    for(int i=0;i<nm;i++) a_O[i]-=d*Qf[(size_t)k * q_stride +i];
                }
                for(int i=0;i<nm;i++)vc_sub[i]+=(j==1?-1:1)*a_O[i]*a_O[i];
            }
        }
        double ss_e = 0.0;
        for (int a = 0; a < nm; ++a) {
            double acc = thin ? E_sub[a] : 0.0;
            if(!thin) for (int bb = 0; bb < nm; ++bb) acc += eg[obs_cols[bb]] * R_O[(size_t)bb * nm + a];
            E_sub[a] = acc;
            ss_e += acc * acc;
        }
        out_s2_rep[g] = ss_e / (double)dm;

        double tr_RW = 0.0;
        for (int a = 0; a < nm; ++a) {
            if(stride){tr_RW+=thin || stride>1 ? vc_sub[a] : R_O[(size_t)a * nm +a]*Wg[obs_cols[a]];continue;}
            int sa = obs_cols[a];
            for (int bb = 0; bb < nm; ++bb) {
                tr_RW += R_O[(size_t)a * nm + bb] * Wg[obs_cols[bb] * N + sa];
            }
        }
        double vt_rep = fmax(tr_RW, 0.0) / (double)dm;
        out_v_tech_rep[g] = vt_rep;
        out_v_tech_hc2[g] = vt_rep;

        if (estim && dm >= 2 && n2_vc > 1e-20) {
            double max_a = 0.0;
            for (int a = 0; a < nm; ++a) {
                a_O[a] = vc_perp[a] / n2_vc;
                if (fabs(a_O[a]) > max_a) max_a = fabs(a_O[a]);
            }
            double a_thr = 1e-12 * (max_a > 1e-15 ? max_a : 1e-15);
            int any_act = 0, all_lev_ok = 1;
            for (int a = 0; a < nm; ++a) {
                if (fabs(a_O[a]) > a_thr) {
                    any_act = 1;
                    if (R_O[thin ? (size_t)a : (size_t)a * nm + a] < 0.15) { all_lev_ok = 0; break; }
                }
            }
            if (any_act && all_lev_ok) {
                double v_ols_m = 1.0 / n2_vc;
                double vhc2_acc = 0.0, vt_hc2_acc = 0.0;
                for (int i = 0; i < nm; ++i) {
                    double omh = R_O[thin ? (size_t)i : (size_t)i * nm + i];
                    double wi = (omh > 1e-12) ? ((a_O[i] * a_O[i]) / omh) : 0.0;
                    vhc2_acc += (E_sub[i] * E_sub[i]) * wi;
                    if(stride){vt_hc2_acc+=vc_sub[i]*wi;continue;}
                    double rwr_ii = 0.0;
                    for (int a = 0; a < nm; ++a) {
                        double ria = R_O[(size_t)i * nm + a];
                        int sa = obs_cols[a];
                        for (int bb = 0; bb < nm; ++bb) {
                            rwr_ii += ria * Wg[(size_t)sa * N + obs_cols[bb]] * R_O[(size_t)i * nm + bb];
                        }
                    }
                    vt_hc2_acc += rwr_ii * wi;
                }
                if (out_bf) {
                    double sum = 0, quad = 0;
                    for (int i = 0; i < nm; i++) {
                        double h = R_O[thin ? (size_t)i : (size_t)i * nm + i];
                        E_sub[i] = h > 1e-12 ? a_O[i] * a_O[i] / h : 0;
                        sum += E_sub[i];
                    }
                    if(thin) {
                        for(int i=0;i<nm;i++) quad+=E_sub[i]*E_sub[i]*(2*R_O[i]-1);
                        for(int k=0;k<rf;k++) for(int l=0;l<=k;l++){
                            double v=0;
                            for(int i=0;i<nm;i++)
                                v+=E_sub[i]*Qf[(size_t)k*q_stride+i]*Qf[(size_t)l*q_stride+i];
                            quad+=(k==l ? 1 : 2)*v*v;
                        }
                    } else for (int i = 0; i < nm; i++)
                        for (int j = 0; j < nm; j++) {
                            double r = R_O[(size_t)i * nm + j];
                            quad += E_sub[i] * E_sub[j] * r * r;
                        }
                    out_bf[g] = quad > 0 ? fmin(dm, fmax(1, sum * sum / quad)) : dm;
                }
                out_vhc2[g] = vhc2_acc;
                out_vols[g] = v_ols_m;
                out_v_tech_hc2[g] = fmax(vt_hc2_acc, 0.0) / v_ols_m;
                out_b2_hc2[g] = 1;
            }
        }
        free(gr_i_heap); free(gr_d_heap);
    }
    return alloc_err ? -2 : 0;
}

int compute_glm_resid_tech_var_v2_c(
    const double *eta_obs,      /* G x N */
    const double *W_full,       /* G x N x N */
    const double *w_diag,       /* G x N */
    const int *obs_runs,        /* G x N */
    const double *Xn,           /* N x max(p_null, 1) */
    int p_null,
    const double *vc,           /* N */
    int G,
    int N,
    double *out_df_rep,         /* G */
    double *out_s2_rep,         /* G */
    double *out_v_tech_rep,     /* G */
    double *out_v_tech_sym,     /* G */
    double *out_v_tech_hc2,     /* G */
    int *out_is_obs_estimable,  /* G */
    double *out_norm2_vc_perp,  /* G */
    int *out_b2_hc2,            /* G */
    double *out_vhc2,           /* G */
    double *out_vols            /* G */,
    double *out_bf
) {
    return compute_glm_resid_tech_var_v2_c_packed(0,
        eta_obs, W_full, w_diag, obs_runs, Xn, p_null,
        vc, G, N, out_df_rep, out_s2_rep, out_v_tech_rep,
        out_v_tech_sym, out_v_tech_hc2, out_is_obs_estimable, out_norm2_vc_perp, out_b2_hc2, out_vhc2,
        out_vols, out_bf);
}


int compute_glm_resid_tech_var_v7_c(
    const double *eta_obs,      /* G x N */
    const double *W_full,       /* G x N x N */
    const double *w_diag,       /* G x N */
    const int *obs_runs,        /* G x N */
    const double *Xn,           /* N x max(p_null, 1) */
    int p_null,
    const double *vc,           /* N */
    int G,
    int N,
    double *out_df_rep,         /* G */
    double *out_s2_rep,         /* G */
    double *out_v_tech_rep,     /* G */
    double *out_v_tech_sym,     /* G */
    double *out_v_tech_hc2,     /* G */
    int *out_is_obs_estimable,  /* G */
    double *out_norm2_vc_perp,  /* G */
    int *out_b2_hc2,            /* G */
    double *out_vhc2,           /* G */
    double *out_vols            /* G */
) {
    return compute_glm_resid_tech_var_v2_c(eta_obs, W_full, w_diag, obs_runs, Xn, p_null, vc, G, N, out_df_rep, out_s2_rep, out_v_tech_rep, out_v_tech_sym, out_v_tech_hc2, out_is_obs_estimable, out_norm2_vc_perp, out_b2_hc2, out_vhc2, out_vols, NULL);
}

int compute_glm_resid_tech_var_diag_v7_c(
    const double *eta_obs,      /* G x N */
    const double *w_diag,       /* G x N */
    const int *obs_runs,        /* G x N */
    const double *Xn,           /* N x max(p_null, 1) */
    int p_null,
    const double *vc,           /* N */
    int G,
    int N,
    double *out_df_rep,         /* G */
    double *out_s2_rep,         /* G */
    double *out_v_tech_rep,     /* G */
    double *out_v_tech_sym,     /* G */
    double *out_v_tech_hc2,     /* G */
    int *out_is_obs_estimable,  /* G */
    double *out_norm2_vc_perp,  /* G */
    int *out_b2_hc2,            /* G */
    double *out_vhc2,           /* G */
    double *out_vols            /* G */
) {
    return compute_glm_resid_tech_var_v2_c_packed(1, eta_obs, w_diag, w_diag, obs_runs, Xn, p_null, vc, G, N, out_df_rep, out_s2_rep, out_v_tech_rep, out_v_tech_sym, out_v_tech_hc2, out_is_obs_estimable, out_norm2_vc_perp, out_b2_hc2, out_vhc2, out_vols, NULL);
}



/* ============================================================================
 * 7B. Wave-7 Pure-C99 Ion Variance Prior, Stratified Sync, Mixed-DF OVC-EB +
 *     3-Block PAVA, 12-Start DPC, GH7 & Per-Protein EB Frailty, and
 *     d-CovBH Water-Filling + No-Piggybacking MC-BKY
 * ============================================================================ */

int stratified_mode_sync_v7_c(
    const double *Y_hard,
    const double *P0,
    const int *starts,
    const int *ends,
    int M,
    int G,
    int N,
    int n_bins,
    int min_k,
    double *out_cell_shifts,
    double *out_mean_shifts
) {
    if (!Y_hard || !P0 || !starts || !ends || !out_cell_shifts || !out_mean_shifts ||
        M <= 0 || G <= 0 || N < 1 || N > MAX_N_LIMIT || n_bins < 2 || n_bins > 20) return -1;
    int vrc = validate_complete_partition_c(starts, ends, G, M);
    if (vrc != 0) return vrc;
    size_t MN_chk = 0, GN_chk = 0;
    if (checked_mul_size((size_t)M, (size_t)N, &MN_chk) != 0 ||
        checked_mul_size((size_t)G, (size_t)N, &GN_chk) != 0) return -1;

    int *counts = (int *)malloc((size_t)G * sizeof(int));
    double *P1 = (double *)malloc(GN_chk * sizeof(double));
    double *p_mean_ion = (double *)malloc((size_t)G * sizeof(double));
    double *p_sd = (double *)malloc((size_t)G * sizeof(double));
    unsigned char *good = (unsigned char *)calloc((size_t)G, 1);
    unsigned char *anchors = (unsigned char *)calloc((size_t)G, 1);
    double *ion_m = (double *)malloc((size_t)M * sizeof(double));
    double *tmp_v = (double *)malloc((size_t)(M > G ? M : G) * sizeof(double));
    if (!counts || !P1 || !p_mean_ion || !p_sd || !good || !anchors || !ion_m || !tmp_v) {
        free(counts); free(P1); free(p_mean_ion); free(p_sd); free(good); free(anchors); free(ion_m); free(tmp_v);
        return -2;
    }

    for (int g = 0; g < G; ++g) counts[g] = ends[g] - starts[g];
    double gsh_st[MAX_N], bin_shifts_st[21 * MAX_N];
    double *st_heap = NULL;
    double *gsh = gsh_st, *bin_shifts = bin_shifts_st;
    if (N > MAX_N) {
        st_heap = (double *)calloc(22u * (size_t)N, sizeof(double));
        if (!st_heap) {
            free(counts); free(P1); free(p_mean_ion); free(p_sd); free(good); free(anchors); free(ion_m); free(tmp_v);
            return -2;
        }
        gsh = st_heap;
        bin_shifts = st_heap + N;
    }
    int prc = pairwise_mode_sync_v7_c(P0, counts, G, N, min_k, 50, gsh);
    if (prc != 0) {
        free(st_heap);
        free(counts); free(P1); free(p_mean_ion); free(p_sd); free(good); free(anchors); free(ion_m); free(tmp_v);
        return prc;
    }

    for (int i = 0; i < M; ++i)
        for (int s = 0; s < N; ++s) out_cell_shifts[(size_t)i * (size_t)N + (size_t)s] = gsh[s];
    for (int s = 0; s < N; ++s) out_mean_shifts[s] = gsh[s];

    int min_nobs = (N - 1 > 2) ? (N - 1) : 2;
    int n_good = 0;
    for (int g = 0; g < G; ++g) {
        int s0 = starts[g], s1 = ends[g];
        double sm_i = 0.0;
        int cnt_i = 0;
        for (int r = s0; r < s1; ++r) {
            for (int s = 0; s < N; ++s) {
                double y = Y_hard[(size_t)r * (size_t)N + (size_t)s];
                if (isfinite(y)) { sm_i += (y - gsh[s]); cnt_i++; }
            }
        }
        p_mean_ion[g] = (cnt_i > 0) ? (sm_i / (double)cnt_i) : NAN;

        int no = 0;
        double sm_p = 0.0;
        for (int s = 0; s < N; ++s) {
            double pv = P0[(size_t)g * (size_t)N + (size_t)s];
            double p1v = isfinite(pv) ? (pv - gsh[s]) : NAN;
            P1[(size_t)g * (size_t)N + (size_t)s] = p1v;
            if (isfinite(p1v)) { sm_p += p1v; no++; }
        }
        if (no >= 1) {
            double mu = sm_p / (double)no, ss = 0.0;
            for (int s = 0; s < N; ++s) {
                double p1v = P1[(size_t)g * (size_t)N + (size_t)s];
                if (isfinite(p1v)) { double d = p1v - mu; ss += d * d; }
            }
            p_sd[g] = sqrt(ss / (double)no);
        } else {
            p_sd[g] = NAN;
        }
        if (isfinite(p_mean_ion[g]) && isfinite(p_sd[g]) && counts[g] >= min_k && no >= min_nobs) {
            good[g] = 1;
            tmp_v[n_good++] = p_sd[g];
        }
    }

    if (n_good >= 250) {
        double med_sd = median_buf_size(tmp_v, (size_t)n_good);
        int n_anc = 0;
        for (int g = 0; g < G; ++g) {
            if (good[g] && p_sd[g] <= 1.3 * med_sd) {
                anchors[g] = 1;
                tmp_v[n_anc++] = p_mean_ion[g];
            }
        }
        if (n_anc >= 200) {
            sort_double_buf(tmp_v, (size_t)n_anc);
            double raw_edges[22], edges[22];
            for (int b = 0; b <= n_bins; ++b) {
                raw_edges[b] = quantile_sorted_c(tmp_v, (size_t)n_anc, (double)b / (double)n_bins);
            }
            int n_ed = unique_sorted_tol_c(raw_edges, n_bins + 1, edges);
            if (n_ed >= 4) {
                int nb = n_ed - 1;
                double bin_centers[21];
                if (N <= MAX_N) memset(bin_shifts_st, 0, sizeof(bin_shifts_st));
                else memset(bin_shifts, 0, 21u * (size_t)N * sizeof(double));
                double *P_sub = (double *)malloc((size_t)n_anc * (size_t)N * sizeof(double));
                if (!P_sub) {
                    free(st_heap);
                    free(counts); free(P1); free(p_mean_ion); free(p_sd); free(good); free(anchors); free(ion_m); free(tmp_v);
                    return -2;
                }
                {
                    for (int b = 0; b < nb; ++b) {
                        int mb_cnt = 0;
                        double elo = edges[b], ehi = edges[b + 1];
                        for (int g = 0; g < G; ++g) {
                            if (!anchors[g]) continue;
                            double pm = p_mean_ion[g];
                            int in_b = (b < nb - 1) ? (pm >= elo && pm < ehi) : (pm >= elo && pm <= ehi);
                            if (in_b) {
                                tmp_v[mb_cnt] = pm;
                                memcpy(&P_sub[(size_t)mb_cnt * (size_t)N], &P1[(size_t)g * (size_t)N], (size_t)N * sizeof(double));
                                mb_cnt++;
                            }
                        }
                        if (mb_cnt >= 40) {
                            bin_centers[b] = median_buf_size(tmp_v, (size_t)mb_cnt);
                            int brc = pairwise_mode_sync_v7_c(P_sub, NULL, mb_cnt, N, 1, 50, &bin_shifts[b * N]);
                            if (brc != 0) {
                                free(st_heap);
                                free(P_sub);
                                free(counts); free(P1); free(p_mean_ion); free(p_sd); free(good); free(anchors); free(ion_m); free(tmp_v);
                                return brc;
                            }
                        } else {
                            bin_centers[b] = 0.5 * (elo + ehi);
                        }
                    }
                    free(P_sub);

                    int n_im = 0;
                    for (int i = 0; i < M; ++i) {
                        double sm = 0.0; int no = 0;
                        for (int s = 0; s < N; ++s) {
                            double y = Y_hard[(size_t)i * (size_t)N + (size_t)s];
                            if (isfinite(y)) { sm += (y - gsh[s]); no++; }
                        }
                        ion_m[i] = (no > 0) ? (sm / (double)no) : NAN;
                        if (isfinite(ion_m[i])) tmp_v[n_im++] = ion_m[i];
                    }
                    double med_im = (n_im > 0) ? median_buf_size(tmp_v, (size_t)n_im) : 0.0;
                    double bcol[21];
                    for (int s = 0; s < N; ++s) {
                        for (int b = 0; b < nb; ++b) bcol[b] = bin_shifts[(size_t)b * N + s];
                        double sm_col = 0.0;
                        for (int i = 0; i < M; ++i) {
                            double im = isfinite(ion_m[i]) ? ion_m[i] : med_im;
                            double v = gsh[s] + interp_1d_clamped_c(im, bin_centers, bcol, nb);
                            out_cell_shifts[(size_t)i * (size_t)N + (size_t)s] = v;
                            sm_col += v;
                        }
                        out_mean_shifts[s] = sm_col / (double)M;
                    }
                }
            }
        }
    }

    free(st_heap);
    free(counts); free(P1); free(p_mean_ion); free(p_sd); free(good); free(anchors); free(ion_m); free(tmp_v);
    return 0;
}

/* Pure-C99 Ion Variance Prior Trend + QC Trend + Jensen Multiplier */
int fit_ion_var_prior_v7_c(
    const double *Yn_hard,
    const double *ion_ss,
    const double *ion_df,
    const double *qc_sorted,    /* M or NULL */
    int M,
    int N,
    double *out_im_safe,        /* M */
    double *out_s0_geom,        /* M */
    double *out_jensen_mult,    /* scalar */
    int *out_n_valid            /* scalar */
) {
    if (!Yn_hard || !ion_ss || !ion_df || !out_im_safe || !out_s0_geom || !out_jensen_mult || !out_n_valid ||
        M <= 0 || N < 1 || N > MAX_N_LIMIT) return -1;

    double *ion_mean = (double *)malloc((size_t)M * sizeof(double));
    double *tmp_m = (double *)malloc((size_t)M * sizeof(double));
    int *val_idx = (int *)malloc((size_t)M * sizeof(int));
    if (!ion_mean || !tmp_m || !val_idx) {
        free(ion_mean); free(tmp_m); free(val_idx);
        return -2;
    }

    int n_im = 0, n_val = 0;
    for (int i = 0; i < M; ++i) {
        double sm = 0.0; int no = 0;
        for (int s = 0; s < N; ++s) {
            double y = Yn_hard[(size_t)i * (size_t)N + (size_t)s];
            if (isfinite(y)) { sm += y; no++; }
        }
        double im = (no > 0) ? (sm / (double)no) : NAN;
        ion_mean[i] = im;
        if (isfinite(im)) tmp_m[n_im++] = im;
        if (isfinite(ion_ss[i]) && ion_ss[i] > 1e-8 && isfinite(im) && ion_df[i] >= 1.0) {
            val_idx[n_val++] = i;
        }
    }
    double med_im = (n_im > 0) ? median_buf_size(tmp_m, (size_t)n_im) : 0.0;
    for (int i = 0; i < M; ++i) out_im_safe[i] = isfinite(ion_mean[i]) ? ion_mean[i] : med_im;
    *out_n_valid = n_val;

    if (n_val < 50) {
        *out_jensen_mult = 1.0;
        for (int i = 0; i < M; ++i) out_s0_geom[i] = 0.09;
        free(ion_mean); free(tmp_m); free(val_idx);
        return 0;
    }

    double *im_v = (double *)malloc((size_t)n_val * sizeof(double));
    double *df_v = (double *)malloc((size_t)n_val * sizeof(double));
    double *ls2 = (double *)malloc((size_t)n_val * sizeof(double));
    double *ls2_s = (double *)malloc((size_t)n_val * sizeof(double));
    double *prior_ls2 = (double *)malloc((size_t)M * sizeof(double));
    if (!im_v || !df_v || !ls2 || !ls2_s || !prior_ls2) {
        free(im_v); free(df_v); free(ls2); free(ls2_s); free(prior_ls2);
        free(ion_mean); free(tmp_m); free(val_idx);
        return -2;
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n_val >= 512)
#endif
    for (int k = 0; k < n_val; ++k) {
        int i = val_idx[k];
        double hd = 0.5 * ion_df[i];
        im_v[k] = ion_mean[i];
        df_v[k] = ion_df[i];
        ls2[k] = log(ion_ss[i]) - (digamma_c(hd) - log(hd));
        ls2_s[k] = ls2[k];
    }
    sort_double_buf(ls2_s, (size_t)n_val);
    double lo = quantile_sorted_c(ls2_s, (size_t)n_val, 0.02);
    double hi = quantile_sorted_c(ls2_s, (size_t)n_val, 0.98);
    for (int k = 0; k < n_val; ++k) {
        if (ls2[k] < lo) ls2[k] = lo;
        if (ls2[k] > hi) ls2[k] = hi;
    }

    double grid64[64], pred64[64];
    int trc = fit_smooth_trend_1d_v7_c(im_v, ls2, df_v, n_val, 6, grid64, pred64);
    if (trc != 0) {
        free(im_v); free(df_v); free(ls2); free(ls2_s); free(prior_ls2);
        free(ion_mean); free(tmp_m); free(val_idx);
        return trc;
    }
    for (int i = 0; i < M; ++i) prior_ls2[i] = interp_1d_clamped_c(out_im_safe[i], grid64, pred64, 64);

    if (qc_sorted != NULL) {
        int n_q = 0;
        double q_mu = 0.0;
        for (int k = 0; k < n_val; ++k) {
            double qv = qc_sorted[val_idx[k]];
            if (isfinite(qv)) { q_mu += qv; n_q++; }
        }
        if (n_q >= 100) {
            q_mu /= (double)n_q;
            double q_var = 0.0;
            for (int k = 0; k < n_val; ++k) {
                double qv = qc_sorted[val_idx[k]];
                if (isfinite(qv)) { double d = qv - q_mu; q_var += d * d; }
            }
            if (sqrt(q_var / (double)n_q) > 1e-8) {
                double *qv_ok = (double *)malloc((size_t)n_q * sizeof(double));
                double *res_ok = (double *)malloc((size_t)n_q * sizeof(double));
                double *w_ok = (double *)malloc((size_t)n_q * sizeof(double));
                double *qv_med_b = (double *)malloc((size_t)n_q * sizeof(double));
                if (!qv_ok || !res_ok || !w_ok || !qv_med_b) {
                    free(qv_ok); free(res_ok); free(w_ok); free(qv_med_b);
                    free(im_v); free(df_v); free(ls2); free(ls2_s); free(prior_ls2);
                    free(ion_mean); free(tmp_m); free(val_idx);
                    return -2;
                }
                int c = 0;
                for (int k = 0; k < n_val; ++k) {
                    int i = val_idx[k];
                    double qv = qc_sorted[i];
                    if (isfinite(qv)) {
                        qv_ok[c] = qv;
                        qv_med_b[c] = qv;
                        res_ok[c] = ls2[k] - interp_1d_clamped_c(im_v[k], grid64, pred64, 64);
                        w_ok[c] = df_v[k];
                        c++;
                    }
                }
                double qg[64], qp[64];
                int qrc = fit_smooth_trend_1d_v7_c(qv_ok, res_ok, w_ok, c, 4, qg, qp);
                if (qrc != 0) {
                    free(qv_ok); free(res_ok); free(w_ok); free(qv_med_b);
                    free(im_v); free(df_v); free(ls2); free(ls2_s); free(prior_ls2);
                    free(ion_mean); free(tmp_m); free(val_idx);
                    return qrc;
                }
                double med_q = median_buf_size(qv_med_b, (size_t)c);
                for (int i = 0; i < M; ++i) {
                    double qs = isfinite(qc_sorted[i]) ? qc_sorted[i] : med_q;
                    double adj = interp_1d_clamped_c(qs, qg, qp, 64);
                    if (adj < -1.0) adj = -1.0;
                    if (adj > 1.0) adj = 1.0;
                    prior_ls2[i] += adj;
                }
                free(qv_ok); free(res_ok); free(w_ok); free(qv_med_b);
            }
        }
    }

    for (int i = 0; i < M; ++i) {
        double v = exp(prior_ls2[i]);
        if (v < 1e-4) v = 1e-4;
        if (v > 4.0) v = 4.0;
        out_s0_geom[i] = v;
    }

    double sum_r = 0.0;
    for (int k = 0; k < n_val; ++k) sum_r += (ls2[k] - prior_ls2[val_idx[k]]);
    double mean_r = sum_r / (double)n_val;
    double ss_r = 0.0, sum_tg = 0.0;
    for (int k = 0; k < n_val; ++k) {
        double dr = (ls2[k] - prior_ls2[val_idx[k]]) - mean_r;
        ss_r += dr * dr;
        sum_tg += trigamma_c(0.5 * df_v[k]);
    }
    double var_r = (n_val > 1) ? (ss_r / (double)(n_val - 1)) : 0.0;
    double v_prior_log = var_r - (sum_tg / (double)n_val);
    if (v_prior_log < 0.0) v_prior_log = 0.0;
    if (v_prior_log > 1.2) v_prior_log = 1.2;
    *out_jensen_mult = exp(0.5 * v_prior_log);

    free(im_v); free(df_v); free(ls2); free(ls2_s); free(prior_ls2);
    free(ion_mean); free(tmp_m); free(val_idx);
    return 0;
}

/* Pure-C99 Mixed-DF Winsorised log(F) Moment Matching & OVC-EB + 3-Block PAVA */
/* Merge sorted index runs. Left wins ties, matching the old index key.
   Retain the historical order of every floating-point CDF addition. */
static void mix_merge(const double *q, size_t *src, size_t *dst,
                      size_t first, size_t mid, size_t last) {
    size_t l=first, r=mid;
    for(size_t i=first;i<last;i++) {
        if(r==last || (l<mid && q[src[l]]<=q[src[r]])) dst[i]=src[l++];
        else dst[i]=src[r++];
    }
}

typedef struct {
    const double *uniq_d;
    const double *wt_d;
    const double *c_d;
    int n_ud;
    double p_lo;
    double p_hi;
    double var_target;
    double *q_buf;
    size_t *order, *tmp;
    double v_low, v_hi;
    double recent[2], means[2];
    double *cdf_buf;
    double *sq_buf;
} mix_winsor_ctx_t;

static double interp_1d_clamped_sz_c(double x, const double *xp, const double *fp, size_t n) {
    if (n == 0u) return 0.0;
    if (n == 1u || x <= xp[0]) return fp[0];
    if (x >= xp[n - 1u]) return fp[n - 1u];
    size_t lo = 0u, hi = n - 1u;
    while (hi - lo > 1u) {
        size_t mid = lo + ((hi - lo) >> 1);
        if (xp[mid] <= x) lo = mid;
        else hi = mid;
    }
    double dx = xp[hi] - xp[lo];
    if (dx <= 0.0) return fp[lo];
    return fp[lo] + ((x - xp[lo]) / dx) * (fp[hi] - fp[lo]);
}

static void eval_mix_winsor_moments_c(const mix_winsor_ctx_t *ctx, double d0_val, double *out_mu, double *out_var) {
    int n_ud = ctx->n_ud;
    double coeff[16];
    if(d0_val<1e5) bgrat_coeffs(.5*d0_val,coeff);
    size_t tot = (size_t)n_ud * 256u;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(tot >= 512u)
#endif
    for (int k = 0; k < n_ud; ++k) {
        double dk = ctx->uniq_d[k];
        double ck = ctx->c_d[k];
        const double *pc=dk>=200. && (d0_val<=30. || d0_val<=.10*dk) ? coeff : NULL;
        size_t base = (size_t)k * 256u;
        for (size_t u = 0u; u < 256u; ++u) {
            double ug = ((double)u + 0.5) / 256.0;
            double qv = (d0_val >= 1e5) ? (log(chi2_ppf_c(ug, dk) / dk) - ck)
                                        : (log(f_ppf_impl(ug, dk, d0_val,pc)) - ck);
            ctx->q_buf[base + u] = qv;
        }
    }

    double x_lo, x_hi;
    if (n_ud == 1) {
        double u_grid[256];
        for (size_t u = 0u; u < 256u; ++u) u_grid[u] = ((double)u + 0.5) / 256.0;
        x_lo = interp_1d_clamped_sz_c(ctx->p_lo, u_grid, ctx->q_buf, 256u);
        x_hi = interp_1d_clamped_sz_c(1.0 - ctx->p_hi, u_grid, ctx->q_buf, 256u);
    } else {
        size_t *ord=ctx->order, *tmp=ctx->tmp;
        size_t step=256;
        for(size_t i=0;i<tot;i++){
            ord[i]=i;
            if((i%256) && ctx->q_buf[i]<ctx->q_buf[i-1]) step=1;
        }
        for(;step<tot;step*=2){
            size_t blocks=(tot+2*step-1)/(2*step);
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(blocks>=4 && tot>=8192)
#endif
            for(size_t b=0;b<blocks;b++){
                size_t l=b*2*step,m=l+step,h=m+step;
                mix_merge(ctx->q_buf,ord,tmp,l,m<tot?m:tot,h<tot?h:tot);
            }
            size_t *t=ord; ord=tmp; tmp=t;
        }
        double csum=0.;
        for(size_t i=0;i<tot;i++){
            double sw=ctx->wt_d[ord[i]/256]/256.;
            csum+=sw;
            ctx->cdf_buf[i]=csum-.5*sw;
            ctx->sq_buf[i]=ctx->q_buf[ord[i]];
        }
        x_lo = interp_1d_clamped_sz_c(ctx->p_lo, ctx->cdf_buf, ctx->sq_buf, tot);
        x_hi = interp_1d_clamped_sz_c(1.0 - ctx->p_hi, ctx->cdf_buf, ctx->sq_buf, tot);
    }

    double mu = 0.0;
    for (int k = 0; k < n_ud; ++k) {
        double wk = ctx->wt_d[k] / 256.0;
        size_t base = (size_t)k * 256u;
        for (size_t u = 0u; u < 256u; ++u) {
            double qc = ctx->q_buf[base + u];
            if (qc < x_lo) qc = x_lo;
            if (qc > x_hi) qc = x_hi;
            mu += wk * qc;
        }
    }
    double var = 0.0;
    for (int k = 0; k < n_ud; ++k) {
        double wk = ctx->wt_d[k] / 256.0;
        size_t base = (size_t)k * 256u;
        for (size_t u = 0u; u < 256u; ++u) {
            double qc = ctx->q_buf[base + u];
            if (qc < x_lo) qc = x_lo;
            if (qc > x_hi) qc = x_hi;
            double d = qc - mu;
            var += wk * d * d;
        }
    }
    *out_mu = mu;
    *out_var = var;
}

static double mix_winsor_brent_fn(double d0, void *vctx) {
    mix_winsor_ctx_t *ctx = (mix_winsor_ctx_t *)vctx;
    if(d0==0.5) return ctx->v_low-ctx->var_target;
    if(d0==1e4) return ctx->v_hi-ctx->var_target;
    double mu = 0.0, var = 0.0;
    eval_mix_winsor_moments_c(ctx, d0, &mu, &var);
    ctx->recent[1]=ctx->recent[0]; ctx->means[1]=ctx->means[0];
    ctx->recent[0]=d0; ctx->means[0]=mu;
    return var - ctx->var_target;
}

int fit_d0_mixed_df_winsor_v7_c(
    const double *e_raw,
    const double *dfv,
    int n_v,
    double p_lo,
    double p_hi,
    double d0_min,
    double d0_max,
    double brentq_xtol,
    double *out_d0_eb,
    double *out_bias_corr
) {
    if (!e_raw || !dfv || !out_d0_eb || !out_bias_corr || n_v < 2 ||
        !(isfinite(p_lo) && isfinite(p_hi) && p_lo >= 0.0 && p_hi >= 0.0 && (p_lo + p_hi) < 0.95) ||
        !(isfinite(d0_min) && isfinite(d0_max) && d0_min > 0.0 && d0_max >= d0_min)) {
        return -1;
    }
    for (int i = 0; i < n_v; ++i) {
        if (!isfinite(e_raw[i]) || !isfinite(dfv[i]) || !(dfv[i] > 0.0)) return -1;
    }

    double *es = (double *)malloc((size_t)n_v * sizeof(double));
    double *ds = (double *)malloc((size_t)n_v * sizeof(double));
    if (!es || !ds) { free(es); free(ds); return -2; }
    for (int i = 0; i < n_v; ++i) {
        es[i] = e_raw[i];
        ds[i] = floor(dfv[i] * 1000000.0 + 0.5) / 1000000.0;
    }
    sort_double_buf(es, (size_t)n_v);
    sort_double_buf(ds, (size_t)n_v);

    double w_lo = quantile_sorted_c(es, (size_t)n_v, p_lo);
    double w_hi = quantile_sorted_c(es, (size_t)n_v, 1.0 - p_hi);
    double e_mean = 0.0;
    for (int i = 0; i < n_v; ++i) {
        double ew = e_raw[i];
        if (ew < w_lo) ew = w_lo;
        if (ew > w_hi) ew = w_hi;
        e_mean += ew;
    }
    e_mean /= (double)n_v;
    double ss_ew = 0.0;
    for (int i = 0; i < n_v; ++i) {
        double ew = e_raw[i];
        if (ew < w_lo) ew = w_lo;
        if (ew > w_hi) ew = w_hi;
        double d = ew - e_mean;
        ss_ew += d * d;
    }
    double var_e_win = ss_ew / (double)(n_v - 1);

    double *uniq_d = (double *)malloc((size_t)n_v * sizeof(double));
    double *wt_d = (double *)malloc((size_t)n_v * sizeof(double));
    double *c_d = (double *)malloc((size_t)n_v * sizeof(double));
    if (!uniq_d || !wt_d || !c_d) {
        free(es); free(ds); free(uniq_d); free(wt_d); free(c_d);
        return -2;
    }
    int n_ud = 0;
    int i_pos = 0;
    while (i_pos < n_v) {
        double dv = ds[i_pos];
        int cnt = 1;
        while (i_pos + cnt < n_v && ds[i_pos + cnt] == dv) cnt++;
        uniq_d[n_ud] = dv;
        wt_d[n_ud] = (double)cnt / (double)n_v;
        c_d[n_ud] = digamma_c(0.5 * dv) - log(0.5 * dv);
        n_ud++;
        i_pos += cnt;
    }
    free(es); free(ds);

    size_t tot = 0u, tot_bytes_p = 0u;
    if (checked_mul_size((size_t)n_ud, 256u, &tot) != 0 ||
        checked_mul_size(tot, 2*sizeof(size_t)+sizeof(double), &tot_bytes_p) != 0) {
        free(uniq_d); free(wt_d); free(c_d);
        return -1;
    }
    double *q_buf = (double *)malloc(tot * sizeof(double));
    size_t *pairs_buf = (n_ud > 1) ? malloc(2*tot*sizeof(size_t)) : NULL;
    double *cdf_buf = (n_ud > 1) ? (double *)malloc(tot * sizeof(double)) : NULL;
    double *sq_buf = (n_ud > 1) ? (double *)malloc(tot * sizeof(double)) : NULL;
    if (!q_buf || (n_ud > 1 && (!pairs_buf || !cdf_buf || !sq_buf))) {
        free(uniq_d); free(wt_d); free(c_d); free(q_buf); free(pairs_buf); free(cdf_buf); free(sq_buf);
        return -2;
    }

    mix_winsor_ctx_t ctx={0};
    ctx.uniq_d = uniq_d; ctx.wt_d = wt_d; ctx.c_d = c_d; ctx.n_ud = n_ud;
    ctx.p_lo = p_lo; ctx.p_hi = p_hi; ctx.var_target = var_e_win;
    ctx.q_buf = q_buf; ctx.order = pairs_buf; ctx.tmp = pairs_buf ? pairs_buf+tot : NULL; ctx.cdf_buf = cdf_buf; ctx.sq_buf = sq_buf;

    /* For the standard bounded fit, test the upper boundary first.
       A smaller observed variance puts the moment root above the cap.
       Stay on the original Brent path near the boundary, for unusual
       tails and for small residual df. Use the actual cap grid for bias. */
    if(d0_max==20. && d0_min==.5 && p_lo==.05 && p_hi==.10 &&
       n_ud>=16 && uniq_d[0]>=1. && isfinite(var_e_win)){
        double mc,vc;
        eval_mix_winsor_moments_c(&ctx,d0_max,&mc,&vc);
        if(isfinite(vc) && var_e_win < vc-1e-6){
            *out_d0_eb=d0_max;
            *out_bias_corr=fmin(2.5,fmax(.7,exp(e_mean-mc)));
            free(uniq_d); free(wt_d); free(c_d); free(q_buf); free(pairs_buf); free(cdf_buf); free(sq_buf);
            return 0;
        }
    }
    double mu_tmp = 0.0, v_hi = 0.0, v_low = 0.0;
    eval_mix_winsor_moments_c(&ctx, 1e4, &mu_tmp, &v_hi);
    eval_mix_winsor_moments_c(&ctx, 0.5, &mu_tmp, &v_low);
    if (!isfinite(v_hi) || !isfinite(v_low) || !isfinite(var_e_win)) {
        free(uniq_d); free(wt_d); free(c_d); free(q_buf); free(pairs_buf); free(cdf_buf); free(sq_buf);
        return -3;
    }

    ctx.v_low=v_low; ctx.v_hi=v_hi;
    double d0_raw;
    if (var_e_win <= v_hi) {
        d0_raw = d0_max;
    } else if (var_e_win >= v_low) {
        d0_raw = 0.5;
    } else {
        int brc = 0;
        double rtol = (brentq_xtol > 0.0 && brentq_xtol < 1e-12) ? brentq_xtol : 1e-12;
        d0_raw = brentq_c(mix_winsor_brent_fn, &ctx, 0.5, 1e4, brentq_xtol, rtol, 120, &brc);
        if (brc != 0 || !isfinite(d0_raw)) {
            free(uniq_d); free(wt_d); free(c_d); free(q_buf); free(pairs_buf); free(cdf_buf); free(sq_buf);
            return -3;
        }
    }
    double d0_eb = d0_raw;
    if (d0_eb < d0_min) d0_eb = d0_min;
    if (d0_eb > d0_max) d0_eb = d0_max;

    double mu_theo = 0.0, v_theo = 0.0;
    if(d0_eb==ctx.recent[0]) mu_theo=ctx.means[0];
    else if(d0_eb==ctx.recent[1]) mu_theo=ctx.means[1];
    else if(d0_eb==0.5) mu_theo=mu_tmp;
    else eval_mix_winsor_moments_c(&ctx, d0_eb, &mu_theo, &v_theo);
    double bc = exp(e_mean - mu_theo);
    if (bc < 0.7) bc = 0.7;
    if (bc > 2.5) bc = 2.5;
    *out_d0_eb = d0_eb;
    *out_bias_corr = bc;

    free(uniq_d); free(wt_d); free(c_d); free(q_buf); free(pairs_buf); free(cdf_buf); free(sq_buf);
    return 0;
}

typedef struct {
    const double *sv_c;
    const double *df_c;
    const double *vt_c;
    const double *as_c;
    int n_c;
    double gamma_floor;
} ovc_eb_opt_ctx_t;

static void ovc_nll_fg_hess_3_c(const double *th, void *vctx, double *out_f, double *out_g, double *out_H) {
    const ovc_eb_opt_ctx_t *c = (const ovc_eb_opt_ctx_t *)vctx;
    double c0 = th[0], c1 = th[1], lg = th[2];
    double eg = exp(lg);
    double gam = c->gamma_floor + eg;

    double loss = 0.5 * c1 * c1;
    double g0 = 0.0, g1 = c1, g2 = 0.0;
    double h00 = 0.0, h01 = 0.0, h02 = 0.0, h11 = 1.0, h12 = 0.0, h22 = 0.0;

    for (int i = 0; i < c->n_c; ++i) {
        double a = c->as_c[i];
        double df = c->df_c[i];
        double sv = c->sv_c[i];
        double vt = c->vt_c[i];
        double tp = exp(c0 + c1 * a);
        double mu = tp + gam * vt;
        double inv_mu = 1.0 / mu;
        double inv_mu2 = inv_mu * inv_mu;
        loss += 0.5 * df * (log(mu) + sv * inv_mu);

        double d1 = 0.5 * df * (inv_mu - sv * inv_mu2);
        double d2 = 0.5 * df * (-inv_mu2 + 2.0 * sv * inv_mu2 * inv_mu);
        double dt0 = tp;
        double dt1 = tp * a;
        double dm2 = vt * eg;

        g0 += d1 * dt0;
        g1 += d1 * dt1;
        g2 += d1 * dm2;

        h00 += d2 * dt0 * dt0 + d1 * dt0;
        h01 += d2 * dt0 * dt1 + d1 * dt1;
        h02 += d2 * dt0 * dm2;
        h11 += d2 * dt1 * dt1 + d1 * dt1 * a;
        h12 += d2 * dt1 * dm2;
        h22 += d2 * dm2 * dm2 + d1 * dm2;
    }
    *out_f = loss;
    out_g[0] = g0; out_g[1] = g1; out_g[2] = g2;
    out_H[0] = h00; out_H[1] = h01; out_H[2] = h02;
    out_H[3] = h01; out_H[4] = h11; out_H[5] = h12;
    out_H[6] = h02; out_H[7] = h12; out_H[8] = h22;
}

static void ovc_nll_fg_hess_2_c(const double *th, void *vctx, double *out_f, double *out_g, double *out_H) {
    const ovc_eb_opt_ctx_t *c = (const ovc_eb_opt_ctx_t *)vctx;
    double c0 = th[0], c1 = th[1];
    double loss = 0.5 * c1 * c1;
    double g0 = 0.0, g1 = c1;
    double h00 = 0.0, h01 = 0.0, h11 = 1.0;

    for (int i = 0; i < c->n_c; ++i) {
        double a = c->as_c[i];
        double df = c->df_c[i];
        double sv = c->sv_c[i];
        double mu = exp(c0 + c1 * a);
        double ratio = sv / mu;
        loss += 0.5 * df * ((c0 + c1 * a) + ratio);
        double d_lin = 0.5 * df * (1.0 - ratio);
        double h_lin = 0.5 * df * ratio;
        g0 += d_lin;
        g1 += d_lin * a;
        h00 += h_lin;
        h01 += h_lin * a;
        h11 += h_lin * a * a;
    }
    *out_f = loss;
    out_g[0] = g0; out_g[1] = g1;
    out_H[0] = h00; out_H[1] = h01;
    out_H[2] = h01; out_H[3] = h11;
}

int fit_ovc_eb_v7_c(
    const double *s2_rep,
    const double *df_rep,
    const double *v_tech_bar,
    const double *ave_expr,
    const int *k_eff,
    int G,
    double g_clin,
    double p_lo,
    double p_hi,
    double gamma_floor,
    double brentq_xtol,
    double *out_sigma0,         /* G */
    double *out_tau0_sq,        /* G */
    double *out_d0_base,        /* G */
    double *out_d0_eff,         /* G */
    double *out_scalars5        /* d0_eb, d0_low, d0_mid, d0_hi, gamma_scale_eff */
) {
    if (!s2_rep || !df_rep || !v_tech_bar || !ave_expr || !k_eff ||
        !out_sigma0 || !out_tau0_sq || !out_d0_base || !out_d0_eff || !out_scalars5 || G <= 0 ||
        !isfinite(g_clin) || !isfinite(gamma_floor) ||
        !(isfinite(p_lo) && isfinite(p_hi) && p_lo >= 0.0 && p_hi >= 0.0 && (p_lo + p_hi) < 0.95)) {
        return -1;
    }

    int *val_idx = (int *)malloc((size_t)G * sizeof(int));
    if (!val_idx) return -2;
    int n_v = 0;
    int has_tech_floor = 0;
    for (int g = 0; g < G; ++g) {
        if (isfinite(s2_rep[g]) && s2_rep[g] > 1e-12 && isfinite(df_rep[g]) && df_rep[g] >= 1.0 &&
            isfinite(v_tech_bar[g]) && v_tech_bar[g] >= 0.0) {
            val_idx[n_v++] = g;
            if (v_tech_bar[g] > 1e-12) has_tech_floor = 1;
        }
    }

    if (n_v < 30) {
        double *tmp_s = (double *)malloc((size_t)(n_v > 0 ? n_v : 1) * sizeof(double));
        if (!tmp_s) { free(val_idx); return -2; }
        for (int i = 0; i < n_v; ++i) tmp_s[i] = s2_rep[val_idx[i]];
        double med_s2 = (n_v > 0) ? median_buf_size(tmp_s, (size_t)n_v) : 0.1;
        free(tmp_s);
        double t0 = fmax(med_s2 * 0.5, 1e-4);
        for (int g = 0; g < G; ++g) {
            out_sigma0[g] = med_s2;
            out_tau0_sq[g] = t0;
            out_d0_base[g] = 4.0;
            out_d0_eff[g] = 4.0;
        }
        out_scalars5[0] = 4.0; out_scalars5[1] = 4.0; out_scalars5[2] = 4.0; out_scalars5[3] = 4.0;
        out_scalars5[4] = has_tech_floor ? 1.0 : 0.0;
        free(val_idx);
        return 0;
    }

    double *sv = (double *)malloc((size_t)n_v * sizeof(double));
    double *dfv = (double *)malloc((size_t)n_v * sizeof(double));
    double *vtv = (double *)malloc((size_t)n_v * sizeof(double));
    double *av = (double *)malloc((size_t)n_v * sizeof(double));
    double *a_std = (double *)malloc((size_t)n_v * sizeof(double));
    double *r0 = (double *)malloc((size_t)n_v * sizeof(double));
    double *tmp_b = (double *)malloc((size_t)n_v * sizeof(double));
    if (!sv || !dfv || !vtv || !av || !a_std || !r0 || !tmp_b) {
        free(val_idx); free(sv); free(dfv); free(vtv); free(av); free(a_std); free(r0); free(tmp_b);
        return -2;
    }

    for (int i = 0; i < n_v; ++i) {
        int g = val_idx[i];
        sv[i] = s2_rep[g];
        dfv[i] = df_rep[g];
        vtv[i] = v_tech_bar[g];
        av[i] = ave_expr[g];
        tmp_b[i] = ave_expr[g];
    }
    sort_double_buf(tmp_b, (size_t)n_v);
    double a_med = quantile_sorted_c(tmp_b, (size_t)n_v, 0.50);
    double a_iqr = fmax(quantile_sorted_c(tmp_b, (size_t)n_v, 0.75) - quantile_sorted_c(tmp_b, (size_t)n_v, 0.25), 1.0);

    for (int i = 0; i < n_v; ++i) {
        double as = (av[i] - a_med) / a_iqr;
        if (as < -3.0) as = -3.0;
        if (as > 3.0) as = 3.0;
        a_std[i] = as;
        r0[i] = log(sv[i]) - (has_tech_floor ? log(fmax(vtv[i], 1e-3)) : 0.0);
        tmp_b[i] = r0[i];
    }
    sort_double_buf(tmp_b, (size_t)n_v);
    double q_lo = quantile_sorted_c(tmp_b, (size_t)n_v, 0.05);
    double q_hi = quantile_sorted_c(tmp_b, (size_t)n_v, 0.95);

    double *sv_c = (double *)malloc((size_t)n_v * sizeof(double));
    double *df_c = (double *)malloc((size_t)n_v * sizeof(double));
    double *vt_c = (double *)malloc((size_t)n_v * sizeof(double));
    double *as_c = (double *)malloc((size_t)n_v * sizeof(double));
    if (!sv_c || !df_c || !vt_c || !as_c) {
        free(val_idx); free(sv); free(dfv); free(vtv); free(av); free(a_std); free(r0); free(tmp_b);
        free(sv_c); free(df_c); free(vt_c); free(as_c);
        return -2;
    }
    int n_c = 0;
    for (int i = 0; i < n_v; ++i) {
        if (r0[i] >= q_lo && r0[i] <= q_hi) {
            sv_c[n_c] = sv[i];
            df_c[n_c] = dfv[i];
            vt_c[n_c] = vtv[i];
            as_c[n_c] = a_std[i];
            n_c++;
        }
    }

    ovc_eb_opt_ctx_t octx;
    octx.sv_c = sv_c; octx.df_c = df_c; octx.vt_c = vt_c; octx.as_c = as_c;
    octx.n_c = n_c; octx.gamma_floor = gamma_floor;

    double c0_hat = 0.0, c1_hat = 0.0, gamma_scale = 0.0;
    if (has_tech_floor) {
        int n_k4 = 0;
        for (int i = 0; i < n_v; ++i) if (k_eff[val_idx[i]] >= 4) tmp_b[n_k4++] = sv[i];
        double init_tau = 0.01;
        if (n_k4 >= 20) {
            sort_double_buf(tmp_b, (size_t)n_k4);
            init_tau = fmax(quantile_sorted_c(tmp_b, (size_t)n_k4, 0.25), 1e-4);
        }
        double x0[3] = {fmin(fmax(log(init_tau), -10.0), 2.0), -0.1, log(0.15)};
        double lo3[3] = {-10.0, -3.0, -6.0};
        double hi3[3] = {2.0, 3.0, 0.97};
        double x_opt[3];
        box_minimize_smooth_c(3, ovc_nll_fg_hess_3_c, &octx, x0, lo3, hi3, 1e-14, 100, x_opt);
        c0_hat = x_opt[0];
        c1_hat = x_opt[1];
        gamma_scale = fmin(fmax(gamma_floor + exp(x_opt[2]), gamma_floor), 3.5);
    } else {
        for (int i = 0; i < n_c; ++i) tmp_b[i] = sv_c[i];
        double med_sc = fmax(median_buf_size(tmp_b, (size_t)n_c), 1e-4);
        double x0[2] = {fmin(fmax(log(med_sc), -10.0), 2.0), -0.1};
        double lo2[2] = {-10.0, -3.0};
        double hi2[2] = {2.0, 3.0};
        double x_opt[2];
        box_minimize_smooth_c(2, ovc_nll_fg_hess_2_c, &octx, x0, lo2, hi2, 1e-14, 100, x_opt);
        c0_hat = x_opt[0];
        c1_hat = x_opt[1];
        gamma_scale = 0.0;
    }

    for (int g = 0; g < G; ++g) {
        double av_g = isfinite(ave_expr[g]) ? ave_expr[g] : a_med;
        double as = (av_g - a_med) / a_iqr;
        if (as < -3.0) as = -3.0;
        if (as > 3.0) as = 3.0;
        double lin = c0_hat + c1_hat * as;
        if (lin < -9.0) lin = -9.0;
        if (lin > 2.0) lin = 2.0;
        double t0 = fmax(exp(lin), 5e-4);
        out_tau0_sq[g] = t0;
        double vts = (has_tech_floor && isfinite(v_tech_bar[g]) && v_tech_bar[g] > 0.0) ? v_tech_bar[g] : 0.0;
        out_sigma0[g] = t0 + gamma_scale * vts;
    }

    double *e_raw = tmp_b;
    for (int i = 0; i < n_v; ++i) {
        int g = val_idx[i];
        double hd = 0.5 * dfv[i];
        e_raw[i] = log(sv[i] / out_sigma0[g]) - (digamma_c(hd) - log(hd));
    }
    double d0_eb = 4.0, bias_corr = 1.0;
    int drc = fit_d0_mixed_df_winsor_v7_c(e_raw, dfv, n_v, p_lo, p_hi, 0.5, 20.0, brentq_xtol, &d0_eb, &bias_corr);
    if (drc != 0) {
        free(val_idx); free(sv); free(dfv); free(vtv); free(av); free(a_std); free(r0); free(tmp_b);
        free(sv_c); free(df_c); free(vt_c); free(as_c);
        return drc;
    }

    double gamma_scale_eff = has_tech_floor ? fmax(gamma_floor, gamma_scale * bias_corr) : 0.0;
    for (int g = 0; g < G; ++g) {
        out_tau0_sq[g] *= bias_corr;
        double vts = (has_tech_floor && isfinite(v_tech_bar[g]) && v_tech_bar[g] > 0.0) ? v_tech_bar[g] : 0.0;
        out_sigma0[g] = out_tau0_sq[g] + gamma_scale_eff * vts;
        out_d0_base[g] = d0_eb;
    }

    double d0_t0_use = d0_eb, d0_mid_use = d0_eb, d0_hi_use = d0_eb;
    if (g_clin > 0.0) {
        int tier_cnt[3] = {0, 0, 0};
        for (int i = 0; i < n_v; ++i) {
            int g = val_idx[i];
            if (df_rep[g] >= 2.0 && isfinite(out_sigma0[g]) && out_sigma0[g] > 1e-12) {
                int t = (k_eff[g] <= 1) ? 0 : ((k_eff[g] <= 3) ? 1 : 2);
                tier_cnt[t]++;
            }
        }
        int tot_t = tier_cnt[0] + tier_cnt[1] + tier_cnt[2];
        if (tot_t >= 80) {
            size_t cap_t = (size_t)tot_t + 1u;
            double *te_arr[3] = {NULL, NULL, NULL};
            double *td_arr[3] = {NULL, NULL, NULL};
            int tn[3] = {0, 0, 0};
            for (int t = 0; t < 3; ++t) {
                te_arr[t] = (double *)malloc(cap_t * sizeof(double));
                td_arr[t] = (double *)malloc(cap_t * sizeof(double));
            }
            if (!te_arr[0] || !te_arr[1] || !te_arr[2] || !td_arr[0] || !td_arr[1] || !td_arr[2]) {
                for (int t = 0; t < 3; ++t) { free(te_arr[t]); free(td_arr[t]); }
                free(val_idx); free(sv); free(dfv); free(vtv); free(av); free(a_std); free(r0); free(tmp_b);
                free(sv_c); free(df_c); free(vt_c); free(as_c);
                return -2;
            }
            for (int i = 0; i < n_v; ++i) {
                int g = val_idx[i];
                if (df_rep[g] >= 2.0 && isfinite(out_sigma0[g]) && out_sigma0[g] > 1e-12) {
                    int t = (k_eff[g] <= 1) ? 0 : ((k_eff[g] <= 3) ? 1 : 2);
                    double hd = 0.5 * df_rep[g];
                    te_arr[t][tn[t]] = log(s2_rep[g] / out_sigma0[g]) - (digamma_c(hd) - log(hd));
                    td_arr[t][tn[t]] = df_rep[g];
                    tn[t]++;
                }
            }
            /* Merge under-populated (< 50) blocks & run exact 3-block PAVA */
            int blk_mask[3] = {0, 0, 0};
            double *be[3] = {NULL, NULL, NULL};
            double *bd[3] = {NULL, NULL, NULL};
            int bn[3] = {0, 0, 0};
            int n_init = 0;
            for (int t = 0; t < 3; ++t) {
                be[t] = (double *)malloc(cap_t * sizeof(double));
                bd[t] = (double *)malloc(cap_t * sizeof(double));
            }
            if (!be[0] || !be[1] || !be[2] || !bd[0] || !bd[1] || !bd[2]) {
                for (int t = 0; t < 3; ++t) { free(be[t]); free(bd[t]); free(te_arr[t]); free(td_arr[t]); }
                free(val_idx); free(sv); free(dfv); free(vtv); free(av); free(a_std); free(r0); free(tmp_b);
                free(sv_c); free(df_c); free(vt_c); free(as_c);
                return -2;
            }
            for (int t = 0; t < 3; ++t) {
                if (n_init > 0 && bn[n_init - 1] < 50) {
                    int p = n_init - 1;
                    blk_mask[p] |= (1 << t);
                    memcpy(&be[p][bn[p]], te_arr[t], (size_t)tn[t] * sizeof(double));
                    memcpy(&bd[p][bn[p]], td_arr[t], (size_t)tn[t] * sizeof(double));
                    bn[p] += tn[t];
                } else {
                    blk_mask[n_init] = (1 << t);
                    memcpy(be[n_init], te_arr[t], (size_t)tn[t] * sizeof(double));
                    memcpy(bd[n_init], td_arr[t], (size_t)tn[t] * sizeof(double));
                    bn[n_init] = tn[t];
                    n_init++;
                }
            }
            if (n_init >= 2 && bn[n_init - 1] < 50) {
                int last = n_init - 1;
                blk_mask[last - 1] |= blk_mask[last];
                memcpy(&be[last - 1][bn[last - 1]], be[last], (size_t)bn[last] * sizeof(double));
                memcpy(&bd[last - 1][bn[last - 1]], bd[last], (size_t)bn[last] * sizeof(double));
                bn[last - 1] += bn[last];
                n_init--;
            }

            double bd0[3] = {d0_eb, d0_eb, d0_eb};
            int st_mask[3] = {0, 0, 0};
            double *st_e[3] = {NULL, NULL, NULL};
            double *st_d[3] = {NULL, NULL, NULL};
            int st_n[3] = {0, 0, 0};
            int sp = 0;
            int pava_err = 0;
            for (int b = 0; b < n_init; ++b) {
                double dv = d0_eb, btmp = 1.0;
                if (bn[b] >= 50) {
                    int brc = fit_d0_mixed_df_winsor_v7_c(be[b], bd[b], bn[b], p_lo, p_hi, 0.5, 20.0, brentq_xtol, &dv, &btmp);
                    if (brc != 0) { pava_err = brc; break; }
                }
                st_mask[sp] = blk_mask[b];
                st_e[sp] = be[b];
                st_d[sp] = bd[b];
                st_n[sp] = bn[b];
                bd0[sp] = dv;
                sp++;
                while (sp >= 2 && bd0[sp - 2] > bd0[sp - 1]) {
                    int r = sp - 1, l = sp - 2;
                    st_mask[l] |= st_mask[r];
                    memcpy(&st_e[l][st_n[l]], st_e[r], (size_t)st_n[r] * sizeof(double));
                    memcpy(&st_d[l][st_n[l]], st_d[r], (size_t)st_n[r] * sizeof(double));
                    st_n[l] += st_n[r];
                    double dm = d0_eb, bm = 1.0;
                    if (st_n[l] >= 50) {
                        int mrc = fit_d0_mixed_df_winsor_v7_c(st_e[l], st_d[l], st_n[l], p_lo, p_hi, 0.5, 20.0, brentq_xtol, &dm, &bm);
                        if (mrc != 0) { pava_err = mrc; break; }
                    }
                    bd0[l] = dm;
                    sp--;
                }
                if (pava_err != 0) break;
            }
            if (pava_err != 0) {
                for (int t = 0; t < 3; ++t) { free(be[t]); free(bd[t]); free(te_arr[t]); free(td_arr[t]); }
                free(val_idx); free(sv); free(dfv); free(vtv); free(av); free(a_std); free(r0); free(tmp_b);
                free(sv_c); free(df_c); free(vt_c); free(as_c);
                return pava_err;
            }

            double tier_pava[3] = {d0_eb, d0_eb, d0_eb};
            for (int s = 0; s < sp; ++s) {
                double du = (bd0[s] > d0_eb) ? bd0[s] : d0_eb;
                for (int t = 0; t < 3; ++t) if (st_mask[s] & (1 << t)) tier_pava[t] = du;
            }
            double blends[3];
            for (int t = 0; t < 3; ++t) blends[t] = d0_eb + g_clin * (tier_pava[t] - d0_eb);
            for (int g = 0; g < G; ++g) {
                int t = (k_eff[g] <= 1) ? 0 : ((k_eff[g] <= 3) ? 1 : 2);
                out_d0_base[g] = blends[t];
            }
            d0_t0_use = blends[0]; d0_mid_use = blends[1]; d0_hi_use = blends[2];
            for (int t = 0; t < 3; ++t) { free(be[t]); free(bd[t]); free(te_arr[t]); free(td_arr[t]); }
        }
    }

    memcpy(out_d0_eff, out_d0_base, (size_t)G * sizeof(double));
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n_v >= 256)
#endif
    for (int i = 0; i < n_v; ++i) {
        int g = val_idx[i];
        double ratio = s2_rep[g] / out_sigma0[g];
        if (ratio > 1.5) {
            double pt = f_sf_c(ratio, df_rep[g], out_d0_base[g]);
            if (pt < 0.01) {
                double pt_safe = (pt > 1e-15) ? pt : 1e-15;
                double mult = 1.0 / (1.0 + sqrt(0.01 / pt_safe));
                if (mult < 0.01) mult = 0.01;
                if (mult > 1.0) mult = 1.0;
                out_d0_eff[g] = out_d0_base[g] * mult;
            }
        }
    }

    out_scalars5[0] = d0_eb;
    out_scalars5[1] = d0_t0_use;
    out_scalars5[2] = d0_mid_use;
    out_scalars5[3] = d0_hi_use;
    out_scalars5[4] = gamma_scale_eff;

    free(val_idx); free(sv); free(dfv); free(vtv); free(av); free(a_std); free(r0); free(tmp_b);
    free(sv_c); free(df_c); free(vt_c); free(as_c);
    return 0;
}

/* Pure-C99 12-Start Orthogonalized (x50, log_beta) DPC Optimizer */
typedef struct {
    double x;
    double r;
    int idx;
} xr_pair_t;

static int cmp_xr_pair(const void *a, const void *b) {
    const xr_pair_t *pa = (const xr_pair_t *)a;
    const xr_pair_t *pb = (const xr_pair_t *)b;
    if (pa->x != pb->x) return (pa->x > pb->x) - (pa->x < pb->x);
    return (pa->idx > pb->idx) - (pa->idx < pb->idx);
}

/* The input is in increasing idx order. Stable LSD passes therefore
   preserve the tie-break, including for signed zeros. Verify the order
   before use, falling back to the reference sort on other representations. */
static uint64_t dpc_key(double x) {
    uint64_t u = 0;
    if (x != 0) memcpy(&u, &x, sizeof u);
    return u ^ ((u >> 63) ? UINT64_MAX : UINT64_C(1) << 63);
}
static void sort_run_events(xr_pair_t *v, int n) {
    xr_pair_t *tmp = NULL;
    if (n >= 1024 && sizeof(double) == sizeof(uint64_t) && DBL_MANT_DIG == 53)
        tmp = malloc((size_t)n * sizeof *tmp);
    if (tmp) {
        for (int i = 0; i < n; ++i)
            if (!isfinite(v[i].x)) goto fallback;
        for (int shift = 0; shift < 64; shift += 11) {
            int count[2048] = {0};
            xr_pair_t *src = shift % 2 ? tmp : v, *dst = shift % 2 ? v : tmp;
            for (int i = 0; i < n; ++i)
                count[(dpc_key(src[i].x) >> shift) & 2047]++;
            int start = 0;
            for (int i = 0; i < 2048; ++i) {
                int next = start + count[i];
                count[i] = start;
                start = next;
            }
            for (int i = 0; i < n; ++i)
                dst[count[(dpc_key(src[i].x) >> shift) & 2047]++] = src[i];
        }
        for (int i = 1; i < n; ++i)
            if (cmp_xr_pair(v+i-1, v+i) > 0) goto fallback;
        free(tmp);
        return;
    }
fallback:
    free(tmp);
    qsort(v, (size_t)n, sizeof *v, cmp_xr_pair);
}

typedef struct {
    const double *bx;
    const double *bn;
    const double *bk;
    int nb;
    double emp_pi0;
    double pen_w;
    double lb0;
    double gb;
    double ga;
} dpc_opt_ctx_t;

static void dpc_nll_fg_hess_2d_c(const double *params, void *vctx, double *out_f, double *out_g, double *out_H) {
    const dpc_opt_ctx_t *c = (const dpc_opt_ctx_t *)vctx;
    double x50 = params[0];
    double lb = params[1];
    double b = exp(lb);
    const double eps_p = 1e-12;
    const double om_pi0 = 1.0 - c->emp_pi0;

    double ll = 0.0;
    double sum_w = 0.0, sum_wz = 0.0;
    double h_xx = 0.0, h_xl = 0.0, h_ll = c->pen_w;

    for (int i = 0; i < c->nb; ++i) {
        double dx = c->bx[i] - x50;
        double z = b * dx;
        double raw_po = om_pi0 * norm_cdf_c(z);
        double po = raw_po;
        if (po < eps_p) po = eps_p;
        if (po > 1.0 - eps_p) po = 1.0 - eps_p;
        double bki = c->bk[i], bni = c->bn[i];
        ll += bki * log(po) + (bni - bki) * log(1.0 - po);

        if (raw_po > eps_p && raw_po < 1.0 - eps_p) {
            double z2 = z * z;
            double pdf_z = (z2 < 700.0) ? (0.39894228040143267794 * exp(-0.5 * z2)) : 0.0;
            double dp_dz = om_pi0 * pdf_z;
            double d1_po = bki / po - (bni - bki) / (1.0 - po);
            double ws = d1_po * dp_dz;
            sum_w += ws;
            sum_wz += ws * z;

            /* Positive Fisher/observed information wrt z: d^2(-ll)/dz^2 */
            double info_po = bki / (po * po) + (bni - bki) / ((1.0 - po) * (1.0 - po));
            double d2_z = info_po * dp_dz * dp_dz + d1_po * dp_dz * z;
            if (d2_z < 1e-12) d2_z = info_po * dp_dz * dp_dz;
            /* dz/dx50 = -b, dz/dlb = z, d^2 z / (dx50 dlb) = -b, d^2 z / dlb^2 = z */
            h_xx += d2_z * b * b;
            h_xl += -d2_z * b * z + ws * b;
            h_ll += d2_z * z * z - ws * z;
        }
    }
    *out_f = -ll + 0.5 * c->pen_w * (lb - c->lb0) * (lb - c->lb0);
    out_g[0] = sum_w * b;
    out_g[1] = -sum_wz + c->pen_w * (lb - c->lb0);
    out_H[0] = h_xx; out_H[1] = h_xl;
    out_H[2] = h_xl; out_H[3] = h_ll;
}

static void dpc_nll_fg_hess_1d_c(const double *aa, void *vctx, double *out_f, double *out_g, double *out_H) {
    const dpc_opt_ctx_t *c = (const dpc_opt_ctx_t *)vctx;
    double a0 = aa[0];
    const double eps_p = 1e-12;
    const double om_pi0 = 1.0 - c->emp_pi0;

    double ll = 0.0, sum_w = 0.0, h_aa = 2.0;
    for (int i = 0; i < c->nb; ++i) {
        double z = a0 + c->gb * c->bx[i];
        double raw_po = om_pi0 * norm_cdf_c(z);
        double po = raw_po;
        if (po < eps_p) po = eps_p;
        if (po > 1.0 - eps_p) po = 1.0 - eps_p;
        double bki = c->bk[i], bni = c->bn[i];
        ll += bki * log(po) + (bni - bki) * log(1.0 - po);
        if (raw_po > eps_p && raw_po < 1.0 - eps_p) {
            double z2 = z * z;
            double pdf_z = (z2 < 700.0) ? (0.39894228040143267794 * exp(-0.5 * z2)) : 0.0;
            double dp_dz = om_pi0 * pdf_z;
            double d1_po = bki / po - (bni - bki) / (1.0 - po);
            sum_w += d1_po * dp_dz;
            double info_po = bki / (po * po) + (bni - bki) / ((1.0 - po) * (1.0 - po));
            double d2_z = info_po * dp_dz * dp_dz + d1_po * dp_dz * z;
            if (d2_z < 0.0) d2_z = info_po * dp_dz * dp_dz;
            h_aa += d2_z;
        }
    }
    double da = a0 - c->ga;
    *out_f = -ll + da * da;
    out_g[0] = -sum_w + 2.0 * da;
    out_H[0] = h_aa;
}

static int bin_sorted_dpc_events_c(
    const xr_pair_t *pairs,
    int n_ev,
    int n_quant,
    double *out_bx,
    double *out_bn,
    double *out_bk
) {
    double *xs = (double *)malloc((size_t)n_ev * sizeof(double));
    if (!xs) return -2;
    for (int i = 0; i < n_ev; ++i) xs[i] = pairs[i].x;

    double raw_edges[45], edges[45];
    for (int q = 0; q < n_quant; ++q) {
        raw_edges[q] = quantile_sorted_c(xs, (size_t)n_ev, (double)q / (double)(n_quant - 1));
    }
    free(xs);
    int n_ed = unique_sorted_tol_c(raw_edges, n_quant, edges);
    if (n_ed < 5) return 0;

    int nb_max = n_ed - 1;
    double *sx = (double *)calloc((size_t)nb_max, sizeof(double));
    double *sn = (double *)calloc((size_t)nb_max, sizeof(double));
    double *sk = (double *)calloc((size_t)nb_max, sizeof(double));
    if (!sx || !sn || !sk) { free(sx); free(sn); free(sk); return -2; }

    /* Match np.clip(np.digitize(xs, edges[1:-1]), 0, n_ed - 2): bin b has edges[b] <= x < edges[b+1] (last <=) */
    int b_cur = 0;
    for (int i = 0; i < n_ev; ++i) {
        double xv = pairs[i].x;
        while (b_cur < nb_max - 1 && xv >= edges[b_cur + 1]) b_cur++;
        sx[b_cur] += xv;
        sn[b_cur] += 1.0;
        sk[b_cur] += pairs[i].r;
    }
    int nb_out = 0;
    for (int b = 0; b < nb_max; ++b) {
        if (sn[b] > 0.0) {
            out_bx[nb_out] = sx[b] / sn[b];
            out_bn[nb_out] = sn[b];
            out_bk[nb_out] = sk[b];
            nb_out++;
        }
    }
    free(sx); free(sn); free(sk);
    return nb_out;
}

/* Approximate the all-run median of sibling differences by the mean
   of centred sibling intensities. Exclude the target ion from its run
   effect and the target run from each baseline. No M by N event grid. */
enum { ICE_TILE=64 };
static void dpc_run_events(const double *y,const int *st,const int *en,
        const int *anc,int G,int N,int first,int len,const double *sum,const int *count,
        xr_pair_t *events,size_t stride,int *m) {
    for(int g=0;g<G;g++) {
        if(anc && !anc[g]) continue;
        double shift[ICE_TILE]={0};
        int k[ICE_TILE]={0};
        if(anc) for(int i=st[g];i<en[g];i++){
            if(count[i]<=1) continue;
            const double *row=y+(size_t)i*N+first;
            for(int j=0;j<len;j++) if(isfinite(row[j])){
                shift[j]+=row[j]-(sum[i]-row[j])/(count[i]-1);
                k[j]++;
            }
        }
        for(int i=st[g];i<en[g];i++){
            const double *row=y+(size_t)i*N+first;
            for(int j=0;j<len;j++){
                double v=row[j];
                int ob=isfinite(v)!=0;
                if(count[i]<=ob || (anc && k[j]<=ob)) continue;
                double x=(sum[i]-(ob?v:0))/(count[i]-ob);
                if(anc) x+=(shift[j]-(ob?v-x:0))/(k[j]-ob);
                xr_pair_t *ev=events+stride*j+m[j];
                ev->x=x; ev->r=ob; ev->idx=m[j]++;
            }
        }
    }
}

static int fit_dpc_12start_v7_core_c(
    const double *Yn,
    const int *starts,
    const int *ends,
    const double *P0,
    int M,
    int G,
    int N,
    double anchor_kappa,
    double *out_alpha_s,        /* N */
    double *out_beta_s,         /* N */
    double *out_pi0_s,          /* N */
    double *out_globals4,       /* global_alpha, global_beta, global_pi0, best_nll */
    int *out_is_saturated,      /* scalar */
    int force_stream
) {
    if (!Yn || !starts || !ends || !P0 || !out_alpha_s || !out_beta_s || !out_pi0_s ||
        !out_globals4 || !out_is_saturated || M <= 0 || G <= 0 || N < 2 || N > MAX_N_LIMIT) {
        return -1;
    }
    int vrc = validate_disjoint_intervals_c(starts, ends, G, M);
    if (vrc != 0) return vrc;

    size_t cap = 0;
    if (checked_mul_size((size_t)M, (size_t)N, &cap) != 0) return -1;

    /* Bound only the pooled quantile training sample. The individual
       run fits below see every eligible event. */
    int stream = force_stream || N > 128 || cap > INT_MAX;
    if(stream && cap>1500000) cap=1500000;
    if(cap<(size_t)G) cap=G;
    double *xb = (double *)malloc(cap * sizeof(double));
    double *rb = (double *)malloc(cap * sizeof(double));
    int *sb = (int *)malloc((cap+(size_t)M)*sizeof(int));
    int *anc = (int *)malloc((size_t)G * sizeof(int));
    double *p_sd = (double *)malloc(((size_t)G+M)*sizeof(double));
    if (!xb || !rb || !sb || !anc || !p_sd) {
        free(xb); free(rb); free(sb); free(anc); free(p_sd);
        return -2;
    }

    int n_k2 = 0;
    for (int g = 0; g < G; ++g) if (ends[g] - starts[g] >= 2) n_k2++;
    int use_add = (n_k2 >= 50);
    int n_ev = 0;

    double *sum=p_sd+G;
    int *count=sb+cap;
    if (use_add) {
        int min_nobs = (N - 1 > 2) ? (N - 1) : 2;
        int n_good = 0;
        for (int g = 0; g < G; ++g) {
            int cnt = ends[g] - starts[g];
            int no = 0; double sm = 0.0;
            for (int s = 0; s < N; ++s) {
                double v = P0[(size_t)g * (size_t)N + (size_t)s];
                if (isfinite(v)) { sm += v; no++; }
            }
            if (no >= 1) {
                double mu = sm / (double)no, ss = 0.0;
                for (int s = 0; s < N; ++s) {
                    double v = P0[(size_t)g * (size_t)N + (size_t)s];
                    if (isfinite(v)) { double d = v - mu; ss += d * d; }
                }
                p_sd[g] = sqrt(ss / (double)no);
            } else {
                p_sd[g] = NAN;
            }
            if (isfinite(p_sd[g]) && cnt >= 2 && no >= min_nobs) {
                xb[n_good++] = p_sd[g];
                anc[g] = 1;
            } else {
                anc[g] = 0;
            }
        }
        if (n_good >= 200) {
            double med_sd = median_buf_size(xb, (size_t)n_good);
            int n_anc = 0;
            for (int g = 0; g < G; ++g) {
                if (anc[g] && p_sd[g] <= anchor_kappa * med_sd) n_anc++;
                else anc[g] = 0;
            }
            if (n_anc < 150) {
                for (int g = 0; g < G; ++g) anc[g] = (ends[g] - starts[g] >= 2) ? 1 : 0;
            }
        } else {
            for (int g = 0; g < G; ++g) anc[g] = (ends[g] - starts[g] >= 2) ? 1 : 0;
        }

    }
    if(stream) {
#ifdef _OPENMP
#pragma omp parallel for
#endif
        for(int i=0;i<M;i++){
            sum[i]=0;count[i]=0;
            for(int r=0;r<N;r++){
                double v=Yn[(size_t)i*N+r];
                if(isfinite(v)){sum[i]+=v;count[i]++;}
            }
        }
        /* Write each run's deterministic quota to a disjoint range,
           then compact short quotas in run order. */
        int *used=malloc((size_t)N*sizeof(int)),failed=0;
        size_t pitch=(size_t)M+1;
        if(!used || pitch>SIZE_MAX/ICE_TILE/sizeof(xr_pair_t)){
            free(used);free(xb);free(rb);free(sb);free(anc);free(p_sd);return -2;
        }
        for(;;){
#ifdef _OPENMP
#pragma omp parallel reduction(|:failed)
#endif
            {
            xr_pair_t *events=malloc(ICE_TILE*pitch*sizeof(*events));
            if(!events) failed=1;
#ifdef _OPENMP
#pragma omp for
#endif
            for(int tile=0;tile<=(N-1)/ICE_TILE;tile++){
                if(!events) continue;
                int start=tile*ICE_TILE,len=N-start<ICE_TILE?N-start:ICE_TILE;
                int sizes[ICE_TILE]={0};
                dpc_run_events(Yn,starts,ends,use_add?anc:NULL,G,N,start,len,sum,count,events,pitch,sizes);
                for(int j=0;j<len;j++){
                    int r=start+j,m=sizes[j];
                    size_t begin=cap*r/N, quota=cap*(r+1)/N-begin;
                    if(quota>(size_t)m) quota=m;
                    used[r]=(int)quota;
                    for(size_t q=0;q<quota;q++){
                        size_t idx=(q*m+(size_t)r%m)%((size_t)m*quota)/quota;
                        xb[begin+q]=events[pitch*j+idx].x;
                        rb[begin+q]=events[pitch*j+idx].r;
                    }
                }
            }
            free(events);
            }
            if(failed){free(used);free(xb);free(rb);free(sb);free(anc);free(p_sd);return -2;}
            n_ev=0;
            for(int r=0;r<N;r++){
                size_t begin=cap*r/N;
                if((size_t)n_ev!=begin){
                    memmove(xb+n_ev,xb+begin,(size_t)used[r]*sizeof(double));
                    memmove(rb+n_ev,rb+begin,(size_t)used[r]*sizeof(double));
                }
                n_ev+=used[r];
            }
            if(!use_add || n_ev>=500) break;
            use_add=0;
        }
        free(used);
    } else if(use_add) {
        long long nev_ll = additive_loo_dpc_events_c(Yn, starts, ends, anc, M, G, N, cap, xb, rb, sb);
        if (nev_ll < 0) {
            free(xb); free(rb); free(sb); free(anc); free(p_sd);
            return (int)nev_ll;
        }
        if (nev_ll > (long long)INT_MAX) {
            free(xb); free(rb); free(sb); free(anc); free(p_sd);
            return -1;
        }
        if (nev_ll >= 500) n_ev = (int)nev_ll;
        else use_add = 0;
    }

    if (!use_add && !stream) {
        size_t n_ev_sz = 0u;
        for (int i = 0; i < M; ++i) {
            int rcnt = 0; double rsum = 0.0;
            for (int s = 0; s < N; ++s) {
                double y = Yn[(size_t)i * (size_t)N + (size_t)s];
                if (isfinite(y)) { rsum += y; rcnt++; }
            }
            for (int s = 0; s < N; ++s) {
                double y = Yn[(size_t)i * (size_t)N + (size_t)s];
                int ob = isfinite(y);
                int ocnt = rcnt - ob;
                if (ocnt >= 1) {
                    double osum = rsum - (ob ? y : 0.0);
                    xb[n_ev_sz] = osum / (double)ocnt;
                    rb[n_ev_sz] = ob ? 1.0 : 0.0;
                    sb[n_ev_sz] = s;
                    n_ev_sz++;
                }
            }
        }
        if (n_ev_sz > (size_t)INT_MAX) {
            free(xb); free(rb); free(sb); free(anc); free(p_sd);
            return -1;
        }
        n_ev = (int)n_ev_sz;
    }
    if (n_ev < 50) {
            for (int s = 0; s < N; ++s) { out_alpha_s[s] = -5.0; out_beta_s[s] = 0.5; out_pi0_s[s] = 0.01; }
            out_globals4[0] = -5.0; out_globals4[1] = 0.5; out_globals4[2] = 0.01; out_globals4[3] = 0.0;
            *out_is_saturated = 0;
            free(xb); free(rb); free(sb); free(anc); free(p_sd);
            return 0;
        }

    xr_pair_t *pairs = (xr_pair_t *)malloc((size_t)n_ev * sizeof(xr_pair_t));
    double *xs_only = (double *)malloc((size_t)n_ev * sizeof(double));
    if (!pairs || !xs_only) {
        free(xb); free(rb); free(sb); free(anc); free(p_sd); free(pairs); free(xs_only);
        return -2;
    }
    for (int i = 0; i < n_ev; ++i) {
        pairs[i].x = xb[i];
        pairs[i].r = rb[i];
        pairs[i].idx = i;
    }
    qsort(pairs, (size_t)n_ev, sizeof(xr_pair_t), cmp_xr_pair);
    for (int i = 0; i < n_ev; ++i) xs_only[i] = pairs[i].x;

    double q90 = quantile_sorted_c(xs_only, (size_t)n_ev, 0.90);
    int n_hi = 0; double r_hi = 0.0;
    for (int i = 0; i < n_ev; ++i) {
        if (xb[i] >= q90) { r_hi += rb[i]; n_hi++; }
    }
    double emp_pi0 = 0.01;
    if (n_hi >= 20) {
        emp_pi0 = 1.0 - (r_hi / (double)n_hi);
        if (emp_pi0 < 1e-4) emp_pi0 = 1e-4;
        if (emp_pi0 > 0.35) emp_pi0 = 0.35;
    }

    double bx[42], bn[42], bk[42];
    int nb = bin_sorted_dpc_events_c(pairs, n_ev, 41, bx, bn, bk);
    if (nb <= 0) {
        double med_x = quantile_sorted_c(xs_only, (size_t)n_ev, 0.50);
        for (int s = 0; s < N; ++s) { out_alpha_s[s] = -0.5 * med_x; out_beta_s[s] = 0.5; out_pi0_s[s] = emp_pi0; }
        out_globals4[0] = -0.5 * med_x; out_globals4[1] = 0.5; out_globals4[2] = emp_pi0; out_globals4[3] = 0.0;
        *out_is_saturated = 0;
        free(xb); free(rb); free(sb); free(anc); free(p_sd); free(pairs); free(xs_only);
        return (nb < 0) ? nb : 0;
    }

    double n_tot = 0.0;
    for (int b = 0; b < nb; ++b) n_tot += bn[b];
    double pen_w = 0.5 * fmax(n_tot / 1000.0, 1.0);
    double lb0 = log(0.65);

    double x_min = xs_only[0], x_max = xs_only[n_ev - 1];
    double x50_lo = x_min - 6.0, x50_hi = x_max + 2.0;
    double lb_lo = -3.5, lb_hi = 0.65;

    double med_x = quantile_sorted_c(xs_only, (size_t)n_ev, 0.50);
    double mu_x = 0.0;
    for (int i = 0; i < n_ev; ++i) mu_x += xs_only[i];
    mu_x /= (double)n_ev;
    double vx = 0.0;
    for (int i = 0; i < n_ev; ++i) { double d = xs_only[i] - mu_x; vx += d * d; }
    double std_x = fmax(sqrt(vx / (double)n_ev), 0.5);

    double x50_grid[4] = {
        quantile_sorted_c(xs_only, (size_t)n_ev, 0.05),
        quantile_sorted_c(xs_only, (size_t)n_ev, 0.15),
        quantile_sorted_c(xs_only, (size_t)n_ev, 0.30),
        med_x - 0.5 * std_x
    };
    for (int k = 0; k < 4; ++k) {
        if (x50_grid[k] < x50_lo + 1e-4) x50_grid[k] = x50_lo + 1e-4;
        if (x50_grid[k] > x50_hi - 1e-4) x50_grid[k] = x50_hi - 1e-4;
    }
    double lb_grid[3] = {log(0.40), lb0, 0.0};
    free(pairs); free(xs_only);

    dpc_opt_ctx_t dctx;
    dctx.bx = bx; dctx.bn = bn; dctx.bk = bk; dctx.nb = nb;
    dctx.emp_pi0 = emp_pi0; dctx.pen_w = pen_w; dctx.lb0 = lb0;
    dctx.gb = 0.65; dctx.ga = 0.0;

    double cand_f[12];
    double cand_x[12 * 2];
    double lo2[2] = {x50_lo, lb_lo};
    double hi2[2] = {x50_hi, lb_hi};

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int st_i = 0; st_i < 12; ++st_i) {
        double init[2] = {x50_grid[st_i / 3], lb_grid[st_i % 3]};
        double xopt[2];
        cand_f[st_i] = box_minimize_smooth_c(2, dpc_nll_fg_hess_2d_c, &dctx, init, lo2, hi2, 1e-13, 120, xopt);
        cand_x[st_i * 2 + 0] = xopt[0];
        cand_x[st_i * 2 + 1] = xopt[1];
    }

    double best_f = INFINITY;
    double gx50 = x50_grid[1], glb = lb0;
    for (int st_i = 0; st_i < 12; ++st_i) {
        if (isfinite(cand_f[st_i]) && cand_f[st_i] < best_f) {
            best_f = cand_f[st_i];
            gx50 = cand_x[st_i * 2 + 0];
            glb = cand_x[st_i * 2 + 1];
        }
    }

    double gb = exp(glb);
    double ga = -gb * gx50;
    *out_is_saturated = (gx50 <= x50_lo + 1e-3 || gx50 >= x50_hi - 1e-3 ||
                         glb <= lb_lo + 1e-3 || glb >= lb_hi - 1e-3) ? 1 : 0;

    double a_lo = fmin(-gb * x50_hi, ga - 6.0);
    double a_hi = fmax(-gb * x50_lo, ga + 6.0);
    for (int s = 0; s < N; ++s) {
        out_alpha_s[s] = ga;
        out_beta_s[s] = gb;
        out_pi0_s[s] = emp_pi0;
    }

    int alloc_err = 0;
    int step=stream?ICE_TILE:1;
#ifdef _OPENMP
    #pragma omp parallel reduction(|:alloc_err)
#endif
    {
    size_t pitch=(size_t)M+1;
    xr_pair_t *buf=stream?malloc(ICE_TILE*pitch*sizeof(*buf)):NULL;
#ifdef _OPENMP
    #pragma omp for schedule(dynamic, 1)
#endif
    for(int tile=0;tile<=(N-1)/step;tile++){
        int start=tile*step,len=N-start<step?N-start:step;
        int sizes[ICE_TILE]={0};
        if(stream){
            if(!buf){alloc_err=1;continue;}
            dpc_run_events(Yn,starts,ends,use_add?anc:NULL,G,N,start,len,sum,count,buf,pitch,sizes);
        }
        for(int j=0;j<len;j++){
        int s=start+j, ns=sizes[j];
        if(!stream) for (int i = 0; i < n_ev; ++i) if (sb[i] == s) ns++;
        if (ns < 100) continue;
        xr_pair_t *ps=stream?buf+j*pitch:malloc((size_t)ns*sizeof(*ps));
        if (!ps) { alloc_err = 1; continue; }
        int c = 0;
        if(!stream) for (int i = 0; i < n_ev; ++i) {
            if (sb[i] == s) {
                ps[c].x = xb[i];
                ps[c].r = rb[i];
                ps[c].idx = c;
                c++;
            }
        }
        sort_run_events(ps, ns);
        double bxs[32], bns[32], bks[32];
        int nbs = bin_sorted_dpc_events_c(ps, ns, 31, bxs, bns, bks);
        if(!stream) free(ps);
        if (nbs <= 0) { if (nbs < 0) alloc_err = 1; continue; }

        dpc_opt_ctx_t sctx;
        sctx.bx = bxs; sctx.bn = bns; sctx.bk = bks; sctx.nb = nbs;
        sctx.emp_pi0 = emp_pi0; sctx.pen_w = 0.0; sctx.lb0 = 0.0;
        sctx.gb = gb; sctx.ga = ga;

        double inits[3] = {
            ga,
            fmin(fmax(ga - 1.5, a_lo), a_hi),
            fmin(fmax(ga + 1.5, a_lo), a_hi)
        };
        double lo1[1] = {a_lo}, hi1[1] = {a_hi};
        double best_fs = INFINITY, best_as = ga;
        for (int k = 0; k < 3; ++k) {
            double init1[1] = {inits[k]};
            double aopt[1];
            double fs = box_minimize_smooth_c(1, dpc_nll_fg_hess_1d_c, &sctx, init1, lo1, hi1, 1e-13, 80, aopt);
            if (isfinite(fs) && fs < best_fs) {
                best_fs = fs;
                best_as = aopt[0];
            }
        }
        out_alpha_s[s] = best_as;
        }
    }
    free(buf);
    }

    free(xb); free(rb); free(sb); free(anc); free(p_sd);
    if (alloc_err) return -2;

    out_globals4[0] = ga;
    out_globals4[1] = gb;
    out_globals4[2] = emp_pi0;
    out_globals4[3] = best_f;
    return 0;
}

int fit_dpc_12start_v7_c(
    const double *Yn,
    const int *starts,
    const int *ends,
    const double *P0,
    int M,
    int G,
    int N,
    double anchor_kappa,
    double *out_alpha_s,
    double *out_beta_s,
    double *out_pi0_s,
    double *out_globals4,
    int *out_is_saturated
) {
    return fit_dpc_12start_v7_core_c(
        Yn, starts, ends, P0, M, G, N, anchor_kappa,
        out_alpha_s, out_beta_s, out_pi0_s, out_globals4, out_is_saturated, 0
    );
}

/* Pure-C99 GH7 Global & Per-Protein EB Intra-Sample Peptide Missingness Frailty */
static const double GH7_Z_C[7] = {
    -3.7504397177257425, -2.3667594107345415, -1.1544053947399682, 0.0,
    1.1544053947399682, 2.3667594107345415, 3.7504397177257425
};
static const double GH7_WT_C[7] = {
    0.00054826885597221821, 0.030757123967586512, 0.24012317860501273, 0.45714285714285713,
    0.24012317860501273, 0.030757123967586512, 0.00054826885597221821
};

/* Helper: collapse keep_ion > 1 multiplicity rows within protein g into unique kept components */
static int extract_kept_unique_ions_g_c(int per_ion,
    const double *Yn_hard,
    const double *alpha_ion,
    const double *sig2_cell,
    const int *keep_ion,
    int s0,
    int s1,
    int N,
    double *out_Y_u,        /* K x N */
    double *out_alp_u,      /* K */
    double *out_sig2_u      /* K x N */
) {
    int K = s1 - s0;
    if (K <= 0) return 0;

    int kept[1024];
    int *kept_dyn = NULL;
    int *krows = kept;
    if (K > 1024) {
        kept_dyn = (int *)malloc((size_t)K * sizeof(int));
        if (!kept_dyn) return -1;
        krows = kept_dyn;
    }

    int Kh = 0, any_gt1 = 0;
    for (int r = s0; r < s1; ++r) {
        if (keep_ion[r] > 0) {
            krows[Kh++] = r;
            if (keep_ion[r] > 1) any_gt1 = 1;
        }
    }
    if (Kh == 0) { free(kept_dyn); return 0; }

    if (Kh == 1 || !any_gt1) {
        for (int i = 0; i < Kh; ++i) {
            int r = krows[i];
            memcpy(&out_Y_u[(size_t)i * (size_t)N], &Yn_hard[(size_t)r * (size_t)N], (size_t)N * sizeof(double));
            out_alp_u[i] = alpha_ion[r];
            if(per_ion) for(int j=0;j<N;j++) out_sig2_u[(size_t)i*N+j]=sig2_cell[r];
            else memcpy(&out_sig2_u[(size_t)i * (size_t)N], &sig2_cell[(size_t)r * (size_t)N], (size_t)N * sizeof(double));
        }
        free(kept_dyn);
        return Kh;
    }

    int *comp_id = (int *)malloc((size_t)Kh * sizeof(int));
    int *q_bfs = (int *)malloc((size_t)Kh * sizeof(int));
    double *tmp_b = (double *)malloc((size_t)Kh * sizeof(double));
    if (!comp_id || !q_bfs || !tmp_b) {
        free(comp_id); free(q_bfs); free(tmp_b); free(kept_dyn);
        return -1;
    }
    for (int i = 0; i < Kh; ++i) comp_id[i] = -1;

    int Ku = 0;
    for (int i0 = 0; i0 < Kh; ++i0) {
        if (comp_id[i0] >= 0) continue;
        int cid = Ku++;
        comp_id[i0] = cid;
        int qh = 0, qt = 0;
        q_bfs[qt++] = i0;
        while (qh < qt) {
            int ii = q_bfs[qh++];
            int ri = krows[ii];
            double ai = alpha_ion[ri];
            for (int jj = 0; jj < Kh; ++jj) {
                if (comp_id[jj] >= 0) continue;
                int rj = krows[jj];
                double aj = alpha_ion[rj];
                if (isfinite(ai) != isfinite(aj)) continue;
                if (isfinite(ai) && fabs(ai - aj) > NEAR_DUP_ABS_TOL + 1e-8 * 0.5 * (fabs(ai) + fabs(aj))) continue;
                int match_ok = 1;
                for (int s = 0; s < N; ++s) {
                    double yi = Yn_hard[(size_t)ri * (size_t)N + (size_t)s];
                    double yj = Yn_hard[(size_t)rj * (size_t)N + (size_t)s];
                    if (isfinite(yi) != isfinite(yj)) { match_ok = 0; break; }
                    if (isfinite(yi) && fabs(yi - yj) > NEAR_DUP_ABS_TOL + 1e-8 * 0.5 * (fabs(yi) + fabs(yj))) {
                        match_ok = 0; break;
                    }
                }
                if (!match_ok) continue;
                comp_id[jj] = cid;
                q_bfs[qt++] = jj;
            }
        }
        if (qt == 1) {
            int r0 = krows[q_bfs[0]];
            memcpy(&out_Y_u[(size_t)cid * (size_t)N], &Yn_hard[(size_t)r0 * (size_t)N], (size_t)N * sizeof(double));
            out_alp_u[cid] = alpha_ion[r0];
            if(per_ion) for(int j=0;j<N;j++) out_sig2_u[(size_t)cid*N+j]=sig2_cell[r0];
            else memcpy(&out_sig2_u[(size_t)cid * (size_t)N], &sig2_cell[(size_t)r0 * (size_t)N], (size_t)N * sizeof(double));
        } else {
            for (int s = 0; s < N; ++s) {
                int all_fin = 1;
                for (int m = 0; m < qt; ++m) {
                    double yv = Yn_hard[(size_t)krows[q_bfs[m]] * (size_t)N + (size_t)s];
                    if (!isfinite(yv)) { all_fin = 0; break; }
                    tmp_b[m] = yv;
                }
                out_Y_u[(size_t)cid * (size_t)N + (size_t)s] = all_fin ? pooled_mean(tmp_b, (size_t)qt) : NAN;

                size_t n_sv = 0;
                int all_pos = 1;
                for (int m = 0; m < qt; ++m) {
                    double sv = per_ion ? sig2_cell[krows[q_bfs[m]]] : sig2_cell[(size_t)krows[q_bfs[m]] * (size_t)N + (size_t)s];
                    if (isfinite(sv)) {
                        if (sv <= 1e-12) all_pos = 0;
                        else tmp_b[n_sv++] = 1.0 / sv;
                    }
                }
                if (n_sv > 0 && all_pos) {
                    double mean_inv = pooled_mean(tmp_b, n_sv);
                    out_sig2_u[(size_t)cid * (size_t)N + (size_t)s] = 1.0 / mean_inv;
                } else {
                    out_sig2_u[(size_t)cid * (size_t)N + (size_t)s] = 0.0;
                }
            }
            for (int m = 0; m < qt; ++m) tmp_b[m] = alpha_ion[krows[q_bfs[m]]];
            out_alp_u[cid] = pooled_mean(tmp_b, (size_t)qt);
        }
    }

    free(comp_id); free(q_bfs); free(tmp_b); free(kept_dyn);
    return Ku;
}

/* Region-owned workspace. No state survives a native call. */
typedef struct { double *data; size_t capacity; } ion_scratch;

static double *reserve_ions(ion_scratch *s, size_t count) {
    if(count>s->capacity){
        if(count>SIZE_MAX/sizeof(double)) return NULL;
        double *v=realloc(s->data,count*sizeof(double));
        if(!v) return NULL;
        s->data=v;
        s->capacity=count;
    }
    return s->data;
}

#include "iceman_ortho_score_v4.h"
#include "iceman_moments_v41.h"

static void eval_gh7_protein_moments_c(const ice_panel *panel,const ice_quad *rule,
    const double *Y_u,
    const double *alp_u,
    const double *sig2_u,
    int Ku,
    int N,
    const double *mu_g,
    const double *sd_g,
    const double *dpc_alpha,
    const double *dpc_beta,
    const double *dpc_pi0,
    double *out_num_g,
    double *out_den_g, const int *obs, double alt_sd, double *alt
) {
    double num_tot = 0.0, den_tot = 0.0, num_eb = 0., den_eb = 0.;
    /* The prior mean and width are shared over unobserved runs.
       Only include runs whose retained ions are all missing. */
    double moment[ICE_M]={0},weight[ICE_M]={0};
    int first=-1;
    for (int64_t run=0;run<(int64_t)N+ICE_M;run++){
        int node=run>=N, s=node?first:run;
        if(node && first<0) break;
        double S_gs = 0.;
        for(int u=0;u<Ku;u++) S_gs+=!isfinite(Y_u[(size_t)u*N+s]);
        if(!node && panel->basis && !obs[s] && S_gs==Ku &&
           (first<0 || (mu_g[first]==mu_g[s] && sd_g[first]==sd_g[s]))){
            first=s;
            for(int j=0;j<ICE_M;j++) moment[j]+=panel->basis[(size_t)s*ICE_R+j];
            continue;
        }
        if(run==N) ice_contract(ICE_M,panel->d,moment,weight);
        double factor=node?weight[run-N]:1;
        /* Global and local priors only differ on fully missing runs.
           Accumulate both in canonical order, replaying just those nodes. */
        int replay = alt && !obs[s] && sd_g[s] != alt_sd;
        for (int pass=0; pass<=replay; ++pass) {
        double E_S = 0.0, E_S2_0 = 0.0, C_pair = 0.0;
        double bs = dpc_beta[s], as = node?panel->x[run-N]:dpc_alpha[s], pi0 = dpc_pi0[s];
        double mu_s = mu_g[s], sd_s = pass ? alt_sd : sd_g[s];

        double sp[7]={0}, spq[7]={0}, sr[7]={0}, uq[7];
        for(int q=0;q<7;q++) uq[q]=mu_s+sd_s*GH7_Z_C[q];
        for(int u=0;u<Ku;u++){
            double al=isfinite(alp_u[u]) ? alp_u[u] : 0.;
            double s2=sig2_u[(size_t)u*N+s];
            double denom=sqrt(1.+bs*bs*(isfinite(s2)?fmax(s2,1e-4):1e-2));
            for(int q=0;q<7;q++){
                double zq=(as+bs*(al+uq[q]))/denom;
                double pdf, pm=pi0+(1.-pi0)*(rule?ice_survival(rule,zq,&pdf):norm_cdf_c(-zq));
                double pq=pm*fmax(1.-pm,0.);
                sp[q]+=pm;
                spq[q]+=pq;
                sr[q]+=sqrt(fmax(pq,0.));
            }
        }
        for(int q=0;q<7;q++){
            double sum_p=sp[q], sum_pq=spq[q], sum_rt=sr[q];
            double wt = GH7_WT_C[q];
            E_S += wt * sum_p;
            E_S2_0 += wt * (sum_p * sum_p + sum_pq);
            C_pair += wt * fmax(sum_rt * sum_rt - sum_pq, 0.0);
        }
        double V0 = fmax(E_S2_0 - E_S * E_S, 0.0);
        double dS = S_gs - E_S;
        if (!pass) {
            num_tot += factor*(dS * dS - V0);
            den_tot += factor*C_pair;
        }
        if (alt && pass==replay) {
            num_eb += factor*(dS * dS - V0);
            den_eb += factor*C_pair;
        }
        }
    }
    if (alt) {
        alt[0]=num_eb;
        alt[1]=den_eb;
    }
    *out_num_g = num_tot;
    *out_den_g = den_tot;
}

static int estimate_rho_miss_gh7_v7_c_impl(double *cache, int per_ion, const double *mult,
    const double *Yn_hard,
    const int *starts,
    const int *ends,
    const double *eta_obs,
    const int *obs_runs,
    const double *v_diag,
    const double *alpha_ion,
    const int *keep_ion,
    const double *sig2_cell,
    const double *dpc_alpha,
    const double *dpc_beta,
    const double *dpc_pi0,
    double tau0_med,
    int M,
    int G,
    int N,
    double *out_rho3            /* rho_raw, se_rho, rho_eff */
) {
    if (!Yn_hard || !starts || !ends || !eta_obs || !obs_runs || !v_diag || !alpha_ion ||
        !keep_ion || !sig2_cell || !dpc_alpha || !dpc_beta || !dpc_pi0 || !out_rho3 ||
        M <= 0 || G <= 0 || N < 2 || N > MAX_N_LIMIT || !(isfinite(tau0_med) && tau0_med >= 0.0)) return -1;
    int vrc = validate_disjoint_intervals_c(starts, ends, G, M);
    if (vrc != 0) return vrc;
    out_rho3[0] = 0.0; out_rho3[1] = 0.0; out_rho3[2] = 0.0;

    int *k_ret = (int *)calloc((size_t)G, sizeof(int));
    int *n_obs_g = (int *)calloc((size_t)G, sizeof(int));
    double *ave = (double *)malloc((size_t)G * sizeof(double));
    double *eta_sd = (double *)malloc((size_t)G * sizeof(double));
    unsigned char *cand = (unsigned char *)calloc((size_t)G, 1);
    double *num_arr = (double *)calloc((size_t)G, sizeof(double));
    double *den_arr = (double *)calloc((size_t)G, sizeof(double));
    double *sd_buf = (double *)malloc((size_t)G * sizeof(double));
    if (!k_ret || !n_obs_g || !ave || !eta_sd || !cand || !num_arr || !den_arr || !sd_buf) {
        free(k_ret); free(n_obs_g); free(ave); free(eta_sd); free(cand); free(num_arr); free(den_arr); free(sd_buf);
        return -2;
    }

    int alloc_err = 0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 64) reduction(|:alloc_err)
#endif
    for (int g = 0; g < G; ++g) {
        int s0 = starts[g], s1 = ends[g];
        int K = s1 - s0;
        int duplicates=0;
        for(int i=s0;i<s1;i++) {
            k_ret[g]+=keep_ion[i]>0;
            duplicates|=keep_ion[i]>1;
        }
        if (duplicates) {
            double *Yu = (double *)malloc((size_t)K * (size_t)N * sizeof(double));
            double *au = (double *)malloc((size_t)K * sizeof(double));
            double *su = (double *)malloc((size_t)K * (size_t)N * sizeof(double));
            if (!Yu || !au || !su) {
                free(Yu); free(au); free(su);
                alloc_err = 1;
                continue;
            }
            int Ku = extract_kept_unique_ions_g_c(per_ion,Yn_hard, alpha_ion, sig2_cell, keep_ion, s0, s1, N, Yu, au, su);
            if (Ku < 0) alloc_err = 1;
            else k_ret[g] = Ku;
            free(Yu); free(au); free(su);
        }
        int no = 0; double sm = 0.0;
        for (int s = 0; s < N; ++s) {
            if (obs_runs[(size_t)g * (size_t)N + (size_t)s]) {
                double ev = eta_obs[(size_t)g * (size_t)N + (size_t)s];
                if (isfinite(ev)) { sm += ev; no++; }
            }
        }
        n_obs_g[g] = no;
        if (no >= 1) {
            double mu = sm / (double)no, ss = 0.0;
            for (int s = 0; s < N; ++s) {
                if (obs_runs[(size_t)g * (size_t)N + (size_t)s]) {
                    double ev = eta_obs[(size_t)g * (size_t)N + (size_t)s];
                    if (isfinite(ev)) { double d = ev - mu; ss += d * d; }
                }
            }
            ave[g] = mu;
            eta_sd[g] = sqrt(ss / (double)no);
            if (cache && no>=2) cache[2u*g+1] = ss / (double)(no-1);
        } else {
            ave[g] = NAN;
            eta_sd[g] = NAN;
        }
    }
    if (alloc_err) {
        free(k_ret); free(n_obs_g); free(ave); free(eta_sd); free(cand); free(num_arr); free(den_arr); free(sd_buf);
        return -2;
    }

    int min_runs = (N < (N / 2) + 1) ? N : ((N / 2) + 1);
    int n_cand = 0;
    for (int g = 0; g < G; ++g) {
        if (k_ret[g] >= 2 && n_obs_g[g] >= min_runs && isfinite(ave[g]) && isfinite(eta_sd[g])) {
            cand[g] = 1;
            n_cand++;
        }
    }
    if (N <= 3 && n_cand < 30) {
        n_cand = 0;
        memset(cand, 0, (size_t)G);
        for (int g = 0; g < G; ++g) {
            if (k_ret[g] >= 2 && n_obs_g[g] >= 2 && isfinite(ave[g])) {
                cand[g] = 1;
                n_cand++;
            }
        }
    }
    if (n_cand < 15) {
        free(k_ret); free(n_obs_g); free(ave); free(eta_sd); free(cand); free(num_arr); free(den_arr); free(sd_buf);
        return 0;
    }

    int n_ok_sd = 0;
    for (int g = 0; g < G; ++g) if (cand[g] && isfinite(eta_sd[g])) sd_buf[n_ok_sd++] = eta_sd[g];
    if (n_ok_sd >= 40) {
        double med_sd = median_buf_size(sd_buf, (size_t)n_ok_sd);
        double thr = fmax(1.5 * med_sd, 0.25);
        int n_anc = 0;
        for (int g = 0; g < G; ++g) if (cand[g] && isfinite(eta_sd[g]) && eta_sd[g] <= thr) n_anc++;
        if (n_anc >= 25) {
            n_cand = 0;
            for (int g = 0; g < G; ++g) {
                if (cand[g] && isfinite(eta_sd[g]) && eta_sd[g] <= thr) n_cand++;
                else cand[g] = 0;
            }
        }
    }

    int tot_kept_ions = 0;
    for (int g = 0; g < G; ++g) if (cand[g]) tot_kept_ions += k_ret[g];
    if (tot_kept_ions < 30) {
        free(k_ret); free(n_obs_g); free(ave); free(eta_sd); free(cand); free(num_arr); free(den_arr); free(sd_buf);
        return 0;
    }

    double tau_u = fmax(tau0_med, 0.01);
    ice_panel panel={0};
    ice_quad table;
    int fast=cache && per_ion && N>128;
    if(fast){
        ice_normal_init(&table);
        ice_panel_init(&panel,N,dpc_alpha,dpc_beta,dpc_pi0,NULL);
    }
#ifdef _OPENMP
    #pragma omp parallel reduction(|:alloc_err)
#endif
    {
    ion_scratch scratch={0};
#ifdef _OPENMP
    #pragma omp for schedule(dynamic, 32)
#endif
    for (int g = 0; g < G; ++g) {
        if (!cand[g]) continue;
        int s0 = starts[g], s1 = ends[g];
        int K = s1 - s0;
        size_t cells=(size_t)K*N;
        if(cells>(SIZE_MAX/sizeof(double)-K-2u*(size_t)N)/2){ alloc_err=1; continue; }
        double *Yu=reserve_ions(&scratch,2*cells+K+2u*(size_t)N);
        if(!Yu){ alloc_err=1; continue; }
        double *su=Yu+cells, *au=su+cells, *mu_g=au+K, *sd_g=mu_g+N;
        int Ku = extract_kept_unique_ions_g_c(per_ion,Yn_hard, alpha_ion, sig2_cell, keep_ion, s0, s1, N, Yu, au, su);
        if (Ku < 0) { alloc_err = 1;  continue; }
        if (Ku >= 2) {
            double no_d = fmax((double)n_obs_g[g], 1.0);
            for (int s = 0; s < N; ++s) {
                size_t idx = (size_t)g * (size_t)N + (size_t)s;
                if (obs_runs[idx]) {
                    mu_g[s] = eta_obs[idx];
                    double vt = (isfinite(v_diag[idx]) && v_diag[idx] > 0.0) ? v_diag[idx]*(mult?mult[g]:1.) : 0.0;
                    double vu = (tau_u * vt) / fmax(tau_u + vt, 1e-8);
                    sd_g[s] = sqrt(fmax(vu, 1e-8));
                } else {
                    mu_g[s] = ave[g];
                    sd_g[s] = sqrt(fmax(tau_u * (1.0 + 1.0 / no_d), 1e-8));
                }
            }
            eval_gh7_protein_moments_c(&panel,fast?&table:NULL,Yu, au, su, Ku, N, mu_g, sd_g, dpc_alpha, dpc_beta, dpc_pi0,
                                       &num_arr[g], &den_arr[g], obs_runs+(size_t)g*N,
                                       cache ? sqrt(fmax(fmax(cache[2u*g+1],tau_u)*(1.+1./no_d),1e-8)) : 0.,
                                       cache ? cache+2u*g : NULL);

        }

    }
    free(scratch.data);
    }
    ice_panel_free(&panel);
    if (alloc_err) {
        free(k_ret); free(n_obs_g); free(ave); free(eta_sd); free(cand); free(num_arr); free(den_arr); free(sd_buf);
        return -2;
    }

    double sum_num = 0.0, tot_den = 0.0;
    for (int g = 0; g < G; ++g) {
        if (!cand[g]) continue;
        sum_num += num_arr[g];
        tot_den += den_arr[g];
    }
    if (isfinite(tot_den) && tot_den > 1.0) {
        double rho_raw = sum_num / tot_den;
        double ss_res = 0.0;
        for (int g = 0; g < G; ++g) {
            if (!cand[g]) continue;
            double rg = num_arr[g] - rho_raw * den_arr[g];
            ss_res += rg * rg;
        }
        double se_rho = sqrt(ss_res) / tot_den;
        if (isfinite(rho_raw) && isfinite(se_rho)) {
            out_rho3[0] = rho_raw;
            out_rho3[1] = se_rho;
            double thresh = fmax(0.08, 3.5 * se_rho);
            if (rho_raw > thresh) {
                double t_ramp = fmin((rho_raw - thresh) / 0.12, 1.0);
                double w_ramp = t_ramp * t_ramp * (3.0 - 2.0 * t_ramp);
                double rc_cl = fmin(fmax(rho_raw, 0.0), 0.95);
                double rho_tetra = sin(0.5 * 3.14159265358979323846 * rc_cl);
                out_rho3[2] = fmin(fmax(w_ramp * rho_tetra, 0.0), 0.95);
            }
        }
    }

    free(k_ret); free(n_obs_g); free(ave); free(eta_sd); free(cand); free(num_arr); free(den_arr); free(sd_buf);
    return 0;
}
int estimate_rho_miss_gh7_v7_c(
    const double *Yn_hard,
    const int *starts,
    const int *ends,
    const double *eta_obs,
    const int *obs_runs,
    const double *v_diag,
    const double *alpha_ion,
    const int *keep_ion,
    const double *sig2_cell,
    const double *dpc_alpha,
    const double *dpc_beta,
    const double *dpc_pi0,
    double tau0_med,
    int M,
    int G,
    int N,
    double *out_rho3            /* rho_raw, se_rho, rho_eff */
) {
    return estimate_rho_miss_gh7_v7_c_impl(NULL,0,NULL,Yn_hard,starts,ends,eta_obs,obs_runs,v_diag,alpha_ion,keep_ion,sig2_cell,dpc_alpha,dpc_beta,dpc_pi0,tau0_med,M,G,N,out_rho3);
}
int estimate_rho_miss_gh7_v7_c_ion(const double *mult,
    const double *Yn_hard,
    const int *starts,
    const int *ends,
    const double *eta_obs,
    const int *obs_runs,
    const double *v_diag,
    const double *alpha_ion,
    const int *keep_ion,
    const double *sig2_cell,
    const double *dpc_alpha,
    const double *dpc_beta,
    const double *dpc_pi0,
    double tau0_med,
    int M,
    int G,
    int N,
    double *out_rho3            /* rho_raw, se_rho, rho_eff */
) {
    return estimate_rho_miss_gh7_v7_c_impl(NULL,1,mult,Yn_hard,starts,ends,eta_obs,obs_runs,v_diag,alpha_ion,keep_ion,sig2_cell,dpc_alpha,dpc_beta,dpc_pi0,tau0_med,M,G,N,out_rho3);
}


static int estimate_per_prot_rho_eb_v7_c_impl(double *cache, int per_ion, const double *mult,
    const double *Yn_hard,
    const int *starts,
    const int *ends,
    const double *eta_obs,
    const int *obs_runs,
    const double *v_diag,
    const double *alpha_ion,
    const int *keep_ion,
    const double *sig2_cell,
    const double *dpc_alpha,
    const double *dpc_beta,
    const double *dpc_pi0,
    double tau0_med,
    double rho_global,
    double h_clin,
    double prior_c0,
    int M,
    int G,
    int N,
    double *out_rho_vec         /* G */
) {
    if (!Yn_hard || !starts || !ends || !eta_obs || !obs_runs || !v_diag || !alpha_ion ||
        !keep_ion || !sig2_cell || !dpc_alpha || !dpc_beta || !dpc_pi0 || !out_rho_vec ||
        M <= 0 || G <= 0 || N < 2 || N > MAX_N_LIMIT ||
        !(isfinite(tau0_med) && tau0_med >= 0.0) ||
        !(isfinite(rho_global) && rho_global >= 0.0 && rho_global <= 0.95) ||
        !isfinite(h_clin) || !(isfinite(prior_c0) && prior_c0 > 0.0)) return -1;
    int vrc = validate_disjoint_intervals_c(starts, ends, G, M);
    if (vrc != 0) return vrc;

    for (int g = 0; g < G; ++g) out_rho_vec[g] = rho_global;
    if (h_clin <= 0.0) return 0;

    double tau_u = fmax(tau0_med, 0.01);
    int alloc_err = 0;
    ice_panel panel={0};
    ice_quad table;
    int fast=cache && per_ion && N>128;
    if(fast){
        ice_normal_init(&table);
        ice_panel_init(&panel,N,dpc_alpha,dpc_beta,dpc_pi0,NULL);
    }
#ifdef _OPENMP
    #pragma omp parallel reduction(|:alloc_err)
#endif
    {
    ion_scratch scratch={0};
#ifdef _OPENMP
    #pragma omp for schedule(dynamic, 32)
#endif
    for (int g = 0; g < G; ++g) {
        int s0 = starts[g], s1 = ends[g];
        int K = s1 - s0;
        if (K < 2) continue;
        double num_g = 0.0, den_g = 0.0;
        if (cache && isfinite(cache[2u*g])) {
            num_g=cache[2u*g];
            den_g=cache[2u*g+1];
        } else {
        int no = 0; double sm = 0.0;
        for (int s = 0; s < N; ++s) {
            size_t idx = (size_t)g * (size_t)N + (size_t)s;
            if (obs_runs[idx] && isfinite(eta_obs[idx])) { sm += eta_obs[idx]; no++; }
        }
        if (no < 1) continue;
        double ave_g = sm / (double)no;
        double s2_tot = NAN;
        if (no >= 2) {
            double ss = 0.0;
            for (int s = 0; s < N; ++s) {
                size_t idx = (size_t)g * (size_t)N + (size_t)s;
                if (obs_runs[idx] && isfinite(eta_obs[idx])) { double d = eta_obs[idx] - ave_g; ss += d * d; }
            }
            s2_tot = ss / (double)(no - 1);
        }

        size_t cells=(size_t)K*N;
        if(cells>(SIZE_MAX/sizeof(double)-K-2u*(size_t)N)/2){ alloc_err=1; continue; }
        double *Yu=reserve_ions(&scratch,2*cells+K+2u*(size_t)N);
        if(!Yu){ alloc_err=1; continue; }
        double *su=Yu+cells, *au=su+cells, *mu_g=au+K, *sd_g=mu_g+N;
        int Ku = extract_kept_unique_ions_g_c(per_ion,Yn_hard, alpha_ion, sig2_cell, keep_ion, s0, s1, N, Yu, au, su);
        if (Ku < 0) { alloc_err = 1;  continue; }
        if (Ku < 2) {  continue; }

        double tau_disp = (isfinite(s2_tot) && no >= 2) ? fmax(s2_tot, tau_u) : tau_u;
        double no_d = (double)no;
        for (int s = 0; s < N; ++s) {
            size_t idx = (size_t)g * (size_t)N + (size_t)s;
            if (obs_runs[idx]) {
                mu_g[s] = eta_obs[idx];
                double vt = (isfinite(v_diag[idx]) && v_diag[idx] > 0.0) ? v_diag[idx]*(mult?mult[g]:1.) : 0.0;
                double vu = (tau_u * vt) / fmax(tau_u + vt, 1e-8);
                sd_g[s] = sqrt(fmax(vu, 1e-8));
            } else {
                mu_g[s] = ave_g;
                sd_g[s] = sqrt(fmax(tau_disp * (1.0 + 1.0 / no_d), 1e-8));
            }
        }
        eval_gh7_protein_moments_c(&panel,fast?&table:NULL,Yu, au, su, Ku, N, mu_g, sd_g, dpc_alpha, dpc_beta, dpc_pi0, &num_g, &den_g, obs_runs+(size_t)g*N, 0., NULL);
        }



        double rho_tilde = (prior_c0 * rho_global + fmax(num_g, 0.0)) / fmax(prior_c0 + den_g, 1e-8);
        double t_p = fmin(fmax((rho_tilde - 0.22) / 0.22, 0.0), 1.0);
        double w_p = t_p * t_p * (3.0 - 2.0 * t_p);
        double rho_tetra = sin(0.5 * 3.14159265358979323846 * fmin(fmax(rho_tilde, 0.0), 0.95));
        double rho_cand = fmin(fmax(h_clin * w_p * rho_tetra, 0.0), 0.95);
        out_rho_vec[g] = fmax(rho_global, rho_cand);
    }
    free(scratch.data);
    }
    ice_panel_free(&panel);
    return alloc_err ? -2 : 0;
}
int estimate_per_prot_rho_eb_v7_c(
    const double *Yn_hard,
    const int *starts,
    const int *ends,
    const double *eta_obs,
    const int *obs_runs,
    const double *v_diag,
    const double *alpha_ion,
    const int *keep_ion,
    const double *sig2_cell,
    const double *dpc_alpha,
    const double *dpc_beta,
    const double *dpc_pi0,
    double tau0_med,
    double rho_global,
    double h_clin,
    double prior_c0,
    int M,
    int G,
    int N,
    double *out_rho_vec         /* G */
) {
    return estimate_per_prot_rho_eb_v7_c_impl(NULL,0,NULL,Yn_hard,starts,ends,eta_obs,obs_runs,v_diag,alpha_ion,keep_ion,sig2_cell,dpc_alpha,dpc_beta,dpc_pi0,tau0_med,rho_global,h_clin,prior_c0,M,G,N,out_rho_vec);
}
int estimate_per_prot_rho_eb_v7_c_ion(const double *mult,
    const double *Yn_hard,
    const int *starts,
    const int *ends,
    const double *eta_obs,
    const int *obs_runs,
    const double *v_diag,
    const double *alpha_ion,
    const int *keep_ion,
    const double *sig2_cell,
    const double *dpc_alpha,
    const double *dpc_beta,
    const double *dpc_pi0,
    double tau0_med,
    double rho_global,
    double h_clin,
    double prior_c0,
    int M,
    int G,
    int N,
    double *out_rho_vec         /* G */
) {
    return estimate_per_prot_rho_eb_v7_c_impl(NULL,1,mult,Yn_hard,starts,ends,eta_obs,obs_runs,v_diag,alpha_ion,keep_ion,sig2_cell,dpc_alpha,dpc_beta,dpc_pi0,tau0_med,rho_global,h_clin,prior_c0,M,G,N,out_rho_vec);
}


/* Private combined entry point. An excluded anchor still gets the
   regular local fit, marked by a missing first moment in the cache. */
int ice_rho_joint(const double *mult, const double *y, const int *st, const int *en,
    const double *eta, const int *obs, const double *vd, const double *alpha,
    const int *keep, const double *s2, const double *a, const double *b,
    const double *pi, double tau, int m, int g, int n, double *global,
    double clinical, double prior, double *local) {
    if (g<1 || (size_t)g>SIZE_MAX/sizeof(double)/2) return -1;
    double *cache=malloc(2u*(size_t)g*sizeof(double));
    if (!cache) return -2;
    for (int i=0;i<g;++i) cache[2u*i]=cache[2u*i+1]=NAN;
    int rc=estimate_rho_miss_gh7_v7_c_impl(cache,1,mult,y,st,en,eta,obs,vd,alpha,
        keep,s2,a,b,pi,tau,m,g,n,global);
    if (!rc) rc=estimate_per_prot_rho_eb_v7_c_impl(cache,1,mult,y,st,en,eta,obs,vd,
        alpha,keep,s2,a,b,pi,tau,global[2],clinical,prior,m,g,n,local);
    free(cache);
    return rc;
}

/* Pure-C99 Benjamini-Hochberg, Water-Filling Box-Simplex, MC-BKY, & 5-Fold OOF d-CovBH */
typedef struct {
    double p;
    int idx;
} p_idx_t;

static int cmp_p_idx(const void *a, const void *b) {
    const p_idx_t *pa = (const p_idx_t *)a;
    const p_idx_t *pb = (const p_idx_t *)b;
    if (pa->p != pb->p) return (pa->p > pb->p) - (pa->p < pb->p);
    return (pa->idx > pb->idx) - (pa->idx < pb->idx);
}

int bh_adjust_v7_c(const double *pvals, int n, double *out_q) {
    if (!pvals || !out_q || n < 0) return -1;
    if (n == 0) return 0;

    p_idx_t *arr = (p_idx_t *)malloc((size_t)n * sizeof(p_idx_t));
    if (!arr) return -2;
    int m = 0;
    for (int i = 0; i < n; ++i) {
        out_q[i] = NAN;
        if (isfinite(pvals[i])) {
            double pv = pvals[i];
            if (pv < 0.0) pv = 0.0;
            if (pv > 1.0) pv = 1.0;
            arr[m].p = pv;
            arr[m].idx = i;
            m++;
        }
    }
    if (m == 0) { free(arr); return 0; }

    qsort(arr, (size_t)m, sizeof(p_idx_t), cmp_p_idx);
    double run_min = 1.0;
    for (int r = m - 1; r >= 0; --r) {
        double adj = arr[r].p * (double)m / (double)(r + 1);
        if (adj < run_min) run_min = adj;
        double qv = (run_min < 0.0) ? 0.0 : ((run_min > 1.0) ? 1.0 : run_min);
        out_q[arr[r].idx] = qv;
    }
    free(arr);
    return 0;
}

int project_box_simplex_mean1_v7_c(const double *raw_w, int n, double lo, double hi, double *out_w) {
    if (!raw_w || !out_w || n < 0 || !(lo > 0.0 && lo <= 1.0 && hi >= 1.0 && hi >= lo)) return -1;
    if (n == 0) return 0;

    int any_pos = 0;
    double max_v = 1e-15, min_v = 1e300;
    for (int i = 0; i < n; ++i) {
        if (isfinite(raw_w[i]) && raw_w[i] > 0.0) any_pos = 1;
        double vp = (isfinite(raw_w[i]) && raw_w[i] > 1e-15) ? raw_w[i] : 1e-15;
        if (vp > max_v) max_v = vp;
        if (vp < min_v) min_v = vp;
    }
    if (!any_pos) {
        for (int i = 0; i < n; ++i) out_w[i] = 1.0;
        return 0;
    }
    if (min_v < 1e-15) min_v = 1e-15;

    double c_lo = lo / max_v;
    double c_hi = hi / min_v;
    for (int it = 0; it < 80; ++it) {
        double cm = 0.5 * (c_lo + c_hi);
        if (cm <= c_lo || cm >= c_hi) break;
        double sm = 0.0;
        for (int i = 0; i < n; ++i) {
            double vp = (isfinite(raw_w[i]) && raw_w[i] > 1e-15) ? raw_w[i] : 1e-15;
            double v = cm * vp;
            if (v < lo) v = lo;
            if (v > hi) v = hi;
            sm += v;
        }
        if ((sm / (double)n) < 1.0) c_lo = cm;
        else c_hi = cm;
    }
    double cf = 0.5 * (c_lo + c_hi);
    for (int i = 0; i < n; ++i) {
        double vp = (isfinite(raw_w[i]) && raw_w[i] > 1e-15) ? raw_w[i] : 1e-15;
        double v = cf * vp;
        if (v < lo) v = lo;
        if (v > hi) v = hi;
        out_w[i] = v;
    }
    return 0;
}

int mc_stopped_bky_v7_c(
    const double *p_w,
    const int *k_eff,
    int G,
    double alpha,
    int min_k_adapt,
    double eta_damp,
    double *out_q_stage1,       /* G */
    double *out_q_mcbky,        /* G */
    int *out_active,
    int *out_r1,
    double *out_gamma,
    int *out_n_elig
) {
    if (!p_w || !k_eff || !out_q_stage1 || !out_q_mcbky || !out_active ||
        !out_r1 || !out_gamma || !out_n_elig || G <= 0) return -1;

    int rc = bh_adjust_v7_c(p_w, G, out_q_stage1);
    if (rc != 0) return rc;

    int m = 0, r1 = 0, n_elig = 0;
    double a1 = alpha / (1.0 + alpha);
    for (int g = 0; g < G; ++g) {
        if (isfinite(p_w[g])) {
            m++;
            if (out_q_stage1[g] <= a1) r1++;
            if (k_eff[g] >= min_k_adapt) n_elig++;
        }
    }
    *out_r1 = r1;
    *out_n_elig = n_elig;

    if (m == 0) {
        for (int g = 0; g < G; ++g) out_q_mcbky[g] = NAN;
        *out_active = 0;
        *out_gamma = 1.0;
        return 0;
    }
    if (r1 == 0 || eta_damp <= 0.0) {
        for (int g = 0; g < G; ++g) {
            out_q_mcbky[g] = isfinite(p_w[g]) ? fmin(1.0, out_q_stage1[g] * (1.0 + alpha)) : NAN;
        }
        *out_active = 0;
        *out_gamma = 1.0;
        return 0;
    }
    if (r1 >= m) {
        for (int g = 0; g < G; ++g) {
            out_q_mcbky[g] = (isfinite(p_w[g]) && k_eff[g] >= min_k_adapt) ? 0.0 : out_q_stage1[g];
        }
        *out_active = 1;
        *out_gamma = 0.50;
        return 0;
    }

    double gamma_bky = fmin(1.0, fmax(0.50, (1.0 + alpha) * (1.0 - eta_damp * ((double)r1 / (double)m))));
    if (gamma_bky >= 1.0) {
        memcpy(out_q_mcbky, out_q_stage1, (size_t)G * sizeof(double));
        *out_active = 0;
        *out_gamma = 1.0;
        return 0;
    }

    double *p_s2 = (double *)malloc((size_t)G * sizeof(double));
    double *q2 = (double *)malloc((size_t)G * sizeof(double));
    if (!p_s2 || !q2) { free(p_s2); free(q2); return -2; }
    for (int g = 0; g < G; ++g) {
        p_s2[g] = (isfinite(p_w[g]) && k_eff[g] >= min_k_adapt) ? (p_w[g] * gamma_bky) : p_w[g];
    }
    rc = bh_adjust_v7_c(p_s2, G, q2);
    if (rc == 0) {
        for (int g = 0; g < G; ++g) {
            out_q_mcbky[g] = (k_eff[g] >= min_k_adapt) ? q2[g] : out_q_stage1[g];
        }
    }
    free(p_s2); free(q2);
    *out_active = 1;
    *out_gamma = gamma_bky;
    return rc;
}

static void fit_l2_logistic_newton_c(
    const double *Z_tr,         /* n_tr x P */
    const double *yt,           /* n_tr */
    int n_tr,
    int P,                      /* <= 16 */
    double *out_w
) {
    double w[16];
    memset(w, 0, sizeof(w));

    for (int it = 0; it < 60; ++it) {
        double g[16], H[16 * 16];
        memset(g, 0, sizeof(g));
        memset(H, 0, sizeof(H));
        double loss = 0.0;
        for (int j = 1; j < P; ++j) {
            loss += 7.5 * w[j] * w[j];
            g[j] = 15.0 * w[j];
            H[(size_t)j * P + j] = 15.0;
        }
        for (int i = 0; i < n_tr; ++i) {
            const double *zi = &Z_tr[(size_t)i * (size_t)P];
            double eta = 0.0;
            for (int j = 0; j < P; ++j) eta += zi[j] * w[j];
            if (eta < -20.0) eta = -20.0;
            if (eta > 20.0) eta = 20.0;
            double pr = expit_c(eta);
            double pr_c1 = (pr > 1e-12) ? pr : 1e-12;
            double pr_c0 = (1.0 - pr > 1e-12) ? (1.0 - pr) : 1e-12;
            loss -= (yt[i] * log(pr_c1) + (1.0 - yt[i]) * log(pr_c0));
            double diff = pr - yt[i];
            double wt = pr * (1.0 - pr);
            if (wt < 1e-12) wt = 1e-12;
            for (int j = 0; j < P; ++j) {
                g[j] += zi[j] * diff;
                double wzj = wt * zi[j];
                for (int k = j; k < P; ++k) H[(size_t)j * P + k] += wzj * zi[k];
            }
        }
        double max_g = 0.0;
        for (int j = 0; j < P; ++j) {
            if (fabs(g[j]) > max_g) max_g = fabs(g[j]);
            for (int k = j + 1; k < P; ++k) H[(size_t)k * P + j] = H[(size_t)j * P + k];
        }
        if (max_g < 1e-13) break;

        for (int j = 0; j < P; ++j) H[(size_t)j * P + j] += 1e-12;
        double step[16], ng[16];
        for (int j = 0; j < P; ++j) ng[j] = -g[j];
        if (solve_general_dense_c(P, H, ng, step) != 0) break;

        double gdot = 0.0;
        for (int j = 0; j < P; ++j) gdot += g[j] * step[j];
        if (!(gdot < 0.0)) {
            for (int j = 0; j < P; ++j) step[j] = -g[j];
            gdot = 0.0;
            for (int j = 0; j < P; ++j) gdot -= g[j] * g[j];
        }

        double als = 1.0;
        int ok_ls = 0;
        for (int ls = 0; ls < 20; ++ls) {
            double wt_try[16];
            for (int j = 0; j < P; ++j) wt_try[j] = w[j] + als * step[j];
            double l_try = 0.0;
            for (int j = 1; j < P; ++j) l_try += 7.5 * wt_try[j] * wt_try[j];
            for (int i = 0; i < n_tr; ++i) {
                const double *zi = &Z_tr[(size_t)i * (size_t)P];
                double eta = 0.0;
                for (int j = 0; j < P; ++j) eta += zi[j] * wt_try[j];
                if (eta < -20.0) eta = -20.0;
                if (eta > 20.0) eta = 20.0;
                double pr = expit_c(eta);
                double pr_c1 = (pr > 1e-12) ? pr : 1e-12;
                double pr_c0 = (1.0 - pr > 1e-12) ? (1.0 - pr) : 1e-12;
                l_try -= (yt[i] * log(pr_c1) + (1.0 - yt[i]) * log(pr_c0));
            }
            if (isfinite(l_try) && l_try <= loss + 1e-4 * als * gdot) {
                memcpy(w, wt_try, (size_t)P * sizeof(double));
                ok_ls = 1;
                break;
            }
            als *= 0.5;
        }
        if (!ok_ls) break;
    }
    memcpy(out_w, w, (size_t)P * sizeof(double));
}

static uint64_t splitmix64_next_c(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

int dcov_bh_mcbky_v7_c(
    const double *t_stat,       /* G */
    const double *df_eff,       /* G */
    const double *covariates,   /* G x D_cov */
    const int *k_eff,           /* G */
    const int *folds_in,        /* m_ok or NULL (when NULL, deterministic SplitMix64 seed) */
    int G,
    int D_cov,
    double alpha,
    double w_lo,
    double w_hi,
    int dir_min_sym_calls,
    int cov_min_sym_calls,
    uint64_t seed,
    int use_mcbky,
    int mcbky_min_k,
    double mcbky_eta_damp,
    double *out_p_dcov,         /* G */
    double *out_q_stage1,       /* G */
    double *out_q_dcov,         /* G */
    int *out_dir_active,
    int *out_mcbky_active,
    int *out_mcbky_r1,
    double *out_mcbky_gamma,
    int *out_mcbky_n_elig
) {
    if (!t_stat || !df_eff || !covariates || !k_eff || !out_p_dcov || !out_q_stage1 || !out_q_dcov ||
        !out_dir_active || !out_mcbky_active || !out_mcbky_r1 || !out_mcbky_gamma || !out_mcbky_n_elig ||
        G <= 0 || D_cov < 1 || D_cov > 15 ||
        !(isfinite(alpha) && alpha > 0.0 && alpha < 1.0) ||
        !(isfinite(w_lo) && isfinite(w_hi) && w_lo > 0.0 && w_lo <= 1.0 && w_hi >= 1.0 && w_hi >= w_lo) ||
        !isfinite(mcbky_eta_damp)) return -1;

    size_t GD_chk = 0u;
    if (checked_mul_size((size_t)G, (size_t)D_cov, &GD_chk) != 0) return -1;

    int *idx_ok = (int *)malloc((size_t)G * sizeof(int));
    if (!idx_ok) return -2;
    int m = 0;
    for (int g = 0; g < G; ++g) {
        if (isfinite(t_stat[g]) && isfinite(df_eff[g]) && df_eff[g] > 0.0) {
            idx_ok[m++] = g;
        }
    }

    if (m >= 50 && folds_in != NULL) {
        for (int i = 0; i < m; ++i) {
            if (folds_in[i] < 0 || folds_in[i] >= 5) {
                free(idx_ok);
                return -1;
            }
        }
    }

    if (m < 50) {
        double *p_tmp = (double *)malloc((size_t)G * sizeof(double));
        if (!p_tmp) { free(idx_ok); return -2; }
        for (int g = 0; g < G; ++g) p_tmp[g] = NAN;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(m >= 256)
#endif
        for (int i = 0; i < m; ++i) {
            int g = idx_ok[i];
            p_tmp[g] = t_sf_two_sided_c(t_stat[g], df_eff[g]);
        }
        free(idx_ok);
        int rc_sm;
        if (use_mcbky) {
            rc_sm = mc_stopped_bky_v7_c(p_tmp, k_eff, G, alpha, mcbky_min_k, mcbky_eta_damp,
                                        out_q_stage1, out_q_dcov, out_mcbky_active,
                                        out_mcbky_r1, out_mcbky_gamma, out_mcbky_n_elig);
        } else {
            rc_sm = bh_adjust_v7_c(p_tmp, G, out_q_stage1);
            if (rc_sm == 0) {
                memcpy(out_q_dcov, out_q_stage1, (size_t)G * sizeof(double));
                int r1 = 0;
                for (int g = 0; g < G; ++g) if (isfinite(out_q_stage1[g]) && out_q_stage1[g] <= alpha) r1++;
                *out_mcbky_active = 0; *out_mcbky_r1 = r1; *out_mcbky_gamma = 1.0; *out_mcbky_n_elig = 0;
            }
        }
        if (rc_sm == 0) {
            *out_dir_active = 0;
            memcpy(out_p_dcov, p_tmp, (size_t)G * sizeof(double));
        }
        free(p_tmp);
        return rc_sm;
    }

    double *t_ok = (double *)malloc((size_t)m * sizeof(double));
    double *p_plus = (double *)malloc((size_t)m * sizeof(double));
    double *p_minus = (double *)malloc((size_t)m * sizeof(double));
    double *p_sym_ok = (double *)malloc((size_t)m * sizeof(double));
    double *X_ok = (double *)malloc((size_t)m * (size_t)D_cov * sizeof(double));
    int *folds = (int *)malloc((size_t)m * sizeof(int));
    double *p_w_dir_ok = (double *)malloc((size_t)m * sizeof(double));
    unsigned char *assigned_ok = (unsigned char *)calloc((size_t)m, 1);
    if (!t_ok || !p_plus || !p_minus || !p_sym_ok || !X_ok || !folds || !p_w_dir_ok || !assigned_ok) {
        free(idx_ok); free(t_ok); free(p_plus); free(p_minus); free(p_sym_ok);
        free(X_ok); free(folds); free(p_w_dir_ok); free(assigned_ok);
        return -2;
    }
    for (int i = 0; i < m; ++i) p_w_dir_ok[i] = 1.0;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(m >= 256)
#endif
    for (int i = 0; i < m; ++i) {
        int g = idx_ok[i];
        double tv = t_stat[g], dv = df_eff[g];
        t_ok[i] = tv;
        double p2 = t_sf_two_sided_c(tv, dv);
        p_sym_ok[i] = (p2 < 1.0) ? p2 : 1.0;
        if (tv > 0.0) {
            p_plus[i] = 0.5 * p2;
            p_minus[i] = 1.0 - 0.5 * p2;
        } else if (tv < 0.0) {
            p_plus[i] = 1.0 - 0.5 * p2;
            p_minus[i] = 0.5 * p2;
        } else {
            p_plus[i] = 0.5;
            p_minus[i] = 0.5;
        }
        for (int j = 0; j < D_cov; ++j) {
            X_ok[(size_t)i * (size_t)D_cov + (size_t)j] = covariates[(size_t)g * (size_t)D_cov + (size_t)j];
        }
    }

    /* Impute any non-finite covariate entries by column median */
    double *col_buf = (double *)malloc((size_t)m * sizeof(double));
    if (!col_buf) {
        free(idx_ok); free(t_ok); free(p_plus); free(p_minus); free(p_sym_ok);
        free(X_ok); free(folds); free(p_w_dir_ok); free(assigned_ok);
        return -2;
    }
    for (int j = 0; j < D_cov; ++j) {
        int n_bad = 0, n_good = 0;
        for (int i = 0; i < m; ++i) {
            double v = X_ok[(size_t)i * (size_t)D_cov + (size_t)j];
            if (isfinite(v)) col_buf[n_good++] = v;
            else n_bad++;
        }
        if (n_bad > 0) {
            double med = (n_good > 0) ? median_buf_size(col_buf, (size_t)n_good) : 0.0;
            for (int i = 0; i < m; ++i) {
                if (!isfinite(X_ok[(size_t)i * (size_t)D_cov + (size_t)j])) {
                    X_ok[(size_t)i * (size_t)D_cov + (size_t)j] = med;
                }
            }
        }
    }
    free(col_buf);

    if (folds_in != NULL) {
        for (int i = 0; i < m; ++i) folds[i] = folds_in[i];
    } else {
        int *perm = (int *)malloc((size_t)m * sizeof(int));
        if (!perm) {
            free(idx_ok); free(t_ok); free(p_plus); free(p_minus); free(p_sym_ok);
            free(X_ok); free(folds); free(p_w_dir_ok); free(assigned_ok);
            return -2;
        }
        for (int i = 0; i < m; ++i) perm[i] = i;
        uint64_t st = seed ^ 0x6a09e667f3bcc908ULL;
        for (int i = m - 1; i > 0; --i) {
            uint64_t r = splitmix64_next_c(&st) % (uint64_t)(i + 1);
            int tmp = perm[i]; perm[i] = perm[(int)r]; perm[(int)r] = tmp;
        }
        for (int k = 0; k < 5; ++k) {
            for (int pos = k; pos < m; pos += 5) folds[perm[pos]] = k;
        }
        free(perm);
    }

    int fold_dir[5] = {0, 0, 0, 0, 0};
    int alloc_err = 0;
    const int P_lr = D_cov + 1;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) reduction(|:alloc_err)
#endif
    for (int k = 0; k < 5; ++k) {
        int n_tr = 0, n_te = 0;
        for (int i = 0; i < m; ++i) {
            if (folds[i] == k) n_te++;
            else n_tr++;
        }
        if (n_te == 0) continue;

        double *p_tr = (double *)malloc((size_t)(n_tr > 0 ? n_tr : 1) * sizeof(double));
        double *q_tr = (double *)malloc((size_t)(n_tr > 0 ? n_tr : 1) * sizeof(double));
        int *tr_idx = (int *)malloc((size_t)(n_tr > 0 ? n_tr : 1) * sizeof(int));
        int *te_idx = (int *)malloc((size_t)n_te * sizeof(int));
        double *w_te = (double *)malloc((size_t)n_te * sizeof(double));
        double *raw_w = (double *)malloc((size_t)n_te * sizeof(double));
        if (!p_tr || !q_tr || !tr_idx || !te_idx || !w_te || !raw_w) {
            free(p_tr); free(q_tr); free(tr_idx); free(te_idx); free(w_te); free(raw_w);
            alloc_err = 1;
            continue;
        }

        int ctr = 0, cte = 0;
        for (int i = 0; i < m; ++i) {
            if (folds[i] == k) te_idx[cte++] = i;
            else { tr_idx[ctr] = i; p_tr[ctr] = p_sym_ok[i]; ctr++; }
        }
        if (bh_adjust_v7_c(p_tr, n_tr, q_tr) != 0) {
            free(p_tr); free(q_tr); free(tr_idx); free(te_idx); free(w_te); free(raw_w);
            alloc_err = 1;
            continue;
        }

        int n_sym_tr = 0;
        double n_pos = 0.0, n_neg = 0.0;
        for (int a = 0; a < n_tr; ++a) {
            if (q_tr[a] <= alpha) {
                n_sym_tr++;
                double tv = t_ok[tr_idx[a]];
                if (tv > 0.0) n_pos += 1.0;
                else if (tv < 0.0) n_neg += 1.0;
            }
        }

        double rho_pos = 0.50, rho_neg = 0.50;
        if (n_sym_tr >= dir_min_sym_calls) {
            fold_dir[k] = 1;
            double denom_dir = n_pos + n_neg + 10.0;
            rho_pos = fmin(fmax((n_pos + 5.0) / denom_dir, 0.12), 0.88);
            rho_neg = fmin(fmax((n_neg + 5.0) / denom_dir, 0.12), 0.88);
        }

        for (int a = 0; a < n_te; ++a) w_te[a] = 1.0;

        if (n_sym_tr >= cov_min_sym_calls && n_tr > 0) {
            double p_star = fmax(alpha * (double)(n_sym_tr > 1 ? n_sym_tr : 1) / (double)n_tr, 1e-4);
            double p_hi_b = fmin(4.0 * p_star, 0.05);
            double p_lo_b = 0.10 * p_star;

            double *y_bnd = (double *)malloc((size_t)n_tr * sizeof(double));
            double *y_sig = (double *)malloc((size_t)n_tr * sizeof(double));
            double *Z_tr = (double *)malloc((size_t)n_tr * (size_t)P_lr * sizeof(double));
            if (!y_bnd || !y_sig || !Z_tr) {
                free(y_bnd); free(y_sig); free(Z_tr);
                alloc_err = 1;
            } else {
                int nb_pos = 0;
                for (int a = 0; a < n_tr; ++a) {
                    int ib = (p_tr[a] >= p_lo_b && p_tr[a] <= p_hi_b) ? 1 : 0;
                    y_bnd[a] = (double)ib;
                    nb_pos += ib;
                    y_sig[a] = (q_tr[a] <= 0.10) ? 1.0 : 0.0;
                }
                if (nb_pos >= 15 && (n_tr - nb_pos) >= 15) {
                    double mu_x[16], sd_x[16];
                    for (int j = 0; j < D_cov; ++j) {
                        double sm = 0.0;
                        for (int a = 0; a < n_tr; ++a) sm += X_ok[(size_t)tr_idx[a] * (size_t)D_cov + (size_t)j];
                        mu_x[j] = sm / (double)n_tr;
                        double ss = 0.0;
                        for (int a = 0; a < n_tr; ++a) {
                            double d = X_ok[(size_t)tr_idx[a] * (size_t)D_cov + (size_t)j] - mu_x[j];
                            ss += d * d;
                        }
                        sd_x[j] = fmax(sqrt(ss / (double)n_tr), 1e-6);
                    }
                    for (int a = 0; a < n_tr; ++a) {
                        int ii = tr_idx[a];
                        Z_tr[(size_t)a * (size_t)P_lr + 0] = 1.0;
                        for (int j = 0; j < D_cov; ++j) {
                            Z_tr[(size_t)a * (size_t)P_lr + (size_t)(j + 1)] =
                                (X_ok[(size_t)ii * (size_t)D_cov + (size_t)j] - mu_x[j]) / sd_x[j];
                        }
                    }
                    double w_bnd[16], w_sig[16];
                    fit_l2_logistic_newton_c(Z_tr, y_bnd, n_tr, P_lr, w_bnd);
                    fit_l2_logistic_newton_c(Z_tr, y_sig, n_tr, P_lr, w_sig);

                    double null_rate = p_hi_b - p_lo_b;
                    for (int a = 0; a < n_te; ++a) {
                        int ii = te_idx[a];
                        double eb = w_bnd[0], es = w_sig[0];
                        for (int j = 0; j < D_cov; ++j) {
                            double zj = (X_ok[(size_t)ii * (size_t)D_cov + (size_t)j] - mu_x[j]) / sd_x[j];
                            eb += zj * w_bnd[j + 1];
                            es += zj * w_sig[j + 1];
                        }
                        if (eb < -10.0) eb = -10.0;
                        if (eb > 10.0) eb = 10.0;
                        if (es < -10.0) es = -10.0;
                        if (es > 10.0) es = 10.0;
                        double p_bnd = expit_c(eb);
                        double p_sig = expit_c(es);
                        double exc = fmax(p_bnd - null_rate * (1.0 - p_sig), 0.005);
                        raw_w[a] = pow(exc, 0.55) * pow(fmax(p_sig, 0.05), 0.25);
                    }
                    if (project_box_simplex_mean1_v7_c(raw_w, n_te, w_lo, w_hi, w_te) != 0) {
                        alloc_err = 1;
                    }
                }
                free(y_bnd); free(y_sig); free(Z_tr);
            }
        }

        for (int a = 0; a < n_te; ++a) {
            int ii = te_idx[a];
            double tv = t_ok[ii];
            double pd = (tv > 0.0) ? (p_plus[ii] / rho_pos) : ((tv < 0.0) ? (p_minus[ii] / rho_neg) : 1.0);
            if (pd < 0.0) pd = 0.0;
            if (pd > 1.0) pd = 1.0;
            double pw = pd / w_te[a];
            if (pw < 0.0) pw = 0.0;
            if (pw > 1.0) pw = 1.0;
            p_w_dir_ok[ii] = pw;
            assigned_ok[ii] = 1;
        }

        free(p_tr); free(q_tr); free(tr_idx); free(te_idx); free(w_te); free(raw_w);
    }

    int all_assigned = 1;
    for (int i = 0; i < m; ++i) if (!assigned_ok[i]) all_assigned = 0;
    free(assigned_ok);

    if (alloc_err || !all_assigned) {
        free(idx_ok); free(t_ok); free(p_plus); free(p_minus); free(p_sym_ok); free(X_ok); free(folds); free(p_w_dir_ok);
        return alloc_err ? -2 : -1;
    }

    double *p_dc_tmp = (double *)malloc((size_t)G * sizeof(double));
    if (!p_dc_tmp) {
        free(idx_ok); free(t_ok); free(p_plus); free(p_minus); free(p_sym_ok); free(X_ok); free(folds); free(p_w_dir_ok);
        return -2;
    }
    for (int g = 0; g < G; ++g) p_dc_tmp[g] = NAN;
    for (int i = 0; i < m; ++i) p_dc_tmp[idx_ok[i]] = p_w_dir_ok[i];

    free(idx_ok); free(t_ok); free(p_plus); free(p_minus); free(p_sym_ok); free(X_ok); free(folds); free(p_w_dir_ok);

    int rc;
    if (use_mcbky) {
        rc = mc_stopped_bky_v7_c(p_dc_tmp, k_eff, G, alpha, mcbky_min_k, mcbky_eta_damp,
                                 out_q_stage1, out_q_dcov, out_mcbky_active,
                                 out_mcbky_r1, out_mcbky_gamma, out_mcbky_n_elig);
    } else {
        rc = bh_adjust_v7_c(p_dc_tmp, G, out_q_stage1);
        if (rc == 0) {
            memcpy(out_q_dcov, out_q_stage1, (size_t)G * sizeof(double));
            int r1 = 0;
            for (int g = 0; g < G; ++g) if (isfinite(out_q_stage1[g]) && out_q_stage1[g] <= alpha) r1++;
            *out_mcbky_active = 0; *out_mcbky_r1 = r1; *out_mcbky_gamma = 1.0; *out_mcbky_n_elig = 0;
        }
    }
    if (rc == 0) {
        int da_any = 0;
        for (int k = 0; k < 5; ++k) if (fold_dir[k]) da_any = 1;
        *out_dir_active = da_any;
        memcpy(out_p_dcov, p_dc_tmp, (size_t)G * sizeof(double));
    }
    free(p_dc_tmp);
    return rc;
}

int digamma_vec_v7_c(const double *z, int n, double *out) {
    if (!z || !out || n < 0) return -1;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n >= 1024)
#endif
    for (int i = 0; i < n; ++i) {
        out[i] = digamma_c(z[i]);
    }
    return 0;
}

int trigamma_vec_v7_c(const double *z, int n, double *out) {
    if (!z || !out || n < 0) return -1;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n >= 1024)
#endif
    for (int i = 0; i < n; ++i) {
        out[i] = trigamma_c(z[i]);
    }
    return 0;
}

int t_sf_two_sided_vec_v7_c(const double *t_stat, const double *df, int n, double *out) {
    if (!t_stat || !df || !out || n < 0) return -1;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n >= 1024)
#endif
    for (int i = 0; i < n; ++i) {
        out[i] = t_sf_two_sided_c(t_stat[i], df[i]);
    }
    return 0;
}

int scale_or_blend_w_tech_v7_c_packed(int width,
    const double *V_full,       /* G x N x N */
    const double *v_diag,       /* G x N */
    const double *U_xi,         /* G x N x N or NULL */
    const int *obs_runs,        /* G x N */
    const double *scale_g,      /* G (m_int_2s or c_pw_g) */
    const double *rho_g,        /* G or NULL (when NULL, 2-stratum scale_g * V_full) */
    int G,
    int N,
    double *out_W_tech,         /* G x N x N */
    double *out_w_diag          /* G x N */
) {
    if (width!=ICE_CSR && width!=ICE_SCHUR_ONLY && width && width<5) return -1;
    if (!V_full || !v_diag || !obs_runs || !scale_g || !out_W_tech || !out_w_diag ||
        G <= 0 || N < 1 || N > MAX_N_LIMIT || (rho_g != NULL && !U_xi)) return -1;
    if(width==ICE_SCHUR_ONLY && rho_g) return -1;
    if(width<0 && out_W_tech!=V_full) memcpy(out_W_tech,V_full,((size_t)G+1)*sizeof(double));
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(G >= 256)
#endif
    for (int g = 0; g < G; ++g) {
        int stride=factor_width(V_full,g,width);
        size_t NN=(size_t)N*(stride?stride:N);
        size_t base=factor_offset(V_full,g,G,N,width);
        const double *Vg=V_full+base;
        const double *vd = &v_diag[(size_t)g * (size_t)N];
        const int *og = &obs_runs[(size_t)g * (size_t)N];
        double *Wg = out_W_tech+base;
        double *wd = &out_w_diag[(size_t)g * (size_t)N];
        double sc = scale_g[g];
        if (stride) {
            const double *u = rho_g ? U_xi+base : NULL;
            if(width<0){
                if(factor_blocked(V_full,g,width)){
                    for(size_t i=0;i<(size_t)ICE_EXTRA*N;i+=2){
                        Wg[NN+i]=Vg[NN+i];
                        Wg[NN+i+1]=sc*Vg[NN+i+1];
                    }
                }
                size_t split=width==ICE_SCHUR_ONLY ? NN : (size_t)(2+(stride-2)/3)*N;
                for(size_t i=0;i<NN;i++)
                    Wg[i]=i<(size_t)N ? sc*Vg[i] : i<split ? sqrt(sc)*Vg[i] :
                        u ? sqrt(sc*rho_g[g])*u[i] : 0;
            } else
            for (size_t i=0;i<NN;i++)
                Wg[i] = i<(size_t)N ? sc*Vg[i] :
                    sqrt(sc)*Vg[i] + (u ? sqrt(sc*rho_g[g])*u[i] : 0);
            for(int i=0;i<N;i++)
                wd[i]=u ? (og[i] ? factor_entry(Wg,N,stride,i,i) : NAN) : sc*vd[i];
            continue;
        }
        if (rho_g != NULL) {
            const double *Ug = &U_xi[(size_t)g * NN];
            double rg = rho_g[g];
            for (size_t idx = 0; idx < NN; ++idx) Wg[idx] = sc * (Vg[idx] + rg * Ug[idx]);
            for (int s = 0; s < N; ++s) wd[s] = (og[s] > 0) ? Wg[(size_t)s * N + s] : NAN;
        } else {
            for (size_t idx = 0; idx < NN; ++idx) Wg[idx] = sc * Vg[idx];
            for (int s = 0; s < N; ++s) wd[s] = sc * vd[s];
        }
    }
    return 0;
}

int scale_or_blend_w_tech_v7_c(
    const double *V_full,       /* G x N x N */
    const double *v_diag,       /* G x N */
    const double *U_xi,         /* G x N x N or NULL */
    const int *obs_runs,        /* G x N */
    const double *scale_g,      /* G (m_int_2s or c_pw_g) */
    const double *rho_g,        /* G or NULL (when NULL, 2-stratum scale_g * V_full) */
    int G,
    int N,
    double *out_W_tech,         /* G x N x N */
    double *out_w_diag          /* G x N */
) {
    return scale_or_blend_w_tech_v7_c_packed(0,
        V_full, v_diag, U_xi, obs_runs, scale_g, rho_g,
        G, N, out_W_tech, out_w_diag);
}


/* ============================================================================
 * 8. Wave-8 / ICEMAN v1.0 Pure ISO C99 Extensions:
 *    - 35%-Shorth Pairwise Mode Sync & OOF-Shorth Sync (pairwise_mode_sync_shorth_v8_c, oof_shorth_sync_v8_c)
 *    - Single-Ion Unverified Variance Guard & Auto Col-0 Detection (fit_ion_var_prior_v8_c, fit_cell_var_oof_v8_c)
 *    - Empirical Residual-Subspace Technical Variance Calibration for Multi-Plex TMT (fit_ovc_eb_v8_c)
 *    - Label-Blind Beta-Binomial Protein Run-Dropout Estimator & Exact Leave-Two-Out Symmetric Log-DP
 *      (estimate_prot_mcar_beta_v8_c, eval_beta_binom_miss_dp_c)
 *    - First-Class PTM / Phosphoproteomics Site-Level Stoichiometry Censored GLM LRT
 *      (ice_eval_single_ptm_obj_grad_hess_v8_c, ice_lrt_v8_c, ice_lrt_ptm_v8_c)
 * ============================================================================ */

static int pairwise_mode_sync_shorth_v8_c_impl(int compat,
    const double *P0,
    const int *k_per_prot,
    int G,
    int N,
    int min_k,
    int min_overlap,
    double shorth_frac,
    double *out_shifts
) {
    if (!P0 || !out_shifts || G <= 0 || N < 1 || N > MAX_N_LIMIT ||
        !(isfinite(shorth_frac) && shorth_frac > 0.0 && shorth_frac <= 1.0)) {
        return -1;
    }
    if (N == 1) { out_shifts[0] = 0.0; return 0; }

    if(N>(compat ? 128 : 64)) return consensus_shorth(P0,NULL,k_per_prot,G,N,min_k,min_overlap,shorth_frac,out_shifts);
    int use_hi_mask = 0;
    if (k_per_prot != NULL) {
        int n_hi = 0;
        for (int g = 0; g < G; ++g) if (k_per_prot[g] >= min_k) n_hi++;
        if (n_hi >= min_overlap) use_hi_mask = 1;
    }

    int npairs = (N * (N - 1)) / 2;
    double M_mat_st[MAX_N * MAX_N], W_mat_st[MAX_N * MAX_N], A_st[MAX_N * MAX_N], deg_st[MAX_N], b_st[MAX_N];
    int pair_s_st[MAX_N * MAX_N], pair_r_st[MAX_N * MAX_N];
    double *pw_d_heap = NULL;
    int *pw_i_heap = NULL;
    double *M_mat = M_mat_st, *W_mat = W_mat_st, *A = A_st, *deg = deg_st, *b = b_st;
    int *pair_s = pair_s_st, *pair_r = pair_r_st;
    if (N > MAX_N) {
        size_t nn = (size_t)N * (size_t)N;
        pw_d_heap = (double *)calloc(3u * nn + 2u * (size_t)N, sizeof(double));
        pw_i_heap = (int *)malloc(2u * (size_t)npairs * sizeof(int));
        if (!pw_d_heap || !pw_i_heap) { free(pw_d_heap); free(pw_i_heap); return -2; }
        M_mat = pw_d_heap; W_mat = M_mat + nn; A = W_mat + nn; deg = A + nn; b = deg + N;
        pair_s = pw_i_heap; pair_r = pair_s + npairs;
    } else {
        memset(M_mat_st, 0, sizeof(M_mat_st));
        memset(W_mat_st, 0, sizeof(W_mat_st));
    }
    int pidx = 0;
    for (int s = 0; s < N; ++s) {
        for (int r = s + 1; r < N; ++r) {
            pair_s[pidx] = s;
            pair_r[pidx] = r;
            pidx++;
        }
    }

    int alloc_err = 0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) reduction(|:alloc_err)
#endif
    for (int p = 0; p < npairs; ++p) {
        int s = pair_s[p];
        int r = pair_r[p];
        double *diffs = (double *)malloc((size_t)G * sizeof(double));
        if (!diffs) { alloc_err = 1; continue; }
        int cnt = 0;
        if (use_hi_mask) {
            for (int g = 0; g < G; ++g) {
                if (k_per_prot[g] < min_k) continue;
                double ys = P0[(size_t)g * (size_t)N + (size_t)s];
                double yr = P0[(size_t)g * (size_t)N + (size_t)r];
                if (isfinite(ys) && isfinite(yr)) diffs[cnt++] = ys - yr;
            }
        }
        if (!use_hi_mask || cnt < 10) {
            cnt = 0;
            for (int g = 0; g < G; ++g) {
                double ys = P0[(size_t)g * (size_t)N + (size_t)s];
                double yr = P0[(size_t)g * (size_t)N + (size_t)r];
                if (isfinite(ys) && isfinite(yr)) diffs[cnt++] = ys - yr;
            }
        }
        if (cnt >= 5) {
            double m_sr = 0.0;
            if (shorth_location_sym_rc_c(diffs, cnt, shorth_frac, &m_sr) != 0) {
                alloc_err = 1;
            } else {
                M_mat[(size_t)s * N + r] = m_sr;
                M_mat[(size_t)r * N + s] = -m_sr;
                W_mat[(size_t)s * N + r] = (double)cnt;
                W_mat[(size_t)r * N + s] = (double)cnt;
            }
        }
        free(diffs);
    }
    if (alloc_err) { free(pw_d_heap); free(pw_i_heap); return -2; }
    double deg_sum = 0.0;
    for (int s = 0; s < N; ++s) {
        double ds = 0.0, bs = 0.0;
        for (int r = 0; r < N; ++r) {
            ds += W_mat[(size_t)s * N + r];
            bs += W_mat[(size_t)s * N + r] * M_mat[(size_t)s * N + r];
        }
        deg[s] = ds;
        b[s] = bs;
        deg_sum += ds;
    }
    double scale = deg_sum / (double)N;
    if (scale < 1.0) scale = 1.0;
    double c_add = scale / (double)N;
    for (int s = 0; s < N; ++s) {
        for (int r = 0; r < N; ++r) {
            A[(size_t)s * N + r] = ((s == r) ? deg[s] : 0.0) - W_mat[(size_t)s * N + r] + c_add;
        }
    }
    int s_rc1 = solve_general_dense_c(N, A, b, out_shifts);
    if (s_rc1 == -2) { free(pw_d_heap); free(pw_i_heap); return -2; }
    if (s_rc1 != 0) {
        for (int s = 0; s < N; ++s) A[(size_t)s * N + s] += 1e-6;
        int s_rc2 = solve_general_dense_c(N, A, b, out_shifts);
        if (s_rc2 == -2) { free(pw_d_heap); free(pw_i_heap); return -2; }
        if (s_rc2 != 0) {
            for (int s = 0; s < N; ++s) out_shifts[s] = 0.0;
            free(pw_d_heap); free(pw_i_heap);
            return 0;
        }
    }
    double m_sh = 0.0;
    for (int s = 0; s < N; ++s) m_sh += out_shifts[s];
    m_sh /= (double)N;
    for (int s = 0; s < N; ++s) out_shifts[s] -= m_sh;
    free(pw_d_heap); free(pw_i_heap);
    return 0;
}
int pairwise_mode_sync_shorth_v8_c(
    const double *P0,
    const int *k_per_prot,
    int G,
    int N,
    int min_k,
    int min_overlap,
    double shorth_frac,
    double *out_shifts
) {
    return pairwise_mode_sync_shorth_v8_c_impl(0,P0,k_per_prot,G,N,min_k,min_overlap,shorth_frac,out_shifts);
}

static int oof_shorth_one_side_v8_c(
    const double *Y,
    const int *starts,
    const int *ends,
    int M,
    int G,
    int N,
    int n_bins,
    int n_iter,
    double shorth_frac,
    double pw_shorth_frac,
    double smooth_lambda,
    double r_cross_gate,
    double rms_gate,
    double sv2_ratio_gate,
    int force_apply,
    double *out_cell_shifts,
    double *out_diag7
) {
    if (M <= 0 || G <= 0 || N < 2 || N > MAX_N_LIMIT) return -1;
    for (int k = 0; k < 7; ++k) out_diag7[k] = 0.0;
    size_t MN = 0, GN = 0, mn_bytes = 0, gn_bytes = 0, max_mg_bytes = 0;
    if (checked_mul_size((size_t)M, (size_t)N, &MN) != 0 ||
        checked_mul_size((size_t)G, (size_t)N, &GN) != 0 ||
        checked_mul_size(MN, sizeof(double), &mn_bytes) != 0 ||
        checked_mul_size(GN, sizeof(double), &gn_bytes) != 0 ||
        checked_mul_size((size_t)(M > G ? M : G), sizeof(double), &max_mg_bytes) != 0) {
        return -2;
    }

    int *counts = (int *)malloc((size_t)G * sizeof(int));
    int *ion_to_prot = (int *)malloc((size_t)M * sizeof(int));
    double *P_cur = (double *)malloc(gn_bytes);
    double *Y_cur = (double *)malloc(mn_bytes);
    double *p_sd = (double *)malloc((size_t)G * sizeof(double));
    double *p_mean = (double *)malloc((size_t)G * sizeof(double));
    int *p_nobs = (int *)malloc((size_t)G * sizeof(int));
    double *ion_mean = (double *)malloc((size_t)M * sizeof(double));
    int *ion_nobs = (int *)malloc((size_t)M * sizeof(int));
    unsigned char *p_good = (unsigned char *)malloc((size_t)G);
    unsigned char *p_anc = (unsigned char *)malloc((size_t)G);
    unsigned char *even_anc = (unsigned char *)malloc((size_t)G);
    unsigned char *odd_anc = (unsigned char *)malloc((size_t)G);
    unsigned char *use_all = (unsigned char *)malloc((size_t)M);
    double *tmp_vec = (double *)malloc(max_mg_bytes);

    if (!counts || !ion_to_prot || !P_cur || !Y_cur || !p_sd || !p_mean || !p_nobs ||
        !ion_mean || !ion_nobs || !p_good || !p_anc || !even_anc || !odd_anc || !use_all || !tmp_vec) {
        free(counts); free(ion_to_prot); free(P_cur); free(Y_cur); free(p_sd); free(p_mean); free(p_nobs);
        free(ion_mean); free(ion_nobs); free(p_good); free(p_anc); free(even_anc); free(odd_anc); free(use_all); free(tmp_vec);
        return -2;
    }

    for (int r = 0; r < M; ++r) ion_to_prot[r] = -1;
    for (int g = 0; g < G; ++g) {
        counts[g] = ends[g] - starts[g];
        for (int r = starts[g]; r < ends[g]; ++r) ion_to_prot[r] = g;
    }

    int rc = prelim_profiles_c(Y, starts, ends, M, G, N, P_cur);
    if (rc != 0) {
        free(counts); free(ion_to_prot); free(P_cur); free(Y_cur); free(p_sd); free(p_mean); free(p_nobs);
        free(ion_mean); free(ion_nobs); free(p_good); free(p_anc); free(even_anc); free(odd_anc); free(use_all); free(tmp_vec);
        return rc;
    }
    double gsh_st[MAX_N], bs_sm_st[25 * MAX_N], s_even_st[25 * MAX_N], s_odd_st[25 * MAX_N], me_st[MAX_N], mo_st[MAX_N];
    double *oof_heap = NULL;
    double *gsh = gsh_st, *bs_sm = bs_sm_st, *s_even = s_even_st, *s_odd = s_odd_st, *me = me_st, *mo = mo_st;
    if (N > MAX_N) {
        oof_heap = (double *)malloc(78u * (size_t)N * sizeof(double));
        if (!oof_heap) {
            free(counts); free(ion_to_prot); free(P_cur); free(Y_cur); free(p_sd); free(p_mean); free(p_nobs);
            free(ion_mean); free(ion_nobs); free(p_good); free(p_anc); free(even_anc); free(odd_anc); free(use_all); free(tmp_vec);
            return -2;
        }
        gsh = oof_heap; bs_sm = gsh + N; s_even = bs_sm + 25 * N; s_odd = s_even + 25 * N; me = s_odd + 25 * N; mo = me + N;
    }
    rc = pairwise_mode_sync_v7_c_impl(1,P_cur, counts, G, N, 3, 50, gsh);
    if (rc != 0) {
        free(oof_heap);
        free(counts); free(ion_to_prot); free(P_cur); free(Y_cur); free(p_sd); free(p_mean); free(p_nobs);
        free(ion_mean); free(ion_nobs); free(p_good); free(p_anc); free(even_anc); free(odd_anc); free(use_all); free(tmp_vec);
        return rc;
    }

    for (int i = 0; i < M; ++i) {
        for (int s = 0; s < N; ++s) {
            size_t idx = (size_t)i * (size_t)N + (size_t)s;
            out_cell_shifts[idx] = gsh[s];
            Y_cur[idx] = Y[idx] - gsh[s];
        }
    }

    int min_nobs = (N - 1 > 2) ? (N - 1) : 2;
    double w_oof_saved = 0.0;

    for (int it = 0; it < n_iter; ++it) {
        int prc = prelim_profiles_c(Y_cur, starts, ends, M, G, N, P_cur);
        if (prc != 0) { rc = prc; break; }

        int n_pgood = 0;
        for (int g = 0; g < G; ++g) {
            int no = 0;
            double sm = 0.0;
            for (int s = 0; s < N; ++s) {
                double v = P_cur[(size_t)g * (size_t)N + (size_t)s];
                if (isfinite(v)) { sm += v; no++; }
            }
            p_nobs[g] = no;
            if (no >= 1) {
                double mu = sm / (double)no;
                p_mean[g] = mu;
                double ss = 0.0;
                for (int s = 0; s < N; ++s) {
                    double v = P_cur[(size_t)g * (size_t)N + (size_t)s];
                    if (isfinite(v)) { double d = v - mu; ss += d * d; }
                }
                p_sd[g] = sqrt(ss / (double)no);
            } else {
                p_mean[g] = NAN;
                p_sd[g] = NAN;
            }
            p_good[g] = (unsigned char)(isfinite(p_sd[g]) && isfinite(p_mean[g]) && no >= min_nobs);
            if (p_good[g]) n_pgood++;
        }

        for (int i = 0; i < M; ++i) {
            int no = 0;
            double sm = 0.0;
            for (int s = 0; s < N; ++s) {
                double v = Y_cur[(size_t)i * (size_t)N + (size_t)s];
                if (isfinite(v)) { sm += v; no++; }
            }
            ion_nobs[i] = no;
            ion_mean[i] = (no > 0) ? (sm / (double)no) : NAN;
        }

        memset(p_anc, 0, (size_t)G);
        if (n_pgood >= 100) {
            int c_g = 0;
            for (int g = 0; g < G; ++g) if (p_good[g]) tmp_vec[c_g++] = p_mean[g];
            sort_double_buf(tmp_vec, (size_t)c_g);
            double q_edges[5];
            for (int q = 0; q < 5; ++q) q_edges[q] = quantile_sorted_c(tmp_vec, (size_t)c_g, 0.25 * (double)q);
            for (int q = 0; q < 4; ++q) {
                double hi_b = q_edges[q + 1] + ((q == 3) ? 1e-9 : -1e-12);
                int n_qm = 0;
                for (int g = 0; g < G; ++g) {
                    if (p_good[g] && p_mean[g] >= q_edges[q] && p_mean[g] <= hi_b) tmp_vec[n_qm++] = p_sd[g];
                }
                if (n_qm >= 20) {
                    sort_double_buf(tmp_vec, (size_t)n_qm);
                    double thr = quantile_sorted_c(tmp_vec, (size_t)n_qm, 0.55);
                    for (int g = 0; g < G; ++g) {
                        if (p_good[g] && p_mean[g] >= q_edges[q] && p_mean[g] <= hi_b && p_sd[g] <= thr) p_anc[g] = 1;
                    }
                }
            }
        }
        int n_anc = 0;
        for (int g = 0; g < G; ++g) if (p_anc[g]) n_anc++;
        if (n_anc < 100) {
            memcpy(p_anc, p_good, (size_t)G);
            n_anc = n_pgood;
        }
        if (!force_apply && n_anc < 80) break;

        memset(even_anc, 0, (size_t)G);
        memset(odd_anc, 0, (size_t)G);
        int n_ev = 0, n_od = 0, seen_a = 0;
        for (int g = 0; g < G; ++g) {
            if (!p_anc[g]) continue;
            if ((seen_a & 1) == 0) { even_anc[g] = 1; n_ev++; }
            else { odd_anc[g] = 1; n_od++; }
            seen_a++;
        }
        if (!force_apply && (n_ev < 40 || n_od < 40)) break;

        int n_uall = 0;
        for (int i = 0; i < M; ++i) {
            int pg = ion_to_prot[i];
            unsigned char u = (unsigned char)(pg >= 0 && pg < G && isfinite(ion_mean[i]) && ion_nobs[i] >= min_nobs && p_anc[pg]);
            use_all[i] = u;
            if (u) n_uall++;
        }
        if (n_uall < 200) {
            n_uall = 0;
            for (int i = 0; i < M; ++i) {
                unsigned char u = (unsigned char)(isfinite(ion_mean[i]) && ion_nobs[i] >= min_nobs);
                use_all[i] = u;
                if (u) n_uall++;
            }
        }
        if (n_uall < 120) break;

        int c_u = 0;
        for (int i = 0; i < M; ++i) if (use_all[i]) tmp_vec[c_u++] = ion_mean[i];
        sort_double_buf(tmp_vec, (size_t)c_u);
        int nb_req = (n_bins > 24) ? 24 : (n_bins < 4 ? 4 : n_bins);
        double raw_edges[26], edges[26];
        for (int b = 0; b <= nb_req; ++b) {
            raw_edges[b] = quantile_sorted_c(tmp_vec, (size_t)c_u, (double)b / (double)nb_req);
        }
        int n_ed = unique_sorted_tol_c(raw_edges, nb_req + 1, edges);
        int nb = n_ed - 1;
        if (nb < 4) break;

        double bc_f[25], bw_f[25];
        int ok_f = fit_shorth_bins_block_c(Y_cur, ion_mean, ion_nobs, ion_to_prot, NULL, use_all,
                                           edges, nb, M, N, min_nobs, 30, 15, shorth_frac, smooth_lambda,
                                           bc_f, bs_sm, NULL, bw_f);
        if (ok_f < 0) { rc = ok_f; break; }
        if (!ok_f) break;

        double ss_sm = 0.0;
        for (int idx = 0; idx < nb * N; ++idx) ss_sm += bs_sm[idx] * bs_sm[idx];
        double rms = sqrt(ss_sm / (double)(nb * N));

        double ev0 = 0.0, ev1 = 0.0;
        if (N <= MAX_N) {
            double gram_sm[MAX_N * MAX_N], evals_sm[MAX_N];
            for (int s1 = 0; s1 < N; ++s1) {
                for (int s2 = s1; s2 < N; ++s2) {
                    double acc = 0.0;
                    for (int b = 0; b < nb; ++b) acc += bs_sm[(size_t)b * N + s1] * bs_sm[(size_t)b * N + s2];
                    gram_sm[(size_t)s1 * N + s2] = gram_sm[(size_t)s2 * N + s1] = acc;
                }
            }
            (void)jacobi_sym_eig_desc_c(N, gram_sm, evals_sm);
            ev0 = (evals_sm[0] > 0.0) ? evals_sm[0] : 0.0;
            ev1 = (N >= 2 && evals_sm[1] > 0.0) ? evals_sm[1] : 0.0;
        } else {
            double gram_bb[25 * 25], evals_bb[25];
            for (int b1 = 0; b1 < nb; ++b1) {
                for (int b2 = b1; b2 < nb; ++b2) {
                    double acc = 0.0;
                    for (int s = 0; s < N; ++s) acc += bs_sm[(size_t)b1 * N + s] * bs_sm[(size_t)b2 * N + s];
                    gram_bb[b1 * nb + b2] = gram_bb[b2 * nb + b1] = acc;
                }
            }
            (void)jacobi_sym_eig_desc_c(nb, gram_bb, evals_bb);
            ev0 = (evals_bb[0] > 0.0) ? evals_bb[0] : 0.0;
            ev1 = (nb >= 2 && evals_bb[1] > 0.0) ? evals_bb[1] : 0.0;
        }
        double sv2_ratio = (N >= 2) ? (sqrt(ev1) / (sqrt(ev0) > 1e-12 ? sqrt(ev0) : 1e-12)) : 1.0;

        double bc_e[25], bw_e[25];
        double bc_o[25], bw_o[25];
        int ok_e = fit_shorth_bins_block_c(Y_cur, ion_mean, ion_nobs, ion_to_prot, even_anc, use_all,
                                           edges, nb, M, N, min_nobs, 15, 10, shorth_frac, smooth_lambda,
                                           bc_e, s_even, NULL, bw_e);
        int ok_o = fit_shorth_bins_block_c(Y_cur, ion_mean, ion_nobs, ion_to_prot, odd_anc, use_all,
                                           edges, nb, M, N, min_nobs, 15, 10, shorth_frac, smooth_lambda,
                                           bc_o, s_odd, NULL, bw_o);
        if (ok_e < 0 || ok_o < 0) { rc = -2; break; }
        if (!force_apply && !(ok_e && ok_o)) {
            if (it == 0) {
                out_diag7[0] = rms;
                out_diag7[1] = 0.0;
                out_diag7[2] = 0.0;
                out_diag7[3] = sv2_ratio;
                out_diag7[4] = rms;
                out_diag7[5] = 0.0;
            }
            break;
        }

        double r_cross = 0.0;
        if (ok_e && ok_o) {
            for (int s = 0; s < N; ++s) {
                double ae = 0.0, ao = 0.0;
                for (int b = 0; b < nb; ++b) { ae += s_even[(size_t)b * N + s]; ao += s_odd[(size_t)b * N + s]; }
                me[s] = ae / (double)nb;
                mo[s] = ao / (double)nb;
            }
            double ne = 0.0, no = 0.0, dot = 0.0;
            for (int b = 0; b < nb; ++b) {
                for (int s = 0; s < N; ++s) {
                    double ce = s_even[(size_t)b * N + s] - me[s];
                    double co = s_odd[(size_t)b * N + s] - mo[s];
                    ne += ce * ce;
                    no += co * co;
                    dot += ce * co;
                }
            }
            if (ne > 1e-12 && no > 1e-12) r_cross = dot / sqrt(ne * no);
        }

        double w_oof;
        if (it == 0) {
            double med_p_sd = 0.0;
            if (n_pgood >= 50) {
                int c_sd = 0;
                for (int g = 0; g < G; ++g) if (p_good[g]) tmp_vec[c_sd++] = p_sd[g];
                med_p_sd = median_buf_size(tmp_vec, (size_t)c_sd);
            }
            out_diag7[0] = rms;
            out_diag7[1] = r_cross;
            out_diag7[3] = sv2_ratio;
            out_diag7[6] = med_p_sd;

            double t_cs = (med_p_sd - 0.28) / 0.10;
            if (t_cs < 0.0) t_cs = 0.0;
            if (t_cs > 1.0) t_cs = 1.0;
            double w_cs = t_cs * t_cs * (3.0 - 2.0 * t_cs);
            double r_gate_eff = r_cross_gate + w_cs * (0.88 - r_cross_gate);
            double rms_gate_eff = rms_gate + w_cs * (0.060 - rms_gate);
            int pass_rank = (N < 4) || (sv2_ratio >= sv2_ratio_gate);

            if (force_apply) {
                w_oof = 1.0;
            } else if (r_cross >= r_gate_eff && rms >= rms_gate_eff && pass_rank) {
                double ramp = (r_cross - 0.60) / 0.25;
                if (ramp > 1.0) ramp = 1.0;
                double w_sb = (2.0 * r_cross) / (1.0 + r_cross);
                w_oof = (r_cross >= 0.85) ? ((ramp > w_sb) ? ramp : w_sb) : (ramp * w_sb);
                if (w_oof < 0.0) w_oof = 0.0;
                if (w_oof > 1.0) w_oof = 1.0;
            } else {
                w_oof = 0.0;
            }
            w_oof_saved = floor(w_oof * 10000.0 + 0.5) / 10000.0;
            out_diag7[2] = w_oof;
            if (w_oof <= 0.0) {
                out_diag7[4] = rms;
                out_diag7[5] = 0.0;
                break;
            }
            out_diag7[5] = 1.0;
        } else {
            w_oof = w_oof_saved;
        }

        out_diag7[4] = rms;
        int n_im_fin = 0;
        for (int i = 0; i < M; ++i) if (isfinite(ion_mean[i])) tmp_vec[n_im_fin++] = ion_mean[i];
        double med_im = (n_im_fin > 0) ? median_buf_size(tmp_vec, (size_t)n_im_fin) : 0.0;

        double bs_col[25];
        for (int s = 0; s < N; ++s) {
            for (int b = 0; b < nb; ++b) bs_col[b] = bs_sm[(size_t)b * N + s];
            for (int i = 0; i < M; ++i) {
                double im = isfinite(ion_mean[i]) ? ion_mean[i] : med_im;
                double step_v = w_oof * interp_1d_clamped_c(im, bc_f, bs_col, nb);
                size_t idx = (size_t)i * (size_t)N + (size_t)s;
                out_cell_shifts[idx] += step_v;
                Y_cur[idx] -= step_v;
            }
        }
    }

    if (rc == 0 && out_diag7[5] < 0.5 && pw_shorth_frac > 0.0 && pw_shorth_frac <= 1.0) {
        rc = prelim_profiles_c(Y, starts, ends, M, G, N, P_cur);
        if (rc == 0) {
            rc = pairwise_mode_sync_shorth_v8_c_impl(1,P_cur, counts, G, N, 3, 50, pw_shorth_frac, gsh);
            if (rc == 0) {
                for (int i = 0; i < M; ++i) {
                    for (int s = 0; s < N; ++s) {
                        out_cell_shifts[(size_t)i * (size_t)N + (size_t)s] = gsh[s];
                    }
                }
            }
        }
    }

    free(oof_heap);
    free(counts); free(ion_to_prot); free(P_cur); free(Y_cur); free(p_sd); free(p_mean); free(p_nobs);
    free(ion_mean); free(ion_nobs); free(p_good); free(p_anc); free(even_anc); free(odd_anc); free(use_all); free(tmp_vec);
    return rc;
}

int oof_shorth_sync_v8_c(
    const double *Y_in,
    const int *starts,
    const int *ends,
    int M,
    int G,
    int N,
    int n_bins,
    int n_iter,
    double shorth_frac,
    double pw_shorth_frac,
    double smooth_lambda,
    double r_cross_gate,
    double rms_gate,
    double sv2_ratio_gate,
    int force_apply,
    double *out_Y_norm,
    double *out_cell_shifts,
    double *out_diag6
) {
    if (!Y_in || !starts || !ends || !out_Y_norm || (!out_cell_shifts && N<=128) || !out_diag6 ||
        M <= 0 || G <= 0 || N < 2 || N > MAX_N_LIMIT ||
        !(isfinite(shorth_frac) && shorth_frac > 0.0 && shorth_frac <= 1.0) ||
        !(isfinite(pw_shorth_frac) && pw_shorth_frac >= 0.0 && pw_shorth_frac <= 1.0)) {
        return -1;
    }
    int vrc = validate_complete_partition_c(starts, ends, G, M);
    if (vrc != 0) return vrc;

    size_t MN = 0, mn_bytes = 0;
    if (checked_mul_size((size_t)M, (size_t)N, &MN) != 0 ||
        checked_mul_size(MN, sizeof(double), &mn_bytes) != 0) return -1;

    if(N>128){
        double *prof=malloc((size_t)G*N*sizeof(double)), *shift=malloc((size_t)N*sizeof(double));
        int *counts=malloc((size_t)G*sizeof(int));
        if(!prof || !shift || !counts){free(prof);free(shift);free(counts);return -2;}
        for(int i=0;i<G;i++) counts[i]=ends[i]-starts[i];
        int rc=prelim_profiles_c(Y_in,starts,ends,M,G,N,prof);
        if(!rc) rc=consensus_shorth(prof,NULL,counts,G,N,3,50,pw_shorth_frac,shift);
        if(!rc){
            memset(out_diag6,0,6*sizeof(double));
            for(size_t i=0;i<MN;i++){
                out_Y_norm[i]=Y_in[i]-shift[i%N];
                if(out_cell_shifts) out_cell_shifts[i]=shift[i%N];
            }
        }
        free(prof); free(shift); free(counts);
        return rc;
    }

    double *Y_neg = (double *)malloc(mn_bytes);
    double *sh_pos = (double *)malloc(mn_bytes);
    double *sh_neg = (double *)malloc(mn_bytes);
    if (!Y_neg || !sh_pos || !sh_neg) {
        free(Y_neg); free(sh_pos); free(sh_neg);
        return -2;
    }
    for (size_t idx = 0; idx < MN; ++idx) Y_neg[idx] = -Y_in[idx];

    double d_pos[7], d_neg[7];
    int rc1 = oof_shorth_one_side_v8_c(Y_in, starts, ends, M, G, N, n_bins, n_iter, shorth_frac, pw_shorth_frac,
                                       smooth_lambda, r_cross_gate, rms_gate, sv2_ratio_gate,
                                       force_apply, sh_pos, d_pos);
    int rc2 = (rc1 == 0) ? oof_shorth_one_side_v8_c(Y_neg, starts, ends, M, G, N, n_bins, n_iter, shorth_frac, pw_shorth_frac,
                                                    smooth_lambda, r_cross_gate, rms_gate, sv2_ratio_gate,
                                                    force_apply, sh_neg, d_neg) : rc1;
    if (rc1 != 0 || rc2 != 0) {
        free(Y_neg); free(sh_pos); free(sh_neg);
        return (rc1 != 0) ? rc1 : rc2;
    }

    for (size_t idx = 0; idx < MN; ++idx) {
        double cs = 0.5 * (sh_pos[idx] - sh_neg[idx]);
        out_cell_shifts[idx] = cs;
        out_Y_norm[idx] = Y_in[idx] - cs;
    }
    for (int k = 0; k < 5; ++k) out_diag6[k] = 0.5 * (d_pos[k] + d_neg[k]);
    out_diag6[5] = (d_pos[5] > 0.5 || d_neg[5] > 0.5) ? 1.0 : 0;

    free(Y_neg); free(sh_pos); free(sh_neg);
    return 0;
}

int fit_ion_var_prior_v8_c(
    const double *Yn_hard,
    const double *ion_ss,
    const double *ion_df,
    const double *qc_sorted,
    const int *starts,
    const int *ends,
    int M,
    int G,
    int N,
    int enforce_k1_floor,
    double *out_im_safe,
    double *out_s0_geom,
    double *out_jensen_mult,
    int *out_n_valid
) {
    if (!Yn_hard || !ion_ss || !ion_df || !starts || !ends ||
        !out_im_safe || !out_s0_geom || !out_jensen_mult || !out_n_valid ||
        M <= 0 || G <= 0 || N < 1 || N > MAX_N_LIMIT) {
        return -1;
    }
    int vrc = validate_complete_partition_c(starts, ends, G, M);
    if (vrc != 0) return vrc;
    size_t MN_chk = 0;
    if (checked_mul_size((size_t)M, (size_t)N, &MN_chk) != 0) return -1;

    unsigned char *is_k1 = (unsigned char *)calloc((size_t)M, 1);
    double *ion_mean = (double *)malloc((size_t)M * sizeof(double));
    double *tmp_m = (double *)malloc((size_t)M * sizeof(double));
    int *val_idx = (int *)malloc((size_t)M * sizeof(int));
    if (!is_k1 || !ion_mean || !tmp_m || !val_idx) {
        free(is_k1); free(ion_mean); free(tmp_m); free(val_idx);
        return -2;
    }
    for (int g = 0; g < G; ++g) {
        if (ends[g] - starts[g] == 1) is_k1[starts[g]] = 1;
    }

    int n_im = 0;
    for (int i = 0; i < M; ++i) {
        double sm = 0.0; int no = 0;
        for (int s = 0; s < N; ++s) {
            double v = Yn_hard[(size_t)i * (size_t)N + (size_t)s];
            if (isfinite(v)) { sm += v; no++; }
        }
        if (no > 0) {
            double mu = sm / (double)no;
            ion_mean[i] = mu;
            tmp_m[n_im++] = mu;
        } else {
            ion_mean[i] = NAN;
        }
    }
    double med_im = (n_im > 0) ? median_buf_size(tmp_m, (size_t)n_im) : 0.0;
    for (int i = 0; i < M; ++i) out_im_safe[i] = isfinite(ion_mean[i]) ? ion_mean[i] : med_im;

    int n_val = 0;
    for (int i = 0; i < M; ++i) {
        if (isfinite(ion_ss[i]) && ion_ss[i] > 1e-8 && isfinite(ion_df[i]) && ion_df[i] >= 1.0 && isfinite(ion_mean[i])) {
            val_idx[n_val++] = i;
        }
    }
    *out_n_valid = n_val;
    if (n_val < 50) {
        for (int i = 0; i < M; ++i) out_s0_geom[i] = 0.09;
        *out_jensen_mult = 1.0;
        free(is_k1); free(ion_mean); free(tmp_m); free(val_idx);
        return 0;
    }

    double *im_v = (double *)malloc((size_t)n_val * sizeof(double));
    double *df_v = (double *)malloc((size_t)n_val * sizeof(double));
    double *ls2 = (double *)malloc((size_t)n_val * sizeof(double));
    double *ls2_s = (double *)malloc((size_t)n_val * sizeof(double));
    double *prior_ls2 = (double *)malloc((size_t)M * sizeof(double));
    if (!im_v || !df_v || !ls2 || !ls2_s || !prior_ls2) {
        free(is_k1); free(ion_mean); free(tmp_m); free(val_idx);
        free(im_v); free(df_v); free(ls2); free(ls2_s); free(prior_ls2);
        return -2;
    }

    for (int k = 0; k < n_val; ++k) {
        int i = val_idx[k];
        im_v[k] = ion_mean[i];
        df_v[k] = ion_df[i];
        double hd = 0.5 * ion_df[i];
        double v = log(ion_ss[i]) - (digamma_c(hd) - log(hd));
        ls2[k] = v;
        ls2_s[k] = v;
    }
    sort_double_buf(ls2_s, (size_t)n_val);
    double q01 = quantile_sorted_c(ls2_s, (size_t)n_val, 0.01);
    double q99 = quantile_sorted_c(ls2_s, (size_t)n_val, 0.99);
    for (int k = 0; k < n_val; ++k) {
        if (ls2[k] < q01) ls2[k] = q01;
        if (ls2[k] > q99) ls2[k] = q99;
    }

    double grid64[64], pred64[64];
    int trc = fit_smooth_trend_1d_v7_c(im_v, ls2, df_v, n_val, 5, grid64, pred64);
    if (trc != 0) {
        free(is_k1); free(im_v); free(df_v); free(ls2); free(ls2_s); free(prior_ls2);
        free(ion_mean); free(tmp_m); free(val_idx);
        return trc;
    }
    for (int i = 0; i < M; ++i) prior_ls2[i] = interp_1d_clamped_c(out_im_safe[i], grid64, pred64, 64);

    if (qc_sorted != NULL) {
        int n_qok = 0;
        double qmin = 1e300, qmax = -1e300;
        for (int k = 0; k < n_val; ++k) {
            double qv = qc_sorted[val_idx[k]];
            if (isfinite(qv)) {
                n_qok++;
                if (qv < qmin) qmin = qv;
                if (qv > qmax) qmax = qv;
            }
        }
        if (n_qok >= 50) {
            double mean_q = 0.0;
            for (int k = 0; k < n_val; ++k) {
                double qv = qc_sorted[val_idx[k]];
                if (isfinite(qv)) mean_q += qv;
            }
            mean_q /= (double)n_qok;
            double vq = 0.0;
            for (int k = 0; k < n_val; ++k) {
                double qv = qc_sorted[val_idx[k]];
                if (isfinite(qv)) { double d = qv - mean_q; vq += d * d; }
            }
            double sd_q = sqrt(vq / (double)n_qok);
            if (sd_q > 1e-6) {
                double *qv_ok = (double *)malloc((size_t)n_qok * sizeof(double));
                double *res_ok = (double *)malloc((size_t)n_qok * sizeof(double));
                double *w_ok = (double *)malloc((size_t)n_qok * sizeof(double));
                double *qv_med_b = (double *)malloc((size_t)n_qok * sizeof(double));
                if (!qv_ok || !res_ok || !w_ok || !qv_med_b) {
                    free(qv_ok); free(res_ok); free(w_ok); free(qv_med_b);
                    free(is_k1); free(im_v); free(df_v); free(ls2); free(ls2_s); free(prior_ls2);
                    free(ion_mean); free(tmp_m); free(val_idx);
                    return -2;
                }
                int c = 0;
                for (int k = 0; k < n_val; ++k) {
                    int i = val_idx[k];
                    double qv = qc_sorted[i];
                    if (isfinite(qv)) {
                        qv_ok[c] = qv;
                        qv_med_b[c] = qv;
                        res_ok[c] = ls2[k] - interp_1d_clamped_c(im_v[k], grid64, pred64, 64);
                        w_ok[c] = df_v[k];
                        c++;
                    }
                }
                double qg[64], qp[64];
                int qrc = fit_smooth_trend_1d_v7_c(qv_ok, res_ok, w_ok, c, 4, qg, qp);
                if (qrc != 0) {
                    free(qv_ok); free(res_ok); free(w_ok); free(qv_med_b);
                    free(is_k1); free(im_v); free(df_v); free(ls2); free(ls2_s); free(prior_ls2);
                    free(ion_mean); free(tmp_m); free(val_idx);
                    return qrc;
                }
                double med_q = median_buf_size(qv_med_b, (size_t)c);
                for (int i = 0; i < M; ++i) {
                    double qs = isfinite(qc_sorted[i]) ? qc_sorted[i] : med_q;
                    double adj = interp_1d_clamped_c(qs, qg, qp, 64);
                    if (adj < -1.0) adj = -1.0;
                    if (adj > 1.0) adj = 1.0;
                    if (enforce_k1_floor && is_k1[i] && adj < 0.0) adj = 0.0;
                    prior_ls2[i] += adj;
                }
                free(qv_ok); free(res_ok); free(w_ok); free(qv_med_b);
            }
        }
    }

    for (int i = 0; i < M; ++i) {
        double v = exp(prior_ls2[i]);
        if (v < 1e-4) v = 1e-4;
        if (v > 4.0) v = 4.0;
        out_s0_geom[i] = v;
    }

    double sum_r = 0.0;
    for (int k = 0; k < n_val; ++k) sum_r += (ls2[k] - prior_ls2[val_idx[k]]);
    double mean_r = sum_r / (double)n_val;
    double ss_r = 0.0, sum_tg = 0.0;
    for (int k = 0; k < n_val; ++k) {
        double dr = (ls2[k] - prior_ls2[val_idx[k]]) - mean_r;
        ss_r += dr * dr;
        sum_tg += trigamma_c(0.5 * df_v[k]);
    }
    double var_r = (n_val > 1) ? (ss_r / (double)(n_val - 1)) : 0.0;
    double v_prior_log = var_r - (sum_tg / (double)n_val);
    if (v_prior_log < 0.0) v_prior_log = 0.0;
    if (v_prior_log > 1.2) v_prior_log = 1.2;
    *out_jensen_mult = exp(0.5 * v_prior_log);

    free(is_k1); free(im_v); free(df_v); free(ls2); free(ls2_s); free(prior_ls2);
    free(ion_mean); free(tmp_m); free(val_idx);
    return 0;
}

int fit_cell_var_oof_v8_c(
    const double *Yn_hard,
    const double *im_safe,
    const double *sig2_base,
    const double *cell_resid,
    const double *cell_sc,
    const double *cf_sorted,   /* M x N x D */
    const int *starts,
    const int *ends,
    int M,
    int G,
    int N,
    int D,
    int cross_fit,
    int enforce_k1_floor,
    double *out_sig2_cell,
    int *out_applied,
    int *out_min_fold_cells
) {
    if (!Yn_hard || !im_safe || !sig2_base || !cell_resid || !cell_sc || !cf_sorted ||
        !starts || !ends || !out_sig2_cell || !out_applied || !out_min_fold_cells ||
        M <= 0 || G <= 0 || N < 1 || N > MAX_N_LIMIT || D < 1 || D > 31) {
        return -1;
    }
    int vrc = validate_complete_partition_c(starts, ends, G, M);
    if (vrc != 0) return vrc;

    size_t MN = 0, MND = 0;
    if (checked_mul_size((size_t)M, (size_t)N, &MN) != 0 ||
        checked_mul_size(MN, (size_t)D, &MND) != 0) return -1;

    /* Detect whether cf_sorted[..., 0] is already (Yn_hard - im_safe); if distinct and D <= 30, include d = 0! */
    double max_col0_diff = 0.0;
    for (int r = 0; r < M; ++r) {
        double im = im_safe[r];
        for (int s = 0; s < N; ++s) {
            size_t idx = (size_t)r * (size_t)N + (size_t)s;
            double y = Yn_hard[idx];
            double c0 = cf_sorted[idx * (size_t)D + 0u];
            if (isfinite(y) && isfinite(im) && isfinite(c0)) {
                double df = fabs(c0 - (y - im));
                if (df > max_col0_diff) max_col0_diff = df;
            }
        }
    }
    const int use_col0 = (max_col0_diff > 1e-7 && D <= 30) ? 1 : 0;
    const int d_start = use_col0 ? 0 : 1;
    const int D_eff = 1 + (D - d_start); /* <= 31 */

    unsigned char *c_ok = (unsigned char *)calloc(MN, 1);
    unsigned char *is_k1 = (unsigned char *)calloc((size_t)M, 1);
    double *y_full = (double *)calloc(MN, sizeof(double));
    int *row_fold = (int *)malloc((size_t)M * sizeof(int));
    double *lm = (double *)calloc(MN, sizeof(double));
    if (!c_ok || !is_k1 || !y_full || !row_fold || !lm) {
        free(c_ok); free(is_k1); free(y_full); free(row_fold); free(lm);
        return -2;
    }

    memcpy(out_sig2_cell, sig2_base, MN * sizeof(double));
    *out_applied = 0;
    *out_min_fold_cells = 0;

    for (int r = 0; r < M; ++r) row_fold[r] = -1;
    for (int g = 0; g < G; ++g) {
        int fg = g % 5;
        if (ends[g] - starts[g] == 1) is_k1[starts[g]] = 1;
        for (int r = starts[g]; r < ends[g]; ++r) row_fold[r] = fg;
    }

    const double E_LOG_CHI2_1 = -1.2703628454614782;
    size_t n_ok_tot = 0;
    size_t fold_ok_cnt[5] = {0, 0, 0, 0, 0};
    int fold_has_row[5] = {0, 0, 0, 0, 0};
    for (int r = 0; r < M; ++r) {
        int rf = row_fold[r];
        if (rf < 0 || rf >= 5) continue;
        fold_has_row[rf] = 1;
        double im = im_safe[r];
        for (int s = 0; s < N; ++s) {
            size_t idx = (size_t)r * (size_t)N + (size_t)s;
            double y = Yn_hard[idx];
            double cr = cell_resid[idx];
            double cs = cell_sc[idx];
            if (!isfinite(y) || !isfinite(cr) || !(cs > 0.1) || !(sig2_base[idx] > 0.0)) continue;
            int all_fin = isfinite(y - im);
            for (int d = d_start; d < D && all_fin; ++d) {
                if (!isfinite(cf_sorted[idx * (size_t)D + (size_t)d])) all_fin = 0;
            }
            if (all_fin) {
                c_ok[idx] = 1;
                double cr2 = cr * cr;
                if (cr2 < 1e-10) cr2 = 1e-10;
                double yv = log(cr2 / cs) - E_LOG_CHI2_1 - log(sig2_base[idx]);
                if (yv < -4.0) yv = -4.0;
                if (yv > 4.0) yv = 4.0;
                y_full[idx] = yv;
                n_ok_tot++;
                fold_ok_cnt[rf]++;
            }
        }
    }

    if (n_ok_tot < 500u || G < 10 || (cross_fit && G < 25)) {
        *out_min_fold_cells = (n_ok_tot > (size_t)INT_MAX) ? INT_MAX : (int)n_ok_tot;
        free(c_ok); free(is_k1); free(y_full); free(row_fold); free(lm);
        return 0;
    }

    size_t min_tr = n_ok_tot;
    if (cross_fit) {
        for (int f = 0; f < 5; ++f) {
            if (!fold_has_row[f]) continue;
            size_t tr_c = n_ok_tot - fold_ok_cnt[f];
            if (tr_c < min_tr) min_tr = tr_c;
        }
        if (min_tr < 200u) {
            *out_min_fold_cells = (int)min_tr;
            free(c_ok); free(is_k1); free(y_full); free(row_fold); free(lm);
            return 0;
        }
    }

    int n_passes = cross_fit ? 5 : 1;
    int P = D_eff + 1;
    for (int f = 0; f < n_passes; ++f) {
        if (cross_fit && !fold_has_row[f]) continue;
        double fm[32], fs[32];
        memset(fm, 0, sizeof(fm));
        memset(fs, 0, sizeof(fs));
        size_t n_tr = 0;
        for (int r = 0; r < M; ++r) {
            if (cross_fit && row_fold[r] == f) continue;
            double im = im_safe[r];
            for (int s = 0; s < N; ++s) {
                size_t idx = (size_t)r * (size_t)N + (size_t)s;
                if (!c_ok[idx]) continue;
                fm[0] += (Yn_hard[idx] - im);
                for (int d = d_start; d < D; ++d) fm[1 + (d - d_start)] += cf_sorted[idx * (size_t)D + (size_t)d];
                n_tr++;
            }
        }
        if (n_tr == 0u) continue;
        for (int d = 0; d < D_eff; ++d) fm[d] /= (double)n_tr;

        for (int r = 0; r < M; ++r) {
            if (cross_fit && row_fold[r] == f) continue;
            double im = im_safe[r];
            for (int s = 0; s < N; ++s) {
                size_t idx = (size_t)r * (size_t)N + (size_t)s;
                if (!c_ok[idx]) continue;
                double v0 = (Yn_hard[idx] - im) - fm[0];
                fs[0] += v0 * v0;
                for (int d = d_start; d < D; ++d) {
                    int k = 1 + (d - d_start);
                    double vd = cf_sorted[idx * (size_t)D + (size_t)d] - fm[k];
                    fs[k] += vd * vd;
                }
            }
        }
        for (int d = 0; d < D_eff; ++d) {
            fs[d] = sqrt(fs[d] / (double)n_tr);
            if (fs[d] < 1e-6) fs[d] = 1e-6;
        }

        double G_mat[32 * 32], rhs[32], bc[32];
        memset(G_mat, 0, sizeof(G_mat));
        memset(rhs, 0, sizeof(rhs));
        for (int r = 0; r < M; ++r) {
            if (cross_fit && row_fold[r] == f) continue;
            double im = im_safe[r];
            for (int s = 0; s < N; ++s) {
                size_t idx = (size_t)r * (size_t)N + (size_t)s;
                if (!c_ok[idx]) continue;
                double z[32];
                z[0] = 1.0;
                z[1] = ((Yn_hard[idx] - im) - fm[0]) / fs[0];
                for (int d = d_start; d < D; ++d) {
                    int k = 1 + (d - d_start);
                    z[k + 1] = (cf_sorted[idx * (size_t)D + (size_t)d] - fm[k]) / fs[k];
                }
                double yv = y_full[idx];
                for (int a = 0; a < P; ++a) {
                    rhs[a] += z[a] * yv;
                    for (int bb = a; bb < P; ++bb) G_mat[(size_t)a * P + bb] += z[a] * z[bb];
                }
            }
        }
        for (int a = 0; a < P; ++a) {
            if (a >= 1) G_mat[(size_t)a * P + a] += 25.0;
            for (int bb = a + 1; bb < P; ++bb) G_mat[(size_t)bb * P + a] = G_mat[(size_t)a * P + bb];
        }
        if (solve_general_dense_c(P, G_mat, rhs, bc) != 0) memset(bc, 0, sizeof(bc));

        for (int r = 0; r < M; ++r) {
            if (cross_fit && row_fold[r] != f) continue;
            double im = im_safe[r];
            for (int s = 0; s < N; ++s) {
                size_t idx = (size_t)r * (size_t)N + (size_t)s;
                double acc = bc[0];
                double f0 = isfinite(Yn_hard[idx] - im) ? (Yn_hard[idx] - im) : fm[0];
                double z0 = (f0 - fm[0]) / fs[0];
                if (z0 < -4.0) z0 = -4.0;
                if (z0 > 4.0) z0 = 4.0;
                acc += bc[1] * z0;
                for (int d = d_start; d < D; ++d) {
                    int k = 1 + (d - d_start);
                    double fv = cf_sorted[idx * (size_t)D + (size_t)d];
                    if (!isfinite(fv)) fv = fm[k];
                    double zd = (fv - fm[k]) / fs[k];
                    if (zd < -4.0) zd = -4.0;
                    if (zd > 4.0) zd = 4.0;
                    acc += bc[k + 1] * zd;
                }
                if (acc < -1.2) acc = -1.2;
                if (acc > 1.5) acc = 1.5;
                lm[idx] = acc;
            }
        }
    }

    double sum_mult = 0.0;
    size_t n_oh = 0;
    for (size_t idx = 0; idx < MN; ++idx) {
        if (isfinite(Yn_hard[idx])) {
            sum_mult += exp(lm[idx]);
            n_oh++;
        }
    }
    double mean_mult = (n_oh > 0) ? (sum_mult / (double)n_oh) : 1.0;
    double inv_mm = (mean_mult > 1e-8) ? (1.0 / mean_mult) : 1.0;

    for (int r = 0; r < M; ++r) {
        int k1_r = enforce_k1_floor && is_k1[r];
        for (int s = 0; s < N; ++s) {
            size_t idx = (size_t)r * (size_t)N + (size_t)s;
            double v = sig2_base[idx] * exp(lm[idx]) * inv_mm;
            if (k1_r && v < sig2_base[idx]) v = sig2_base[idx];
            if (v < 1e-4) v = 1e-4;
            if (v > 6.0) v = 6.0;
            out_sig2_cell[idx] = v;
        }
    }
    *out_applied = 1;
    *out_min_fold_cells = (min_tr > (size_t)INT_MAX) ? INT_MAX : (int)min_tr;

    free(c_ok); free(is_k1); free(y_full); free(row_fold); free(lm);
    return 0;
}

int fit_ovc_eb_v8_c(
    const double *s2_rep,
    const double *df_rep,
    const double *v_tech_bar,
    const double *ave_expr,
    const int *k_eff,
    int G,
    double g_clin,
    double p_lo,
    double p_hi,
    double gamma_floor,
    double brentq_xtol,
    double *out_sigma0,         /* G */
    double *out_tau0_sq,        /* G */
    double *out_d0_base,        /* G */
    double *out_d0_eff,         /* G */
    double *out_scalars6        /* d0_eb, d0_low, d0_mid, d0_hi, gamma_scale_eff, c_subspace_scale */
) {
    if (!s2_rep || !df_rep || !v_tech_bar || !ave_expr || !k_eff ||
        !out_sigma0 || !out_tau0_sq || !out_d0_base || !out_d0_eff || !out_scalars6 || G <= 0 ||
        !isfinite(g_clin) || !isfinite(gamma_floor) ||
        !(isfinite(p_lo) && isfinite(p_hi) && p_lo >= 0.0 && p_hi >= 0.0 && (p_lo + p_hi) < 0.95)) {
        return -1;
    }

    /* Check empirical residual-to-technical variance ratio r_emp across proteins with df_rep >= 2 */
    double *rat_buf = (double *)malloc((size_t)G * sizeof(double));
    double *s2_buf = (double *)malloc((size_t)G * sizeof(double));
    double *df_buf = (double *)malloc((size_t)G * sizeof(double));
    if (!rat_buf || !s2_buf || !df_buf) { free(rat_buf); free(s2_buf); free(df_buf); return -2; }
    int n_rat = 0, n_s2 = 0;
    for (int g = 0; g < G; ++g) {
        if (isfinite(s2_rep[g]) && s2_rep[g] > 1e-12 && isfinite(df_rep[g]) && df_rep[g] >= 1.0) {
            s2_buf[n_s2++] = s2_rep[g];
            if (df_rep[g] >= 2.0 && isfinite(v_tech_bar[g]) && v_tech_bar[g] > 1e-12) {
                rat_buf[n_rat] = s2_rep[g] / v_tech_bar[g];
                df_buf[n_rat] = df_rep[g];
                n_rat++;
            }
        }
    }

    double r_emp = (n_rat >= 30) ? median_buf_size(rat_buf, (size_t)n_rat) : 1.0;
    double med_df = (n_rat >= 30) ? median_buf_size(df_buf, (size_t)n_rat) : 10.0;
    double med_s2 = (n_s2 >= 30) ? median_buf_size(s2_buf, (size_t)n_s2) : 0.05;
    free(rat_buf);
    free(s2_buf);
    free(df_buf);

    /* Exact 0.0-ULP Wave-7 fast path whenever r_emp >= 0.60 (all standard LFQ/DIA/clinical designs) */
    if (!(n_rat >= 30 && r_emp < 0.60)) {
        double sc5[5];
        int rc7 = fit_ovc_eb_v7_c(
            s2_rep, df_rep, v_tech_bar, ave_expr, k_eff, G, g_clin, p_lo, p_hi,
            gamma_floor, brentq_xtol, out_sigma0, out_tau0_sq, out_d0_base, out_d0_eff, sc5
        );
        if (rc7 != 0) return rc7;
        for (int k = 0; k < 5; ++k) out_scalars6[k] = sc5[k];
        out_scalars6[5] = 1.0;
        return 0;
    }

    /* Smooth cubic Hermite subspace technical variance calibration with exact F_{med_df, 12} median-to-mean bias correction */
    double t_sub = fmin(fmax((0.60 - r_emp) / 0.20, 0.0), 1.0);
    double w_sub = t_sub * t_sub * (3.0 - 2.0 * t_sub);
    double gf_den = (gamma_floor > 0.10) ? gamma_floor : 0.10;
    double f_q50 = f_ppf_c(0.5, fmax(med_df, 2.0), 12.0);
    double f_med_bias = isfinite(f_q50) ? fmin(1.0, fmax(0.70, (10.0 / 12.0) * f_q50)) : 0.8638;
    double c_raw = fmin(1.0, fmax(0.02, r_emp / (f_med_bias * gf_den)));
    double c_sub = 1.0 - w_sub * (1.0 - c_raw);

    double scale_raw = fmax(1.0, 0.02 / fmax(med_s2, 1e-8));
    double scale_var = 1.0 + w_sub * (scale_raw - 1.0);

    double *s2_sc = (double *)malloc((size_t)G * sizeof(double));
    double *vt_sc = (double *)malloc((size_t)G * sizeof(double));
    if (!s2_sc || !vt_sc) { free(s2_sc); free(vt_sc); return -2; }
    for (int g = 0; g < G; ++g) {
        s2_sc[g] = isfinite(s2_rep[g]) ? (s2_rep[g] * scale_var) : s2_rep[g];
        vt_sc[g] = isfinite(v_tech_bar[g]) ? (v_tech_bar[g] * c_sub * scale_var) : v_tech_bar[g];
    }

    double sc5[5];
    int rc7 = fit_ovc_eb_v7_c(
        s2_sc, df_rep, vt_sc, ave_expr, k_eff, G, g_clin, p_lo, p_hi,
        gamma_floor, brentq_xtol, out_sigma0, out_tau0_sq, out_d0_base, out_d0_eff, sc5
    );
    free(s2_sc);
    free(vt_sc);
    if (rc7 != 0) return rc7;

    double inv_sv = 1.0 / scale_var;
    for (int g = 0; g < G; ++g) {
        out_sigma0[g] *= inv_sv;
        out_tau0_sq[g] *= inv_sv;
    }
    for (int k = 0; k < 5; ++k) out_scalars6[k] = sc5[k];
    out_scalars6[5] = c_sub;
    return 0;
}

int estimate_prot_mcar_beta_v8_c(
    const double *eta_obs,      /* G x N */
    const int *obs_runs,        /* G x N */
    const int *k_eff,           /* G */
    double dpc_alpha,
    double dpc_beta,
    double dpc_pi0,
    int G,
    int N,
    double *out_bb_alpha,
    double *out_bb_beta
) {
    if (!eta_obs || !obs_runs || !k_eff || !out_bb_alpha || !out_bb_beta ||
        G <= 0 || N < 1 || N > MAX_N_LIMIT ||
        !isfinite(dpc_alpha) || !(isfinite(dpc_beta) && dpc_beta > 0.0) ||
        !(isfinite(dpc_pi0) && dpc_pi0 >= 0.0 && dpc_pi0 < 1.0)) {
        return -1;
    }
    *out_bb_alpha = 0.0;
    *out_bb_beta = 1.0;
    if (N < 4 || G < 80 || dpc_beta <= 1e-6) return 0;

    double *z_arr = (double *)malloc((size_t)G * sizeof(double));
    double *pdpc_arr = (double *)malloc((size_t)G * sizeof(double));
    int *m_arr = (int *)malloc((size_t)G * sizeof(int));
    if (!z_arr || !pdpc_arr || !m_arr) {
        free(z_arr); free(pdpc_arr); free(m_arr);
        return -2;
    }

    double ebuf_st[MAX_N];
    double *ebuf_heap = (N > MAX_N) ? (double *)malloc((size_t)N * sizeof(double)) : NULL;
    if (N > MAX_N && !ebuf_heap) {
        free(z_arr); free(pdpc_arr); free(m_arr);
        return -2;
    }
    double *ebuf = (N > MAX_N) ? ebuf_heap : ebuf_st;
    const double x50 = -dpc_alpha / dpc_beta;
    for (int g = 0; g < G; ++g) {
        int no = 0;
        for (int s = 0; s < N; ++s) {
            size_t idx = (size_t)g * (size_t)N + (size_t)s;
            if (obs_runs[idx] && isfinite(eta_obs[idx])) {
                ebuf[no++] = eta_obs[idx];
            }
        }
        m_arr[g] = N - no;
        if (no >= 1) {
            double ave_g = sorted_mean_buf(ebuf, (size_t)no);
            double zg = dpc_beta * (ave_g - x50);
            z_arr[g] = zg;
            double pm1 = dpc_pi0 + (1.0 - dpc_pi0) * norm_cdf(-zg);
            int ke = (k_eff[g] >= 1) ? k_eff[g] : 1;
            pdpc_arr[g] = pow(fmin(fmax(pm1, 1e-12), 1.0), (double)ke);
        } else {
            z_arr[g] = NAN;
            pdpc_arr[g] = NAN;
        }
    }

    double z_thr = 1.5;
    int n_hi = 0;
    for (int g = 0; g < G; ++g) if (isfinite(z_arr[g]) && z_arr[g] >= z_thr) n_hi++;
    if (n_hi < 100) {
        z_thr = 1.2;
        n_hi = 0;
        for (int g = 0; g < G; ++g) if (isfinite(z_arr[g]) && z_arr[g] >= z_thr) n_hi++;
    }
    free(ebuf_heap);
    if (n_hi < 80) {
        free(z_arr); free(pdpc_arr); free(m_arr);
        return 0;
    }

    double sum_m = 0.0, sum_pdpc = 0.0;
    for (int g = 0; g < G; ++g) {
        if (isfinite(z_arr[g]) && z_arr[g] >= z_thr) {
            sum_m += (double)m_arr[g];
            sum_pdpc += pdpc_arr[g];
        }
    }
    double mean_m = sum_m / (double)n_hi;
    double mu_obs = mean_m / (double)N;
    double mean_pdpc = sum_pdpc / (double)n_hi;
    double mu_exc = mu_obs - mean_pdpc;

    double ss_m = 0.0;
    for (int g = 0; g < G; ++g) {
        if (isfinite(z_arr[g]) && z_arr[g] >= z_thr) {
            double dm = (double)m_arr[g] - mean_m;
            ss_m += dm * dm;
        }
    }
    free(z_arr); free(pdpc_arr); free(m_arr);

    double var_m = (n_hi > 1) ? (ss_m / (double)(n_hi - 1)) : 0.0;
    double v_bin = fmax((double)N * mu_obs * (1.0 - mu_obs), 1e-8);
    double rho_bb = (var_m / v_bin - 1.0) / (double)(N - 1);

    /* Smooth cubic Hermite activation on high-intensity excess whole-protein run dropout & clustering */
    double u_mu = fmin(fmax((mu_exc - 0.015) / 0.015, 0.0), 1.0);
    double u_rho = fmin(fmax((rho_bb - 0.50) / 0.12, 0.0), 1.0);
    double w_bb = (u_mu * u_mu * (3.0 - 2.0 * u_mu)) * (u_rho * u_rho * (3.0 - 2.0 * u_rho));
    if (w_bb <= 1e-9) {
        return 0;
    }

    double mu_eff = fmin(fmax(w_bb * mu_exc, 1e-4), 0.20);
    double rho_eff = fmin(fmax(rho_bb, 0.25), 0.85);
    double S0 = (1.0 - rho_eff) / rho_eff;
    *out_bb_alpha = fmax(mu_eff * S0, 1e-4);
    *out_bb_beta = fmax((1.0 - mu_eff) * S0, 0.10);
    return 0;
}

typedef struct {
    double ell;
    double gc;
    double hc;
    int run_s;
} bb_miss_item_t;

static int cmp_bb_miss_item(const void *a, const void *b) {
    const bb_miss_item_t *ia = (const bb_miss_item_t *)a;
    const bb_miss_item_t *ib = (const bb_miss_item_t *)b;
    if (ia->ell != ib->ell) return (ia->ell > ib->ell) - (ia->ell < ib->ell);
    return (ia->run_s > ib->run_s) - (ia->run_s < ib->run_s);
}

static inline double logaddexp_bb_c(double a, double b) {
    if (a <= -1e299) return b;
    if (b <= -1e299) return a;
    double mx = (a > b) ? a : b;
    return mx + log(exp(a - mx) + exp(b - mx));
}

/*
 * Exact leave-two-out symmetric log-DP evaluation of the Beta-Binomial whole-protein
 * run-dropout marginal log-likelihood, gradient weights theta1[r] = d(log M)/d(ell_r),
 * and second-derivative covariance matrix H_ell[r, t] = d^2(log M)/(d ell_r d ell_t)
 * across m <= MAX_N completely missing active runs.
 * Items are pre-sorted by (ell, run_s) for exact 0.0-ULP S_N permutation invariance.
 */
static double eval_beta_binom_miss_dp_c(
    int m,
    int n_act,
    double a0,
    double b0,
    const double *ell,          /* m */
    int want_grad,
    int want_hess,
    double *out_theta1,         /* m (when want_grad || want_hess) */
    double *out_H_ell           /* m x m (when want_hess) */
) {
    if (m < 0 || m > MAX_N_LIMIT || n_act < m || n_act > MAX_N_LIMIT) return NAN;
    const double NEG_INF = -1e300;
    const double base_b = lgamma_pos_c(a0) + lgamma_pos_c(b0) - lgamma_pos_c(a0 + b0);
    if (m == 0) {
        return lgamma_pos_c(a0) + lgamma_pos_c(b0 + (double)n_act)
             - lgamma_pos_c(a0 + b0 + (double)n_act) - base_b;
    }

    const int ld = (m <= MAX_N) ? (MAX_N + 1) : (m + 1);
    double log_W_st[MAX_N + 1], terms_st[MAX_N + 1], L_mid_st[MAX_N + 1];
    double L_pre_st[(MAX_N + 1) * (MAX_N + 1)], L_suf_st[(MAX_N + 1) * (MAX_N + 1)];
    double E_no_r_st[MAX_N], tr_arr_st[MAX_N], L_pm_st[MAX_N], E_no_rs_st[MAX_N], trs_arr_st[MAX_N];
    double *bb_heap = NULL;
    double *log_W = log_W_st, *terms = terms_st, *L_mid = L_mid_st;
    double *L_pre = L_pre_st, *L_suf = L_suf_st;
    double *E_no_r = E_no_r_st, *tr_arr = tr_arr_st, *L_pm = L_pm_st, *E_no_rs = E_no_rs_st, *trs_arr = trs_arr_st;
    if (m > MAX_N) {
        size_t mp1 = (size_t)(m + 1);
        size_t mp2 = mp1 * mp1;
        bb_heap = (double *)malloc((2u * mp2 + 3u * mp1 + 5u * (size_t)m) * sizeof(double));
        if (!bb_heap) return NAN;
        L_pre = bb_heap;
        L_suf = L_pre + mp2;
        log_W = L_suf + mp2;
        terms = log_W + mp1;
        L_mid = terms + mp1;
        E_no_r = L_mid + mp1;
        tr_arr = E_no_r + m;
        L_pm = tr_arr + m;
        E_no_rs = L_pm + m;
        trs_arr = E_no_rs + m;
    }

    for (int k = 0; k <= m; ++k) {
        log_W[k] = lgamma_pos_c(a0 + (double)k)
                 + lgamma_pos_c(b0 + (double)(n_act - k))
                 - lgamma_pos_c(a0 + b0 + (double)n_act)
                 - base_b;
    }

    for (int r = 0; r <= m; ++r) {
        for (int j = 0; j <= m; ++j) {
            L_pre[(size_t)r * ld + j] = NEG_INF;
            L_suf[(size_t)r * ld + j] = NEG_INF;
        }
    }
    L_pre[0] = 0.0;
    for (int r = 0; r < m; ++r) {
        L_pre[(r + 1) * ld + 0] = 0.0;
        for (int j = 1; j <= r + 1; ++j) {
            L_pre[(r + 1) * ld + j] = logaddexp_bb_c(L_pre[(size_t)r * ld + j], L_pre[(size_t)r * ld + (j - 1)] + ell[r]);
        }
    }
    L_suf[(size_t)m * ld + 0] = 0.0;
    for (int r = m - 1; r >= 0; --r) {
        L_suf[(size_t)r * ld + 0] = 0.0;
        for (int j = 1; j <= m - r; ++j) {
            L_suf[(size_t)r * ld + j] = logaddexp_bb_c(L_suf[(r + 1) * ld + j], L_suf[(r + 1) * ld + (j - 1)] + ell[r]);
        }
    }

    double mx = NEG_INF;
    for (int j = 0; j <= m; ++j) {
        double tv = log_W[m - j] + L_pre[(size_t)m * ld + j];
        terms[j] = tv;
        if (tv > mx) mx = tv;
    }
    double sum_e = 0.0;
    for (int j = 0; j <= m; ++j) sum_e += exp(terms[j] - mx);
    if (sum_e < 1e-300) sum_e = 1e-300;
    const double log_M = mx + log(sum_e);

    if (!want_grad && !want_hess) { free(bb_heap); return log_M; }

    for (int r = 0; r < m; ++r) {
        for (int j = 0; j < m; ++j) E_no_r[j] = NEG_INF;
        for (int j1 = 0; j1 <= r; ++j1) {
            double lp = L_pre[(size_t)r * ld + j1];
            if (lp <= -1e299) continue;
            for (int j2 = 0; j2 <= m - 1 - r; ++j2) {
                double ls = L_suf[(r + 1) * ld + j2];
                if (ls <= -1e299) continue;
                E_no_r[j1 + j2] = logaddexp_bb_c(E_no_r[j1 + j2], lp + ls);
            }
        }
        double mx_r = NEG_INF;
        for (int j = 0; j < m; ++j) {
            double tv = log_W[m - 1 - j] + ell[r] + E_no_r[j];
            tr_arr[j] = tv;
            if (tv > mx_r) mx_r = tv;
        }
        double sr = 0.0;
        for (int j = 0; j < m; ++j) sr += exp(tr_arr[j] - mx_r);
        double log_num = mx_r + log(sr > 1e-300 ? sr : 1e-300);
        double th = exp(log_num - log_M);
        if (th < 0.0) th = 0.0;
        if (th > 1.0) th = 1.0;
        out_theta1[r] = th;
    }

    if (!want_hess) { free(bb_heap); return log_M; }

    for (int r = 0; r < m; ++r) {
        out_H_ell[r * m + r] = out_theta1[r] * (1.0 - out_theta1[r]);
    }
    for (int r = 0; r < m; ++r) {
        for (int j = 0; j <= m; ++j) L_mid[j] = NEG_INF;
        L_mid[0] = 0.0;
        for (int s = r + 1; s < m; ++s) {
            for (int j = 0; j < s; ++j) L_pm[j] = NEG_INF;
            for (int j1 = 0; j1 <= r; ++j1) {
                double lp = L_pre[(size_t)r * ld + j1];
                if (lp <= -1e299) continue;
                for (int jm = 0; jm <= s - 1 - r; ++jm) {
                    double lm = L_mid[jm];
                    if (lm <= -1e299) continue;
                    L_pm[j1 + jm] = logaddexp_bb_c(L_pm[j1 + jm], lp + lm);
                }
            }
            for (int j = 0; j < m - 1; ++j) E_no_rs[j] = NEG_INF;
            for (int j12 = 0; j12 < s; ++j12) {
                double l12 = L_pm[j12];
                if (l12 <= -1e299) continue;
                for (int j3 = 0; j3 <= m - 1 - s; ++j3) {
                    double l3 = L_suf[(s + 1) * ld + j3];
                    if (l3 <= -1e299) continue;
                    E_no_rs[j12 + j3] = logaddexp_bb_c(E_no_rs[j12 + j3], l12 + l3);
                }
            }
            double mx_rs = NEG_INF;
            for (int j = 0; j < m - 1; ++j) {
                double tv = log_W[m - 2 - j] + ell[r] + ell[s] + E_no_rs[j];
                trs_arr[j] = tv;
                if (tv > mx_rs) mx_rs = tv;
            }
            double srs = 0.0;
            for (int j = 0; j < m - 1; ++j) srs += exp(trs_arr[j] - mx_rs);
            double log_num_rs = mx_rs + log(srs > 1e-300 ? srs : 1e-300);
            double th_rs = exp(log_num_rs - log_M);
            double cov_rs = th_rs - out_theta1[r] * out_theta1[s];
            out_H_ell[r * m + s] = cov_rs;
            out_H_ell[s * m + r] = cov_rs;

            for (int jm = s - r; jm >= 1; --jm) {
                L_mid[jm] = logaddexp_bb_c(L_mid[jm], L_mid[jm - 1] + ell[s]);
            }
        }
    }
    free(bb_heap);
    return log_M;
}

static int factor_sigma(int blocked,ice_wb_Dual *inverse,const double *v,int stride,int N,
        int n,const int *obs,const double *lat,double gamma,double *tmp) {
    for(int i=0;i<n;i++) tmp[i]=lat[obs[i]]+gamma*v[obs[i]];
    if(blocked){
        if(ice_wb_blocks(inverse,n,stride-1,tmp,v+(size_t)stride*N,N,obs,gamma)) return 1;
    } else if(ice_wb_base(inverse,n,stride-1,tmp,NULL,0)) return 1;
    for(int j=stride-1;j>=1;j--){
        const double *u=v+(size_t)j*N;
        int any=0;
        for(int i=0;i<n;i++){tmp[i]=sqrt(gamma)*u[obs[i]]; any|=tmp[i]!=0;}
        if(any && ice_wb_update(inverse,tmp,j==1?-1:1)) return 1;
    }
    return 0;
}

/* Beta mixture in log odds x. Conditional on x the indicators are
   independent Bernoullis, so the projected Hessian needs only p by p
   moments of the conditional score, never an m by m covariance.
   The log density is unimodal: its derivative divided by t(1-t)
   is decreasing, with t=logistic(x). Integrate outwards from the mode. */
static double bb_density(int m, double a, double b, const double *e,
                         double x, double *slope) {
    double t = exp(-fabs(x)), l = log1p(t);
    double d = x>0 ? (a*t-b)/(1+t) : (a-b*t)/(1+t);
    double f = (x>0 ? -b*x : a*x) - (a+b)*l;
    for(int i=0;i<m;i++) {
        double z=x>0 ? 1+t*e[i] : t+e[i];
        f+=log(z)-l;
        d+=t*(1-e[i])/((1+t)*z);
    }
    *slope=d;
    return f;
}
static double bb_marginal(int m,int n,double a,double b,const bb_miss_item_t *items,
                          double *ell,int grad,int hess,double *theta,double *H,
                          int p,const double *X) {
    if(n<=256 || !m) return eval_beta_binom_miss_dp_c(m,n,a,b,ell,grad,hess,theta,H);
    static const double nodes[]={.1252334085114689,.3678314989981802,.5873179542866175,
                                .7699026741943047,.9041172563704749,.9815606342467193};
    static const double weights[]={.2491470458134028,.2334925365383548,.2031674267230659,
                                  .1600783285433462,.1069393259953184,.0471753363865118};
    double norm=lgamma_pos_c(a+b)-lgamma_pos_c(a)-lgamma_pos_c(b);
    b+=n-m;
    double low=-48, high=48, deriv;
    for(int i=0;i<m;i++){
        low=fmin(low,ell[i]-48);
        ell[i]=exp(fmax(-700,ell[i]));
        theta[i]=0;
    }
    low=fmax(-748,low);
    double lo=low,hi=high;
    for(int i=0;i<52;i++){
        double x=(lo+hi)*.5;
        bb_density(m,a,b,ell,x,&deriv);
        if(deriv>0) lo=x; else hi=x;
    }
    double mode=(lo+hi)*.5, peak=bb_density(m,a,b,ell,mode,&deriv);
    double mass=0, *score=hess?H+(size_t)p*p:NULL, *mean=hess?score+p:NULL;
    if(hess) memset(H,0,((size_t)p*p+2u*p)*sizeof(double));
    for(int dir=-1;dir<=1;dir+=2){
        double edge=dir<0?low:high;
        double x=mode;
        for(;;){
            int tail=x==edge;
            double dx=edge-x;
            if(!tail){
                if(fabs(dx)>3) dx=3*dir;
                /* Bisect panels with large log variation to resolve narrow peaks. */
                while(bb_density(m,a,b,ell,x+dx,&deriv) <
                      bb_density(m,a,b,ell,x,&deriv)-6 && fabs(dx)>1e-12) dx*=.5;
            }
            for(int j=0;j<(tail?1:12);j++){
                double u=tail ? x : x+dx*.5*(1+(j%2?1:-1)*nodes[j/2]);
                double w=tail ? 1/(dir<0?a:b) : weights[j/2]*fabs(dx)*.5;
                w*=exp(bb_density(m,a,b,ell,u,&deriv)-peak);
                mass+=w;
                if(!grad && !hess) continue;
                double t=exp(-fabs(u));
                if(hess) memset(score,0,(size_t)p*sizeof(double));
                for(int i=0;i<m;i++){
                    double q=u>0 ? t*ell[i]/(1+t*ell[i]) : ell[i]/(t+ell[i]);
                    theta[i]+=w*q;
                    if(!hess) continue;
                    const double *r=X+(size_t)items[i].run_s*p;
                    double g=items[i].gc;
                    for(int k=0;k<p;k++){
                        score[k]+=q*g*r[k];
                        for(int l=0;l<p;l++) H[(size_t)k*p+l]+=w*q*(1-q)*g*g*r[k]*r[l];
                    }
                }
                if(hess) for(int k=0;k<p;k++){
                    mean[k]+=w*score[k];
                    for(int l=0;l<p;l++) H[(size_t)k*p+l]+=w*score[k]*score[l];
                }
            }
            if(tail) break;
            x=fabs(dx)>=fabs(edge-x) ? edge : x+dx;
            if(bb_density(m,a,b,ell,x,&deriv)<peak-55) break;
        }
    }
    for(int i=0;i<m;i++) theta[i]/=mass;
    if(hess) for(int k=0;k<p;k++) for(int l=0;l<p;l++)
        H[(size_t)k*p+l]=(H[(size_t)k*p+l]-mean[k]*mean[l]/mass)/mass;
    return norm+peak+log(mass);
}

static double eval_protein_obj_grad_hess_v8_c(
    ice_summary *summary,const ice_quad *quad,
    ice_wb_Dual *dual, double *precision_X, double *workspace, double *cache, int p,
    const double *b_vec,
    const double *X_des,
    int has_ridge,
    double ridge_prec,
    int n_obs,
    const int *obs_idx,
    const int *pos_in_obs,
    const int *active,
    const double *eta_obs_g,
    const double *offset_g,         /* N or NULL */
    const double *d_lat_g,          /* N: tau_sq + v_off[s] */
    const double *Sigma_inv,
    double const_term1,
    const double *J_c,
    const double *v_post_obs,
    const double *Y_p,
    const double *Q_p,
    const double *alpha_p,
    const double *pi_p,
    const double *sig2_p,
    int Ku,
    int N,
    int use_ascertainment,
    double rho_eff,
    double bb_alpha,
    double bb_beta,
    const double *dpc_alpha,
    const double *dpc_beta,
    const double *dpc_pi0,
    const double *decoy_mu,
    const double *decoy_var,
    const double *gh_z,
    const double *gh_log_w,
    int Q,
    int exact_hess,
    double *out_g,
    double *out_H, ortho_info *extra
) {
    if(summary && !summary->direct && exact_hess){
        double value=ice_moment_fit(summary,quad,b_vec,n_obs,obs_idx,precision_X,eta_obs_g,
            d_lat_g[0],const_term1,v_post_obs,Y_p,alpha_p,sig2_p,Ku,N,
            use_ascertainment,rho_eff,dpc_alpha,gh_z,gh_log_w,
            has_ridge?ridge_prec:0,out_g,out_H,extra);
        if(isfinite(value)) return value;
        summary->direct=1;
        if(extra){
            memset(extra->influence,0,(size_t)N*sizeof(double));
            memset(extra->hat,0,(size_t)N*sizeof(double));
            extra->sand=0; extra->collapsed=0;
        }
    }
    /* Fast bit-exact delegation to Wave-7 kernel when no PTM offset and no Beta-Binomial active */
    if (!extra && !dual && offset_g == NULL && !(bb_alpha > 0.0)) {
        int all_same_tau = 1;
        double t0 = d_lat_g[0];
        for (int s = 1; s < N; ++s) {
            if (d_lat_g[s] != t0) { all_same_tau = 0; break; }
        }
        if (all_same_tau) {
            return eval_protein_obj_grad_hess_pooled_c(
                p, b_vec, X_des, has_ridge, ridge_prec, n_obs, obs_idx, pos_in_obs, active,
                eta_obs_g, Sigma_inv, const_term1, t0, J_c, v_post_obs,
                Y_p, Q_p, alpha_p, pi_p, sig2_p, Ku, N, use_ascertainment, rho_eff,
                dpc_alpha, dpc_beta, dpc_pi0, decoy_mu, decoy_var, gh_z, gh_log_w, Q,
                exact_hess, out_g, out_H
            );
        }
    }

    double grad_st[MAX_N], *grad_work = grad_st;
    double mu_phys_st[MAX_N], diff_o_st[MAX_N], Sinv_d_st[MAX_N];
    double ell_arr_st[MAX_N], theta1_st[MAX_N], H_ell_st[MAX_N * MAX_N];
    double gs_arr_st[MAX_N], ps_arr_st[MAX_N];
    double ell_a_st[MAX_N], theta1_a_st[MAX_N], H_ell_a_st[MAX_N * MAX_N];
    bb_miss_item_t bb_items_st[MAX_N], asc_items_st[MAX_N];

    double *ev8_d_heap = NULL;
    bb_miss_item_t *ev8_b_heap = NULL;
    double *mu_phys = mu_phys_st, *diff_o = diff_o_st, *Sinv_d = Sinv_d_st;
    double *ell_arr = ell_arr_st, *theta1 = theta1_st, *H_ell = H_ell_st;
    double *gs_arr = gs_arr_st, *ps_arr = ps_arr_st;
    double *ell_a = ell_a_st, *theta1_a = theta1_a_st, *H_ell_a = H_ell_a_st;
    bb_miss_item_t *bb_items = bb_items_st, *asc_items = asc_items_st;
    if (out_g) memset(out_g, 0, (size_t)p * sizeof(double));
    if (out_H) memset(out_H, 0, (size_t)p * (size_t)p * sizeof(double));
    if (N > MAX_N) {
        size_t nn = bb_alpha>0 && exact_hess && out_H ?
            (N<=256 ? (size_t)N*N : 65536u+(size_t)p*p+2u*p) : 0;
        if(!workspace) {
        ev8_d_heap = (double *)malloc((nn + 10u * (size_t)N) * sizeof(double));
        ev8_b_heap = (bb_miss_item_t *)malloc(2u * (size_t)N * sizeof(bb_miss_item_t));
        if (!ev8_d_heap || !ev8_b_heap) { free(ev8_d_heap); free(ev8_b_heap); return NAN; }
        }
        H_ell = H_ell_a = workspace ? workspace : ev8_d_heap;
        mu_phys = H_ell_a + nn;
        diff_o = mu_phys + N;
        Sinv_d = diff_o + N;
        ell_arr = Sinv_d + N;
        theta1 = ell_arr + N;
        gs_arr = theta1 + N;
        ps_arr = gs_arr + N;
        ell_a = ps_arr + N;
        theta1_a = ell_a + N;
        grad_work = theta1_a + N;
        bb_items = workspace ? (bb_miss_item_t *)(grad_work+N) : ev8_b_heap;
        asc_items = bb_items + N;
    }

    int n_act = 0;
    for (int s = 0; s < N; ++s) {
        if (active[s]) n_act++;
        double ms = 0.0;
        for (int j = 0; j < p; ++j) ms += X_des[(size_t)s * p + j] * b_vec[j];
        mu_phys[s] = (offset_g != NULL && active[s]) ? (ms + offset_g[s]) : ms;
    }
    for (int a = 0; a < n_obs; ++a) {
        int sa = obs_idx[a];
        diff_o[a] = eta_obs_g[sa] - mu_phys[sa];
    }
    double quad1 = 0.0;
    if (dual) {
        ice_wb_apply(dual,diff_o,Sinv_d);
        quad1=ice_wb_dot(n_obs,diff_o,Sinv_d);
        if(!cache && (out_g||out_H)) for(int j=0;j<p;j++){
            for(int i=0;i<n_obs;i++)diff_o[i]=X_des[obs_idx[i]*p+j];
            ice_wb_apply(dual,diff_o,precision_X+(size_t)j*n_obs);
        }
    } else for (int a = 0; a < n_obs; ++a) {
        double acc = 0.0;
        for (int bb = 0; bb < n_obs; ++bb) acc += Sigma_inv[(size_t)a * n_obs + bb] * diff_o[bb];
        Sinv_d[a] = acc;
        quad1 += diff_o[a] * acc;
    }
    double ll_tot = const_term1 - 0.5 * quad1;
    if (out_g) memset(out_g, 0, (size_t)p * sizeof(double));
    if (out_H) memset(out_H, 0, (size_t)p * (size_t)p * sizeof(double));

    /* The observed Gaussian information X' Sigma^-1 X is fixed.
       Accumulate once in the original order. Keep the compensated
       residual quadratic and the individual HC2 scores unchanged. */
    double *fixed = cache && p==2 && out_H ? cache + 4u*(size_t)N : NULL;
    int reuse = fixed && isfinite(fixed[0]);
    if (reuse) memcpy(out_H, fixed, 4*sizeof(double));
    if (out_g || out_H) {
        for (int a = 0; a < n_obs; ++a) {
            int sa = obs_idx[a];
            if (out_g) {
                for (int j = 0; j < p; ++j) out_g[j] += X_des[(size_t)sa * p + j] * Sinv_d[a];
            }
            if(extra){
                for(int j=0;j<p;j++){
                    grad_work[j]=0;
                    if(dual)grad_work[j]=precision_X[(size_t)j*n_obs+a];
                    else for(int l=0;l<n_obs;l++)
                        grad_work[j]+=Sigma_inv[(size_t)a*n_obs+l]*X_des[(size_t)obs_idx[l]*p+j];
                }
                ortho_meat(extra,sa,X_des+(size_t)sa*p,grad_work,Sinv_d[a]);
            }
            if (reuse) continue;
            if(out_H && dual) {
                for(int j=0;j<p;j++)for(int k=0;k<p;k++)
                    out_H[(size_t)j * p +k]+=X_des[(size_t)sa * p +j]*precision_X[(size_t)k*n_obs+a];
            } else if (out_H) {
                for (int bb = 0; bb < n_obs; ++bb) {
                    int sb = obs_idx[bb];
                    double w_ab = Sigma_inv[(size_t)a * n_obs + bb];
                    if (fabs(w_ab) > 0.0) {
                        for (int j = 0; j < p; ++j) {
                            double xaj = X_des[(size_t)sa * p + j] * w_ab;
                            for (int k = 0; k < p; ++k) out_H[(size_t)j * p + k] += xaj * X_des[(size_t)sb * p + k];
                        }
                    }
                }
            }
        }
    }

    if (fixed && !reuse) memcpy(fixed, out_H, 4*sizeof(double));

    const int use_bb = (bb_alpha > 0.0 && bb_beta > 0.0);
    /* Long singleton fits subtract two nearly equal objectives.
       Compensate the generic quadrature sum as well as the fast path. */
    double ll_error = 0;
    int m_miss = 0;

    for (int s = 0; s < N; ++s) {
        if (!active[s]) continue;
        int pos_o = pos_in_obs[s];
        int ho = (pos_o >= 0);
        if (ho && Ku==1 && !Q_p && isfinite(Y_p[s])) continue;
        double c_s = ho ? (mu_phys[s] + d_lat_g[s] * Sinv_d[pos_o]) : mu_phys[s];
        double vp_s = ho ? v_post_obs[pos_o] : d_lat_g[s];
        double dm_s = (decoy_mu != NULL) ? decoy_mu[s] : 0.0;
        double dv_s = (decoy_var != NULL) ? decoy_var[s] : 1.0;

        int has_soft_s = 0;
        if (!ho && Q_p != NULL) {
            for (int u = 0; u < Ku; ++u) {
                size_t idx = (size_t)u * (size_t)N + (size_t)s;
                if (isfinite(Y_p[idx]) && Q_p[idx] > 0.0) { has_soft_s = 1; break; }
            }
        }

        double ll2 = 0.0, gc = 0.0, hc = 0.0;
        /* Within one fit vp, observations and all ion parameters are
           fixed. Reuse exact curvature only, including the HC2 replay. */
        double *slot = cache && exact_hess ? cache + 4u*(size_t)s : NULL;
        if (slot && isfinite(slot[0]) && !memcmp(slot, &c_s, sizeof c_s)) {
            ll2 = slot[1]; gc = slot[2]; hc = slot[3];
        } else {
            eval_term2_pooled_c(quad, ll_tot, c_s, vp_s, ho, Y_p, Q_p, alpha_p, pi_p, sig2_p, Ku, s, N,
                            rho_eff, dpc_alpha[s], dpc_beta[s], dpc_pi0[s], dm_s, dv_s,
                            gh_z, gh_log_w, Q, exact_hess, &ll2, &gc, &hc);
            if (slot) {
                slot[0] = c_s; slot[1] = ll2; slot[2] = gc; slot[3] = hc;
            }
        }

        if (use_bb && !ho && !has_soft_s) {
            bb_items[m_miss].ell = ll2;
            bb_items[m_miss].gc = gc;
            bb_items[m_miss].hc = hc;
            bb_items[m_miss].run_s = s;
            m_miss++;
        } else {
            if (dual && Ku == 1 && N > MAX_N) {
                double term = ll2 - ll_error, total = ll_tot + term;
                ll_error = (total - ll_tot) - term;
                ll_tot = total;
            } else {
                ll_tot += ll2;
            }
            if ((out_g || out_H) && (gc != 0.0 || hc != 0.0)) {
                double *dc_db = grad_work;
                if (ho && dual) {
                    for(int j=0;j<p;j++)
                        dc_db[j]=X_des[(size_t)s * p +j]-d_lat_g[s]*precision_X[(size_t)j*n_obs+pos_o];
                } else if (ho) {
                    for (int j = 0; j < p; ++j) {
                        double acc = 0.0;
                        for (int bb = 0; bb < n_obs; ++bb) acc += J_c[(size_t)pos_o * n_obs + bb] * X_des[obs_idx[bb] * p + j];
                        dc_db[j] = acc;
                    }
                } else {
                    for (int j = 0; j < p; ++j) dc_db[j] = X_des[(size_t)s * p + j];
                }
                if(extra){
                    for(int j=0;j<p;j++)extra->work[j]=hc*dc_db[j];
                    ortho_meat(extra,s,dc_db,extra->work,gc);
                }
                if (out_g) {
                    for (int j = 0; j < p; ++j) out_g[j] += gc * dc_db[j];
                }
                if (out_H) {
                    for (int j = 0; j < p; ++j)
                        for (int k = 0; k < p; ++k)
                            out_H[(size_t)j * p + k] += hc * dc_db[j] * dc_db[k];
                }
            }
        }
    }

    if (use_bb) {
        if (n_act<=256 && m_miss >= 2) {
            qsort(bb_items, (size_t)m_miss, sizeof(bb_miss_item_t), cmp_bb_miss_item);
        }
        memset(ell_arr, 0, (size_t)N * sizeof(double));
        memset(theta1, 0, (size_t)N * sizeof(double));

        for (int r = 0; r < m_miss; ++r) ell_arr[r] = bb_items[r].ell;
        int wg = (out_g != NULL || out_H != NULL) ? 1 : 0;
        int wh = (out_H != NULL && exact_hess) ? 1 : 0;
        double ll_bb = bb_marginal(m_miss, n_act, bb_alpha, bb_beta, bb_items, ell_arr, wg, wh, theta1, H_ell, p, X_des
        );
        if (!isfinite(ll_bb)) { free(ev8_d_heap); free(ev8_b_heap); return NAN; }
        ll_tot += ll_bb;

        if (wg && m_miss > 0) {
            for (int r = 0; r < m_miss; ++r) {
                int sr = bb_items[r].run_s;
                double gr_eff = theta1[r] * bb_items[r].gc;
                double hr_diag = theta1[r] * bb_items[r].hc;
                if (!exact_hess && hr_diag < 0.0) hr_diag = 0.0;
                if(extra){
                    for(int j=0;j<p;j++)extra->work[j]=hr_diag*X_des[(size_t)sr*p+j];
                    ortho_meat(extra,sr,X_des+(size_t)sr*p,extra->work,gr_eff);
                }
                if (out_g && gr_eff != 0.0) {
                    for (int j = 0; j < p; ++j) out_g[j] += gr_eff * X_des[(size_t)sr * p + j];
                }
                if (out_H && hr_diag != 0.0) {
                    for (int j = 0; j < p; ++j)
                        for (int k = 0; k < p; ++k)
                            out_H[(size_t)j * p + k] += hr_diag * X_des[(size_t)sr * p + j] * X_des[(size_t)sr * p + k];
                }
            }
            if (wh) {
                if(n_act>256 && m_miss) {
                    for(size_t k=0;k<(size_t)p*p;k++) out_H[k]-=H_ell[k];
                } else for (int r = 0; r < m_miss; ++r) {
                    int sr = bb_items[r].run_s;
                    double gr = bb_items[r].gc;
                    if (gr == 0.0) continue;
                    for (int t = 0; t < m_miss; ++t) {
                        int st = bb_items[t].run_s;
                        double gt = bb_items[t].gc;
                        double h_cov = -H_ell[r * m_miss + t] * gr * gt;
                        if (h_cov != 0.0) {
                            for (int j = 0; j < p; ++j) {
                                double xrj = h_cov * X_des[(size_t)sr * p + j];
                                for (int k = 0; k < p; ++k) {
                                    out_H[(size_t)j * p + k] += xrj * X_des[(size_t)st * p + k];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (use_ascertainment && Ku > 0) {
        const double LOG_P00_CAP = -1e-12;
        const double w_frail_asc = (Ku >= 2 && rho_eff > 0.0)
                                   ? (1.0 / (1.0 + ((double)(Ku - 1)) * rho_eff))
                                   : 1.0;
        for (int u = 0; u < Ku; ++u) {
            double p_i = (pi_p != NULL && isfinite(pi_p[u])) ? pi_p[u] : 1.0;
            if (p_i < 0.20) p_i = 0.20;
            if (p_i > 1.00) p_i = 1.00;

            if (!use_bb) {
                double log_p00 = 0.0;
                for (int s = 0; s < N; ++s) {
                    gs_arr[s] = 0.0;
                    ps_arr[s] = 0.0;
                    if (!active[s]) continue;
                    double sig2 = sig2_p[(size_t)u * (size_t)N + (size_t)s];
                    if (!(isfinite(sig2) && sig2 > 1e-12)) sig2 = 1e-4;
                    double v_m = sig2 + p_i * p_i * d_lat_g[s];
                    double denom = sqrt(1.0 + dpc_beta[s] * dpc_beta[s] * v_m);
                    double tb = dpc_beta[s] / denom;
                    double ta = dpc_alpha[s] / denom;
                    double z = ta + tb * (alpha_p[u] + p_i * mu_phys[s]);
                    double pm = 0.0, log_pm = 0.0;
                    eval_pmiss_and_log(z, dpc_pi0[s], &pm, &log_pm);
                    log_p00 += log_pm;
                    /* Every remaining factor is a probability <= 1. */
                    if(N>128 && log_p00 < -60){log_p00=-INFINITY;break;}
                    if (pm > 1e-300 && (out_g || out_H)) {
                        double r = (1.0 - dpc_pi0[s]) * norm_pdf(z) / pm;
                        double tbp = tb * p_i;
                        gs_arr[s] = -tbp * r;
                        ps_arr[s] = -tbp * tbp * r * (r - z);
                    }
                }
                if (log_p00 >= LOG_P00_CAP) {
                    ll_tot -= w_frail_asc * log(-expm1(LOG_P00_CAP));
                } else if (log_p00 > -700.0) {
                    double one_minus_p00 = -expm1(log_p00);
                    double p00 = exp(log_p00);
                    ll_tot -= w_frail_asc * log(one_minus_p00);
                    if (out_g || out_H) {
                        double eta_a = p00 / one_minus_p00;
                        double *g_beta = grad_work;
                        memset(g_beta, 0, (size_t)p * sizeof(double));
                        for (int s = 0; s < N; ++s) {
                            if (!active[s]) continue;
                            if (gs_arr[s] != 0.0) {
                                if (extra) ortho_meat(extra, s, X_des+(size_t)s*p, NULL, w_frail_asc*eta_a*gs_arr[s]);
                                for (int j = 0; j < p; ++j) g_beta[j] += gs_arr[s] * X_des[(size_t)s * p + j];
                            }
                            if (out_H) {
                                double h_asc_d = -w_frail_asc * eta_a * ps_arr[s];
                                if (exact_hess || h_asc_d > 0.0) {
                                    for (int j = 0; j < p; ++j)
                                        for (int k = 0; k < p; ++k)
                                            out_H[(size_t)j * p + k] += h_asc_d * X_des[(size_t)s * p + j] * X_des[(size_t)s * p + k];
                                }
                            }
                        }
                        if (out_g) {
                            for (int j = 0; j < p; ++j) out_g[j] += w_frail_asc * eta_a * g_beta[j];
                        }
                        if (out_H && exact_hess) {
                            double c_gg = w_frail_asc * eta_a * (1.0 + eta_a);
                            for (int j = 0; j < p; ++j)
                                for (int k = 0; k < p; ++k)
                                    out_H[(size_t)j * p + k] -= c_gg * g_beta[j] * g_beta[k];
                        }
                    }
                }
            } else {
                int n_act_u = 0;
                for (int s = 0; s < N; ++s) {
                    if (!active[s]) continue;
                    double sig2 = sig2_p[(size_t)u * (size_t)N + (size_t)s];
                    if (!(isfinite(sig2) && sig2 > 1e-12)) sig2 = 1e-4;
                    double v_m = sig2 + p_i * p_i * d_lat_g[s];
                    double denom = sqrt(1.0 + dpc_beta[s] * dpc_beta[s] * v_m);
                    double tb = dpc_beta[s] / denom;
                    double ta = dpc_alpha[s] / denom;
                    double z = ta + tb * (alpha_p[u] + p_i * mu_phys[s]);
                    double pm = 0.0, log_pm = 0.0;
                    eval_pmiss_and_log(z, dpc_pi0[s], &pm, &log_pm);
                    double gs_s = 0.0, ps_s = 0.0;
                    if (pm > 1e-300 && (out_g || out_H)) {
                        double r = (1.0 - dpc_pi0[s]) * norm_pdf(z) / pm;
                        double tbp = tb * p_i;
                        gs_s = -tbp * r;
                        ps_s = -tbp * tbp * r * (r - z);
                    }
                    asc_items[n_act_u].ell = log_pm;
                    asc_items[n_act_u].gc = gs_s;
                    asc_items[n_act_u].hc = ps_s;
                    asc_items[n_act_u].run_s = s;
                    n_act_u++;
                }
                if (n_act_u<=256 && n_act_u >= 2) {
                    qsort(asc_items, (size_t)n_act_u, sizeof(bb_miss_item_t), cmp_bb_miss_item);
                }
                memset(ell_a, 0, (size_t)N * sizeof(double));
                memset(theta1_a, 0, (size_t)N * sizeof(double));

                for (int r = 0; r < n_act_u; ++r) ell_a[r] = asc_items[r].ell;
                int wg_a = (out_g != NULL || out_H != NULL) ? 1 : 0;
                int wh_a = (out_H != NULL && exact_hess) ? 1 : 0;
                double log_p00 = bb_marginal(n_act_u, n_act_u, bb_alpha, bb_beta, asc_items, ell_a, wg_a, wh_a, theta1_a, H_ell_a, p, X_des
                );
                if (!isfinite(log_p00)) { free(ev8_d_heap); free(ev8_b_heap); return NAN; }
                if (log_p00 >= LOG_P00_CAP) {
                    ll_tot -= w_frail_asc * log(-expm1(LOG_P00_CAP));
                } else if (log_p00 > -700.0) {
                    double one_minus_p00 = -expm1(log_p00);
                    double p00 = exp(log_p00);
                    ll_tot -= w_frail_asc * log(one_minus_p00);
                    if (out_g || out_H) {
                        double eta_a = p00 / one_minus_p00;
                        double *g_beta = grad_work;
                        memset(g_beta, 0, (size_t)p * sizeof(double));
                        for (int r = 0; r < n_act_u; ++r) {
                            int sr = asc_items[r].run_s;
                            double gs_eff = theta1_a[r] * asc_items[r].gc;
                            if (gs_eff != 0.0) {
                                if (extra) ortho_meat(extra, sr, X_des+(size_t)sr*p, NULL, w_frail_asc*eta_a*gs_eff);
                                for (int j = 0; j < p; ++j) g_beta[j] += gs_eff * X_des[(size_t)sr * p + j];
                            }
                            if (out_H) {
                                double h_asc_d = -w_frail_asc * eta_a * theta1_a[r] * asc_items[r].hc;
                                if (exact_hess || h_asc_d > 0.0) {
                                    for (int j = 0; j < p; ++j)
                                        for (int k = 0; k < p; ++k)
                                            out_H[(size_t)j * p + k] += h_asc_d * X_des[(size_t)sr * p + j] * X_des[(size_t)sr * p + k];
                                }
                            }
                        }
                        if (out_g) {
                            for (int j = 0; j < p; ++j) out_g[j] += w_frail_asc * eta_a * g_beta[j];
                        }
                        if (out_H && exact_hess) {
                            if(n_act_u>256){
                                for(size_t k=0;k<(size_t)p*p;k++) out_H[k]-=w_frail_asc*eta_a*H_ell_a[k];
                            } else for (int r = 0; r < n_act_u; ++r) {
                                int sr = asc_items[r].run_s;
                                double gr = asc_items[r].gc;
                                if (gr == 0.0) continue;
                                for (int t = 0; t < n_act_u; ++t) {
                                    int st = asc_items[t].run_s;
                                    double gt = asc_items[t].gc;
                                    double h_cov_a = -w_frail_asc * eta_a * H_ell_a[r * n_act_u + t] * gr * gt;
                                    if (h_cov_a != 0.0) {
                                        for (int j = 0; j < p; ++j) {
                                            double xrj = h_cov_a * X_des[(size_t)sr * p + j];
                                            for (int k = 0; k < p; ++k) {
                                                out_H[(size_t)j * p + k] += xrj * X_des[(size_t)st * p + k];
                                            }
                                        }
                                    }
                                }
                            }
                            double c_gg = w_frail_asc * eta_a * (1.0 + eta_a);
                            for (int j = 0; j < p; ++j)
                                for (int k = 0; k < p; ++k)
                                    out_H[(size_t)j * p + k] -= c_gg * g_beta[j] * g_beta[k];
                        }
                    }
                }
            }
        }
    }

    if (has_ridge) {
        double dv = b_vec[p - 1];
        ll_tot -= 0.5 * ridge_prec * dv * dv;
        if (out_g) out_g[p - 1] -= ridge_prec * dv;
        if (out_H) out_H[(p - 1) * p + (p - 1)] += ridge_prec;
    }
    free(ev8_d_heap);
    free(ev8_b_heap);
    return ll_tot;
}

int ice_eval_single_ptm_obj_grad_hess_v8_c(
    int p,
    const double *b_vec,
    const double *X_des,
    int has_ridge,
    double ridge_prec,
    int N,
    const double *eta_obs_g,
    const int *obs_runs_g,
    const double *V_tech_g,
    double tau_sq,
    double gamma_scale,
    const double *offset_g,         /* N or NULL */
    const double *offset_var_g,     /* N or NULL */
    double bb_alpha,
    double bb_beta,
    const double *Y_ion_g,
    const double *Q_sub_g,
    const double *alpha_ion_g,
    const double *pi_ion_g,
    const double *sigma2_cell_g,
    const int *keep_ion_g,
    int K,
    int use_ascertainment,
    double rho_miss,
    const double *dpc_alpha,
    const double *dpc_beta,
    const double *dpc_pi0,
    const double *decoy_mu,
    const double *decoy_var,
    const double *gh_z,
    const double *gh_log_w,
    int Q,
    int exact_hess,
    double *out_ll,
    double *out_g,
    double *out_H
) {
    if (!b_vec || !X_des || !eta_obs_g || !obs_runs_g || !V_tech_g || !Y_ion_g ||
        !alpha_ion_g || !sigma2_cell_g || !keep_ion_g || !dpc_alpha || !dpc_beta ||
        !dpc_pi0 || !gh_z || !gh_log_w || !out_ll ||
        p < 1 || p > N || N < 2 || N > MAX_N_LIMIT || K < 1 || Q < 1 || Q > MAX_GH_Q ||
        !(isfinite(tau_sq) && tau_sq > 1e-12) || !(isfinite(gamma_scale) && gamma_scale >= 0.0) ||
        !(isfinite(rho_miss) && rho_miss >= 0.0 && rho_miss <= 0.95) ||
        !(isfinite(bb_alpha) && bb_alpha >= 0.0) ||
        (bb_alpha > 0.0 && !(isfinite(bb_beta) && bb_beta > 0.0)) ||
        (has_ridge && !(isfinite(ridge_prec) && ridge_prec >= 0.0))) {
        return -1;
    }
    for (int j = 0; j < p; ++j) if (!isfinite(b_vec[j])) return -1;
    for (size_t idx = 0; idx < (size_t)N * p; ++idx) if (!isfinite(X_des[idx])) return -1;
    for (size_t idx = 0; idx < (size_t)N * N; ++idx) if (!isfinite(V_tech_g[idx])) return -1;
    for (int s = 0; s < N; ++s) {
        if (!(isfinite(dpc_alpha[s]) && isfinite(dpc_beta[s]) && isfinite(dpc_pi0[s]) &&
              dpc_pi0[s] >= 0.0 && dpc_pi0[s] < 1.0)) return -1;
        if (offset_g != NULL && isinf(offset_g[s])) return -1;
        if (offset_var_g != NULL && (isinf(offset_var_g[s]) || offset_var_g[s] < 0.0)) return -1;
    }
    if (Q_sub_g != NULL) {
        if (!decoy_mu || !decoy_var) return -1;
        for (int s = 0; s < N; ++s) {
            if (!(isfinite(decoy_mu[s]) && isfinite(decoy_var[s]) && decoy_var[s] > 1e-6)) return -1;
        }
    }

    int active_st[MAX_N], obs_idx_st[MAX_N], pos_in_obs_st[MAX_N];
    double d_lat_g_st[MAX_N], Sigma_obs_st[MAX_N * MAX_N], Sigma_inv_st[MAX_N * MAX_N], J_c_st[MAX_N * MAX_N], v_post_obs_st[MAX_N];
    int *ws_i_heap = NULL;
    double *ws_d_heap = NULL;
    int *active = active_st, *obs_idx = obs_idx_st, *pos_in_obs = pos_in_obs_st;
    double *d_lat_g = d_lat_g_st, *Sigma_obs = Sigma_obs_st, *Sigma_inv = Sigma_inv_st, *J_c = J_c_st, *v_post_obs = v_post_obs_st;
    if (N > MAX_N) {
        size_t nn = (size_t)N * (size_t)N;
        ws_i_heap = (int *)malloc(3u * (size_t)N * sizeof(int));
        ws_d_heap = (double *)malloc((3u * nn + 2u * (size_t)N) * sizeof(double));
        if (!ws_i_heap || !ws_d_heap) { free(ws_i_heap); free(ws_d_heap); return -2; }
        active = ws_i_heap; obs_idx = active + N; pos_in_obs = obs_idx + N;
        Sigma_obs = ws_d_heap; Sigma_inv = Sigma_obs + nn; J_c = Sigma_inv + nn; d_lat_g = J_c + nn; v_post_obs = d_lat_g + N;
    }
    int n_obs = 0, n_act = 0;
    for (int s = 0; s < N; ++s) {
        pos_in_obs[s] = -1;
        int off_ok = (offset_g == NULL) || isfinite(offset_g[s]);
        double voff = (offset_var_g != NULL && isfinite(offset_var_g[s]) && offset_var_g[s] > 0.0)
                      ? offset_var_g[s] : 0.0;
        d_lat_g[s] = tau_sq + voff;
        if (!off_ok) {
            active[s] = 0;
            continue;
        }
        active[s] = 1;
        n_act++;
        if (obs_runs_g[s] && isfinite(eta_obs_g[s])) {
            pos_in_obs[s] = n_obs;
            obs_idx[n_obs++] = s;
        }
    }
    if (n_obs < 1 || n_act < 2) { free(ws_i_heap); free(ws_d_heap); return -1; }

    double logdet_Sigma = 0.0;
    for (int a = 0; a < n_obs; ++a) {
        int sa = obs_idx[a];
        for (int bb = 0; bb < n_obs; ++bb) {
            int sb = obs_idx[bb];
            double val = gamma_scale * V_tech_g[(size_t)sa * N + sb];
            if (a == bb) val += d_lat_g[sa];
            Sigma_obs[(size_t)a * n_obs + bb] = val;
        }
    }
    if (inv_and_logdet_spd(n_obs, Sigma_obs, Sigma_inv, &logdet_Sigma) != 0) {
        free(ws_i_heap); free(ws_d_heap);
        return -2;
    }

    size_t KN = 0, kbytes = 0;
    if (checked_mul_size((size_t)K, (size_t)N, &KN) != 0 ||
        checked_mul_size(KN, sizeof(double), &kbytes) != 0) {
        free(ws_i_heap); free(ws_d_heap);
        return -2;
    }
    double *Y_p = (double *)malloc(kbytes);
    double *Q_p = (Q_sub_g != NULL) ? (double *)malloc(kbytes) : NULL;
    double *sig2_p = (double *)malloc(kbytes);
    double *alpha_p = (double *)malloc((size_t)K * sizeof(double));
    double *pi_p = (pi_ion_g != NULL) ? (double *)malloc((size_t)K * sizeof(double)) : NULL;
    if (!Y_p || !sig2_p || !alpha_p || (Q_sub_g && !Q_p) || (pi_ion_g && !pi_p)) {
        free(ws_i_heap); free(ws_d_heap);
        free(Y_p); free(Q_p); free(sig2_p); free(alpha_p); free(pi_p);
        return -2;
    }
    int Ku = pool_protein_ions_sym_c(
        Y_ion_g, Q_sub_g, alpha_ion_g, pi_ion_g, sigma2_cell_g, NULL, keep_ion_g, 0, K, N,
        Y_p, Q_p, alpha_p, pi_p, sig2_p, NULL, NULL, NULL
    );
    if (Ku < 0) {
        free(ws_i_heap); free(ws_d_heap);
        free(Y_p); free(Q_p); free(sig2_p); free(alpha_p); free(pi_p);
        return -2;
    }
    double rho_col = 0.0;
    if (compute_collinearity_rho_c(Y_p, Q_p, sig2_p, Ku, N, NULL, &rho_col) != 0) {
        free(ws_i_heap); free(ws_d_heap);
        free(Y_p); free(Q_p); free(sig2_p); free(alpha_p); free(pi_p);
        return -2;
    }
    double rho_eff = (rho_col > rho_miss) ? rho_col : rho_miss;

    double const_term1 = -0.5 * ((double)n_obs * log(6.2831853071795864769) + logdet_Sigma);
    for (int a = 0; a < n_obs; ++a) {
        double da = d_lat_g[obs_idx[a]];
        double vp = da - (da * da) * Sigma_inv[(size_t)a * n_obs + a];
        v_post_obs[a] = (vp > 1e-12) ? vp : 1e-12;
        for (int bb = 0; bb < n_obs; ++bb) {
            J_c[(size_t)a * n_obs + bb] = ((a == bb) ? 1.0 : 0.0) - da * Sigma_inv[(size_t)a * n_obs + bb];
        }
    }
    *out_ll = eval_protein_obj_grad_hess_v8_c(NULL,NULL, NULL, NULL, NULL, NULL,
        p, b_vec, X_des, has_ridge, ridge_prec, n_obs, obs_idx, pos_in_obs, active,
        eta_obs_g, offset_g, d_lat_g, Sigma_inv, const_term1, J_c, v_post_obs,
        Y_p, Q_p, alpha_p, pi_p, sig2_p, Ku, N, use_ascertainment, rho_eff,
        bb_alpha, bb_beta, dpc_alpha, dpc_beta, dpc_pi0, decoy_mu, decoy_var,
        gh_z, gh_log_w, Q, exact_hess, out_g, out_H, NULL
    );
    free(ws_i_heap); free(ws_d_heap);
    free(Y_p); free(Q_p); free(sig2_p); free(alpha_p); free(pi_p);
    return isfinite(*out_ll) ? 0 : -2;
}

/* Repeat only the canonical ion pooling for an opt-in snapshot. No solver
   outputs enter this buffer. Offsets refer to the caller's covariance block.
   Size in doubles is 5*G + M*(1+2*N). */
int ice_de_snapshot(int layout, int G, int N, int M, const double *y,
                    const double *alpha, const double *variance, const int *keep,
                    const int *start, const int *end, const double *tech,
                    double rho, const double *rho_g, double *state) {
    if (G < 0 || N <= 0 || M < 0 || !y || !alpha || !variance || !keep ||
        !start || !end || !state) return -1;
    for (int g=0; g<G; ++g) {
        int s=start[g], e=end[g];
        if (s<0 || e<=s || e>M) return -1;
        int k=e-s;
        size_t width=1+2*(size_t)N;
        double *a=state+5*(size_t)G+s*width;
        double *Y=a+k, *V=Y+(size_t)k*N;
        int n=pool_protein_ions_sym_c(y,NULL,alpha,NULL,variance,NULL,keep,
                                      s,k,N,Y,NULL,a,NULL,V,NULL,NULL,NULL);
        double col=0;
        if (n<0 || compute_collinearity_rho_c(Y,NULL,V,n,N,NULL,&col)) return -2;
        double *meta=state+5*(size_t)g;
        meta[0]=n;
        meta[1]=fmax(col,rho_g ? fmax(rho,rho_g[g]) : rho);
        if (tech) {
            meta[2]=(double)factor_offset(tech,g,G,N,layout);
            meta[3]=factor_width(tech,g,layout);
            meta[4]=factor_blocked(tech,g,layout);
        }
    }
    return 0;
}

int ice_ortho_lrt(int layout,
    const double *Y_ion,
    const double *Q_sub,
    const double *alpha_ion,
    const double *pi_ion,
    const double *sigma2_cell,
    const int *keep_ion,
    const int *prot_starts,
    const int *prot_ends,
    int M,
    const double *eta_obs,
    const double *v_tech_diag,
    const double *V_tech_full,
    int use_full_schur,
    int use_ascertainment,
    double rho_miss,
    const double *rho_miss_vec,
    const int *obs_runs,
    const double *tau_tilde_sq,
    double gamma_scale,
    const double *dpc_alpha,
    const double *dpc_beta,
    const double *dpc_pi0,
    const double *decoy_mu,
    const double *decoy_var,
    const double *X_null,
    int p_null,
    const double *v_contrast,
    double tau_delta,
    const double *protein_offset,       /* G x N or NULL */
    const double *protein_offset_var,   /* G x N or NULL */
    double bb_alpha,
    double bb_beta,
    const double *gh_z,
    const double *gh_log_w,
    int Q,
    int G,
    int N,
    double *out_delta,
    double *out_se,
    double *out_lrt,
    int *out_status,
    const double *robust_df
) {
    if (layout!=ICE_CSR && layout!=ICE_SCHUR_ONLY && layout && layout<5) return -1;
    if (!Y_ion || !alpha_ion || !sigma2_cell || !keep_ion || !prot_starts || !prot_ends ||
        !eta_obs || !v_tech_diag || !obs_runs || !tau_tilde_sq || !dpc_alpha || !dpc_beta ||
        !dpc_pi0 || !v_contrast || !gh_z || !gh_log_w ||
        !out_delta || !out_se || !out_lrt) {
        return -1;
    }
    if (M <= 0 || G <= 0 || N <= 1 || N > MAX_N_LIMIT || p_null < 0 || p_null >= N || (p_null > 0 && !X_null) || Q < 1 || Q > MAX_GH_Q) {
        return -1;
    }
    if (use_full_schur && V_tech_full == NULL) return -1;
    if (!(isfinite(tau_delta) && tau_delta > 0.0) || !(isfinite(gamma_scale) && gamma_scale >= 0.0) ||
        !(isfinite(rho_miss) && rho_miss >= 0.0 && rho_miss <= 0.95) ||
        !(isfinite(bb_alpha) && bb_alpha >= 0.0) ||
        (bb_alpha > 0.0 && !(isfinite(bb_beta) && bb_beta > 0.0))) {
        return -1;
    }
    if (rho_miss_vec != NULL) {
        for (int g_chk = 0; g_chk < G; ++g_chk) {
            if (!(isfinite(rho_miss_vec[g_chk]) && rho_miss_vec[g_chk] >= 0.0 && rho_miss_vec[g_chk] <= 0.95)) {
                return -1;
            }
        }
    }
    if (Q_sub != NULL) {
        if (!decoy_mu || !decoy_var) return -1;
        for (int s = 0; s < N; ++s) {
            if (!(isfinite(decoy_mu[s]) && isfinite(decoy_var[s]) && decoy_var[s] > 1e-6)) return -1;
        }
    }

    size_t MN = 0, GN = 0, GNN = 0;
    if (checked_mul_size((size_t)M, (size_t)N, &MN) != 0 ||
        checked_mul_size((size_t)G, (size_t)N, &GN) != 0 ||
        (!layout && checked_mul_size(GN, (size_t)N, &GNN) != 0)) {
        return -1;
    }
    if (protein_offset != NULL) {
        for (size_t idx = 0; idx < GN; ++idx) {
            if (isinf(protein_offset[idx])) return -1;
        }
    }
    if (protein_offset_var != NULL) {
        for (size_t idx = 0; idx < GN; ++idx) {
            double vv = protein_offset_var[idx];
            if (isinf(vv) || vv < 0.0) return -1;
        }
    }
    int vrc = validate_disjoint_intervals_c(prot_starts, prot_ends, G, M);
    if (vrc != 0) return vrc;

    for (int s = 0; s < N; ++s) {
        if (!(isfinite(dpc_alpha[s]) && isfinite(dpc_beta[s]) && isfinite(dpc_pi0[s]) &&
              dpc_pi0[s] >= 0.0 && dpc_pi0[s] < 1.0)) {
            return -1;
        }
    }

    double vc_tot_norm2 = 0.0;
    for (int s = 0; s < N; ++s) {
        if (!isfinite(v_contrast[s])) return -1;
        vc_tot_norm2 += v_contrast[s] * v_contrast[s];
    }
    if (!(vc_tot_norm2 > 1e-24)) return -1;
    const double vc_tot_norm = sqrt(vc_tot_norm2);
    if (p_null > 0) {
        for (size_t idx = 0; idx < (size_t)N * p_null; ++idx) {
            if (!isfinite(X_null[idx])) return -1;
        }
    }

    /* Fast exact 0.0-ULP Wave-7 delegation when no PTM offsets and no Beta-Binomial active */
    if (!robust_df && !layout && protein_offset == NULL && protein_offset_var == NULL && !(bb_alpha > 0.0)) {
        return ice_lrt_v6_perprot_c(
            Y_ion, Q_sub, alpha_ion, pi_ion, sigma2_cell, keep_ion, prot_starts, prot_ends, M,
            eta_obs, v_tech_diag, V_tech_full, use_full_schur, use_ascertainment, rho_miss,
            rho_miss_vec, obs_runs, tau_tilde_sq, gamma_scale, dpc_alpha, dpc_beta, dpc_pi0,
            decoy_mu, decoy_var, X_null, p_null, v_contrast, tau_delta, gh_z, gh_log_w, Q, G, N,
            out_delta, out_se, out_lrt, out_status
        );
    }

    for (int g = 0; g < G; ++g) {
        out_delta[g] = NAN;
        out_se[g] = NAN;
        out_lrt[g] = NAN;
        if (out_status) out_status[g] = -1;
    }

    const double ridge_prec = 1.0 / (tau_delta * tau_delta);
    int is_v5_unit_baseline = 0;
    if (p_null == 1) {
        is_v5_unit_baseline = 1;
        for (int s = 0; s < N; ++s) {
            if (X_null[s] != 1.0) { is_v5_unit_baseline = 0; break; }
        }
    }
    ice_quad storage;
    const ice_quad *rule = NULL;
    /* R uses full CSR for two-arm fits and layout 5 without factors
       for singletons. Python defers arm factors in the Schur-only CSR. */
    if (N > 128 && (layout == ICE_SCHUR_ONLY || layout == ICE_CSR ||
                    (layout == 5 && !V_tech_full)) && is_v5_unit_baseline &&
        Q == 16 && !pi_ion && !Q_sub && !protein_offset && !protein_offset_var && !(bb_alpha > 0.)) {
        ice_normal_init(&storage);
        for (int i=0; i<16; ++i) storage.weight[i]=exp(gh_log_w[i]);
        storage.normal_rule=ice_standard16(gh_z,gh_log_w);
        if (storage.normal_rule) rule=&storage;
    }
    ice_panel panel={0};
    if(rule) ice_panel_init(&panel,N,dpc_alpha,dpc_beta,dpc_pi0,v_contrast);
    int alloc_err = 0;

#ifdef _OPENMP
    #pragma omp parallel reduction(|:alloc_err)
#endif
    {
    ion_scratch ions={0}, fit={0};
#ifdef _OPENMP
    #pragma omp for schedule(dynamic, 1)
#endif
    for (int g = 0; g < G; ++g) {
        int stride=factor_width(V_tech_full,g,layout);
        int s0 = prot_starts[g];
        int s1 = prot_ends[g];
        if (s1 <= s0) continue;
        int K = s1 - s0;

        size_t KN = 0, kbytes = 0;
        if (checked_mul_size((size_t)K, (size_t)N, &KN) != 0 ||
            checked_mul_size(KN, sizeof(double), &kbytes) != 0) {
            alloc_err = 1;
            if (out_status) out_status[g] = -2;
            continue;
        }
        size_t planes=Q_sub ? 3 : 2, scalars=pi_ion ? 2 : 1;
        double *Y_p=KN<=(SIZE_MAX/sizeof(double)-scalars*K)/planes ?
            reserve_ions(&ions,planes*KN+scalars*K) : NULL;
        if(!Y_p){
            alloc_err=1;
            if(out_status) out_status[g]=-2;
            continue;
        }
        double *sig2_p=Y_p+KN, *Q_p=Q_sub ? sig2_p+KN : NULL;
        double *alpha_p=Y_p+planes*KN, *pi_p=pi_ion ? alpha_p+K : NULL;
        int Ku = pool_protein_ions_sym_c(
            Y_ion, Q_sub, alpha_ion, pi_ion, sigma2_cell, NULL, keep_ion, s0, K, N,
            Y_p, Q_p, alpha_p, pi_p, sig2_p, NULL, NULL, NULL
        );
        if (Ku < 0) {

            alloc_err = 1;
            if (out_status) out_status[g] = -2;
            continue;
        }
        double rho_col_g = 0.0;
        if (compute_collinearity_rho_c(Y_p, Q_p, sig2_p, Ku, N, NULL, &rho_col_g) != 0) {

            alloc_err = 1;
            if (out_status) out_status[g] = -2;
            continue;
        }
        double rho_base_g = (rho_miss_vec != NULL && rho_miss_vec[g] > rho_miss) ? rho_miss_vec[g] : rho_miss;
        double rho_eff_g = (rho_col_g > rho_base_g) ? rho_col_g : rho_base_g;

        const double *off_g = (protein_offset != NULL) ? &protein_offset[(size_t)g * (size_t)N] : NULL;
        const double *offv_g = (protein_offset_var != NULL) ? &protein_offset_var[(size_t)g * (size_t)N] : NULL;

        const int wb_stride = (N <= MAX_N) ? MAX_N : N;
        ice_wb_Dual inverse = {0};
        ice_wb_Dual *dual = stride ? &inverse : NULL;
        size_t width = (size_t)p_null + 1, square = width*width;
        size_t nn = (size_t)N*N, np = width*wb_stride;
        int *lrt_i_heap = calloc(6u*N + 3*width, sizeof(int));
        size_t block = dual ? np : nn;
        /* A single allocation for both fits and all line searches. */
        size_t eval_size = (dual ? 14u : 10u)*(size_t)N + (2u*(size_t)N*sizeof(bb_miss_item_t)+sizeof(double)-1)/sizeof(double);
        if(bb_alpha>0) eval_size+=N<=256 ? nn : 65536u+square+2*width;
        size_t fit_count=4u+N+3*block+5*np+8u*N+19*width+16*square+eval_size;
        double *lrt_d_heap=reserve_ions(&fit,fit_count);
        if(lrt_d_heap){
            if(rule && dual) memset(lrt_d_heap+N+3*block+5*np+8u*N,0,(19*width+16*square)*sizeof(double));
            else memset(lrt_d_heap,0,(fit_count-eval_size)*sizeof(double));
        }
        double *workspace = lrt_d_heap ? lrt_d_heap+N+3*block+5*np+8u*N+19*width+16*square : NULL;
        if (!lrt_i_heap || !lrt_d_heap) {
            free(inverse.d); free(lrt_i_heap);

            alloc_err = 1;
            if (out_status) out_status[g] = -2;
            continue;
        }
        int *active = lrt_i_heap, *sig_run = active+N, *obs_idx = sig_run+N;
        int *pos_in_obs = obs_idx+N, *sig_idx = pos_in_obs+N, *miss_s = sig_idx+N;
        int *flags = miss_s+N;
        double *G_qq = lrt_d_heap, *Sigma_obs = G_qq+N, *Sigma_inv = Sigma_obs+block;
        double *J_c = Sigma_inv+block, *Z_red = J_c+block, *B_miss = Z_red+np;
        double *W_B = B_miss+np, *Q_B = W_B+np, *X_full = Q_B+np;
        double *qv = X_full+np, *u_nn = qv+N, *ray_v = u_nn+N, *rc_vec = ray_v+N;
        double *d_lat_g = rc_vec+N, *v_post_obs = d_lat_g+N, *si_eta = v_post_obs+N, *z_X = si_eta+N;
        double *vectors = z_X+N, *matrices = vectors + 19*width;
        int n_act = 0, n_obs = 0, n_any_signal_runs = 0;
        double y_sum = 0.0;
        int had_nan_offset = 0;

        for (int s = 0; s < N; ++s) {
            pos_in_obs[s] = -1;
            sig_run[s] = 0;
            if (off_g != NULL && !isfinite(off_g[s])) {
                active[s] = 0;
                had_nan_offset = 1;
                continue;
            }
            int raw_hard_o = 0;
            int any_soft_o = 0;
            for (int i = s0; i < s1; ++i) {
                double y = Y_ion[(size_t)i * (size_t)N + (size_t)s];
                double qp = (Q_sub != NULL) ? Q_sub[(size_t)i * (size_t)N + (size_t)s] : 0.0;
                if (isfinite(y) && !(qp > 0.0)) { raw_hard_o = 1; break; }
            }
            for (int u = 0; u < Ku; ++u) {
                double y = Y_p[(size_t)u * (size_t)N + (size_t)s];
                double qp = (Q_p != NULL) ? Q_p[(size_t)u * (size_t)N + (size_t)s] : 0.0;
                if (isfinite(y) && qp > 0.0) { any_soft_o = 1; break; }
            }
            int ho = obs_runs[(size_t)g * (size_t)N + (size_t)s] &&
                     isfinite(eta_obs[(size_t)g * (size_t)N + (size_t)s]);
            if (raw_hard_o && !ho) {
                active[s] = 0;
            } else {
                active[s] = 1;
                n_act++;
                if (ho || any_soft_o) {
                    sig_run[s] = 1;
                    n_any_signal_runs++;
                }
            }
            if (ho && active[s]) {
                pos_in_obs[s] = n_obs;
                obs_idx[n_obs++] = s;
                double e_adj = eta_obs[(size_t)g * (size_t)N + (size_t)s] - ((off_g != NULL) ? off_g[s] : 0.0);
                y_sum += e_adj;
            }
        }
        if (n_any_signal_runs < 2 || n_obs < 1 || n_act < 2) {
            free(inverse.d); free(lrt_i_heap);
            continue;
        }

        /* When a run was deactivated by NaN host-protein offset, always verify contrast estimability on remaining active runs */
        const int unit_fast_ok = is_v5_unit_baseline && !had_nan_offset;
        int p0_loc = p_null;
        int r0_anc = p_null;
        const double *X0_use = X_null;

        if (!unit_fast_ok) {
            int n_sig = 0;
            for (int s = 0; s < N; ++s) {
                if (active[s] && sig_run[s]) sig_idx[n_sig++] = s;
            }
            if (p_null > 0) {
                double *U_S = matrices;
                int r0 = 0;
                double *G_sig = matrices + 1 * square;
                memset(G_sig, 0, square * sizeof(*G_sig));
                double max_diag_sig = 0.0;
                for (int j1 = 0; j1 < p_null; ++j1) {
                    for (int j2 = j1; j2 < p_null; ++j2) {
                        double acc = 0.0;
                        for (int si = 0; si < n_sig; ++si) {
                            int s = sig_idx[si];
                            acc += X_null[(size_t)s * p_null + j1] * X_null[(size_t)s * p_null + j2];
                        }
                        G_sig[(size_t)j1 * p_null + j2] = acc;
                        G_sig[(size_t)j2 * p_null + j1] = acc;
                    }
                    if (G_sig[(size_t)j1 * p_null + j1] > max_diag_sig) max_diag_sig = G_sig[(size_t)j1 * p_null + j1];
                }
                const double u_tol = 1e-9 * sqrt(max_diag_sig > 1e-24 ? max_diag_sig : 1.0);
                int *u_used = flags;
                memset(u_used, 0, width * sizeof(*u_used));
                for (int step = 0; step < p_null; ++step) {
                    int best_j = -1;
                    double best_v = -1.0;
                    for (int j = 0; j < p_null; ++j) {
                        if (!u_used[j] && G_sig[(size_t)j * p_null + j] > best_v + 1e-8) {
                            best_v = G_sig[(size_t)j * p_null + j];
                            best_j = j;
                        }
                    }
                    if (best_j < 0 || best_v <= u_tol * u_tol) break;
                    u_used[best_j] = 1;
                    double *uv = vectors;
                    for (int j = 0; j < p_null; ++j) uv[j] = G_sig[(size_t)j * p_null + best_j];
                    for (int pass = 0; pass < 2; ++pass) {
                        for (int k = 0; k < r0; ++k) {
                            double dot = 0.0;
                            for (int j = 0; j < p_null; ++j) dot += U_S[(size_t)k * p_null + j] * uv[j];
                            for (int j = 0; j < p_null; ++j) uv[j] -= dot * U_S[(size_t)k * p_null + j];
                        }
                    }
                    double un2 = 0.0;
                    for (int j = 0; j < p_null; ++j) un2 += uv[j] * uv[j];
                    double un = sqrt(un2);
                    if (un <= u_tol * u_tol) continue;
                    double sgn_u = (uv[best_j] >= 0.0) ? 1.0 : -1.0;
                    for (int j = 0; j < p_null; ++j) U_S[(size_t)r0 * p_null + j] = sgn_u * (uv[j] / un);

                    double xun2 = 0.0;
                    for (int si = 0; si < n_sig; ++si) {
                        int s = sig_idx[si];
                        double acc = 0.0;
                        for (int j = 0; j < p_null; ++j) acc += X_null[(size_t)s * p_null + j] * U_S[(size_t)r0 * p_null + j];
                        xun2 += acc * acc;
                    }
                    if (sqrt(xun2) <= u_tol) continue;
                    double *gu = vectors + 1 * width;
                    for (int j = 0; j < p_null; ++j) {
                        double acc = 0.0;
                        for (int k = 0; k < p_null; ++k) acc += G_sig[(size_t)j * p_null + k] * U_S[(size_t)r0 * p_null + k];
                        gu[j] = acc;
                    }
                    double u_gu = 0.0;
                    for (int j = 0; j < p_null; ++j) u_gu += U_S[(size_t)r0 * p_null + j] * gu[j];
                    for (int j1 = 0; j1 < p_null; ++j1) {
                        double u1 = U_S[(size_t)r0 * p_null + j1];
                        for (int j2 = 0; j2 < p_null; ++j2) {
                            double u2 = U_S[(size_t)r0 * p_null + j2];
                            G_sig[(size_t)j1 * p_null + j2] -= (u1 * gu[j2] + gu[j1] * u2 - u_gu * u1 * u2);
                        }
                    }
                    r0++;
                }

                if (p_null >= 2 && n_obs <= r0) {
                    free(inverse.d); free(lrt_i_heap);
                    continue;
                }

                const int q_unanc = p_null - r0;
                int r_rem = 0;
                double *U_rem = matrices + 2 * square;
                if (q_unanc > 0) {
                    double *U_perp = matrices + 3 * square;
                    int n_up = 0;
                    int *up_used = flags + 1 * width;
                    memset(up_used, 0, width * sizeof(*up_used));
                    for (int step = 0; step < p_null && n_up < q_unanc; ++step) {
                        int best_j = -1;
                        double best_rem2 = -1.0;
                        for (int j = 0; j < p_null; ++j) {
                            if (up_used[j]) continue;
                            double proj2 = 0.0;
                            for (int k = 0; k < r0; ++k) proj2 += U_S[(size_t)k * p_null + j] * U_S[(size_t)k * p_null + j];
                            for (int l = 0; l < n_up; ++l) proj2 += U_perp[(size_t)l * p_null + j] * U_perp[(size_t)l * p_null + j];
                            double rem2 = 1.0 - proj2;
                            if (rem2 > best_rem2 + 1e-10) { best_rem2 = rem2; best_j = j; }
                        }
                        if (best_j < 0 || best_rem2 <= 1e-14) break;
                        up_used[best_j] = 1;
                        double *uv = vectors;
                        for (int j = 0; j < p_null; ++j) uv[j] = (j == best_j) ? 1.0 : 0.0;
                        for (int pass = 0; pass < 2; ++pass) {
                            for (int k = 0; k < r0; ++k) {
                                double dot = 0.0;
                                for (int j = 0; j < p_null; ++j) dot += U_S[(size_t)k * p_null + j] * uv[j];
                                for (int j = 0; j < p_null; ++j) uv[j] -= dot * U_S[(size_t)k * p_null + j];
                            }
                            for (int l = 0; l < n_up; ++l) {
                                double dot = 0.0;
                                for (int j = 0; j < p_null; ++j) dot += U_perp[(size_t)l * p_null + j] * uv[j];
                                for (int j = 0; j < p_null; ++j) uv[j] -= dot * U_perp[(size_t)l * p_null + j];
                            }
                        }
                        double un2 = 0.0;
                        for (int j = 0; j < p_null; ++j) un2 += uv[j] * uv[j];
                        if (un2 <= 1e-16) continue;
                        double inv_un = 1.0 / sqrt(un2);
                        double sgn = (uv[best_j] >= 0.0) ? 1.0 : -1.0;
                        for (int j = 0; j < p_null; ++j) U_perp[(size_t)n_up * p_null + j] = sgn * uv[j] * inv_un;
                        n_up++;
                    }

                    for (int peel_it = 0; peel_it <= n_up && n_up > 0; ++peel_it) {
                        int m_unanc = 0;
                        for (int s = 0; s < N; ++s) {
                            if (!active[s] || sig_run[s]) continue;
                            double row2 = 0.0;
                            for (int j = 0; j < p_null; ++j) {
                                double xv = X_null[(size_t)s * p_null + j];
                                row2 += xv * xv;
                            }
                            double *b_row = vectors + 2 * width;
                            double b_n2 = 0.0;
                            for (int l = 0; l < n_up; ++l) {
                                double dot = 0.0;
                                for (int j = 0; j < p_null; ++j) dot += X_null[(size_t)s * p_null + j] * U_perp[(size_t)l * p_null + j];
                                b_row[l] = dot;
                                b_n2 += dot * dot;
                            }
                            if (sqrt(b_n2) > 1e-9 * (1.0 + sqrt(row2))) {
                                miss_s[m_unanc] = s;
                                for (int l = 0; l < n_up; ++l) B_miss[m_unanc * n_up + l] = b_row[l];
                                m_unanc++;
                            }
                        }
                        r_rem = 0;
                        if (m_unanc == 0) break;

                        int *b_used = flags + 2 * width;
                        double max_bcol = 0.0;
                        for (int l = 0; l < n_up; ++l) {
                            b_used[l] = 0;
                            double cn2 = 0.0;
                            for (int i = 0; i < m_unanc; ++i) {
                                double v = B_miss[i * n_up + l];
                                W_B[(size_t)l * wb_stride + i] = v;
                                cn2 += v * v;
                            }
                            if (sqrt(cn2) > max_bcol) max_bcol = sqrt(cn2);
                        }
                        const double b_tol = 1e-10 * (max_bcol > 1e-24 ? max_bcol : 1.0);
                        double *V_B = matrices + 4 * square;
                        int r_B = 0;
                        for (int step = 0; step < n_up; ++step) {
                            int best_l = -1;
                            double best_cn2 = -1.0;
                            for (int l = 0; l < n_up; ++l) {
                                if (b_used[l]) continue;
                                double cn2 = 0.0;
                                for (int i = 0; i < m_unanc; ++i) {
                                    double v = W_B[(size_t)l * wb_stride + i];
                                    cn2 += v * v;
                                }
                                if (cn2 > best_cn2 + 1e-12) { best_cn2 = cn2; best_l = l; }
                            }
                            if (best_l < 0 || sqrt(best_cn2) <= b_tol) break;
                            b_used[best_l] = 1;
                            for (int i = 0; i < m_unanc; ++i) qv[i] = W_B[(size_t)best_l * wb_stride + i];
                            for (int pass = 0; pass < 2; ++pass) {
                                for (int c = 0; c < r_B; ++c) {
                                    double dot = 0.0;
                                    for (int i = 0; i < m_unanc; ++i) dot += Q_B[(size_t)c * m_unanc + i] * qv[i];
                                    for (int i = 0; i < m_unanc; ++i) qv[i] -= dot * Q_B[(size_t)c * m_unanc + i];
                                }
                            }
                            double qn2 = 0.0;
                            for (int i = 0; i < m_unanc; ++i) qn2 += qv[i] * qv[i];
                            double qn = sqrt(qn2);
                            if (qn <= b_tol) continue;
                            for (int i = 0; i < m_unanc; ++i) Q_B[(size_t)r_B * m_unanc + i] = qv[i] / qn;
                            for (int l = 0; l < n_up; ++l) {
                                if (b_used[l]) continue;
                                double dot = 0.0;
                                for (int i = 0; i < m_unanc; ++i) dot += Q_B[(size_t)r_B * m_unanc + i] * W_B[(size_t)l * wb_stride + i];
                                for (int i = 0; i < m_unanc; ++i) W_B[(size_t)l * wb_stride + i] -= dot * Q_B[(size_t)r_B * m_unanc + i];
                            }
                            double *vr = vectors + 3 * width;
                            for (int l = 0; l < n_up; ++l) {
                                double dot = 0.0;
                                for (int i = 0; i < m_unanc; ++i) dot += B_miss[i * n_up + l] * Q_B[(size_t)r_B * m_unanc + i];
                                vr[l] = dot;
                            }
                            for (int pass = 0; pass < 2; ++pass) {
                                for (int c = 0; c < r_B; ++c) {
                                    double dot = 0.0;
                                    for (int l = 0; l < n_up; ++l) dot += V_B[c * n_up + l] * vr[l];
                                    for (int l = 0; l < n_up; ++l) vr[l] -= dot * V_B[c * n_up + l];
                                }
                            }
                            double vn2 = 0.0;
                            for (int l = 0; l < n_up; ++l) vn2 += vr[l] * vr[l];
                            if (sqrt(vn2) <= b_tol) continue;
                            double inv_vn = 1.0 / sqrt(vn2);
                            for (int l = 0; l < n_up; ++l) V_B[r_B * n_up + l] = vr[l] * inv_vn;
                            r_B++;
                        }
                        if (r_B == 0) break;

                        int deactivated_any = 0;
                        if (r_B == 1) {
                            double qmin = 1e300, qmax = -1e300;
                            for (int i = 0; i < m_unanc; ++i) {
                                double v = Q_B[i];
                                if (v < qmin) qmin = v;
                                if (v > qmax) qmax = v;
                            }
                            if (qmax <= 1e-11 || qmin >= -1e-11) {
                                for (int i = 0; i < m_unanc; ++i) {
                                    if (fabs(Q_B[i]) > 1e-9) {
                                        active[miss_s[i]] = 0;
                                        n_act--;
                                        deactivated_any = 1;
                                    }
                                }
                            }
                        } else {
                            for (int i = 0; i < m_unanc; ++i) {
                                double acc = 0;
                                for (int c=0;c<r_B;c++) {
                                    double v=Q_B[(size_t)c*m_unanc+i];
                                    acc+=v*v;
                                }
                                G_qq[i]=acc;
                            }
                            for (int k_t = 0; k_t < m_unanc; ++k_t) {
                                if (G_qq[k_t] <= 1e-16) continue;
                                double *g_dual = vectors + 4 * width;
                                for (int i = 0; i < m_unanc; ++i) u_nn[i] = (i == k_t) ? 1.0 : 0.0;
                                for (int c = 0; c < r_B; ++c) g_dual[c] = Q_B[(size_t)c * m_unanc + k_t];
                                for (int sw = 0; sw < 300; ++sw) {
                                    double max_du = 0.0;
                                    for (int i = 0; i < m_unanc; ++i) {
                                        if (i == k_t) continue;
                                        double gii = G_qq[i];
                                        if (gii <= 1e-18) continue;
                                        double qig = 0.0;
                                        for (int c = 0; c < r_B; ++c) qig += Q_B[(size_t)c * m_unanc + i] * g_dual[c];
                                        double u_new = u_nn[i] - qig / gii;
                                        if (u_new < 0.0) u_new = 0.0;
                                        double du = u_new - u_nn[i];
                                        if (fabs(du) > 0.0) {
                                            u_nn[i] = u_new;
                                            for (int c = 0; c < r_B; ++c) g_dual[c] += du * Q_B[(size_t)c * m_unanc + i];
                                            if (fabs(du) > max_du) max_du = fabs(du);
                                        }
                                    }
                                    if (max_du < 1e-14) break;
                                }
                                double gn2 = 0.0;
                                for (int c = 0; c < r_B; ++c) gn2 += g_dual[c] * g_dual[c];
                                double gn = sqrt(gn2);
                                if (gn > 1e-6) {
                                    double max_pos = -1e300, val_kt = 0.0;
                                    for (int i = 0; i < m_unanc; ++i) {
                                        double rv = 0.0;
                                        for (int c = 0; c < r_B; ++c) rv -= Q_B[(size_t)c * m_unanc + i] * (g_dual[c] / gn);
                                        ray_v[i] = rv;
                                        if (rv > max_pos) max_pos = rv;
                                        if (i == k_t) val_kt = rv;
                                    }
                                    if (max_pos <= 1e-9 && val_kt < -1e-6) {
                                        for (int i = 0; i < m_unanc; ++i) {
                                            if (ray_v[i] < -1e-7) {
                                                active[miss_s[i]] = 0;
                                                n_act--;
                                                deactivated_any = 1;
                                            }
                                        }
                                        if (deactivated_any) break;
                                    }
                                }
                            }
                        }
                        if (!deactivated_any) {
                            r_rem = r_B;
                            for (int c = 0; c < r_B; ++c) {
                                for (int j = 0; j < p_null; ++j) {
                                    double acc = 0.0;
                                    for (int l = 0; l < n_up; ++l) acc += V_B[c * n_up + l] * U_perp[(size_t)l * p_null + j];
                                    U_rem[(size_t)c * p_null + j] = acc;
                                }
                            }
                            break;
                        }
                    }
                }
                if (n_act < 2) {
                    free(inverse.d); free(lrt_i_heap);
                    continue;
                }

                const int p0_tot = r0 + r_rem;
                const int z_stride = (p0_tot > 0) ? p0_tot : 1;
                for (int s = 0; s < N; ++s) {
                    for (int k = 0; k < r0; ++k) {
                        double acc = 0.0;
                        for (int j = 0; j < p_null; ++j) acc += X_null[(size_t)s * p_null + j] * U_S[(size_t)k * p_null + j];
                        Z_red[s * z_stride + k] = acc;
                    }
                    for (int c = 0; c < r_rem; ++c) {
                        double acc = 0.0;
                        for (int j = 0; j < p_null; ++j) acc += X_null[(size_t)s * p_null + j] * U_rem[(size_t)c * p_null + j];
                        Z_red[s * z_stride + (r0 + c)] = acc;
                    }
                }
                p0_loc = p0_tot;
                r0_anc = r0;
                X0_use = Z_red;
            }

            for (int s = 0; s < N; ++s) rc_vec[s] = active[s] ? v_contrast[s] : 0.0;
            if (p0_loc > 0) {
                double *G_A = matrices + 5 * square, *rhs_A = vectors + 5 * width, *th_A = vectors + 6 * width;
                for (int a = 0; a < p0_loc; ++a) {
                    double acc_r = 0.0;
                    for (int s = 0; s < N; ++s) {
                        if (!active[s]) continue;
                        acc_r += X0_use[s * p0_loc + a] * v_contrast[s];
                    }
                    rhs_A[a] = acc_r;
                    for (int b = 0; b < p0_loc; ++b) {
                        double acc_g = 0.0;
                        for (int s = 0; s < N; ++s) {
                            if (!active[s]) continue;
                            acc_g += X0_use[s * p0_loc + a] * X0_use[s * p0_loc + b];
                        }
                        G_A[a * p0_loc + b] = acc_g;
                    }
                }
                if (solve_small_sym(p0_loc, G_A, rhs_A, th_A) != 0) {
                    free(inverse.d); free(lrt_i_heap);
                    continue;
                }
                for (int s = 0; s < N; ++s) {
                    if (!active[s]) continue;
                    double proj = 0.0;
                    for (int a = 0; a < p0_loc; ++a) proj += X0_use[s * p0_loc + a] * th_A[a];
                    rc_vec[s] -= proj;
                }
            }
            double rc_n2 = 0.0;
            for (int s = 0; s < N; ++s) if (active[s]) rc_n2 += rc_vec[s] * rc_vec[s];
            if (!(sqrt(rc_n2) > 1e-7 * vc_tot_norm)) {
                free(inverse.d); free(lrt_i_heap);
                continue;
            }
        }

        double tau_sq = tau_tilde_sq[g];
        if (!(isfinite(tau_sq) && tau_sq > 1e-12)) {
            if (out_status) out_status[g] = -2;
            free(inverse.d); free(lrt_i_heap);
            continue;
        }

        for (int s = 0; s < N; ++s) {
            double voff = (offv_g != NULL && isfinite(offv_g[s]) && offv_g[s] > 0.0) ? offv_g[s] : 0.0;
            d_lat_g[s] = tau_sq + voff;
        }

        double logdet_Sigma = 0.0;
        int bad_sigma_entry = 0;
        if (dual) {
            if(!use_full_schur){
                for(int i=0;i<n_obs;i++) qv[i]=d_lat_g[obs_idx[i]]+gamma_scale*v_tech_diag[(size_t)g*N+obs_idx[i]];
                bad_sigma_entry=ice_wb_base(dual,n_obs,0,qv,NULL,0);
            } else bad_sigma_entry=factor_sigma(factor_blocked(V_tech_full,g,layout),dual,V_tech_full+factor_offset(V_tech_full,g,G,N,layout),stride,N,
                                         n_obs,obs_idx,d_lat_g,gamma_scale,qv);
            logdet_Sigma=dual->ld;
        } else for (int a = 0; a < n_obs; ++a) {
            int sa = obs_idx[a];
            for (int bb = 0; bb < n_obs; ++bb) {
                int sb = obs_idx[bb];
                double val = 0.0;
                if (use_full_schur) {
                    val = gamma_scale * V_tech_full[((size_t)g * (size_t)N + (size_t)sa) * (size_t)N + (size_t)sb];
                } else if (a == bb) {
                    val = gamma_scale * v_tech_diag[(size_t)g * (size_t)N + (size_t)sa];
                }
                if (!isfinite(val)) { bad_sigma_entry = 1; break; }
                if (a == bb) val += d_lat_g[sa];
                Sigma_obs[(size_t)a * n_obs + bb] = val;
            }
            if (bad_sigma_entry) break;
        }
        if (bad_sigma_entry || (!dual && inv_and_logdet_spd(n_obs, Sigma_obs, Sigma_inv, &logdet_Sigma) != 0)) {
            if (out_status) out_status[g] = -2;
            free(inverse.d); free(lrt_i_heap);
            continue;
        }
        const double const_term1 = -0.5 * ((double)n_obs * log(6.2831853071795864769) + logdet_Sigma);

        for (int a = 0; a < n_obs; ++a) {
            double da = d_lat_g[obs_idx[a]];
            double vp = da - (da * da) * (dual ? ice_wb_entry(dual,a,a) : Sigma_inv[(size_t)a * n_obs +a]);
            v_post_obs[a] = (vp > 1e-12) ? vp : 1e-12;
            if (dual) continue;
            for (int bb = 0; bb < n_obs; ++bb) {
                J_c[(size_t)a * n_obs + bb] = ((a == bb) ? 1.0 : 0.0) - da * Sigma_inv[(size_t)a * n_obs + bb];
            }
        }

        const int p1_loc = p0_loc + 1;
        for (int s = 0; s < N; ++s) {
            for (int j = 0; j < p0_loc; ++j) X_full[s * p1_loc + j] = X0_use[s * p0_loc + j];
            X_full[s * p1_loc + p0_loc] = v_contrast[s];
        }

        const ice_quad *quad = unit_fast_ok ? rule : NULL;
        int ordered=0;
        /* Repeat the two fits with the original quadrature for small
           likelihood differences, where the root is ill-conditioned. */
retry_fit:
        ;
        double *b0 = vectors + 7 * width, *b1 = vectors + 8 * width;
        memset(b0, 0, width * sizeof(*b0));
        const double *eta_obs_g = &eta_obs[(size_t)g * (size_t)N];
        if (unit_fast_ok) {
            b0[0] = y_sum / (double)n_obs;
        } else if (p0_loc > 0) {
            double *A_gls = matrices + 6 * square, *u_gls = vectors + 9 * width;
            if (dual) {
                for(int i=0;i<n_obs;i++){
                    int s=obs_idx[i];
                    qv[i]=eta_obs_g[s]-(off_g?off_g[s]:0);
                }
                ice_wb_apply(dual,qv,si_eta);
                for(int j=0;j<p0_loc;j++){
                    for(int i=0;i<n_obs;i++)qv[i]=X0_use[obs_idx[i]*p0_loc+j];
                    ice_wb_apply(dual,qv,z_X);
                    u_gls[j]=ice_wb_dot(n_obs,qv,si_eta);
                    for(int k=0;k<p0_loc;k++){
                        double ar=j==k?1e-10:0;
                        for(int i=0;i<n_obs;i++)ar+=X0_use[obs_idx[i]*p0_loc+k]*z_X[i];
                        A_gls[j*p0_loc+k]=ar;
                    }
                }
            } else {
                for (int a = 0; a < n_obs; ++a) {
                    double acc = 0.0;
                    for (int bb = 0; bb < n_obs; ++bb) {
                        int sb = obs_idx[bb];
                        double e_adj = eta_obs_g[sb] - ((off_g != NULL) ? off_g[sb] : 0.0);
                        acc += Sigma_inv[(size_t)a * n_obs + bb] * e_adj;
                    }
                    si_eta[a] = acc;
                }
                for (int j1 = 0; j1 < p0_loc; ++j1) {
                    double ur = 0.0;
                    for (int a = 0; a < n_obs; ++a) ur += X0_use[obs_idx[a] * p0_loc + j1] * si_eta[a];
                    u_gls[j1] = ur;
                    for (int j2 = 0; j2 < p0_loc; ++j2) {
                        double ar = 0.0;
                        for (int a = 0; a < n_obs; ++a) {
                            double xa = X0_use[obs_idx[a] * p0_loc + j1];
                            for (int bb = 0; bb < n_obs; ++bb) {
                                ar += xa * Sigma_inv[(size_t)a * n_obs + bb] * X0_use[obs_idx[bb] * p0_loc + j2];
                            }
                        }
                        if (j1 == j2) ar += 1e-10;
                        A_gls[j1 * p0_loc + j2] = ar;
                    }
                }
            }
            if (solve_small_sym(p0_loc, A_gls, u_gls, b0) != 0) memset(b0, 0, width * sizeof(*b0));
        }

        double ll0 = NAN, ll1 = NAN;
        int opt_ok[2] = {0, 0};

        /* For the streaming intercept-only null, the scalar Hessian
           is the first entry of the expanded matrix. Keep both the
           accepted and trial matrices in the expanded layout. */
        int expand = dual && p0_loc==1 && p1_loc==2;
        double *cache = NULL;
        if(expand) {
            b0[1]=0.;
            cache = lrt_d_heap + fit_count - 4u*(size_t)N - 4u;
            cache[4u*(size_t)N] = NAN;
            for (int s=0; s<N; ++s) cache[4u*(size_t)s] = NAN;
            /* Both models evaluate with X_full. Precision is constant. */
            for (int j=0; j<p1_loc; ++j) {
                for (int i=0; i<n_obs; ++i) qv[i]=X_full[obs_idx[i]*p1_loc+j];
                ice_wb_apply(dual,qv,J_c+(size_t)j*n_obs);
            }
        }
        ice_summary moments, *summary=NULL;
        if(expand && quad && n_act==N &&
           ice_summarise(&moments,&panel,dual,N,Ku,n_obs,obs_idx,pos_in_obs,
                         eta_obs_g,Y_p,sig2_p,J_c,tau_sq,b0[0],qv,si_eta,Z_red,sig_idx))
            summary=&moments;
        if(summary){
            summary->ordered=ordered;
            summary->cache=cache;
        }
        for (int mode = 0; mode < 2; ++mode) {
            int p = (mode == 0) ? p0_loc : p1_loc;
            double *b_vec = (mode == 0) ? b0 : b1;
            const double *X_des = (mode == 0 && !expand) ? X0_use : X_full;
            int eval_p=expand ? p1_loc : p;
            if (mode == 0 && p == 0) {
                double z_b[1] = {0.0};
                memset(z_X, 0, (size_t)N * sizeof(double));
                ll0 = eval_protein_obj_grad_hess_v8_c(summary,quad, dual, J_c, workspace, cache,
                    1, z_b, z_X, 0, ridge_prec, n_obs, obs_idx, pos_in_obs, active,
                    eta_obs_g, off_g, d_lat_g, Sigma_inv, const_term1, J_c, v_post_obs,
                    Y_p, Q_p, alpha_p, pi_p, sig2_p, Ku, N, use_ascertainment, rho_eff_g,
                    bb_alpha, bb_beta, dpc_alpha, dpc_beta, dpc_pi0, decoy_mu, decoy_var,
                    gh_z, gh_log_w, Q, 0, NULL, NULL, NULL
                );
                opt_ok[0] = isfinite(ll0) ? 1 : 0;
                continue;
            }
            if (mode == 1) {
                for (int j = 0; j < p0_loc; ++j) b1[j] = b0[j];
                b1[p0_loc] = 0.0;
            }

            double *g_cur = vectors + 10 * width, *H_cur = matrices + 7 * square;
            double ll_cur = (expand && mode==1) ? ll0 : eval_protein_obj_grad_hess_v8_c(summary,quad, dual, J_c, workspace, cache,
                eval_p, b_vec, X_des, expand || mode == 1, ridge_prec, n_obs, obs_idx, pos_in_obs, active,
                eta_obs_g, off_g, d_lat_g, Sigma_inv, const_term1, J_c, v_post_obs,
                Y_p, Q_p, alpha_p, pi_p, sig2_p, Ku, N, use_ascertainment, rho_eff_g,
                bb_alpha, bb_beta, dpc_alpha, dpc_beta, dpc_pi0, decoy_mu, decoy_var,
                gh_z, gh_log_w, Q, 1, g_cur, H_cur, NULL
            );
            if (!isfinite(ll_cur)) break;

            double *b_hist1 = vectors + 11 * width, *b_hist2 = vectors + 12 * width, *b_before = vectors + 13 * width;
            int has_h1 = 0, has_h2 = 0;
            for (int it = 0; it < 80; ++it) {
                memcpy(b_before, b_vec, (size_t)p * sizeof(double));
                int cycle2_hit = 0;
                double max_g = 0.0;
                for (int j = 0; j < p; ++j) {
                    if (!isfinite(g_cur[j])) { max_g = NAN; break; }
                    if (fabs(g_cur[j]) > max_g) max_g = fabs(g_cur[j]);
                }
                if (!isfinite(max_g)) break;
                if (max_g < (unit_fast_ok ? 1e-10 : 1e-12)) { opt_ok[mode] = 1; break; }

                double *H_inv_tmp = matrices + 8 * square, *step = vectors + 14 * width;
                int step_ok = 0, exact_spd = 0;
                double gdot = 0.0;
                if (inv_and_logdet_spd(p, H_cur, H_inv_tmp, NULL) == 0) {
                    for (int j = 0; j < p; ++j) {
                        double acc = 0.0;
                        for (int k = 0; k < p; ++k) acc += H_inv_tmp[(size_t)j * p + k] * g_cur[k];
                        step[j] = acc;
                        gdot += g_cur[j] * acc;
                    }
                    if (isfinite(gdot) && gdot >= 0.0) { step_ok = 1; exact_spd = 1; }
                }
                if (!step_ok) {
                    double *H_opt = matrices + 9 * square;
                    (void)eval_protein_obj_grad_hess_v8_c(summary,quad, dual, J_c, workspace, cache,
                        eval_p, b_vec, X_des, expand || mode == 1, ridge_prec, n_obs, obs_idx, pos_in_obs, active,
                        eta_obs_g, off_g, d_lat_g, Sigma_inv, const_term1, J_c, v_post_obs,
                        Y_p, Q_p, alpha_p, pi_p, sig2_p, Ku, N, use_ascertainment, rho_eff_g,
                        bb_alpha, bb_beta, dpc_alpha, dpc_beta, dpc_pi0, decoy_mu, decoy_var,
                        gh_z, gh_log_w, Q, 0, NULL, H_opt, NULL
                    );
                    for (int j = 0; j < p; ++j) H_opt[(size_t)j * p + j] += 1e-10;
                    if (solve_small_sym(p, H_opt, g_cur, step) == 0) {
                        gdot = 0.0;
                        for (int j = 0; j < p; ++j) gdot += g_cur[j] * step[j];
                        if (isfinite(gdot) && gdot > 0.0) step_ok = 1;
                    }
                    if (!step_ok) {
                        gdot = 0.0;
                        for (int j = 0; j < p; ++j) { step[j] = g_cur[j]; gdot += g_cur[j] * g_cur[j]; }
                    }
                }

                double max_s = 0.0;
                for (int j = 0; j < p; ++j) if (fabs(step[j]) > max_s) max_s = fabs(step[j]);
                if (exact_spd && (gdot < (unit_fast_ok ? 1e-13 : 1e-22) || max_s < (unit_fast_ok ? 1e-10 : 1e-12))) {
                    opt_ok[mode] = 1;
                    break;
                }
                if (max_s > 4.0) {
                    double sc_s = 4.0 / max_s;
                    for (int j = 0; j < p; ++j) step[j] *= sc_s;
                    gdot *= sc_s;
                    max_s = 4.0;
                }

                double als = 1.0;
                int improved = 0;
                double *b_try = vectors + 15 * width, *g_try = vectors + 16 * width, *H_try = matrices + 10 * square;
                if(expand && !mode) b_try[1]=0.;
                for (int ls = 0; ls < 24; ++ls) {
                    for (int j = 0; j < p; ++j) b_try[j] = b_vec[j] + als * step[j];
                    if (ls == 0) {
                        double ll_try = eval_protein_obj_grad_hess_v8_c(summary,quad, dual, J_c, workspace, cache,
                            eval_p, b_try, X_des, expand || mode == 1, ridge_prec, n_obs, obs_idx, pos_in_obs, active,
                            eta_obs_g, off_g, d_lat_g, Sigma_inv, const_term1, J_c, v_post_obs,
                            Y_p, Q_p, alpha_p, pi_p, sig2_p, Ku, N, use_ascertainment, rho_eff_g,
                            bb_alpha, bb_beta, dpc_alpha, dpc_beta, dpc_pi0, decoy_mu, decoy_var,
                            gh_z, gh_log_w, Q, 1, g_try, H_try, NULL
                        );
                        double try_max_g = 0.0;
                        for (int j = 0; j < p; ++j) {
                            if (!isfinite(g_try[j])) { try_max_g = NAN; break; }
                            if (fabs(g_try[j]) > try_max_g) try_max_g = fabs(g_try[j]);
                        }
                        double ulp_tol = 1e-13 * (1.0 + fabs(ll_cur));
                        if (isfinite(ll_try) && isfinite(try_max_g) &&
                            (ll_try >= ll_cur || (exact_spd && gdot < 1e-9 && ll_try >= ll_cur - ulp_tol && try_max_g < max_g))) {
                            memcpy(b_vec, b_try, (size_t)p * sizeof(double));
                            memcpy(g_cur, g_try, (size_t)eval_p * sizeof(double));
                            memcpy(H_cur, H_try, (size_t)eval_p * (size_t)eval_p * sizeof(double));
                            ll_cur = ll_try;
                            improved = 2;
                            break;
                        }
                    } else {
                        int b_moved = 0;
                        for (int j = 0; j < p; ++j) {
                            if (b_try[j] != b_vec[j]) { b_moved = 1; break; }
                        }
                        if (!b_moved) break;
                        double ll_try = eval_protein_obj_grad_hess_v8_c(summary,quad, dual, J_c, workspace, cache,
                            eval_p, b_try, X_des, expand || mode == 1, ridge_prec, n_obs, obs_idx, pos_in_obs, active,
                            eta_obs_g, off_g, d_lat_g, Sigma_inv, const_term1, J_c, v_post_obs,
                            Y_p, Q_p, alpha_p, pi_p, sig2_p, Ku, N, use_ascertainment, rho_eff_g,
                            bb_alpha, bb_beta, dpc_alpha, dpc_beta, dpc_pi0, decoy_mu, decoy_var,
                            gh_z, gh_log_w, Q, 0, NULL, NULL, NULL
                        );
                        if (isfinite(ll_try) && ll_try >= ll_cur) {
                            memcpy(b_vec, b_try, (size_t)p * sizeof(double));
                            ll_cur = ll_try;
                            improved = 1;
                            break;
                        }
                    }
                    als *= 0.5;
                }

                if (improved == 1) {
                    ll_cur = eval_protein_obj_grad_hess_v8_c(summary,quad, dual, J_c, workspace, cache,
                        eval_p, b_vec, X_des, expand || mode == 1, ridge_prec, n_obs, obs_idx, pos_in_obs, active,
                        eta_obs_g, off_g, d_lat_g, Sigma_inv, const_term1, J_c, v_post_obs,
                        Y_p, Q_p, alpha_p, pi_p, sig2_p, Ku, N, use_ascertainment, rho_eff_g,
                        bb_alpha, bb_beta, dpc_alpha, dpc_beta, dpc_pi0, decoy_mu, decoy_var,
                        gh_z, gh_log_w, Q, 1, g_cur, H_cur, NULL
                    );
                    if (!isfinite(ll_cur)) break;
                }
                if (improved > 0) {
                    if (has_h1) {
                        int same2 = 1;
                        for (int j = 0; j < p; ++j) if (b_vec[j] != b_hist1[j]) { same2 = 0; break; }
                        if (same2) cycle2_hit = 1;
                    }
                    if (!cycle2_hit && has_h2) {
                        int same3 = 1;
                        for (int j = 0; j < p; ++j) if (b_vec[j] != b_hist2[j]) { same3 = 0; break; }
                        if (same3) cycle2_hit = 1;
                    }
                    if (has_h1) {
                        memcpy(b_hist2, b_hist1, (size_t)p * sizeof(double));
                        has_h2 = 1;
                    }
                    memcpy(b_hist1, b_before, (size_t)p * sizeof(double));
                    has_h1 = 1;
                }

                double post_max_g = 0.0;
                for (int j = 0; j < p; ++j) {
                    if (!isfinite(g_cur[j])) { post_max_g = NAN; break; }
                    if (fabs(g_cur[j]) > post_max_g) post_max_g = fabs(g_cur[j]);
                }
                const double post_g_tol = unit_fast_ok ? 1e-10 : 1e-12;
                const double post_gdot_tol = unit_fast_ok ? 1e-10 : 1e-22;
                const double post_step_tol = unit_fast_ok ? 1e-11 : 1e-12;
                if (isfinite(post_max_g) && (post_max_g < post_g_tol || (exact_spd && (!improved || als * max_s < post_step_tol) && gdot < post_gdot_tol))) {
                    opt_ok[mode] = 1;
                    break;
                }
                if (!improved || cycle2_hit || it == 79) {
                    /* ISS-06: Terminal sub-ULP damped exact-Newton polish + curvature-scaled IEEE-754 stationarity check */
                    double cur_max_g = post_max_g;
                    for (int pol_it = 0; pol_it < 4 && isfinite(cur_max_g); ++pol_it) {
                        double *H_inv_p = matrices + 11 * square, *step_p = vectors + 17 * width;
                        double gdot_p = 0.0;
                        if (inv_and_logdet_spd(p, H_cur, H_inv_p, NULL) != 0) break;
                        for (int j = 0; j < p; ++j) {
                            double acc = 0.0;
                            for (int k = 0; k < p; ++k) acc += H_inv_p[(size_t)j * p + k] * g_cur[k];
                            step_p[j] = acc;
                            gdot_p += g_cur[j] * acc;
                        }
                        if (!(isfinite(gdot_p) && gdot_p >= 0.0 && gdot_p < 1e-6)) break;
                        double als_p = 1.0;
                        double pol_tol = 1e-12 * fmin(1.0 + fabs(ll_cur), 1e3);
                        int pol_ok = 0;
                        for (int ps = 0; ps < 6; ++ps, als_p *= 0.5) {
                            int b_moved = 0;
                            for (int j = 0; j < p; ++j) {
                                b_try[j] = b_vec[j] + als_p * step_p[j];
                                if (b_try[j] != b_vec[j]) b_moved = 1;
                            }
                            if (!b_moved) break;
                            double ll_try = eval_protein_obj_grad_hess_v8_c(summary,quad, dual, J_c, workspace, cache,
                                eval_p, b_try, X_des, expand || mode == 1, ridge_prec, n_obs, obs_idx, pos_in_obs, active,
                                eta_obs_g, off_g, d_lat_g, Sigma_inv, const_term1, J_c, v_post_obs,
                                Y_p, Q_p, alpha_p, pi_p, sig2_p, Ku, N, use_ascertainment, rho_eff_g,
                                bb_alpha, bb_beta, dpc_alpha, dpc_beta, dpc_pi0, decoy_mu, decoy_var,
                                gh_z, gh_log_w, Q, 1, g_try, H_try, NULL
                            );
                            double try_max_g = 0.0;
                            for (int j = 0; j < p; ++j) {
                                if (!isfinite(g_try[j])) { try_max_g = NAN; break; }
                                if (fabs(g_try[j]) > try_max_g) try_max_g = fabs(g_try[j]);
                            }
                            if (isfinite(ll_try) && isfinite(try_max_g) &&
                                ll_try >= ll_cur - pol_tol && try_max_g <= 0.90 * cur_max_g) {
                                memcpy(b_vec, b_try, (size_t)p * sizeof(double));
                                memcpy(g_cur, g_try, (size_t)eval_p * sizeof(double));
                                memcpy(H_cur, H_try, (size_t)eval_p * (size_t)eval_p * sizeof(double));
                                ll_cur = ll_try;
                                cur_max_g = try_max_g;
                                pol_ok = 1;
                                break;
                            }
                        }
                        if (!pol_ok || cur_max_g < post_g_tol) break;
                    }
                    double *H_inv_f = matrices + 12 * square;
                    double gdot_f = 0.0, max_s_f = 0.0, max_b = 0.0;
                    for (int j = 0; j < p; ++j) if (fabs(b_vec[j]) > max_b) max_b = fabs(b_vec[j]);
                    if (isfinite(cur_max_g) && inv_and_logdet_spd(p, H_cur, H_inv_f, NULL) == 0) {
                        for (int j = 0; j < p; ++j) {
                            double acc = 0.0;
                            for (int k = 0; k < p; ++k) acc += H_inv_f[(size_t)j * p + k] * g_cur[k];
                            gdot_f += g_cur[j] * acc;
                            if (fabs(acc) > max_s_f) max_s_f = fabs(acc);
                        }
                        if (isfinite(gdot_f) && gdot_f >= 0.0 &&
                            (cur_max_g < post_g_tol ||
                             (cur_max_g <= 1e-6 && gdot_f <= 1e-14 &&
                              max_s_f <= 1e-9 * (1.0 + fmin(max_b, 1e3))))) {
                            opt_ok[mode] = 1;
                        }
                    }
                    break;
                }
            }
            if (mode == 0) ll0 = ll_cur;
            else ll1 = ll_cur;
        }

        double retry_tol=(!summary || summary->direct) ? 5e-11 : 0.;
        if (quad && (!opt_ok[0] || !opt_ok[1] || !(ll1-ll0 > retry_tol*(double)N*N))) {
            quad=NULL;
            goto retry_fit;
        }
        if (!opt_ok[0] || !opt_ok[1] || !isfinite(ll0) || !isfinite(ll1)) {
            if (out_status) out_status[g] = -3;
            free(inverse.d); free(lrt_i_heap);
            continue;
        }

        /* Every accepted step, including a damped step and terminal polish,
           installs an exact Hessian. Failed trials write separate scratch. */
        double *H1_exact = matrices + 7 * square, *H1_inv = matrices + 14 * square;
        double ll1_chk = ll1;
        int h1_spd_ok = isfinite(ll1_chk) && (inv_and_logdet_spd(p1_loc, H1_exact, H1_inv, NULL) == 0);
        if (!h1_spd_ok && isfinite(ll1_chk) && p0_loc > r0_anc) {
            double *H1_opt = matrices + 15 * square;
            (void)eval_protein_obj_grad_hess_v8_c(summary,quad, dual, J_c, workspace, cache,
                p1_loc, b1, X_full, 1, ridge_prec, n_obs, obs_idx, pos_in_obs, active,
                eta_obs_g, off_g, d_lat_g, Sigma_inv, const_term1, J_c, v_post_obs,
                Y_p, Q_p, alpha_p, pi_p, sig2_p, Ku, N, use_ascertainment, rho_eff_g,
                bb_alpha, bb_beta, dpc_alpha, dpc_beta, dpc_pi0, decoy_mu, decoy_var,
                gh_z, gh_log_w, Q, 0, NULL, H1_opt, NULL
            );
            for (int k = r0_anc; k < p0_loc; ++k) H1_opt[k * p1_loc + k] += 1e-10;
            h1_spd_ok = (inv_and_logdet_spd(p1_loc, H1_opt, H1_inv, NULL) == 0);
        }
        double estimate = b1[p1_loc-1], v_se = h1_spd_ok ? H1_inv[p1_loc*p1_loc-1] : NAN;
        double original_v=v_se;
        if (h1_spd_ok && robust_df && robust_df[g] > 25) {
            size_t p = p1_loc;
            /* Scores and diagonal block leverages are projected immediately
               through the inverse information at the accepted optimum. */
            double *mem = calloc(2u * (size_t)N + p, sizeof(double));
            if (!mem) alloc_err = 1;
            else {
                ortho_info e = {p1_loc, mem, mem + N, mem + 2u*N, H1_inv,0,0};
                double test = eval_protein_obj_grad_hess_v8_c(summary,quad, dual, J_c, workspace, cache,
                    p1_loc, b1, X_full, 1, ridge_prec, n_obs, obs_idx, pos_in_obs, active,
                    eta_obs_g, off_g, d_lat_g, Sigma_inv, const_term1, J_c, v_post_obs,
                    Y_p, Q_p, alpha_p, pi_p, sig2_p, Ku, N, use_ascertainment, rho_eff_g,
                    bb_alpha, bb_beta, dpc_alpha, dpc_beta, dpc_pi0, decoy_mu, decoy_var,
                    gh_z, gh_log_w, Q, 1, NULL, matrices + 15*square, &e);
                if (isfinite(test)) v_se = ortho_variance(&e, N, robust_df[g], v_se);
                free(mem);
            }
        }
        free(inverse.d); free(lrt_i_heap);

        if (!h1_spd_ok) {
            if (out_status) out_status[g] = -4;
            continue;
        }
        if (!(isfinite(v_se) && v_se > 0.0)) {
            if (out_status) out_status[g] = -4;
            continue;
        }
        double raw_lrt = 2.0 * (ll1_chk - ll0);
        if (!isfinite(raw_lrt) || raw_lrt < -1e-6 || !isfinite(estimate)) {
            if (out_status) out_status[g] = -4;
            continue;
        }
        out_delta[g] = estimate;
        out_se[g] = sqrt(v_se);
        /* Apply the same variance ratio to the squared likelihood root. */
        out_lrt[g] = raw_lrt > 0.0 ? raw_lrt * (original_v / v_se) : 0.0;
        if (out_status) out_status[g] = 0;
    }
    free(ions.data);
    free(fit.data);
    }
    ice_panel_free(&panel);
    return alloc_err ? -2 : 0;
}

int ice_lrt_v8_c_packed(int layout,
    const double *Y_ion,
    const double *Q_sub,
    const double *alpha_ion,
    const double *pi_ion,
    const double *sigma2_cell,
    const int *keep_ion,
    const int *prot_starts,
    const int *prot_ends,
    int M,
    const double *eta_obs,
    const double *v_tech_diag,
    const double *V_tech_full,
    int use_full_schur,
    int use_ascertainment,
    double rho_miss,
    const double *rho_miss_vec,
    const int *obs_runs,
    const double *tau_tilde_sq,
    double gamma_scale,
    const double *dpc_alpha,
    const double *dpc_beta,
    const double *dpc_pi0,
    const double *decoy_mu,
    const double *decoy_var,
    const double *X_null,
    int p_null,
    const double *v_contrast,
    double tau_delta,
    const double *protein_offset,       /* G x N or NULL */
    const double *protein_offset_var,   /* G x N or NULL */
    double bb_alpha,
    double bb_beta,
    const double *gh_z,
    const double *gh_log_w,
    int Q,
    int G,
    int N,
    double *out_delta,
    double *out_se,
    double *out_lrt,
    int *out_status
) {
    return ice_ortho_lrt(layout, Y_ion, Q_sub, alpha_ion, pi_ion, sigma2_cell, keep_ion, prot_starts,
                     prot_ends, M, eta_obs, v_tech_diag, V_tech_full, use_full_schur,
                     use_ascertainment, rho_miss, rho_miss_vec, obs_runs, tau_tilde_sq, gamma_scale,
                     dpc_alpha, dpc_beta, dpc_pi0, decoy_mu, decoy_var, X_null, p_null, v_contrast,
                     tau_delta, protein_offset, protein_offset_var, bb_alpha, bb_beta, gh_z,
                     gh_log_w, Q, G, N, out_delta, out_se, out_lrt, out_status, NULL);
}
int ice_lrt_v8_c(
    const double *Y_ion,
    const double *Q_sub,
    const double *alpha_ion,
    const double *pi_ion,
    const double *sigma2_cell,
    const int *keep_ion,
    const int *prot_starts,
    const int *prot_ends,
    int M,
    const double *eta_obs,
    const double *v_tech_diag,
    const double *V_tech_full,
    int use_full_schur,
    int use_ascertainment,
    double rho_miss,
    const double *rho_miss_vec,
    const int *obs_runs,
    const double *tau_tilde_sq,
    double gamma_scale,
    const double *dpc_alpha,
    const double *dpc_beta,
    const double *dpc_pi0,
    const double *decoy_mu,
    const double *decoy_var,
    const double *X_null,
    int p_null,
    const double *v_contrast,
    double tau_delta,
    const double *protein_offset,       /* G x N or NULL */
    const double *protein_offset_var,   /* G x N or NULL */
    double bb_alpha,
    double bb_beta,
    const double *gh_z,
    const double *gh_log_w,
    int Q,
    int G,
    int N,
    double *out_delta,
    double *out_se,
    double *out_lrt,
    int *out_status
) {
    return ice_lrt_v8_c_packed(0,
        Y_ion, Q_sub, alpha_ion, pi_ion, sigma2_cell, keep_ion,
        prot_starts, prot_ends, M, eta_obs, v_tech_diag, V_tech_full,
        use_full_schur, use_ascertainment, rho_miss, rho_miss_vec, obs_runs, tau_tilde_sq,
        gamma_scale, dpc_alpha, dpc_beta, dpc_pi0, decoy_mu, decoy_var,
        X_null, p_null, v_contrast, tau_delta, protein_offset, protein_offset_var,
        bb_alpha, bb_beta, gh_z, gh_log_w, Q, G,
        N, out_delta, out_se, out_lrt, out_status);
}


int ice_lrt_ptm_v8_c(
    const double *Y_ion,
    const double *Q_sub,
    const double *alpha_ion,
    const double *pi_ion,
    const double *sigma2_cell,
    const int *keep_ion,
    const int *prot_starts,
    const int *prot_ends,
    int M,
    const double *eta_obs,
    const double *v_tech_diag,
    const double *V_tech_full,
    int use_full_schur,
    int use_ascertainment,
    double rho_miss,
    const double *rho_miss_vec,
    const int *obs_runs,
    const double *tau_tilde_sq,
    double gamma_scale,
    const double *dpc_alpha,
    const double *dpc_beta,
    const double *dpc_pi0,
    const double *decoy_mu,
    const double *decoy_var,
    const double *X_null,
    int p_null,
    const double *v_contrast,
    double tau_delta,
    const double *protein_offset,
    const double *protein_offset_var,
    double bb_alpha,
    double bb_beta,
    const double *gh_z,
    const double *gh_log_w,
    int Q,
    int G,
    int N,
    double *out_delta,
    double *out_se,
    double *out_lrt,
    int *out_status
) {
    return ice_lrt_v8_c(
        Y_ion, Q_sub, alpha_ion, pi_ion, sigma2_cell, keep_ion, prot_starts, prot_ends, M,
        eta_obs, v_tech_diag, V_tech_full, use_full_schur, use_ascertainment, rho_miss,
        rho_miss_vec, obs_runs, tau_tilde_sq, gamma_scale, dpc_alpha, dpc_beta, dpc_pi0,
        decoy_mu, decoy_var, X_null, p_null, v_contrast, tau_delta,
        protein_offset, protein_offset_var, bb_alpha, bb_beta,
        gh_z, gh_log_w, Q, G, N, out_delta, out_se, out_lrt, out_status
    );
}

int dcov_bh_v8_c(
    const double *t_stat,
    const double *df_eff,
    const double *p_bh,
    const double *cov_in,
    const int *k_eff,
    const int *cap_w1_mask,
    const int *folds_in,
    int G,
    int D_cov,
    double alpha,
    double w_lo,
    double w_hi,
    int dir_min_sym_calls,
    int cov_min_sym_calls,
    uint64_t seed,
    int use_mcbky,
    int mcbky_min_k,
    double mcbky_eta_damp,
    double *out_w_dcov,
    double *out_p_dcov,
    double *out_q_stage1,
    double *out_q_dcov,
    int *out_dir_active,
    int *out_mcbky_active,
    int *out_mcbky_r1,
    double *out_mcbky_gamma,
    int *out_mcbky_n_elig
) {
    if (!t_stat || !df_eff || !p_bh || !cov_in || !k_eff ||
        !out_w_dcov || !out_p_dcov || !out_q_stage1 || !out_q_dcov ||
        !out_dir_active || !out_mcbky_active || !out_mcbky_r1 || !out_mcbky_gamma || !out_mcbky_n_elig) {
        return -1;
    }
    int rc = dcov_bh_mcbky_v7_c(
        t_stat, df_eff, cov_in, k_eff, folds_in, G, D_cov, alpha, w_lo, w_hi,
        dir_min_sym_calls, cov_min_sym_calls, seed, use_mcbky, mcbky_min_k, mcbky_eta_damp,
        out_p_dcov, out_q_stage1, out_q_dcov, out_dir_active,
        out_mcbky_active, out_mcbky_r1, out_mcbky_gamma, out_mcbky_n_elig
    );
    if (rc != 0) return rc;

    int n_cap = 0;
    for (int g = 0; g < G; ++g) {
        if (isfinite(p_bh[g]) && isfinite(out_p_dcov[g])) {
            double wv = (out_p_dcov[g] > 0.0)
                        ? fmin(w_hi, fmax(w_lo, p_bh[g] / fmax(out_p_dcov[g], 1e-300)))
                        : 1.0;
            out_w_dcov[g] = wv;
            if (cap_w1_mask != NULL && cap_w1_mask[g] != 0) n_cap++;
        } else {
            out_w_dcov[g] = NAN;
        }
    }
    if (cap_w1_mask == NULL || n_cap == 0) {
        return 0;
    }

    /* GRW cap after the directional split. Realised ratios do not lie
       on the prior simplex. Preserve all unmasked p-values exactly. */
    for (int g = 0; g < G; ++g) {
        if (cap_w1_mask[g] && isfinite(out_w_dcov[g])) {
            out_w_dcov[g] = fmin(out_w_dcov[g], 1.0);
            out_p_dcov[g] = fmax(out_p_dcov[g], p_bh[g]);
        }
    }
    if (use_mcbky) {
        return mc_stopped_bky_v7_c(
            out_p_dcov, k_eff, G, alpha, mcbky_min_k, mcbky_eta_damp,
            out_q_stage1, out_q_dcov, out_mcbky_active,
            out_mcbky_r1, out_mcbky_gamma, out_mcbky_n_elig
        );
    }
    rc = bh_adjust_v7_c(out_p_dcov, G, out_q_stage1);
    if (rc == 0) {
        memcpy(out_q_dcov, out_q_stage1, (size_t)G * sizeof(double));
        int r1 = 0;
        for (int g = 0; g < G; ++g) if (isfinite(out_q_stage1[g]) && out_q_stage1[g] <= alpha) r1++;
        *out_mcbky_active = 0;
        *out_mcbky_r1 = r1;
        *out_mcbky_gamma = 1.0;
        *out_mcbky_n_elig = 0;
    }
    return rc;
}

#include "iceman_inference_v2.h"

#include "iceman_wposs_v2.h"
#include "iceman_isopure_v2.h"
#include "iceman_joint_ptm_v2.h"
#include "iceman_bridge_tmt_v3.h"

#define ICE_CSVA_NATIVE
#include "iceman_csva_v3.h"
#undef ICE_CSVA_NATIVE

#define ICE_GLMM_API
#include "iceman_glmm_v3.h"
#include "iceman_glmm_precursor_v31.h"

/* Summary-data ABI for both language bindings. Curves are three contiguous
   run vectors in logistic units. Outputs are six G-vectors then G by v
   marginal log variances. Masked tests stay in the BH denominator. */
int ice_glmm_c_receipt(int g, int n, int p, int q, int nc, int nb, int top,
               int gh, int strict, int nl, const int *id, const int *batch,
               const double *y, const double *x, const double *c,
               const double *z, const double *curves, const double *limit,
               double *out, double *diag, double *dpc, int *steps, double *receipt) {
  if (g < 1 || n < 2 || p < 1 || p > 64 || p >= n || !c || !y ||
      !out || !diag || !dpc || (gh != 15 && gh != 32) ||
      (limit && curves) || (limit && nl != 1 && nl != n))
    return -1;
  int nonzero = 0;
  for (int j = 0; j < p; j++) {
    if (!isfinite(c[j])) return -1;
    nonzero |= c[j] != 0;
  }
  if (!nonzero) return -1;
  size_t G = (size_t)g, N = (size_t)n;
  if (!limit && !curves) {
    if (G > SIZE_MAX / N / sizeof(double)) return -1;
    ice_cs_dpc *fit = malloc(N * sizeof *fit);
    ig_key *key = malloc(N * sizeof *key);
    double *ordered = malloc(G * N * sizeof *ordered);
    int status = -2;
    if (fit && key && ordered) {
      for (size_t i = 0; i < N; i++)
        key[i] = (ig_key){y + i, G, N, i};
      qsort(key, N, sizeof *key, ig_compare_key);
      for (size_t j = 0; j < G; j++)
        for (size_t i = 0; i < N; i++)
          ordered[j*N+i] = y[j*N+key[i].index];
      status = ice_cs_curves(ordered, G, N, fit) ? -3 : 0;
      if (!status)
        for (size_t i = 0; i < N; i++) {
          size_t j = key[i].index;
          dpc[j] = fit[i].a;
          dpc[N + j] = fit[i].b;
          dpc[2*N + j] = fit[i].pi;
        }
    }
    free(ordered);
    free(key);
    free(fit);
    if (status) return status;
    curves = dpc;
  } else if (curves) {
    memcpy(dpc, curves, 3*N*sizeof(double));
  }
  /* A supplied unit ceiling is identical to the default. Keep the
     specialised five-visit tensor kernel available for that case. */
  const double *ceiling = NULL;
  if (curves) {
    for (size_t i = 0; i < N; i++)
      if (curves[2*N+i] != 1) { ceiling = curves+2*N; break; }
  }
  ice_glmm_input_v31 h = {
      .G=g, .N=n, .P=p, .q=q, .n_clusters=nc, .n_batches=nb, .topology=top,
      .cluster_id=id, .batch_id=batch, .X=x, .Z=z, .c_vec=c, .eta_obs=y,
      .dpc_alpha=curves, .dpc_beta=curves ? curves+N : NULL,
      .dpc_pi0_asym=ceiling, .limit=limit, .n_limit=nl,
      .gh_order=gh == 32, .require_obs_estimable=strict, .iterations=steps};
  int rc = ig_proteome_fit(&h, out, out+G, out+2*G, out+3*G,
                                       out+4*G, out+6*G, diag, NULL, receipt);
  if (rc < 0) return rc;
  for (size_t i = 0; i < G; i++)
    if (!isfinite(out[4*G+i])) out[4*G+i] = 1;
  return bh_adjust_v7_c(out+4*G, g, out+5*G) ? -2 : rc;
}

int ice_glmm_c(int g, int n, int p, int q, int nc, int nb, int top,
               int gh, int strict, int nl, const int *id, const int *batch,
               const double *y, const double *x, const double *c,
               const double *z, const double *curves, const double *limit,
               double *out, double *diag, double *dpc, int *steps) {
  return ice_glmm_c_receipt(g, n, p, q, nc, nb, top, gh, strict, nl, id, batch,
                            y, x, c, z, curves, limit, out, diag, dpc, steps, NULL);
}

#define ICEMAN_OMNIBUS_API
#include "iceman_omnibus_v31.h"
#include "iceman_ortho_norm_v4.h"
