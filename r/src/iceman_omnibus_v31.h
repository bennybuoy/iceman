#ifndef ICEMAN_OMNIBUS_V31_H
#define ICEMAN_OMNIBUS_V31_H
/* Row-major calibrated omnibus tests. Link with the native ICEMAN engine.
   Define ICEMAN_OMNIBUS_API to emit the external C ABI in one translation unit.
 */
#ifndef ICEMAN_OMNIBUS_API
#define ICEMAN_OMNIBUS_API static inline
#endif
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define I31_P 32
#define I31_S (I31_P * I31_P)
typedef struct {
  double a, b, pi0;
} ice31_curve;
typedef struct {
  double prob, m, v, d, dd;
} ice31_moment;
static inline double i31_dot(int p, const double *x, const double *y) {
  double a = 0;
  for (int j = 0; j < p; j++)
    a += x[j] * y[j];
  return a;
}
/* All dense small matrices are row major. Returns inverse and log determinant.
 */
static inline int i31_inv(int p, const double *h, double *w, double *ld) {
  double l[I31_S];
  *ld = 0;
  for (int j = 0; j < p; j++)
    for (int k = 0; k <= j; k++) {
      double x = h[j * p + k] - i31_dot(k, l + j * p, l + k * p);
      if (j == k) {
        if (!(x > 0) || !isfinite(x))
          return 0;
        l[j * p + k] = sqrt(x);
        *ld += log(x);
      } else
        l[j * p + k] = x / l[k * p + k];
    }
  for (int j = 0; j < p; j++) {
    double z[I31_P];
    for (int k = 0; k < p; k++)
      z[k] = ((k == j) - i31_dot(k, l + k * p, z)) / l[k * p + k];
    for (int k = p - 1; k >= 0; k--) {
      double x = z[k];
      for (int i = k + 1; i < p; i++)
        x -= l[i * p + k] * w[j * p + i];
      w[j * p + k] = x / l[k * p + k];
    }
  }
  return 1;
}
/* GH15 under a standard normal. d,dd differentiate log Pr(missing) with
 respect to location, including the structural dropout floor. */
static inline ice31_moment ice31_missing(double mu, double sd, ice31_curve c) {
  static const double x[] = {0,
                             .7991290683245481,
                             1.6067100690287297,
                             2.432436827009758,
                             3.289082424398767,
                             4.1962077112690155,
                             5.190093591304782,
                             6.3639478888298395};
  static const double w[] = {.3182595182595182,    .2324622936097323,
                             .08941779539984439,   .017365774492137616,
                             .0015673575035499558, .00005642146405189015,
                             5.975419597920582e-7, 8.589649899633293e-10};
  double z = 0, m = 0, v = 0, d = 0, h = 0;
  for (int j = -7; j <= 7; j++) {
    int k = abs(j);
    double u = j < 0 ? -x[k] : x[k],
           s = 1 / (1 + exp(c.a + c.b * (mu + sd * u)));
    double t = w[k] * (c.pi0 + (1 - c.pi0) * s),
           r = w[k] * (1 - c.pi0) * s * (1 - s);
    z += t;
    m += t * u;
    v += t * u * u;
    d -= r;
    h += r * (1 - 2 * s);
  }
  if (!(z > 0))
    return (ice31_moment){0, NAN, NAN, NAN, NAN};
  m /= z;
  d *= c.b / z;
  return (ice31_moment){z, mu + sd * m, sd * sd * fmax(0, v / z - m * m), d,
                        c.b * c.b * h / z - d * d};
}
/* Positive arguments only. Avoid signgam global writes in parallel loops.
   Shift the smaller arguments before using the Stirling correction. */
static inline long double i31_corr(long double x) {
  long double t = 1 / (x * x);
  return (1.L / 12 + t * (-1.L / 360 +
                          t * (1.L / 1260 +
                               t * (-1.L / 1680 +
                                    t * (1.L / 1188 - t * 691.L / 360360))))) /
         x;
}
static inline long double i31_logbinv(long double a, long double b) {
  long double v = 0;
  while (a < 16) {
    v += logl(a / (a + b));
    a++;
  }
  while (b < 16) {
    v += logl(b / (a + b));
    b++;
  }
  return v + a * log1pl(b / a) + b * log1pl(a / b) +
         .5L * (logl(a) + logl(b) - logl(a + b)) -
         0.91893853320467274178032973640562L + i31_corr(a + b) - i31_corr(a) -
         i31_corr(b);
}
static inline double i31b_sf(double f, double q, double df) {
  if (!(q > 0 && df > 0) || !isfinite(q) || !isfinite(df) || isnan(f))
    return NAN;
  if (f <= 0)
    return 1;
  if (isinf(f))
    return 0;
  long double a = .5L * df, b = .5L * q, r = (long double)q * f / df;
  int flip = r < (b + 1) / (a + 1);
  if (flip) {
    long double t = a;
    a = b;
    b = t;
    r = 1 / r;
  }
  long double x = 1 / (1 + r), s = a + b;
  long double logb = i31_logbinv(a, b);
  long double fac = expl(logb - a * log1pl(r) - b * log1pl(1 / r)) / a;
  long double c = 1, d = 1 / (1 - s * x / (a + 1)), h = d;
  for (int j = 1; j <= 10000; j++) {
    for (int k = 0; k <= 1; k++) {
      long double u = a + 2 * j, t = k ? -(a + j) * (s + j) * x / (u * (u + 1))
                                       : j * (b - j) * x / ((u - 1) * u);
      d = 1 + t * d;
      c = 1 + t / c;
      if (fabsl(d) < LDBL_MIN * 16)
        d = LDBL_MIN * 16;
      if (fabsl(c) < LDBL_MIN * 16)
        c = LDBL_MIN * 16;
      d = 1 / d;
      long double change = c * d;
      h *= change;
      if (k && fabsl(change - 1) < 16 * LDBL_EPSILON) {
        long double p = fac * h;
        return (double)(flip ? 1 - p : p);
      }
    }
  }
  return NAN;
}
/* Pivot columns of [X;L] using only the X rows for norms. The transformed
 lower block is L R^-1 (with the matching permutation folded into R). */
static inline int i31_qr(long double *a, int m, int n, int p) {
  for (int j = 0; j < p; j++) {
    long double s = 0;
    for (int i = 0; i < n; i++)
      s = hypotl(s, a[i * p + j]);
    if (s > 0)
      for (int i = 0; i < m; i++)
        a[i * p + j] /= s;
  }
  for (int j = 0; j < p; j++) {
    int k = j;
    long double best = 0;
    for (int t = j; t < p; t++) {
      long double s = 0;
      for (int i = 0; i < n; i++)
        s += a[i * p + t] * a[i * p + t];
      if (s > best) {
        best = s;
        k = t;
      }
    }
    if (sqrtl(best) <= 64 * DBL_EPSILON * p)
      return j;
    for (int i = 0; i < m; i++) {
      long double tmp = a[i * p + j];
      a[i * p + j] = a[i * p + k] / sqrtl(best);
      if (k != j)
        a[i * p + k] = tmp;
    }
    for (int t = j + 1; t < p; t++)
      for (int pass = 0; pass < 2; pass++) {
        long double s = 0;
        for (int i = 0; i < n; i++)
          s += a[i * p + j] * a[i * p + t];
        for (int i = 0; i < m; i++)
          a[i * p + t] -= s * a[i * p + j];
      }
  }
  return p;
}
/* Give DE calibration the same full-rank Q as the omnibus test,
   transforming the anchor by the identical triangular solve. */
ICEMAN_OMNIBUS_API int iceman_omnibus_coordinates(int n, int p, const double *x,
                                                 const double *c, double *out) {
  if (!x || !c || !out || p < 1 || p > I31_P || n <= p || n > 1000000)
    return -1;
  long double *a = malloc((size_t)(n + 1) * p * sizeof *a);
  if (!a)
    return -2;
  for (int i = 0; i < (n + 1) * p; i++)
    a[i] = i < n * p ? x[i] : c[i - n * p];
  int ok = i31_qr(a, n + 1, n, p) == p;
  for (int i = 0; ok && i < (n + 1) * p; i++) {
    out[i] = (double)a[i];
    ok = isfinite(out[i]);
  }
  free(a);
  return ok ? 0 : -1;
}
/* Return rank, or negative error. Q=[Q0,QL] is n by p. */
static inline int ice31_basis(int n, int p, int rows, const double *x,
                              const double *l, double *Q) {
  if (p < 1 || p > I31_P || n < p || n > 1000000 || rows < 1 || rows > 100000 ||
      !x || !l || !Q)
    return -1;
  long double *a = malloc(sizeof(*a) * (n + rows) * p),
              *b = calloc((size_t)(rows + p) * p, sizeof(*b));
  int ret = -1;
  if (!a || !b)
    goto done;
  for (int i = 0; i < (n + rows) * p; i++) {
    a[i] = i < n * p ? x[i] : l[i - n * p];
    if (!isfinite(a[i]))
      goto done;
  }
  if (i31_qr(a, n + rows, n, p) != p)
    goto done;
  /* Pivoted reorthogonalisation of the contrast rows, then complete with
     coordinate directions pivoted only after rank has been determined. */
  for (int i = 0; i < rows; i++) {
    long double s = 0;
    for (int j = 0; j < p; j++)
      s = hypotl(s, a[(n + i) * p + j]);
    if (s > 0)
      for (int j = 0; j < p; j++)
        b[i * p + j] = a[(n + i) * p + j] / s;
  }
  for (int i = 0; i < p; i++)
    b[(rows + i) * p + i] = 1;
  int rank = 0;
  for (int j = 0; j < p; j++) {
    int k = -1;
    for (int phase = 0; phase < 2 && k < 0; phase++) {
      long double best = 0;
      for (int i = phase ? rows : 0; i < (phase ? rows + p : rows); i++) {
        long double s = 0;
        for (int t = 0; t < p; t++)
          s += b[i * p + t] * b[i * p + t];
        if (s > best) {
          best = s;
          k = i;
        }
      }
      if (sqrtl(best) <= 64 * DBL_EPSILON * p) {
        k = -1;
        continue;
      }
      if (!phase)
        rank++;
      for (int t = 0; t < p; t++)
        b[k * p + t] /= sqrtl(best);
    }
    if (k < 0)
      goto done;
    for (int i = 0; i < n; i++) {
      long double s = 0;
      for (int t = 0; t < p; t++)
        s += a[i * p + t] * b[k * p + t];
      Q[i * p + p - 1 - j] = (double)s;
    }
    for (int i = 0; i < rows + p; i++)
      if (i != k)
        for (int pass = 0; pass < 2; pass++) {
          long double s = 0;
          for (int t = 0; t < p; t++)
            s += b[i * p + t] * b[k * p + t];
          for (int t = 0; t < p; t++)
            b[i * p + t] -= s * b[k * p + t];
        }
    memset(b + k * p, 0, sizeof(*b) * p);
  }
  if (rank)
    ret = rank;
done:
  free(a);
  free(b);
  return ret;
}
/* Independent summaries, fixed sd. Observed detection terms cancel.
 Start with the observed least squares solution. Require full observed
 rank to avoid treating a separated group as a finite MLE. */
static inline double i31_profile(int n, int p, int k, const double *x,
                                 const double *y, const ice31_curve *c,
                                 double sd, const int *weights) {
  double h[I31_S] = {0}, w[I31_S], g[I31_P] = {0}, b[I31_P] = {0}, step[I31_P],
         old[I31_P] = {0}, ld;
  for (int i = 0; i < n; i++)
    if (isfinite(y[i])) {
      const double *r = x + i * p;
      for (int j = 0; j < k; j++) {
        double wt = weights ? weights[i] : 1;
        g[j] += wt * r[j] * y[i];
        for (int t = 0; t <= j; t++)
          h[j * k + t] += wt * r[j] * r[t];
      }
    }
  if (!i31_inv(k, h, w, &ld))
    return NAN;
  for (int j = 0; j < k; j++) {
    if (w[j * k + j] > 1e12)
      return NAN;
    b[j] = i31_dot(k, w + j * k, g);
  }
  double last = -INFINITY, alpha = 1;
  for (int it = 0; it < 60; it++) {
    memset(g, 0, sizeof(double) * k);
    memset(h, 0, sizeof(double) * k * k);
    double ll = 0;
    for (int i = 0; i < n; i++) {
      const double *r = x + i * p;
      double mu = i31_dot(k, r, b), s, a, wt = weights ? weights[i] : 1;
      if (isnan(y[i])) {
        ice31_moment z = ice31_missing(mu, sd, c[i]);
        ll += wt * log(z.prob);
        s = z.d;
        a = -z.dd;
      } else {
        double e = (y[i] - mu) / sd;
        ll -= wt * .5 * e * e;
        s = e / sd;
        a = 1 / (sd * sd);
      }
      for (int j = 0; j < k; j++) {
        g[j] += wt * s * r[j];
        for (int t = 0; t <= j; t++)
          h[j * k + t] += wt * a * r[j] * r[t];
      }
    }
    if (!isfinite(ll))
      return NAN;
    if (ll < last - 1e-13 * (1 + fabs(last))) {
      alpha *= .5;
      for (int j = 0; j < k; j++)
        b[j] = old[j] + alpha * step[j];
      continue;
    }
    if (k == 0)
      return ll;
    if (!i31_inv(k, h, w, &ld))
      return NAN;
    for (int j = 0; j < k; j++)
      step[j] = i31_dot(k, w + j * k, g);
    if (i31_dot(k, step, g) < 1e-16)
      return ll;
    last = ll;
    alpha = 1;
    for (int j = 0; j < k; j++) {
      old[j] = b[j];
      b[j] += step[j];
    }
  }
  return NAN;
}
/* Identical design and detection rows share a sufficient statistic.
   The within-cell sum of squares cancels in the likelihood ratio.
   Fall back to individual observations for unstructured designs. */
static inline double i31_difference(int n, int p, int q, const double *x,
                                    const double *y, const ice31_curve *c,
                                    double sd, const int *cell, int groups) {
  double rows[2 * I31_S], ys[2 * I31_P];
  int weights[2 * I31_P] = {0};
  ice31_curve cs[2 * I31_P];
  if (groups) {
    double sums[I31_P] = {0};
    int counts[2 * I31_P] = {0}, rep[I31_P] = {0};
    for (int i = 0; i < n; i++) {
      int j = cell[i];
      rep[j] = i;
      if (isnan(y[i]))
        counts[j * 2 + 1]++;
      else {
        counts[j * 2]++;
        sums[j] += y[i];
      }
    }
    int m = 0;
    for (int j = 0; j < groups; j++)
      for (int h = 0; h < 2; h++) {
        int wt = counts[j * 2 + h];
        if (!wt)
          continue;
        memcpy(rows + m * p, x + rep[j] * p, sizeof(double) * p);
        ys[m] = h ? NAN : sums[j] / wt;
        cs[m] = c[rep[j]];
        weights[m++] = wt;
      }
    x = rows;
    y = ys;
    c = cs;
    n = m;
  }
  double full = i31_profile(n, p, p, x, y, c, sd, groups ? weights : NULL);
  if (!isfinite(full))
    return NAN;
  double null = i31_profile(n, p, p - q, x, y, c, sd, groups ? weights : NULL);
  if (!isfinite(null) || full < null - 1e-8)
    return NAN;
  return fmax(0, 2 * (full - null));
}
/* n x p basis, G x n responses, NaN missing. Optional fixed sd per row
 (required for missing values), scale and denominator df. Columns F,p,BH,
 success flag, deviance (NaN on residual-variance Gaussian path). */
static inline int ice31_omnibus(int G, int n, int p, int q, const double *x,
                                const double *Y, const ice31_curve *c,
                                const double *sd, const double *scale,
                                const double *df, double *out) {
  if (G < 1 || G > INT_MAX / 16 || p < 1 || p > I31_P || n <= p ||
      n > 1000000 || q < 1 || q > p ||
      (size_t)G > SIZE_MAX / sizeof(double) / n || !x || !Y || !out)
    return -1;
  if (c)
    for (int i = 0; i < n; i++)
      if (!(isfinite(c[i].a) && isfinite(c[i].b) && c[i].b >= 0 &&
            c[i].pi0 >= 0 && c[i].pi0 < 1))
        return -1;
  int groups = 0, *cell = c ? malloc(sizeof(int) * n) : NULL;
  if (c && !cell)
    return -2;
  if (cell) {
    int rep[I31_P];
    for (int i = 0; i < n; i++) {
      int j = 0;
      for (; j < groups; j++) {
        int k = rep[j];
        if (c[i].a == c[k].a && c[i].b == c[k].b && c[i].pi0 == c[k].pi0 &&
            !memcmp(x + i * p, x + k * p, p * sizeof(double)))
          break;
      }
      if (j == groups) {
        if (groups == I31_P) {
          groups = 0;
          break;
        }
        rep[groups++] = i;
      }
      cell[i] = j;
    }
    if (groups * 2 >= n)
      groups = 0;
  }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int g = 0; g < G; g++) {
    double *o = out + 5 * (size_t)g;
    const double *y = Y + (size_t)n * g;
    o[0] = o[4] = NAN;
    o[1] = o[2] = 1;
    o[3] = 0;
    int miss = 0;
    for (int i = 0; i < n; i++)
      miss += isnan(y[i]);
    double s = scale ? scale[g] : 1, nu = df ? df[g] : n - p, f;
    if (!(s > 0 && isfinite(s) && nu > 0 && isfinite(nu)) ||
        (sd && !(sd[g] > 0 && isfinite(sd[g]))))
      continue;
    if (!miss) {
      double b[I31_P] = {0};
      long double acc[I31_P] = {0};
      for (int i = 0; i < n; i++)
        for (int j = 0; j < p; j++)
          acc[j] += (long double)x[i * p + j] * y[i];
      for (int j = 0; j < p; j++)
        b[j] = (double)acc[j];
      double ss = i31_dot(q, b + p - q, b + p - q), v = 0;
      if (sd) {
        v = sd[g] * sd[g];
        o[4] = ss / v;
      } else {
        for (int i = 0; i < n; i++) {
          double e = y[i] - i31_dot(p, x + i * p, b);
          v += e * e;
        }
        v /= n - p;
      }
      f = ss / (q * v * s);
    } else {
      if (!sd || !c || n - miss < p)
        continue;
      o[4] = i31_difference(n, p, q, x, y, c, sd[g], cell, groups);
      f = o[4] / (q * s);
    }
    double prob = i31b_sf(f, q, nu);
    if (isfinite(f) && prob >= 0 && prob <= 1) {
      o[0] = f;
      o[1] = prob;
      o[3] = 1;
    }
  }
  free(cell);
  return 0;
}
int bh_adjust_v7_c(const double *, int, double *);
double digamma_c(double);
double trigamma_c(double);
int ice_lrt_v8_c_packed(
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
    int Q, int G, int N, double *out_delta, double *out_se, double *out_lrt,
    int *out_status);
int dcov_bh_v8_c(const double *t_stat, const double *df_eff, const double *p_bh,
                 const double *cov_in, const int *k_eff, const int *cap_w1_mask,
                 const int *folds_in, int G, int D_cov, double alpha,
                 double w_lo, double w_hi, int dir_min_sym_calls,
                 int cov_min_sym_calls, uint64_t seed, int use_mcbky,
                 int mcbky_min_k, double mcbky_eta_damp, double *out_w_dcov,
                 double *out_p_dcov, double *out_q_stage1, double *out_q_dcov,
                 int *out_dir_active, int *out_mcbky_active, int *out_mcbky_r1,
                 double *out_mcbky_gamma, int *out_mcbky_n_elig);
/* Outputs, row major G x 5: F,p,BH,valid,dCovBH. Failed fits stay
   in the testing family with p=1. Adjust once across all blocks.
   For unsigned F use symmetric dCovBH. The native interface takes t:
   invert the two-sided t(2) survival algebraically. This transports
   p-values only, without approximating F by a t distribution. */
ICEMAN_OMNIBUS_API int iceman_omnibus_adjust(int G, int D, const double *cov,
                                             const int *cap, double *o) {
  if (G < 1 || G > INT_MAX / 16 || D < 1 || D > 15 || !cov || !o ||
      (size_t)G > SIZE_MAX / 16 / sizeof(double))
    return -1;
  double *t = malloc(sizeof(double) * 7 * G);
  int *k = malloc(sizeof(int) * G);
  if (!t || !k) {
    free(t);
    free(k);
    return -2;
  }
  double *nu = t + G, *p = nu + G, *w = p + G, *pw = w + G, *st = pw + G,
         *q = st + G;
  int dir, mc, r, ne;
  double gam;
  for (int i = 0; i < G; i++) {
    double *row = o + 5 * i;
    if (row[3] != 1 || !isfinite(row[0]) || row[0] < 0 ||
        !(row[1] >= 0 && row[1] <= 1)) {
      row[0] = NAN;
      row[1] = 1;
      row[3] = 0;
    }
    double a = p[i] = row[1];
    k[i] = 1;
    nu[i] = 2;
    t[i] = (1 - a) * sqrt(2 / (2 - a)) / sqrt(fmax(a, 1e-300));
  }
  int rc = bh_adjust_v7_c(p, G, q);
  if (rc) {
    free(t);
    free(k);
    return rc;
  }
  for (int i = 0; i < G; i++)
    o[5 * i + 2] = q[i];
  rc = dcov_bh_v8_c(t, nu, p, cov, k, cap, NULL, G, D, .05, .35, 2.4, INT_MAX,
                    35, 42, 0, 2, .75, w, pw, st, q, &dir, &mc, &r, &gam, &ne);
  if (!rc)
    for (int i = 0; i < G; i++)
      o[5 * i + 4] = o[5 * i + 3] ? q[i] : 1;
  free(t);
  free(k);
  return rc;
}
/* Normalise a designated calibration contrast BEFORE native preprocessing.
   Hold that scientific comparison fixed when changing the multi-row test.
   The minimum-norm run weights w satisfying X'w = c are proportional
   to QL. Set ||w||_1 = 2, i.e. one difference of means for a balanced
   pair, so changing contrast units cannot silently change the native ridge.
   The calibration direction (including its orientation) is a separate
   input from the row space of L. */
static inline int i31b_anchor(int n, int p, const double *X, const double *c,
                              double *out) {
  if (!out || p < 1 || p > I31_P || n <= p || n > 1000000)
    return -1;
  double *Q = malloc(sizeof(double) * n * p);
  if (!Q)
    return -2;
  if (ice31_basis(n, p, 1, X, c, Q) != 1) {
    free(Q);
    return -1;
  }
  long double one = 0, dot = 0, ss = 0;
  for (int i = 0; i < n; i++)
    one += fabsl(Q[i * p + p - 1]);
  for (int j = 0; j < p; j++) {
    long double a = 0;
    for (int i = 0; i < n; i++)
      a += (long double)X[i * p + j] * Q[i * p + p - 1];
    dot += a * c[j];
    ss += (long double)c[j] * c[j];
  }
  free(Q);
  long double scale = 2 * fabsl(dot) / (one * ss);
  if (!(scale > 0 && isfinite(scale)))
    return -1;
  for (int j = 0; j < p; j++) {
    out[j] = (double)(scale * c[j]);
    if (!isfinite(out[j]))
      return -1;
  }
  return 0;
}
/* Canonical coordinates of a subspace using pivoted projections of run
   axes. Native order is already canonicalised by the ICEMAN caller.
   Round only at native precision, to suppress QR sign/tie noise. */
static inline int i31b_frame(int n, int p, int from, int end, double *Q) {
  for (int j = from; j < end; j++) {
    double best = 0, v[I31_P] = {0};
    int r = 0;
    for (int i = 0; i < n; i++) {
      double s = i31_dot(end - j, Q + i * p + j, Q + i * p + j);
      if (s > best + 1e-13) {
        best = s;
        r = i;
      }
    }
    if (!(best > 0))
      return -1;
    for (int h = j; h < end; h++)
      v[h] = Q[r * p + h] / sqrt(best);
    double sign = v[j] < 0 ? -1 : 1;
    v[j] += sign;
    for (int i = 0; i < n; i++) {
      double *a = Q + i * p;
      double z = i31_dot(end - j, a + j, v + j) / fabs(v[j]);
      for (int h = j; h < end; h++)
        a[h] -= v[h] * z;
      a[j] = round(-sign * a[j] * 1e13) / 1e13;
    }
  }
  return 0;
}
/* The last column is packed separately by the existing GLM residual ABI.
   Frame the entire column space of X, independently of every test row. */
ICEMAN_OMNIBUS_API int iceman_full_frame(int n, int p, int q, const double *x,
                                         const double *l, double *out) {
  double zero[I31_P] = {0};
  if (q < 1 || q > p || ice31_basis(n,p,q,x,l,out) != q ||
      iceman_omnibus_coordinates(n,p,x,zero,out) || i31b_frame(n,p,0,p,out))
    return -1;
  for (int j=0; j<p; ++j) out[n*p+j] = j==p-1;
  return 0;
}

static int ice_ns_cmp(const void *a, const void *b) {
  double x=*(const double*)a, y=*(const double*)b;
  return (x>y)-(x<y);
}

/* Natural spline basis without an intercept, in row-major order. */
ICEMAN_OMNIBUS_API int iceman_ns_basis(int n, int df, const double *x,
                                       const double *knots, const double *boundary,
                                       double *out) {
  if (!x || !out || n<1 || n>1000000 || df<1 || df>=I31_P) return -1;
  double lo=x[0], hi=x[0], k[I31_P];
  for (int i=0;i<n;i++) {
    if (!isfinite(x[i])) return -1;
    lo=fmin(lo,x[i]); hi=fmax(hi,x[i]);
  }
  if (boundary) { lo=boundary[0]; hi=boundary[1]; }
  if (!(hi>lo) || !isfinite(hi-lo)) return -1;
  if (!knots && df>1) {
    double *a=malloc(sizeof(double)*n);
    if (!a) return -2;
    int m=0;
    for (int i=0;i<n;i++) if (lo<=x[i] && x[i]<=hi) a[m++]=x[i];
    if (!m) {free(a); return -1;}
    qsort(a,m,sizeof(double),ice_ns_cmp);
    for (int j=1;j<df;j++) {
      double z=(m-1)*((double)j/df);
      int h=(int)z;
      k[j-1]=a[h]+(z-h)*(a[h+(h<m-1)]-a[h]);
    }
    free(a);
    knots=k;
  }
  /* Cardinal natural interpolants at the interior and right boundary
     knots. The left endpoint is fixed to zero, so an intercept is
     independent. Factor the symmetric tridiagonal curvature system once
     for all right-hand sides. This avoids cancellation of truncated powers. */
  double t[I31_P], h[I31_P], diag[I31_P], M[I31_P][I31_P]={{0}};
  t[0]=lo;
  for (int j=1;j<=df;j++) {
    t[j]=j==df ? hi : knots[j-1];
    h[j]=t[j]-t[j-1];
    if (!(h[j]>0) || !isfinite(h[j])) return -1;
  }
  for (int i=1;i<df;i++) {
    double ratio=i>1 ? h[i]/diag[i-1] : 0;
    diag[i]=2*(h[i]+h[i+1])-ratio*h[i];
    if (!(diag[i]>0) || !isfinite(diag[i])) return -1;
    for (int j=1;j<=df;j++) {
      double left=((i==j)-(i-1==j))/h[i];
      double right=((i+1==j)-(i==j))/h[i+1];
      M[i][j]=6*(right-left)-ratio*M[i-1][j];
    }
  }
  for (int i=df-1;i>=1;i--)
    for (int j=1;j<=df;j++)
      M[i][j]=(M[i][j]-h[i+1]*M[i+1][j])/diag[i];
  for (int i=0;i<n;i++) {
    int r=1;
    while (r<df && x[i]>t[r]) r++;
    double u=(x[i]-t[r-1])/h[r], v=1-u;
    for (int j=1;j<=df;j++) {
      double y0=(j==r-1),y1=(j==r),m0=M[r-1][j],m1=M[r][j];
      double b=v*y0+u*y1;
      if (x[i]<lo) b-=u*h[r]*h[r]*m1/6;
      else if (x[i]>hi) b-=v*h[r]*h[r]*m0/6;
      else b+=((v*v*v-v)*m0+(u*u*u-u)*m1)*h[r]*h[r]/6;
      if (!isfinite(b)) return -1;
      out[i*df+j-1]=b;
    }
  }
  return 0;
}
/* Pick a direction from the tested space in canonical run order when the
   caller has no designated comparison. This is independent of the row
   basis of L. For one row retain its orientation and native ridge units. */
ICEMAN_OMNIBUS_API int iceman_omnibus_anchor(int n, int p, int q,
                                             const double *x, const double *l,
                                             const double *anchor,
                                             double *out) {
  if (p < 1 || p > I31_P || n <= p || n > 1000000 || q < 1 || q > p || !out ||
      (q == 1 && anchor))
    return -1;
  double *Q = malloc(sizeof(double) * (size_t)n * p);
  if (!Q)
    return -2;
  int rc = -1;
  if (ice31_basis(n, p, q, x, l, Q) == q) {
    double c[I31_P] = {0};
    if (!anchor && q > 1) {
      if (i31b_frame(n, p, p - q, p, Q))
        goto done;
      for (int j = 0; j < p; j++) {
        long double z = 0;
        for (int i = 0; i < n; i++)
          z += (long double)x[i * p + j] * Q[i * p + p - q];
        c[j] = (double)z;
      }
      anchor = c;
    }
    rc = i31b_anchor(n, p, x, anchor ? anchor : l, out);
  }
done:
  free(Q);
  return rc;
}
/* Same borrowed arrays and layout as ice_lrt_v8_c_packed (including
   normalisation, Huber-Schur covariance, probit, EB and GH quadrature).
   X,L in native run order. For q=1 supply the matching native
   reparameterisation, ridge width and df_use. For q>1 pass df_bio
   (no single-direction censoring bonus). All components of a nested
   sequence use the identical calibrated data. Remove the directional
   ridge for q>1 so intermediate maximised objectives cancel. */
ICEMAN_OMNIBUS_API int iceman_omnibus_precursor(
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
    const double *df, double *out) {
  if (G < 1 || G > INT_MAX / 16 || N <= p || N > 1000000 || q < 1 || q > p ||
      p > I31_P || !df || !out || !obs_runs || !eta_obs || !Y_ion ||
      (layout < 0 && !V_tech_full) || !tau_tilde_sq || M < G ||
      M > INT_MAX / N || (size_t)M > SIZE_MAX / sizeof(double) / N ||
      (size_t)G > SIZE_MAX / sizeof(double) / 16 ||
      (!layout && (size_t)G > SIZE_MAX / sizeof(double) / N / N) ||
      (layout > 0 && (size_t)G > SIZE_MAX / sizeof(double) / N / layout))
    return -1;
  for (size_t i = 0; i < (size_t)M * N; i++)
    if (isinf(Y_ion[i]))
      return -1;
  double *Q = malloc(sizeof(double) * N * (2 * p + 1)),
         *d = malloc(sizeof(double) * 3 * G);
  int *status = malloc(sizeof(int) * G);
  int rc = -2;
  if (!Q || !d || !status)
    goto done;
  rc = -1;
  if (ice31_basis(N, p, q, X, L, Q) != q)
    goto done;
  if (q > 1 && (i31b_frame(N, p, 0, p - q, Q) || i31b_frame(N, p, p - q, p, Q)))
    goto done;
  for (int i = 0; i < G; i++) {
    double *a = out + 5 * i;
    a[0] = 0;
    a[1] = a[2] = a[4] = 1;
    a[3] = df[i] > 0 && isfinite(df[i]) && tau_tilde_sq[i] > 0 &&
           isfinite(tau_tilde_sq[i]);
    {
      double low = INFINITY, high = -INFINITY;
      double A[I31_S] = {0}, W[I31_S], ld;
      for (int j = 0; j < N; j++)
        if (obs_runs[(size_t)i * N + j]) {
          double eta = eta_obs[(size_t)i * N + j];
          if (!isfinite(eta))
            a[3] = 0;
          low = fmin(low, eta);
          high = fmax(high, eta);
          for (int k = 0; k < p; k++)
            for (int l = 0; l <= k; l++)
              A[k * p + l] += Q[j * p + k] * Q[j * p + l];
        }
      if (!(high > low) || !i31_inv(p, A, W, &ld))
        a[3] = 0;
      else
        for (int k = 0; k < p; k++)
          if (W[k * p + k] > 1e12)
            a[3] = 0;
    }
  }
  for (int h = p - q; h < p; h++) {
    double *b = Q + N * p, *v = b + N * p, *lrt = d + 2 * G;
    const double *xn = b, *vc = v;
    double width = 1e100;
    for (int j = 0; j < N; j++) {
      memcpy(b + j * h, Q + j * p, h * sizeof(double));
      v[j] = Q[j * p + h];
    }
    if (q == 1) {
      if (p_null != h || !v_contrast || (h && !X_null))
        goto done;
      /* Check both subspaces before using the native units. */
      for (int k = 0; k <= h; k++) {
        double z[I31_P] = {0}, norm = 0;
        for (int i = 0; i < N; i++) {
          double a = k == h ? v_contrast[i] : X_null[i * h + k];
          norm += a * a;
          for (int j = 0; j < p; j++)
            z[j] += a * Q[i * p + j];
        }
        if (!(norm > 0) || !isfinite(norm) ||
            fabs(i31_dot(p, z, z) - norm) > 1e-10 * norm ||
            (k < h ? fabs(z[h]) > 1e-9 * sqrt(norm)
                   : fabs(z[h]) < 1e-10 * sqrt(norm)))
          goto done;
      }
      xn = X_null;
      vc = v_contrast;
      width = tau_delta;
    }
    rc = ice_lrt_v8_c_packed(
        layout, Y_ion, Q_sub, alpha_ion, pi_ion, sigma2_cell, keep_ion,
        prot_starts, prot_ends, M, eta_obs, v_tech_diag, V_tech_full,
        use_full_schur, use_ascertainment, rho_miss, rho_miss_vec, obs_runs,
        tau_tilde_sq, gamma_scale, dpc_alpha, dpc_beta, dpc_pi0, decoy_mu,
        decoy_var, xn, h, vc, width, protein_offset, protein_offset_var,
        bb_alpha, bb_beta, gh_z, gh_log_w, gh_count, G, N, d, d + G, lrt,
        status);
    if (rc)
      goto done;
    for (int i = 0; i < G; i++) {
      if (status[i] || !isfinite(lrt[i]) || lrt[i] < 0)
        out[5 * i + 3] = 0;
      else
        out[5 * i] += lrt[i];
    }
  }
  for (int i = 0; i < G; i++) {
    double *a = out + 5 * i;
    a[0] /= q;
    double prob = i31b_sf(a[0], q, df[i]);
    if (a[3] && isfinite(a[0]) && prob >= 0 && prob <= 1)
      a[1] = prob;
    else {
      a[3] = 0;
      a[0] = NAN;
    }
  }
done:
  free(Q);
  free(d);
  free(status);
  return rc;
}
/* Logistic detection, no structural dropout in the automatic model.
   Track 15A inverse-probability moments against 1 and the fraction of
   OTHER runs detected. Profile the intercept out analytically:
   sum_obs exp(-a-b*y)=#missing. Slope matches the missing-run mean
   of the instrument. Return a constant curve on a boundary/failure. */
static inline int i31b_curve(int G, int n, const double *Y, const double *cov,
                             double *tmp, ice31_curve *c) {
  double miss = 0, h = 0, sum = 0;
  for (int g = 0; g < G; g++) {
    double m = cov[2 * g + 1] * n;
    miss += m;
    h += m * (n - m) / (n - 1);
    sum += cov[2 * g] * (n - m);
  }
  double obs = (double)n * G - miss;
  if (!miss) {
    *c = (ice31_curve){0, 0, 0};
    return 0;
  }
  if (obs < 1 || !isfinite(sum))
    return -1;
  *c = (ice31_curve){log(obs / miss), 0, 0};
  double target = h / miss, center = sum / obs, b = 0;
  for (int it = 0; it < 20; it++) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (G >= 256)
#endif
    for (int g = 0; g < G; g++) {
      double s = 0, t = 0;
      for (int i = 0; i < n; i++) {
        double y = Y[(size_t)g * n + i] - center;
        if (isfinite(y)) {
          double e = exp(-b * y);
          s += e;
          t += y * e;
        }
      }
      tmp[2 * g] = s;
      tmp[2 * g + 1] = t;
    }
    long double s = 0, r = 0, j = 0;
    for (int g = 0; g < G; g++) {
      double f = (n - 1 - n * cov[2 * g + 1]) / (n - 1) - target;
      s += tmp[2 * g];
      r += tmp[2 * g] * f;
      j += tmp[2 * g + 1] * f;
    }
    if (!(s > 0 && j > 0 && isfinite(s) && isfinite(j)))
      break;
    if (fabsl(r) < 1e-13 * s) {
      *c = (ice31_curve){log((double)(s / miss)) - b * center, b, 0};
      return 1;
    }
    b += (double)(r / j);
    if (!(b > 0 && isfinite(b)))
      break;
  }
  return 2;
}
/* Estimate log-variance moments after correcting for the sampling
   variance of log chi-square / df. The selection correction compares
   observed variance with Var(Y|detected) at a pooled latent scale
   and protein mean. This is a working approximation under MNAR. */
static inline int i31b_eb(int G, int n, double *sd, double *df,
                          const double *cov, const ice31_curve *c,
                          double *diag) {
  int m = 0;
  long double mean = 0, ss = 0, noise = 0;
  for (int i = 0; i < G; i++)
    if (sd[i] > 0 && df[i] > 0) {
      double a = df[i] / 2, z = log(sd[i]) + log(a) - digamma_c(a);
      m++;
      mean += z;
      ss += z * z;
      noise += trigamma_c(a);
    }
  if (m < 2)
    return -1;
  mean /= m;
  double excess = (double)((ss - m * mean * mean) / (m - 1) - noise / m);
  /* Inverting trigamma near zero amplifies sub-ulp fluctuations in
     residual sums. Stabilise the moment at native QR precision. */
  excess = round(excess * 1e13) / 1e13;
  double lo = .1, hi = 10000;
  for (int i = 0; i < 52; i++) {
    double d = (lo + hi) / 2;
    if (trigamma_c(d / 2) > excess)
      lo = d;
    else
      hi = d;
  }
  double d0 = hi, s0 = exp((double)mean + digamma_c(d0 / 2) - log(d0 / 2));
  /* Reflect Y to use the v31 logistic missing-moment integrator. */
  double a = 0, b = 0;
  for (int i = 0; i < n; i++) {
    a -= c[i].a / n;
    b += c[i].b / n;
  }
  ice31_curve flip = {a, b, 0};
  double pooled = s0;
  if (b > 0)
    for (int it = 0; it < 8; it++) {
      double sum = 0;
      for (int i = 0; i < G; i++)
        if (sd[i] > 0 && df[i] > 0) {
          double mu = -cov[2 * i], sig = sqrt(pooled);
          ice31_moment z;
          for (int k = 0; k < 6; k++) {
            z = ice31_missing(mu, sig, flip);
            mu += -cov[2 * i] - z.m;
          }
          if (!(z.v > 0 && isfinite(z.v)))
            return -1;
          sum += log(pooled / z.v);
        }
      pooled = s0 * exp(sum / m);
    }
  if (!(pooled > 0 && isfinite(pooled)))
    return -1;
  diag[0] = pooled;
  diag[1] = d0;
  for (int i = 0; i < G; i++) {
    if (!(df[i] > 0 && sd[i] > 0))
      continue;
    sd[i] = sqrt((d0 * pooled + df[i] * sd[i] * (pooled / s0)) / (d0 + df[i]));
    df[i] += d0;
  }
  return 0;
}
/* X n x p, L q x p full row rank, Y G x n, NaNs missing.
   Optional supplied n curves. moderate=0 is complete-data OLS only.
   diag[5]: first intercept, slope, prior scale, prior df, curve code
   (-1 supplied, 0 complete, 1 estimated, 2 constant fallback).
   Optional fitted[2*G] stores posterior SD then df for paired tests. */
ICEMAN_OMNIBUS_API int iceman_omnibus_summary(int G, int n, int p, int q,
                                              const double *X, const double *L,
                                              const double *Y,
                                              const double *given, int moderate,
                                              double *diag, double *out,
                                              double *fitted) {
  if (G < 1 || G > INT_MAX / 16 || p < 1 || p > I31_P || n <= p ||
      n > 1000000 || q < 1 || q > p || !X || !L || !Y || !out || !diag ||
      (size_t)G > SIZE_MAX / sizeof(double) / n ||
      (size_t)G > SIZE_MAX / sizeof(double) / 16)
    return -1;
  double *Q = malloc(sizeof(double) * n * p),
         *sd = calloc(6 * (size_t)G, sizeof(double));
  ice31_curve *c = malloc(n * sizeof(*c));
  int rc = -2;
  if (!Q || !sd || !c)
    goto done;
  rc = -1;
  if (ice31_basis(n, p, q, X, L, Q) != q)
    goto done;
  double *df = sd + G, *cov = df + G, *tmp = cov + 2 * G;
  int bad = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(| : bad) if (G >= 256)
#endif
  for (int g = 0; g < G; g++) {
    const double *y = Y + (size_t)n * g;
    int m = 0;
    long double sum = 0;
    double h[I31_S] = {0}, w[I31_S], u[I31_P] = {0}, v[I31_P], ld;
    for (int i = 0; i < n; i++) {
      if (isinf(y[i]))
        bad = 1;
      if (!isfinite(y[i]))
        continue;
      sum += y[i];
      m++;
      for (int j = 0; j < p; j++) {
        double x = Q[i * p + j];
        u[j] += x * y[i];
        for (int k = 0; k <= j; k++)
          h[j * p + k] += x * Q[i * p + k];
      }
    }
    cov[2 * g] = m ? (double)(sum / m) : 0;
    cov[2 * g + 1] = (n - m) / (double)n;
    if (!moderate && m != n)
      bad = 1;
    if (m <= p || !i31_inv(p, h, w, &ld))
      continue;
    int ok = 1;
    for (int j = 0; j < p; j++) {
      v[j] = i31_dot(p, w + j * p, u);
      if (w[j * p + j] > 1e12)
        ok = 0;
    }
    if (!ok)
      continue;
    long double ss = 0, energy = 0;
    for (int i = 0; i < n; i++)
      if (isfinite(y[i])) {
        energy += (long double)y[i] * y[i];
        long double e = y[i];
        for (int j = 0; j < p; j++)
          e -= (long double)Q[i * p + j] * v[j];
        ss += e * e;
      }
    /* A perfect fit must not acquire evidence from borrowed variance. */
    if (!isfinite(ss) || !(ss > energy * pow(64 * DBL_EPSILON * n, 2)))
      continue;
    df[g] = m - p;
    sd[g] = ss / df[g];
  }
  if (bad)
    goto done;
  if (given) {
    for (int i = 0; i < n; i++)
      c[i] = (ice31_curve){given[3 * i], given[3 * i + 1], given[3 * i + 2]};
    for (int i = 0; i < n; i++)
      if (!isfinite(c[i].a) || !isfinite(c[i].b) || c[i].b < 0 ||
          !(c[i].pi0 >= 0 && c[i].pi0 < 1))
        goto done;

    diag[4] = -1;
  } else {
    int code = i31b_curve(G, n, Y, cov, tmp, c);
    if (code < 0)
      goto done;
    diag[4] = code;
    for (int i = 1; i < n; i++)
      c[i] = c[0];
  }
  diag[0] = c[0].a;
  diag[1] = c[0].b;
  diag[2] = diag[3] = 0;
  if (moderate && i31b_eb(G, n, sd, df, cov, c, diag + 2))
    goto done;
  if (fitted)
    memcpy(fitted, sd, 2 * G * sizeof(double));
  rc = ice31_omnibus(G, n, p, q, Q, Y, c, moderate ? sd : NULL, NULL, df, out);
  if (!rc)
    rc = iceman_omnibus_adjust(G, 2, cov, NULL, out);
done:
  free(Q);
  free(sd);
  free(c);
  return rc;
}
#endif
