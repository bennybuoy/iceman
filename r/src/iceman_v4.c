#include "iceman_v4.h"
#include "iceman_unified_v4.h"
#include "iceman_aft_v4.h"

static int finite_array(const double *x, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(x[i]))
      return 0;
  return 1;
}

/* With factor extraction disabled, retain the same covariance pilot. */
static int fit_without_factors(c1_design d, int G, const double *y,
                               const c1_curve *c, double *b, double *V,
                               double *re, int *status, double *receipt) {
  double sig[9], tau;
  double *s = malloc((size_t)G * d.n * sizeof *s);
  double *coverage = malloc((size_t)G * sizeof *coverage);
  int rc = -2;
  if (s && coverage) {
    rc = c1_scores(d, G, y, c, s, coverage) ? -4 :
         c1_pilot(d, G, s, coverage, sig, &tau);
  }
  free(s);
  free(coverage);
  if (rc < 0)
    return rc;
  if (receipt) {
    memcpy(receipt, sig, d.q*d.q*sizeof(double));
    receipt[d.q*d.q] = fmax(.005, tau);
  }
  return c1_fit(d, G, y, c, NULL, sig, fmax(.005, tau), 8, b, V, re, status);
}

int ice_unified_v4_c(const int *dims, const double *y, const double *x,
                     const int *offsets, const int *plate, const double *z,
                     const double *L, const double *curves, double *beta,
                     double *se, double *stats, double *re, double *alignment,
                     int *status, int *k, double *df) {
  return ice_unified_v4_rows_c(dims, y, x, offsets, plate, z, L, curves, beta,
                               se, stats, re, alignment, status, k, df, NULL);
}

int ice_unified_v4_rows_c(const int *dims, const double *y, const double *x,
                     const int *offsets, const int *plate, const double *z,
                     const double *L, const double *curves, double *beta,
                     double *se, double *stats, double *re, double *alignment,
                     int *status, int *k, double *df, double *df_test) {
  return ice_unified_v41_c(dims, y, x, offsets, plate, z, L, curves, beta, se,
                           stats, re, alignment, status, k, df, df_test, NULL, 0, NULL);
}

int ice_unified_v41_c_receipt(const int *dims, const double *y, const double *x,
                     const int *offsets, const int *plate, const double *z,
                     const double *L, const double *curves, double *beta,
                     double *se, double *stats, double *re, double *alignment,
                     int *status, int *k, double *df, double *df_test,
                     const int *controls, int anchor_factors, double *risk, double *receipt);

int ice_unified_v41_c(const int *dims, const double *y, const double *x,
                     const int *offsets, const int *plate, const double *z,
                     const double *L, const double *curves, double *beta,
                     double *se, double *stats, double *re, double *alignment,
                     int *status, int *k, double *df, double *df_test,
                     const int *controls, int anchor_factors, double *risk) {
  return ice_unified_v41_c_receipt(
      dims, y, x, offsets, plate, z, L,
      curves, beta, se, stats, re, alignment, status,
      k, df, df_test, controls, anchor_factors, risk, NULL);
}

int ice_unified_v41_c_receipt(const int *dims, const double *y, const double *x,
                     const int *offsets, const int *plate, const double *z,
                     const double *L, const double *curves, double *beta,
                     double *se, double *stats, double *re, double *alignment,
                     int *status, int *k, double *df, double *df_test,
                     const int *controls, int anchor_factors, double *risk, double *receipt) {
  if (!dims || !y || !L || !curves || !beta || !se || !stats || !re ||
      !alignment || !status || !k || !df)
    return -1;
  int G = dims[0], n = dims[1], p = dims[2], J = dims[3], B = dims[4],
      q = dims[5], r = dims[6], cap = dims[7];
  c1_design d = {n, J, B, q, p, offsets, plate, z, x};
  if (!c1_valid(d) || J <= p || B < 2 || G < 1 || G > INT_MAX / 8 ||
      cap < 0 || cap > 12 || cap > G || p + cap > C1_MAX || r < 1 || r > p ||
      !finite_array(x, (size_t)n * p) || !finite_array(z, (size_t)n * q) ||
      !finite_array(L, r * p) || !finite_array(curves, 2 * G))
    return -1;
  /* Check that the contrast rows are independent even if every fit fails. */
  double lt[C1_MAX * C1_MAX], Q[C1_MAX * C1_MAX], map[C1_MAX * C1_MAX];
  for (int i = 0; i < p; ++i)
    for (int j = 0; j < r; ++j)
      lt[i * r + j] = L[j * p + i];
  if (c1_qr(p, r, lt, Q, map))
    return -6;

  size_t g = (size_t)G, P = p + cap, h = r * cap, stride = q * q + 4;
  if (anchor_factors && !controls)
    return -1;
  unsigned char *mask = controls ? malloc(g) : NULL;
  if (controls) {
    if (!mask)
      return -2;
    int count = 0;
    for (size_t i = 0; i < g; ++i) {
      if (controls[i] != 0 && controls[i] != 1) {
        free(mask);
        return -1;
      }
      count += mask[i] = (unsigned char)controls[i];
    }
    if (!count) {
      free(mask);
      return -3;
    }
  }
  c1_curve *c = malloc(g * sizeof *c);
  double *f = malloc((size_t)n * (cap + 1) * sizeof *f);
  double *b = malloc(g * P * sizeof *b), *V = malloc(g * P * P * sizeof *V);
  double *raw = malloc(g * stride * sizeof *raw);
  double *va = malloc((h * h + 1) * sizeof *va);
  double *S = malloc(g * r * r * sizeof *S), *out = malloc(g * 4 * sizeof *out);
  double diag[12 + 5];
  c1_alignment m[C1_MAX];
  int rc = -2;
  if (!c || !f || !b || !V || !raw || !va || !S || !out)
    goto done;
  rc = -1;
  for (size_t i = 0; i < g; ++i) {
    c[i] = (c1_curve){curves[2 * i], curves[2 * i + 1]};
    if (c[i].noise < 0)
      goto done;
  }
  for (size_t i = 0; i < g * n; ++i)
    if (isinf(y[i]))
      goto done;
  *k = 0;
  rc = cap ? c1_unified_masked_receipt(d, G, y, c, NULL, cap, 39, 8, k, f, diag,
                                 b, V, raw, status, anchor_factors ? mask : NULL, receipt)
           : fit_without_factors(d, G, y, c, b, V, raw, status, receipt);
  if (rc < 0)
    goto done;
  *df = fmin(J - p - *k, B - 1);
  if (*df <= 0) {
    rc = -7;
    goto done;
  }
  /* Reuse the future BH buffer until the raw tails are final. Exclude
     unsupported rows from alignment as well as their individual tests. */
  double *support = stats + 2 * g;
  for (size_t i = 0; i < g; ++i) {
    int residual = c1_support_df(d, y + i * n, *k);
    if (status[i] >= 0 && residual <= 0)
      status[i] = -8;
    support[i] = status[i] >= 0 ? residual : 0;
    if (df_test)
      df_test[i] = support[i];
  }
  rc = c1_debias_masked(G, p, *k, r, L, b, V, status, *df, 1, m, va, beta, S, out, mask);
  if (rc)
    goto done;
  if (receipt && *k) {
    double *dest = receipt + q*q + 1;
    size_t count = (size_t)*k*n, size = (size_t)r*(*k);
    memcpy(dest, f, count*sizeof(double));
    memcpy(dest+count, va, size*size*sizeof(double));
  }
  memset(alignment, 0, (size_t)r * (cap + 1) * sizeof *alignment);
  for (int j = 0; j < r; ++j) {
    double *a = alignment + j * (cap + 1);
    if (risk) {
      ice_cs_meta overlap;
      rc = c1_absorption(n, p, *k, x, L + j*p, f, m + j, &overlap);
      if (rc)
        goto done;
      risk[j] = overlap.joint_r2_x;
      risk[2*r + j] = m[j].fallback;
      ice_cs_energy e = {0};
      int d0 = p + *k;
      double w[C1_MAX] = {0}, shift[C1_MAX] = {0}, tmp[C1_MAX];
      memcpy(w, L + j*p, p * sizeof(double));
      for (int t = 0; t < *k; ++t)
        shift[p+t] = m[j].omega * m[j].alpha[t];
      for (size_t i = 0; *k && i < g; ++i) {
        if (status[i] < 0 || (mask && mask[i]))
          continue;
        const double *row = b + i*d0, *cov = V + i*d0*d0;
        ig_mv(d0, cov, w, tmp);
        double var = ig_dot(d0, w, tmp), cross = ig_dot(d0, shift, tmp);
        ig_mv(d0, cov, shift, tmp);
        ice_cs_accumulate(&e, ig_dot(d0, w, row), var, ig_dot(d0, shift, row),
                          cross, ig_dot(d0, shift, tmp));
      }
      risk[r+j] = *k ? ice_cs_attenuation(e) : 0;
    }
    a[0] = m[j].omega;
    memcpy(a + 1, m[j].alpha, *k * sizeof *a);
  }
  for (size_t i = 0; i < g; ++i) {
    if (mask && mask[i]) {
      status[i] = -9;
      if (df_test)
        df_test[i] = 0;
    }
    int ok = status[i] >= 0;
    for (int j = 0; j < r; ++j) {
      if (!ok)
        beta[i * r + j] = NAN;
      se[i * r + j] = ok ? sqrt(S[(i * r + j) * r + j]) : NAN;
    }
    for (size_t j = 0; j < stride - 3; ++j)
      re[i * (stride - 3) + j] = ok ? raw[i * stride + j] : NAN;
    stats[i] = ok ? out[i * 4] : NAN;
    stats[g + i] = ok && support[i] < *df
                       ? c1_tail(r, stats[i], support[i])
                       : out[i * 4 + 1];
  }
  rc = bh_adjust_v7_c(stats + g, G, stats + 2 * g);
done:
  free(mask);
  free(c);
  free(f);
  free(b);
  free(V);
  free(raw);
  free(va);
  free(S);
  free(out);
  return rc;
}

int ice_survival_v4_c_receipt(int G, int n, int p, int family, const double *y,
                      const double *time, const double *event, const double *x,
                      const double *curves, double *out, int *status, int *selected, double *receipt);

int ice_survival_v4_c(int G, int n, int p, int family, const double *y,
                      const double *time, const double *event, const double *x,
                      const double *curves, double *out, int *status, int *selected) {
  return ice_survival_v4_c_receipt(
      G, n, p, family, y, time, event,
      x, curves, out, status, selected, NULL);
}

int ice_survival_v4_c_receipt(int G, int n, int p, int family, const double *y,
                      const double *time, const double *event, const double *x,
                      const double *curves, double *out, int *status, int *selected, double *receipt) {
  if (G < 1 || n < 2 || p < 1 || p > AF_P || p >= n || n > INT_MAX / (p + 1) ||
      !y || !time || !event || !x || !out || !status || !selected ||
      !finite_array(x, (size_t)n * p))
    return AF_BAD_INPUT;
  af_curve *c = curves ? malloc((size_t)n * sizeof *c) : NULL;
  af_result *rows = malloc((size_t)G * sizeof *rows);
  af_info info;
  int rc = AF_MEMORY;
  if ((curves && !c) || !rows)
    goto done;
  if (curves)
    for (size_t i = 0; i < (size_t)n; ++i)
      c[i] = (af_curve){curves[3*i], curves[3*i+1], curves[3*i+2]};
  rc = ice_aft_profile_v4_receipt(NULL, G, n, p, family, y, time, event, x, c, rows, &info, receipt);
  if (rc)
    goto done;
  *selected = (int)info.family;
  for (size_t i = 0; i < (size_t)G; ++i) {
    const af_result *a = rows + i;
    status[i] = (int)a->status;
    double values[] = {a->beta, a->se, a->root, a->lrt, a->d_eff - p,
                       a->p, a->q, a->d_obs, a->d_eff, a->refined};
    for (size_t j = 0; j < 10; ++j)
      out[j * G + i] = status[i] && j < 5 ? NAN : values[j];
  }
done:
  free(c);
  free(rows);
  return rc;
}
