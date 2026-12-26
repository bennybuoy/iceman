#ifndef ICE_PREC_GLMM_H
#define ICE_PREC_GLMM_H
/* Include after iceman_glmm_v3.h. Normalised log2
   input, NaN denotes missing, dense zero-based sorted protein_ids. */
typedef struct {
  int m, g, n;
  int *start, *obs, *keep, *k, *status, *bridge;
  double *eta, *vt, *cell, *alpha, *rho, *curve;
} pc_data;
static void pc_free(pc_data *s) {
  free(s->start);
  free(s->obs);
  free(s->keep);
  free(s->k);
  free(s->status);
  free(s->bridge);
  free(s->eta);
  free(s->vt);
  free(s->cell);
  free(s->alpha);
  free(s->rho);
  free(s->curve);
  *s = (pc_data){0};
}
/* Off-diagonal covariance of binary detection, pooled over sibling pairs.
   A block counts once when C>1. Shrink towards independence by 8 blocks. */
static double pc_rho(const double *y, const int *keep, int k, int n, int C) {
  double mass = 0;
  for (int u = 0; u < k; u++)
    if (keep[u])
      mass += 1. / keep[u];
  if (mass < 1.5)
    return 0;
  double sum = 0, ss = 0, within = 0;
  int B = n / C;
  for (int j = 0; j < B; j++) {
    double count = 0;
    for (int u = 0; u < k; u++) {
      if (!keep[u]) continue;
      for (int c = 0; c < C; c++)
        if (isfinite(y[(size_t)u * n + j * C + c])) {
          count += 1. / keep[u];
          break;
        }
    }
    sum += count;
    ss += count * count;
  }
  for (int u = 0; u < k; u++) {
    if (!keep[u]) continue;
    double t = 0;
    for (int j = 0; j < B; j++)
      for (int c = 0; c < C; c++)
        if (isfinite(y[(size_t)u * n + j * C + c])) {
          t++;
          break;
        }
    within += t * (1 - t / B) / keep[u];
  }
  return within > 1e-9 ? v2_clip(((ss - sum * sum / B) / within - 1) / (mass - 1) *
                                     B / (B + 8.),
                                 0, .95)
                       : 0;
}
static int pc_reduce(pc_data *s, int m, int g, int n, const int *id,
                     const double *y, int C) {
  if (!s || !id || !y || g < 1 || m < g || n < 2 || C < 1 || n % C ||
      m > INT_MAX / n || id[0] != 0 || id[m - 1] != g - 1)
    return -1;
  size_t gn = (size_t)g * n, mn = (size_t)m * n;
  *s = (pc_data){.m = m, .g = g, .n = n};
  int rc = -2, valid, sat;
  double J, global[4], *work = calloc((size_t)4 * m, sizeof(double));
#define PC_BUF(x, len)                                                         \
  if (!(s->x = calloc(len, sizeof *s->x)))                                     \
  goto done
  PC_BUF(start, g + 1);
  PC_BUF(obs, gn);
  PC_BUF(keep, m);
  PC_BUF(k, g);
  PC_BUF(status, g);
  PC_BUF(bridge, g);
  PC_BUF(eta, gn);
  PC_BUF(vt, gn);
  PC_BUF(alpha, m);
  PC_BUF(rho, g);
  PC_BUF(curve, (size_t)3 * n);
#undef PC_BUF
  if (!work)
    goto done;
  int *st = s->start, *en = st + 1;
  double *ss = work, *df = ss + m, *mean = df + m, *prior = mean + m,
         *a = s->curve, *b = a + n, *p = b + n;
  rc = -1;
  for (int u = 1; u < m; u++) {
    if (id[u] >= g || id[u] < id[u - 1] || id[u] > id[u - 1] + 1)
      goto done;
    if (id[u] != id[u - 1])
      st[id[u]] = u;
  }
  st[g] = m;
  for (size_t i = 0; i < mn; i++)
    if (isinf(y[i]))
      goto done;
  if (C == 1) {
    if ((rc = prelim_profiles_c(y, st, en, m, g, n, s->eta)))
      goto done;
    if ((rc = fit_dpc_12start_v7_core_c(y, st, en, s->eta, m, g, n, 1.3, a, b, p,
                                        global, &sat, (m > 2000 && n >= 80))))
      goto done;
  }
  if ((rc = ion_medpolish_resid_c(y, st, en, m, g, n, ss, df, NULL, NULL)))
    goto done;
  if ((rc = fit_ion_var_prior_v8_c(y, ss, df, NULL, st, en, m, g, n, 1, mean,
                                   prior, &J, &valid)))
    goto done;
  s->cell = malloc(mn * sizeof(double));
  if (!s->cell) {
    rc = -2;
    goto done;
  }
  double fb = .09;
  if (valid < 50) {
    int count = 0;
    for (int i = 0; i < m; i++)
      if (ss[i] > 1e-8 && df[i] >= 1)
        mean[count++] = ss[i];
    if (count)
      fb = v2_clip(median_small(mean, count), .001, 2);
  }
  for (int u = 0; u < m; u++) {
    if (valid < 50)
      prior[u] = fb;
    double v = df[u] > 0 && isfinite(ss[u])
                   ? (8 * prior[u] + df[u] * ss[u]) / (8 + df[u])
                   : prior[u] * (valid < 50 ? 1 : J);
    if (valid < 50 || !(df[u] > 0))
      v = v2_clip(v, 1e-4, 4);
    for (int i = 0; i < n; i++)
      s->cell[(size_t)u * n + i] = v;
  }
  /* Nonzero stride selects the dual Schur solver without N x N storage. */
  if ((rc = huber_schur_v6_c_packed(5, y, s->cell, prior, NULL, st, en, NULL, m,
                                    g, n, 1.345, 0, 1, s->eta, s->vt, NULL,
                                    s->obs, s->alpha, s->keep, s->k, NULL, NULL,
                                    NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                                    s->status, NULL, s->bridge)))
    goto done;
  for (int i = 0; i < g; i++)
    s->rho[i] = pc_rho(y + (size_t)st[i] * n, s->keep + st[i],
                       en[i] - st[i], n, C);
  if (C == 1) {
    if ((rc = ice_polish_c(m, g, n, st, en, y, s->cell, s->obs, s->vt, s->keep,
                           s->k, s->status, s->bridge, s->rho, a, b, p,
                           s->alpha, s->eta)))
      goto done;
    for (int j = 0; j < n; j++)
      ig_probit(a[j], b[j], p[j], a + j, b + j, p + j);
  }
  for (size_t i = 0; i < gn; i++)
    if (!s->obs[i])
      s->eta[i] = NAN;
done:
  free(work);
  if (rc)
    pc_free(s);
  return rc;
}
/* Takes the full native design including optional nested/crossed groups.
   Six G-vectors including BH, optional G by (1+q) log variances. Nonestimable
   rows stay in the family. */
static int pc_fit_state(ig_input h, const double *y, const pc_data *s, double *out,
                  double *theta, double *receipt) {
  size_t g = s->g, n = s->n;
  h.G = g;
  h.N = n;
  h.M = s->m;
  h.prot_starts = s->start;
  h.prot_ends = s->start + 1;
  h.eta_obs = s->eta;
  h.v_tech = s->vt;
  h.obs_runs = NULL;
  h.Y_norm = y;
  h.sig2_cell = s->cell;
  h.alpha_ion = s->alpha;
  h.pi_ion = NULL;
  h.rho_miss = s->rho;
  h.dpc_alpha = s->curve;
  h.dpc_beta = s->curve + n;
  h.dpc_pi0_asym = s->curve + 2 * n;
  int rc = ig_proteome_fit(&h, out, out + g, out + 2 * g, out + 3 * g,
                           out + 4 * g, theta, NULL, s->keep, receipt);
  if (rc < 0)
    return rc;
  for (size_t i = 0; i < g; i++)
    if (!isfinite(out[4 * g + i]))
      out[4 * g + i] = 1;
  return bh_adjust_v7_c(out + 4 * g, g, out + 5 * g) ? -2 : rc;
}
/* Identical profiles (including fully censored visits) can have distinct
   designs. Resolve those ties before choosing any nuisance pivots. */
typedef struct {
  ig_key profile, fixed, random;
} pc_visit;
static int pc_compare_visit(const void *l, const void *r) {
  const pc_visit *a = l, *b = r;
  int k = ig_compare_key(&a->profile, &b->profile);
  if (!k)
    k = ig_compare_key(&a->fixed, &b->fixed);
  return k ? k : ig_compare_key(&a->random, &b->random);
}

/* Use the common binary64 resolution up to 2^20 log units. A shift
   cannot recover finer bits, which can otherwise switch optimiser paths. */
static double pc_level(double y) {
  return fabs(y) < 0x1p20 ? nearbyint(y * 0x1p33) * 0x1p-33 : y;
}

/* Canonicalise visit order before the floating point reductions. */
int ice_glmm_precursor_c_receipt(int m, int g, int n, int P, int q, int nc,
                         const int *id, const double *y, const int *cluster,
                         const double *X, const double *Z,
                         const double *contrast, double *out, int *audit,
                         double *theta, double *receipt) {
  if (!id || !y || !cluster || !X || !Z || !contrast || !out || !audit ||
      g < 1 || m < g || n < 2 || P < 1 || P > 64 || q < 1 || q > 3 || P >= n ||
      nc < 2 || nc >= n || m > INT_MAX / n)
    return -1;
  /* The legacy reduction uses int cell counts. Validate before allocating
     or indexing any input. Protein codes must cover [0,g) in order. */
  if (id[0] || id[m - 1] != g - 1)
    return -1;
  for (int i = 1; i < m; ++i)
    if (id[i] < id[i - 1] || id[i] >= g || id[i] > id[i - 1] + 1)
      return -1;
  int nonzero = 0;
  for (int i = 0; i < P; i++) {
    if (!isfinite(contrast[i]))
      return -1;
    nonzero |= contrast[i] != 0;
  }
  if (!nonzero)
    return -1;
  for (int j = 0; j < n; j++)
    if (cluster[j] < 0 || cluster[j] >= nc)
      return -1;
  for (size_t i = 0; i < (size_t)n * P; i++)
    if (!isfinite(X[i]))
      return -1;
  for (size_t i = 0; i < (size_t)n * q; i++)
    if (!isfinite(Z[i]))
      return -1;
  int rc = -2, *cl = calloc(n, sizeof(int));
  double *ys = calloc((size_t)m * n, sizeof(double)),
         *x = calloc((size_t)P * n, sizeof(double)),
         *z = calloc((size_t)q * n, sizeof(double));
  pc_visit *key = calloc(n, sizeof *key);
  pc_data s = {0};
  if (!cl || !ys || !x || !z || !key)
    goto done;
  for (int j = 0; j < n; j++)
    key[j] = (pc_visit){{y + j, m, n, j},
                        {X + (size_t)j * P, P, 1, j},
                        {Z + (size_t)j * q, q, 1, j}};
  qsort(key, n, sizeof *key, pc_compare_visit);
  for (int j = 0; j < n; j++) {
    size_t l = key[j].profile.index;
    cl[j] = cluster[l];
    memcpy(x + (size_t)j * P, X + l * P, P * sizeof(double));
    memcpy(z + (size_t)j * q, Z + l * q, q * sizeof(double));
  }
  /* Only remove a common level if the nuisance design spans the
     constant. Otherwise a shift can change the requested estimand.
     Centre before DPC estimation so the curve, reduction and fixed-effect
     ridge all use the same origin. */
  ig_input design = {.N = n, .P = P, .X = x, .c_vec = contrast};
  double scale, sums[64] = {0}, origin = 0;
  double *basis = calloc((size_t)n * P, sizeof *basis);
  if (!basis)
    goto done;
  rc = ig_qr(&design, basis, &scale);
  if (rc) {
    free(basis);
    goto done;
  }
  for (int i = 0; i < n; i++)
    for (int j = 0; j < P - 1; j++)
      sums[j] += basis[i * P + j];
  int centre = 1;
  for (int i = 0; i < n; i++)
    if (fabs(1 - ig_dot(P - 1, basis + i * P, sums)) > 1e-10)
      centre = 0;
  free(basis);
  if (centre) {
    double lo = INFINITY, hi = -INFINITY;
    for (size_t i = 0; i < (size_t)m * n; i++)
      if (isfinite(y[i])) {
        lo = fmin(lo, y[i]);
        hi = fmax(hi, y[i]);
      }
    if (lo <= hi)
      origin = .5 * pc_level(lo) + .5 * pc_level(hi);
  }
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++) {
      double value = y[(size_t)i * n + key[j].profile.index];
      ys[(size_t)i * n + j] = centre ? pc_level(value) - origin : value;
    }
  if ((rc = pc_reduce(&s, m, g, n, id, ys, 1)))
    goto done;
  audit[0] = audit[1] = 0;
  for (int i = 0; i < g; i++) {
    audit[0] += s.status[i] != 0;
    for (int j = 0; j < n; j++)
      if (!s.obs[(size_t)i * n + j])
        for (int u = s.start[i]; u < s.start[i + 1]; u++)
          if (isfinite(ys[(size_t)u * n + j])) {
            audit[1]++;
            break;
          }
  }
  ig_input h = {.P = P,
                .q = q,
                .n_clusters = nc,
                .cluster_id = cl,
                .X = x,
                .Z = z,
                .c_vec = contrast,
                .require_obs_estimable = 1};
  if (receipt) {
    /* After the GLMM prior rows, append the canonical permutation,
       centring, curves, technical variances and ion reduction metadata. */
    double *r = receipt + (size_t)g * 8;
    *r++ = centre;
    *r++ = origin;
    for (int j = 0; j < n; j++) *r++ = key[j].profile.index;
    memcpy(r, s.curve, 3u * n * sizeof(double));
    r += 3u * n;
    memcpy(r, s.vt, (size_t)g * n * sizeof(double));
    r += (size_t)g * n;
    for (int i = 0; i < g; i++) {
      *r++ = s.rho[i];
      *r++ = s.bridge[i];
      *r++ = s.status[i] ? 0 : s.k[i];
    }
    for (int i = 0; i < m; i++) {
      *r++ = s.keep[i];
      *r++ = s.cell[(size_t)i * n];
      *r++ = s.alpha[i];
    }
  }
  rc = pc_fit_state(h, ys, &s, out, theta, receipt);
done:
  pc_free(&s);
  free(key);
  free(ys);
  free(cl);
  free(x);
  free(z);
  return rc;
}

int ice_glmm_precursor_c(int m, int g, int n, int P, int q, int nc,
                         const int *id, const double *y, const int *cluster,
                         const double *X, const double *Z,
                         const double *contrast, double *out, int *audit,
                         double *theta) {
  return ice_glmm_precursor_c_receipt(m, g, n, P, q, nc, id, y, cluster,
                                      X, Z, contrast, out, audit, theta, NULL);
}
/* Preserve the six-vector ABI for native callers. */
int ice_prec_glmm(int m, int g, int n, int P, int q, int nc, const int *id,
                  const double *y, const int *cluster, const double *X,
                  const double *Z, const double *contrast, double *out,
                  int *audit) {
  return ice_glmm_precursor_c(m, g, n, P, q, nc, id, y, cluster, X, Z, contrast,
                              out, audit, NULL);
}
#endif
