/* Joint PTM model. Assay matrices are in canonical run and identifier order. */
typedef double (*jp_objective)(const void *, int, const double *, double *);
static double jp_dot(int d, const double *x, const double *y) {
  double v = 0;
  for (int i = 0; i < d; i++)
    v += x[i] * y[i];
  return v;
}
static double jp_max(int d, const double *x) {
  double v = 0;
  for (int i = 0; i < d; i++)
    v = fmax(v, fabs(x[i]));
  return v;
}
/* Inverse BFGS, with gradient improvement as secondary acceptance criterion
   when the Armijo decrease is below the precision of the likelihood. */
static double jp_fit(jp_objective fun, const void *ctx, int d, double *x,
                     int steps, double tol, double *H) {
  size_t dd = (size_t)d * d;
  double *g = H + dd, *z = g + d, *p = z + d, *b = p + d, *s = b + d,
         *u = s + d;
  memset(H, 0, dd * sizeof(double));
  for (int i = 0; i < d; i++)
    H[(size_t)i * d + i] = 1;
  double f = fun(ctx, d, x, g);
  for (int it = 0; it < steps; it++) {
    double mg = jp_max(d, g);
    if (mg < tol)
      break;
    for (int i = 0; i < d; i++)
      p[i] = -jp_dot(d, H + (size_t)i * d, g);
    double slope = jp_dot(d, p, g);
    if (!(slope < 0)) {
      memset(H, 0, dd * sizeof(double));
      for (int i = 0; i < d; i++) {
        p[i] = -g[i];
        H[(size_t)i * d + i] = 1;
      }
      slope = jp_dot(d, p, g);
    }
    double step = 1, val = 0;
    int ok = 0;
    for (int l = 0; l < 12; l++, step *= .5) {
      for (int i = 0; i < d; i++)
        z[i] = x[i] + step * p[i];
      val = fun(ctx, d, z, b);
      if (isfinite(val) && (val <= f + 1e-4 * step * slope ||
                            (fabs(step * slope) <= 1e-11 * fmax(1, fabs(f)) &&
                             jp_max(d, b) < mg))) {
        ok = 1;
        break;
      }
    }
    if (!ok)
      break;
    for (int i = 0; i < d; i++) {
      s[i] = z[i] - x[i];
      p[i] = b[i] - g[i];
      x[i] = z[i];
      g[i] = b[i];
    }
    f = val;
    double sy = jp_dot(d, s, p);
    if (sy > 1e-24 && sy > 1e-20 * jp_dot(d, s, s)) {
      for (int i = 0; i < d; i++)
        u[i] = jp_dot(d, H + (size_t)i * d, p);
      double a = 1 + jp_dot(d, u, p) / sy;
      for (int i = 0; i < d; i++)
        for (int j = 0; j < d; j++)
          H[(size_t)i * d + j] += ((a * s[i] - u[i]) * s[j] - s[i] * u[j]) / sy;
    }
  }
  return f;
}
static double jp_sig(double z) { return 1 / (1 + exp(-v2_clip(z, -40, 40))); }
typedef struct {
  int n, g;
  double *x, *k;
} jp_counts;
static double jp_logistic(const void *ctx, int d, const double *x, double *g) {
  (void)d;
  const jp_counts *c = ctx;
  double l = v2_clip(x[1], -1.5, 1.8), r = v2_clip(x[2], -2, 4.5), b = exp(l),
         pi = jp_sig(r), f = 2 * l * l + .05 * (r - 2.5) * (r - 2.5);
  g[0] = 0;
  g[1] = 4 * l;
  g[2] = .1 * (r - 2.5);
  for (int i = 0; i < c->g; i++) {
    double s = jp_sig(x[0] + b * c->x[i]),
           p = v2_clip(pi * s, 1e-12, 1 - 1e-12), m = c->n - c->k[i],
           v = (m / (1 - p) - c->k[i] / p) * pi * s;
    f -= c->k[i] * log(p) + m * log(1 - p);
    g[0] += v * (1 - s);
    g[1] += v * (1 - s) * c->x[i] * b;
    g[2] += v * (1 - pi);
  }
  return f;
}
static void jp_dpc(int g, int n, const double *y, double *curve, double *buf) {
  jp_counts c = {n, 0, buf, buf + g};
  double *tmp = buf + 2 * g;
  for (int i = 0; i < g; i++) {
    int z = 0;
    for (int j = 0; j < n; j++)
      if (isfinite(y[(size_t)i * n + j]))
        tmp[z++] = y[(size_t)i * n + j];
    if (z) {
      c.x[c.g] = ice_sorted_sum(tmp, z) / z;
      c.k[c.g++] = z;
    }
  }
  curve[0] = -50;
  curve[1] = 1;
  curve[2] = 0;
  if (c.g < 20)
    return;
  int n_act = 0;
  for (int j = 0; j < n; j++)
    for (int i = 0; i < g; i++)
      if (isfinite(y[(size_t)i * n + j])) {
        n_act++;
        break;
      }
  if (n_act > 0)
    c.n = n_act;
  memcpy(tmp, c.x, c.g * sizeof(double));
  double avg = ice_sorted_sum(tmp, c.g) / c.g, ss = 0;
  for (int i = 0; i < c.g; i++)
    ss += (tmp[i] - avg) * (tmp[i] - avg);
  double H[27],
      x[] = {.25 * fmax(.5, sqrt(ss / c.g)) - quantile_sorted_c(tmp, c.g, .1),
             0, 2.5};
  jp_fit(jp_logistic, &c, 3, x, 50, 1e-8, H);
  curve[0] = x[0];
  curve[1] = v2_clip(exp(x[1]), .25, 4);
  curve[2] = v2_clip(jp_sig(x[2]), .5, .995);
}
int ice_joint_summary_c(int m, int g, int n, int mode, const int *st,
                        const int *en, const double *y, const double *weights,
                        double *eta, double *v, int *ke, double *curve) {
  size_t mn = (size_t)m * n, gn = (size_t)g * n;
  double *buf =
      calloc(4 * mn + 6 * (size_t)m + 3 * (size_t)g + n, sizeof(double));
  int *obs = calloc(gn + m, sizeof(int));
  if (!buf || !obs) {
    free(buf);
    free(obs);
    return -1;
  }
  double *a = buf, *s = a + mn, *res = s + mn, *sc = res + mn, *ss = sc + mn,
         *df = ss + m, *im = df + m, *prior = im + m, *alpha = prior + m,
         *phi = alpha + m, *di = phi + g;
  int rc = 0, nv = 0;
  double jc = 1, diag[6];
  if (mode == 1)
    rc = oof_shorth_sync_v8_c(y, st, en, m, g, n, 12, 2, .35, .35, 1.5, .72,
                              .025, .15, 0, a, res, diag);
  else if (mode == 2) {
    for (int i = 0; i < g; i++)
      ke[i] = en[i] - st[i];
    rc = prelim_profiles_c(y, st, en, m, g, n, res);
    if (!rc)
      rc = pairwise_mode_sync_v7_c(res, ke, g, n, 3, 50, sc);
    for (size_t i = 0; i < mn; i++)
      a[i] = y[i] - sc[i % n];
  } else
    memcpy(a, y, mn * sizeof(double));
  if (!rc && m > g)
    rc = ion_medpolish_resid_c(a, st, en, m, g, n, ss, df, res, sc);
  if (!rc && m > g)
    rc = fit_ion_var_prior_v8_c(a, ss, df, NULL, st, en, m, g, n, 1, im, prior,
                                &jc, &nv);
  if (!rc) {
    for (int i = 0; i < m; i++) {
      if (nv < 50)
        prior[i] = .09;
      double v0 = nv < 50 ? .09
                  : isfinite(ss[i]) && df[i] > 0
                      ? (8 * prior[i] + df[i] * ss[i]) / (8 + df[i])
                      : v2_clip(prior[i] * jc, 1e-4, 4);
      double w = weights
                     ? (isfinite(weights[i]) ? v2_clip(weights[i], .05, 1) : .5)
                     : 1;
      prior[i] /= w;
      for (int j = 0; j < n; j++)
        s[(size_t)i * n + j] = v0 / w;
    }
    rc = huber_schur_v6_c_packed(n>128 ? 5 : 0,a, s, prior, NULL, st, en, NULL, m, g, n, 1.345, 0, 0,
                          eta, v, NULL, obs, alpha, obs + gn, ke, phi, di, NULL,
                          NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL);
  }
  if (!rc) {
    for (size_t i = 0; i < gn; i++) {
      int h = i / n;
      if (!obs[i])
        eta[i] = v[i] = NAN;
      else
        v[i] = fmax(1e-6, v[i] * (di[h] >= 1 ? (8 + di[h] * fmax(phi[h], 1)) /
                                                   (8 + di[h])
                                             : 1));
    }
    jp_dpc(g, n, eta, curve, buf);
  }
  free(buf);
  free(obs);
  return rc;
}
typedef struct {
  int n, p;
  const double *X, *H, *S, *vh, *vs, *ch, *cs;
  double th, ts, lam;
} jp_site;
static double jp_miss(const double *c, double mu, double v, double *d) {
  double a = 1 / sqrt(1 + .3926990816987241548 * c[1] * c[1] * v),
         s = jp_sig((c[0] + c[1] * mu) * a);
  *d = c[2] * s * (1 - s) * c[1] * a;
  return 1 - v2_clip(c[2] * s, 1e-12, 1 - 1e-12);
}
static double jp_nll(const void *ctx, int d, const double *x, double *g) {
  const jp_site *t = ctx;
  int p = t->p;
  double f = .00005 * jp_dot(d, x, x), cov = t->lam * t->th,
         sv = t->ts + t->lam * cov;
  for (int j = 0; j < d; j++)
    g[j] = .0001 * x[j];
  for (int r = 0; r < t->n; r++) {
    const double *z = t->X + r * p;
    double h = jp_dot(p, z, x), s = h + jp_dot(d - p, z, x + p),
           a = t->H[r] - h, b = t->S[r] - s, A = t->th + t->vh[r],
           B = sv + t->vs[r], u = 0, v = 0;
    if (isfinite(t->H[r]) && isfinite(t->S[r])) {
      double det = fmax(A * B - cov * cov, 1e-12);
      u = (-B * a + cov * b) / det;
      v = (cov * a - A * b) / det;
      f += .5 * (log(det) - a * u - b * v);
    } else if (isfinite(t->S[r])) {
      double k = cov / B,
             m = jp_miss(t->ch, h + k * b, fmax(0, t->th - k * cov), &u);
      u /= m;
      v = -b / B - k * u;
      f += .5 * (log(B) + b * b / B) - log(m);
    } else if (isfinite(t->H[r])) {
      double k = cov / A,
             m = jp_miss(t->cs, s + k * a, fmax(0, sv - k * cov), &v);
      v /= m;
      u = -a / A - k * v;
      f += .5 * (log(A) + a * a / A) - log(m);
    } else if (t->lam < 1e-6) {
      double mh = jp_miss(t->ch, h, t->th, &u),
             ms = jp_miss(t->cs, s, t->ts, &v);
      f -= log(mh) + log(ms);
      u /= mh;
      v /= ms;
    } else {
      static const double nodes[] = {-2.8569700138728056, -1.3556261799742659,
                                     0, 1.3556261799742659, 2.8569700138728056},
                          weights[] = {.011257411327720689, .22207592200561264,
                                       .5333333333333333, .22207592200561264,
                                       .011257411327720689};
      double m = 0;
      for (int j = 0; j < 5; j++) {
        double l = sqrt(t->th) * nodes[j], du, dv,
               mh = jp_miss(t->ch, h + l, 0, &du),
               ms = jp_miss(t->cs, s + t->lam * l, t->ts, &dv);
        m += weights[j] * mh * ms;
        u += weights[j] * du * ms;
        v += weights[j] * dv * mh;
      }
      m = fmax(m, 1e-12);
      f -= log(m);
      u /= m;
      v /= m;
    }
    for (int j = 0; j < p; j++) {
      g[j] += z[j] * (u + v);
      if (p + j < d)
        g[p + j] += z[j] * v;
    }
  }
  return f;
}
/* Rank-safe least squares. Also used for the contrast leverage vector. */
static int jp_ols(int n, int p, const double *X, const double *y, double *coef,
                  double *buf) {
  size_t pp = (size_t)p * p;
  double *V = buf + pp, *b = V + pp, *u = b + p;
  memset(buf, 0, (2 * pp + 2 * p) * sizeof(double));
  int z = 0;
  double avg = 0;
  for (int r = 0; r < n; r++)
    if (isfinite(y[r])) {
      z++;
      avg += y[r];
    }
  for (int r = 0; r < n; r++)
    if (isfinite(y[r]) || z < p) {
      for (int i = 0; i < p; i++) {
        double x = X[r * p + i];
        b[i] += x * (isfinite(y[r]) ? y[r] : avg / fmax(1, z));
        for (int j = 0; j < p; j++)
          buf[i * p + j] += x * X[r * p + j];
      }
    }
  if (z < p)
    for (int i = 0; i < p; i++)
      buf[i * p + i] += .01;
  double unused, top = wp_eig(p, buf, V, u, &unused);
  memset(coef, 0, p * sizeof(double));
  for (int j = 0; j < p; j++)
    if (buf[j * p + j] > 1e-12 * top) {
      double v = 0;
      for (int i = 0; i < p; i++)
        v += V[i * p + j] * b[i];
      for (int i = 0; i < p; i++)
        coef[i] += V[i * p + j] * v / buf[j * p + j];
    }
  return z;
}
static double jp_var(double *x, int n) {
  double avg = ice_sorted_sum(x, n) / n;
  for (int i = 0; i < n; i++)
    x[i] = (x[i] - avg) * (x[i] - avg);
  return ice_sorted_sum(x, n) / (n - 1);
}
static int jp_eb(int g, int n, int p, const double *y, const double *v,
                 const int *ke, const double *X0, const double *xc,
                 const double *arm, int hc, double *tau, double *df,
                 double *ref, double *stats) {
  size_t gn = (size_t)g * n;
  double *buf = calloc(17u * g + 3u * n + 2u * (size_t)p * p + 3u * p,
                       sizeof(double));
  int *obs = calloc(gn + 4u * g, sizeof(int));
  if (!buf || !obs) {
    free(buf);
    free(obs);
    return -1;
  }
  int *est = obs + gn, *mask = est + g, *cnt = mask + g;
  double *s = buf, *vt = s + g, *sym = vt + g, *extra = sym + g,
         *ave = extra + 4 * g, *s0 = ave + g, *t0 = s0 + g, *db = t0 + g,
         *de = db + g, *tmp = de + g, *a = tmp + g, *coef = a + n,
         *work = coef + p;
  for (int i = 0; i < g; i++) {
    int z = 0;
    for (int j = 0; j < n; j++) {
      size_t l = (size_t)i * n + j;
      if (isfinite(y[l])) {
        obs[l] = 1;
        a[z++] = y[l];
      }
    }
    cnt[i] = z;
    ave[i] = z ? ice_sorted_sum(a, z) / z : 0;
  }
  int rc = compute_glm_resid_tech_var_diag_v7_c(
      y, v, obs, X0, p - 1, xc, g, n, df, s, vt, sym, extra, est,
      extra + g, mask, extra + 2 * g, extra + 3 * g);
  if (rc)
    goto done;
  int z = 0, full = 0;
  double q = .15;
  for (int pass = 0; pass < 3; pass++) {
    z = full = 0;
    for (int i = 0; i < g; i++) {
      mask[i] = ke[i] >= (pass ? 2 : 3) &&
                cnt[i] >= (pass == 0   ? fmax(n - 1, 4)
                           : pass == 1 ? fmax(n - 2, 2)
                                       : fmax(ceil(n * .5), 8));
      if (mask[i]) {
        z++;
        full += cnt[i] == n;
      }
    }
    if (pass == 0 && z >= 20)
      break;
    if (pass == 1 && (n <= 32 || z >= 10))
      break;
  }
  if (z >= 10) {
    int projected = p >= 3 && full >= 10 && n - p + 1 >= 2;
    z = 0;
    for (int i = 0; i < g; i++)
      if (mask[i]) {
        if (projected) {
          if (cnt[i] != n)
            continue;
          jp_ols(n, p - 1, X0, y + (size_t)i * n, coef, work);
          for (int r = 0; r < n; r++) {
            double e = y[(size_t)i * n + r] - jp_dot(p - 1, X0 + r * (p - 1), coef);
            a[r] = e * e;
          }
          tmp[z++] = ice_sorted_sum(a, n) / (n - p + 1);
        } else {
          int h = 0;
          for (int r = 0; r < n; r++)
            if (obs[(size_t)i * n + r])
              a[h++] = y[(size_t)i * n + r];
          tmp[z++] = jp_var(a, h);
        }
      }
    sort_double_buf(tmp, z);
    q = quantile_sorted_c(tmp, z, .25);
  }
  double high = v2_smooth((q - .08) / .04), thr = .01 + .04 * high, sc[6];
  z = 0;
  for (int i = 0; i < g; i++) {
    if (!isfinite(vt[i]))
      vt[i] = sym[i];
    if (!(df[i] >= 1 && vt[i] >= 0))
      vt[i] = NAN;
    if (!(df[i] >= 1 && est[i] && s[i] > 1e-12))
      s[i] = NAN;
    if (isfinite(s[i]) && isfinite(vt[i]))
      tmp[z++] = s[i];
  }
  rc = fit_ovc_eb_v8_c(s, df, vt, ave, ke, g, 1 - v2_smooth((q - .025) / .055),
                       .05, .10, .85, 1e-7, s0, t0, db, de, sc);
  if (rc)
    goto done;
  double floor = .0005, gamma = fmin(1, sc[4]);
  if (sc[5] < 1 && z)
    floor *= fmin(1, fmax(median_small(tmp, z), 1e-8) / .02);
  stats[0] = sc[4];
  stats[1] = q;
  stats[2] = 0;
  z = 0;
  for (int i = 0; i < g; i++) {
    if (high > 0 && s[i] > 1.5 * s0[i] && s0[i] > 1e-12) {
      double pt = f_sf_c(s[i] / s0[i], df[i], db[i]);
      if (pt < thr)
        de[i] = fmin(de[i],
                     db[i] * fmax(.01, 1 / (1 + sqrt(thr / fmax(pt, 1e-15)))));
    }
    double post = s0[i], sub = gamma * sc[5] * fmax(0, vt[i]),
           base = fmax(.25 * fmax(s0[i] - sub, fmax(t0[i], floor)), floor);
    if (isfinite(s[i]) && isfinite(vt[i])) {
      post = (de[i] * s0[i] + df[i] * s[i]) / (de[i] + df[i]);
      if (s0[i] > 1e-12) {
        double h = .5 * df[i];
        tmp[z++] = log(s[i] / s0[i]) - digamma_c(h) + log(h);
      }
    }
    tau[i] = fmin(post, fmax(post - sub, base));
    if (hc && df[i] >= 1) {
      double num = 0, den = 0;
      for (int sign = -1; sign <= 1; sign += 2) {
        int k = 0;
        for (int r = 0; r < n; r++)
          if (arm[r] * sign > 1e-8 && obs[(size_t)i * n + r])
            a[k++] = y[(size_t)i * n + r];
        if (k < 2) {
          den = 0;
          break;
        }
        num += jp_var(a, k) / k;
        den += 1. / k;
      }
      if (den > 0) {
        double alt = (de[i] * s0[i] + df[i] * num / den) / (de[i] + df[i]);
        alt = fmin(alt, fmax(alt - sub, base));
        if (alt > tau[i]) {
          tau[i] = alt;
          stats[2]++;
        }
      }
    }
    tau[i] = v2_clip(tau[i], 1e-4, 4);
  }
  double rho = 1;
  if (z >= 30) {
    sort_double_buf(tmp, z);
    double l = quantile_sorted_c(tmp, z, .05),
           h = quantile_sorted_c(tmp, z, .90);
    for (int i = 0; i < z; i++)
      sym[i] = v2_clip(tmp[i], l, h);
    double u = jp_var(tmp, z), w = jp_var(sym, z);
    if (u > 1e-12 && w > 0)
      rho = fmin(w / u, 1);
  }
  stats[3] = rho;
  for (int i = 0; i < g; i++)
    ref[i] = fmin(.8, de[i] * rho);
done:
  free(buf);
  free(obs);
  return rc;
}
/* Fit unique mapped host rows once. map is a zero-based site-to-host index. */
int ice_joint_c_receipt(int g, int h, int n, int p, int hc, int strict,
                const double *design, const double *contrast, const double *S,
                const double *vs, const int *ks, const int *counts,
                const double *H, const double *vh, const int *kh,
                const int *map, const double *cs, const double *ch, double *out,
                double *cov, int *flags, double *diag, double *receipt) {
  size_t np = (size_t)n * p, gn = (size_t)g * n, pp = (size_t)p * p;
  double *buf =
      calloc(2 * np + 3u * n + 2 * pp + 8u * p + 5 * gn + 3u * g + 3u * h,
             sizeof(double));
  if (!buf)
    return -1;
  double *X = buf, *X0 = X + np, *xc = X0 + np, *arm = xc + n, *v = arm + n,
         *bh = v + p, *bs = bh + p, *work = bs + p, *rh = work + 2 * pp + 2 * p,
         *rs = rh + gn, *tmp = rs + gn, *D = tmp + gn, *vd = D + gn,
         *th = vd + gn, *ts = th + h, *df = ts + g, *ref = df + g + h;
  double norm = sqrt(jp_dot(p, contrast, contrast));
  if (!(norm > 1e-14)) {
    free(buf);
    return -2;
  }
  for (int i = 0; i < p; i++)
    v[i] = contrast[i] / norm - (i == 0);
  double vn = jp_dot(p, v, v);
  for (int r = 0; r < n; r++) {
    double f = vn > 1e-28 ? 2 * jp_dot(p, design + r * p, v) / vn : 0;
    for (int j = 1; j < p; j++)
      X[r * p + j - 1] = X0[r * (p - 1) + j - 1] = design[r * p + j] - v[j] * f;
    X[r * p + p - 1] = xc[r] = (design[r * p] - v[0] * f) / norm;
  }
  if (p > 1)
    jp_ols(n, p - 1, X0, xc, bh, work);
  for (int r = 0; r < n; r++)
    arm[r] = xc[r] - jp_dot(p - 1, X0 + r * (p - 1), bh);
  double scale = jp_dot(n, arm, arm);
  if (!(scale > 1e-24)) {
    free(buf);
    return -3;
  }
  for (int r = 0; r < n; r++)
    arm[r] /= scale;
  int rc = jp_eb(h, n, p, H, vh, kh, X0, xc, arm, 0, th, df, ref, diag);
  if (rc) {
    free(buf);
    return rc;
  }
  size_t k = 0;
  for (int i = 0; i < g; i++)
    if (map[i] >= 0) {
      int j = map[i];
      if (j >= h) {
        free(buf);
        return -4;
      }
      if (jp_ols(n, p, X, H + (size_t)j * n, bh, work) <= p ||
          jp_ols(n, p, X, S + (size_t)i * n, bs, work) <= p)
        continue;
      for (int r = 0; r < n; r++)
        if (isfinite(H[(size_t)j * n + r]) && isfinite(S[(size_t)i * n + r])) {
          rh[k] = H[(size_t)j * n + r] - jp_dot(p, X + r * p, bh);
          rs[k] = S[(size_t)i * n + r] - jp_dot(p, X + r * p, bs);
          tmp[k++] = vh[(size_t)j * n + r];
        }
    }
  double lam = .5;
  if (k >= 30) {
    double med = median_buf_size(tmp, k);
    for (int a = 0; a < 2; a++) {
      double *u = a ? rs : rh;
      for (size_t i = 0; i < k; i++)
        tmp[i] = fabs(u[i]);
      sort_double_buf(tmp, k);
      double q = quantile_sorted_c(tmp, k, .95);
      for (size_t i = 0; i < k; i++)
        u[i] = v2_clip(u[i], -q, q);
    }
    for (size_t i = 0; i < k; i++) {
      rs[i] *= rh[i];
      rh[i] *= rh[i];
    }
    double v0 = ice_sorted_sum(rh, k) / k;
    lam = v2_clip((ice_sorted_sum(rs, k) / k) /
                      fmax(1e-6, fmax(v0 - med, .25 * v0)),
                  0, 1);
  }
  diag[8] = lam;
  for (int i = 0; i < g; i++)
    for (int r = 0; r < n; r++) {
      size_t a = (size_t)i * n + r, b = (size_t)map[i] * n + r;
      D[a] = map[i] < 0 ? NAN : S[a] - lam * H[b];
      vd[a] = isfinite(D[a]) ? vs[a] + lam * lam * vh[b] : NAN;
    }
  rc = jp_eb(g, n, p, D, vd, ks, X0, xc, arm, hc, ts, df, ref, diag + 4);
  if (rc) {
    free(buf);
    return rc;
  }
  /* Conditional site likelihood inputs after shared EB calibration. */
  if (receipt)
    for (int i = 0; i < g; i++) {
      receipt[4u * i] = map[i] >= 0 ? th[map[i]] : NAN;
      receipt[4u * i + 1] = ts[i];
      receipt[4u * i + 2] = df[i];
      receipt[4u * i + 3] = ref[i];
    }
  double amax = 0;
  for (int r = 0; r < n; r++)
    amax = fmax(amax, fabs(arm[r]));
  double athr = fmax(1e-8, 1e-8 * amax);
  int nc = 0, s_act_pos = 0, s_act_neg = 0;
  for (int r = 0; r < n; r++) {
    arm[r] = (arm[r] > athr) - (arm[r] < -athr);
    nc += arm[r] != 0;
    int col_s = 0;
    for (int i = 0; i < g; i++)
      if (isfinite(S[(size_t)i * n + r])) {
        col_s = 1;
        break;
      }
    if (arm[r] > 0)
      s_act_pos += col_s;
    if (arm[r] < 0)
      s_act_neg += col_s;
  }
  int err = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16) reduction(| : err)
#endif
  for (int i = 0; i < g; i++) {
    double *mem = calloc(8 * pp + 24u * p + n, sizeof(double));
    if (!mem) {
      err = 1;
      continue;
    }
    double *x = mem, *grad = x + 2 * p, *scratch = grad + 2 * p,
           *o = out + 5 * i, *c = cov + 7 * i;
    int *f = flags + 9 * i;
    memset(f, 0, 9 * sizeof(int));
    for (int j = 0; j < 5; j++)
      o[j] = NAN;
    int j = map[i], ha = 0, hb = 0, pa = 0, pb = 0;
    for (int r = 0; r < n; r++) {
      int os = isfinite(S[(size_t)i * n + r]), oh = j >= 0 && isfinite(H[(size_t)j * n + r]);
      f[1] += oh;
      f[2] += os && oh;
      f[3] += os && !oh;
      if (os)
        mem[f[0]++] = S[(size_t)i * n + r];
      if (arm[r] > 0) {
        f[4] += os;
        ha += oh;
        pa += os && oh;
      }
      if (arm[r] < 0) {
        f[5] += os;
        hb += oh;
        pb += os && oh;
      }
    }
    c[0] = log1p(counts[i]);
    c[1] = counts[i] < 2;
    c[2] = f[0] ? ice_sorted_sum(mem, f[0]) / f[0] : 0;
    c[3] = 1 - (double)f[0] / n;
    c[4] = c[3] * c[3];
    c[5] = c[3] * c[0];
    int m = 0;
    for (int r = 0; r < n; r++)
      if (isfinite(vs[(size_t)i * n + r]))
        mem[m++] = vs[(size_t)i * n + r];
    c[6] = log(fmax(1e-5, median_small(mem, m)));
    f[6] = !pa || !pb;
    f[7] = f[6] && f[4] + f[5] <= fmax(2, floor(.35 * nc));
    f[8] = -1;
    if (j < 0 || f[0] < 2 || !f[1] || !(f[4] + f[5]) || !ha || !hb ||
        (!cs[2] && (!f[4] || !f[5])) || (!f[4] && !s_act_pos) ||
        (!f[5] && !s_act_neg) || (strict && f[6])) {
      free(mem);
      continue;
    }
    jp_site t = {n,          p,  X,  H + (size_t)j * n, S + (size_t)i * n, vh + (size_t)j * n,
                 vs + (size_t)i * n, ch, cs, th[j],     ts[i],     lam};
    jp_ols(n, p, X, t.H, x, scratch);
    jp_ols(n, p, X, t.S, x + p, scratch);
    for (int l = 0; l < p; l++)
      x[p + l] -= x[l];
    int d = 2 * p;
    double full = jp_fit(jp_nll, &t, d, x, 40, 1e-10, scratch),
           delta = x[d - 1];
    double se = NAN;
    memcpy(scratch, x, d * sizeof(double));
    double *null_x = scratch, *matrix = null_x + d;
    double null = jp_fit(jp_nll, &t, d - 1, null_x, 35, 1e-10, matrix);
    double lrt = fmax(0, 2 * (null - full));
    if (lrt > 1e-3 && fabs(delta) > 1e-6)
      se = fabs(delta) / sqrt(lrt);
    else {
      double *Hmat = scratch, *Vmat = Hmat + (size_t)d * d,
             *gplus = grad, *gminus = Vmat + (size_t)d * d,
             *wvec = gminus + d;
      for (int a = 0; a < d; a++) {
        double xa = x[a];
        x[a] = xa + 1e-5;
        jp_nll(&t, d, x, gplus);
        x[a] = xa - 1e-5;
        jp_nll(&t, d, x, gminus);
        x[a] = xa;
        for (int b = 0; b < d; b++)
          Hmat[(size_t)a * d + b] = (gplus[b] - gminus[b]) / 2e-5;
      }
      for (int a = 0; a < d; a++)
        for (int b = a + 1; b < d; b++) {
          double sym =
              0.5 * (Hmat[(size_t)a * d + b] + Hmat[(size_t)b * d + a]);
          Hmat[(size_t)a * d + b] = Hmat[(size_t)b * d + a] = sym;
        }
      double unused_eig = 0, top_eig = wp_eig(d, Hmat, Vmat, wvec, &unused_eig);
      double inv_cc = 0;
      if (top_eig > 1e-12) {
        for (int ke = 0; ke < d; ke++) {
          double le = Hmat[(size_t)ke * d + ke];
          if (le > 1e-12 * top_eig) {
            double vl = Vmat[(size_t)(d - 1) * d + ke];
            inv_cc += (vl * vl) / le;
          }
        }
      }
      if (inv_cc > 1e-12 && isfinite(inv_cc)) {
        se = sqrt(inv_cc);
        if (lrt <= 1e-3)
          lrt = (delta * delta) / inv_cc;
      }
    }
    if (isfinite(full) && isfinite(null) && isfinite(delta) && se <= 10) {
      o[0] = delta;
      o[1] = se;
      o[2] = lrt;
      o[3] = fmax(df[i], fmax(0, f[0] - p)) + ref[i];
      o[4] = o[3] > 0 ? f_sf_c(lrt, 1, o[3]) : NAN;
      f[8] = 0;
    }
    free(mem);
  }
  free(buf);
  return -err;
}

int ice_joint_c(int g, int h, int n, int p, int hc, int strict,
                const double *design, const double *contrast, const double *S,
                const double *vs, const int *ks, const int *counts,
                const double *H, const double *vh, const int *kh,
                const int *map, const double *cs, const double *ch, double *out,
                double *cov, int *flags, double *diag) {
  return ice_joint_c_receipt(g, h, n, p, hc, strict, design, contrast, S, vs, ks,
                             counts, H, vh, kh, map, cs, ch, out, cov, flags, diag, NULL);
}
