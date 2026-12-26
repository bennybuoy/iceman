/* Private implementation included once after the shared numerical primitives.
   All matrices use row-major order. Each call owns its scratch buffers. */
/* A one-ulp difference can select a different plateau in directional weighting.
   Both front ends use the same scalar transforms before assembling the design. */
int ice_log_covariate_c(int n, const double *x, int auxiliary, double *out) {
  if (n < 0 || !x || !out)
    return -1;
  for (int i = 0; i < n; i++)
    out[i] = auxiliary ? log1p(x[i]) : log(x[i] < 1e-5 ? 1e-5 : x[i]);
  return 0;
}

static double v2_clip(double x, double l, double h) {
  return fmin(h, fmax(l, x));
}
static double v2_smooth(double x) {
  x = v2_clip(x, 0, 1);
  return x * x * (3 - 2 * x);
}
static double v2_mills(double z, double p) {
  return (1 - p) * .39894228040143267794 * exp(-.5 * z * z) /
         fmax(p + (1 - p) * .5 * erfc(z / sqrt(2.)), 1e-300);
}

/* Fixed initial Huber weights. Censored cells update only the ion baseline.
   Re-centre the gauge before interpolating both coordinates together. */
int ice_polish_c(int M, int G, int N, const int *st, const int *en,
                 const double *y, const double *s2, const int *obs,
                 const double *vd, const int *keep, const int *k,
                 const int *status, const int *bridge, const double *rho,
                 const double *a, const double *b, const double *pi,
                 double *alpha, double *eta) {
  if (M < 1 || G < 1 || N < 2)
    return -1;
  for (int g = 0; g < G; g++)
    if (st[g] < 0 || en[g] > M || st[g] >= en[g])
      return -1;
  int error = 0, ordered = 1;
  for (int g = 1; g < G; g++)
    if (en[g-1] > st[g]) ordered = 0;
  (void)ordered;
#ifdef _OPENMP
#pragma omp parallel if(ordered && N > 128 && G >= 4) reduction(|:error)
#endif
  {
  double *tmp = calloc(3u * (size_t)N + M, sizeof(double));
  if (!tmp) error = 1;
#ifdef _OPENMP
#pragma omp for schedule(dynamic,1)
#endif
  for (int g = 0; g < G; g++) {
    if (!tmp) continue;
    double *num = tmp + N, *den = num + N, *trial = den + N;
    if (status[g] || bridge[g] || k[g] < 2)
      continue;
    size_t o = (size_t)g * N;
    int no = 0, active = 0;
    for (int i = st[g]; i < en[g]; i++)
      active += keep[i] > 0;
    for (int j = 0; j < N; j++)
      no += obs[o + j] > 0;
    if (no < 2 || active < 2)
      continue;
    double taper = v2_smooth((N - no) / 2.) * (1 - v2_smooth((k[g] - 6.) / 2.));
    if (!taper)
      continue;
    for (int j = 0; j < N; j++) {
      double miss = 0;
      num[j] = den[j] = 0;
      for (int i = st[g]; i < en[g]; i++)
        if (keep[i] > 0 && !isfinite(y[(size_t)i * N + j]))
          miss += 1. / keep[i];
      tmp[j] = 1 / (1 + fmax(0, miss - 1) * v2_clip(rho[g], 0, .95));
    }
    double sum = 0, gauge = 0;
    int changed = 0;
    for (int i = st[g]; i < en[g]; i++)
      if (keep[i] > 0) {
        double initial = alpha[i], x = initial, H = 0, score = 0;
        int missing = 0;
        for (int j = 0; j < N; j++)
          if (obs[o + j]) {
            size_t t = (size_t)i * N + j;
            if (!isfinite(y[t])) {
              missing++;
              continue;
            }
            double v = fmax(s2[t], 1e-4), res = y[t] - (initial + eta[o + j]),
                   w = fmin(1., 1.345 * sqrt(v) / fmax(fabs(res), 1e-30)) / v;
            H += w;
            score += w * (y[t] - initial - eta[o + j]);
          }
        if (missing && H > 1e-12) {
          changed = 1;
          for (int it = 0; it < 3; it++) {
            double grad = score - (H + .20) * (x - initial), curv = H + .20;
            for (int j = 0; j < N; j++)
              if (obs[o + j]) {
                size_t t = (size_t)i * N + j;
                if (isfinite(y[t]))
                  continue;
                double v = fmax(s2[t], 1e-4) + fmax(0, vd[o + j]),
                       d = sqrt(1 + b[j] * b[j] * v), tb = b[j] / d,
                       z = a[j] / d + tb * (x + eta[o + j]);
                if (z >= 2.4)
                  continue;
                double r = v2_mills(z, pi[j]),
                       w = tmp[j] * fmin(1., (2.4 - z) / 1.2);
                grad -= w * tb * r;
                curv += w * tb * tb * fmax(r * (r - z), 0);
              }
            x = v2_clip(x + v2_clip(grad / curv, -.6, .6), initial - 1.25,
                        initial + 1.25);
          }
        }
        trial[i] = x;
        sum += H / keep[i];
        gauge += H / keep[i] * x;
        for (int j = 0; j < N; j++)
          if (obs[o + j]) {
            size_t t = (size_t)i * N + j;
            if (!isfinite(y[t]))
              continue;
            double v = fmax(s2[t], 1e-4), res = y[t] - (initial + eta[o + j]),
                   w = fmin(1., 1.345 * sqrt(v) / fmax(fabs(res), 1e-30)) / v /
                       keep[i];
            num[j] += w * (y[t] - x);
            den[j] += w;
          }
      }
    for (int j = 0; j < N; j++)
      if (obs[o + j] && den[j] <= 1e-12)
        changed = 0;
    if (!changed || sum <= 1e-12)
      continue;
    gauge /= sum;
    for (int i = st[g]; i < en[g]; i++)
      if (keep[i] > 0)
        alpha[i] += taper * (trial[i] - gauge - alpha[i]);
    for (int j = 0; j < N; j++)
      if (obs[o + j])
        eta[o + j] += taper * (num[j] / den[j] + gauge - eta[o + j]);
  }
  free(tmp);
  }
  return error ? -2 : 0;
}

typedef struct {
  double x, v;
  int g;
} v2_bin;
static int v2_cmp_bin(const void *l, const void *r) {
  const v2_bin *a = l, *b = r;
  return a->x == b->x ? a->g - b->g : (a->x > b->x ? 1 : -1);
}
/* No design or group argument. Sort all run reductions, including technical
   precision and offset uncertainty, before estimating the blind prior. */
static int ice_blind_c_impl(int per_ion,int M, int G, int N, const int *st, const int *en,
                const double *y, const double *s2, const int *obs,
                const double *eta, const double *ki, const double *rho,
                double miss, const double *dpc, const double *off,
                const double *ov, double *se, double *ave, double *vt, double *prior) {
  if (M < 1 || G < 1 || N < 1) return -1;
  int maxk = 1;
  for (int g = 0; g < G; g++) {
    if (st[g] < 0 || en[g] > M || en[g] <= st[g])
      return -1;
    if (en[g] - st[g] > maxk)
      maxk = en[g] - st[g];
  }
  double *buf = calloc(5u * (size_t)G, sizeof(double));
  v2_bin *bins = calloc(G, sizeof(*bins));
  if (!buf || !bins) {
    free(buf);
    free(bins);
    return -2;
  }
  double *var = buf + G, *vo = var + G, *ion = vo + G, *no = ion + G;
  int error = 0;
#ifdef _OPENMP
#pragma omp parallel if(N > 256 && G >= 4) reduction(|:error)
#endif
  {
  /* Each thread has private radix scratch after the active column. */
  size_t rows = 8u + 2u * (size_t)maxk;
  double *z = rows <= SIZE_MAX / sizeof(double) / N ?
              malloc(rows * N * sizeof(double)) : NULL;
  if (!z) error = 1;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 16)
#endif
  for (int g = 0; g < G; g++) {
    if (!z) continue;
    double *res = z + 2u*N, *tech = res + 2u*N, *offset = tech + 2u*N,
           *cells = offset + 2u*N;
    int na = 0, n = 0, nt = 0, nv = 0;
    size_t nc = 0;
    for (int j = 0; j < N; j++) {
      size_t t = (size_t)g * N + j;
      double prec = 0;
      if (maxk > 1)
        for (int i = st[g]; i < en[g]; i++) {
          size_t u = (size_t)i * N + j;
          if (isfinite(y[u])) {
            cells[nc++] = s2[per_ion ? (size_t)i : u];
            if (s2[per_ion ? (size_t)i : u] > 1e-12)
              prec += 1 / s2[per_ion ? (size_t)i : u];
          }
        }
      if (!obs[t] || !isfinite(eta[t]))
        continue;
      z[na++] = eta[t];
      if (off && !isfinite(off[t]))
        continue;
      res[n++] = eta[t] - (off ? off[t] : 0);
      if (prec > 1e-12)
        tech[nt++] = 1 / prec;
      if (ov && isfinite(ov[t]) && ov[t] > 0)
        offset[nv++] = ov[t];
    }
    ave[g] = na ? run_mean(z, na) : NAN;
    no[g] = n;
    vt[g] = nt ? run_mean(tech, nt) : 0;
    vo[g] = nv ? run_mean(offset, nv) : 0;
    ion[g] = nc > INT_MAX ? sorted_mean_buf(cells, nc) : nc ? run_mean(cells, (int)nc) : .09;
    if (n > 1) {
      double m = off ? run_mean(res, n) : ave[g];
      for (int j = 0; j < n; j++)
        res[j] = (res[j] - m) * (res[j] - m);
      var[g] = run_mean(res, n) * n / (n - 1);
    }
  }
  free(z);
  }
  if (error) { free(buf); free(bins); return -2; }
  int nf = 0;
  for (int g = 0; g < G; ++g)
    if (!isnan(ave[g])) buf[nf++] = ave[g];
  double fallback = nf ? median_small(buf, nf) : 0;
  int n = 0;
  for (int pass = 0; pass < 2; pass++) {
    n = 0;
    for (int g = 0; g < G; g++)
      if (no[g] >= (pass ? 2 : fmax(2, fmin(4, N - 1))) && isfinite(var[g]) &&
          isfinite(ave[g]))
        bins[n++] = (v2_bin){ave[g], fmax(var[g] - vt[g] - vo[g], .0005), g};
    if (n >= 25)
      break;
  }
  qsort(bins, n, sizeof(*bins), v2_cmp_bin);
  int nb = (int)v2_clip(n / 25, 1, 5);
  double bx[5] = {0}, by[5] = {.05};
  if (n >= 15)
    for (int j = 0, start = 0; j < nb; j++) {
      int len = n / nb + (j < n % nb);
      bx[j] = .5 * (bins[start + (len - 1) / 2].x + bins[start + len / 2].x);
      for (int u = 0; u < len; u++)
        buf[u] = bins[start + u].v;
      sort_double_buf(buf, len);
      by[j] = quantile_sorted_c(buf, len, .30);
      start += len;
    }
  int ns = 0;
  for (int g = 0; g < G; g++) {
    double av =
        isfinite(ave[g])
            ? ave[g]
            : (n ? .5 * (bins[(n - 1) / 2].x + bins[n / 2].x) : fallback);
    if (!isfinite(ave[g]))
      ave[g] = fallback;
    double tau =
        v2_clip(nb > 1 ? interp_1d_clamped_c(av, bx, by, nb) : by[0], .0005, 4);
    if(prior) prior[g]=tau;
    double w = 1 / (tau + vt[g] + vo[g]), c = 0,
           k = fmin(en[g] - st[g], fmax(1, ki[g]));
    if (dpc[1] > 1e-6) {
      double b = dpc[1], d = sqrt(1 + b * b * (ion[g] + tau + vo[g])),
             zz = v2_clip(dpc[0] / d + b / d * ave[g], -35, 35);
      double r = v2_mills(zz, v2_clip(dpc[2], 0, .999));
      c = fmin(.85 * w,
               k / (1 + (k - 1) * fmax(miss, v2_clip(rho[g], 0, .98))) *
                   (b / d) * (b / d) * fmax(0, r * (r - zz)));
    }
    double s = no[g] * w + (N - no[g]) * c,
           ss = no[g] * w * w + (N - no[g]) * c * c;
    se[g] =
        1 / sqrt(fmax(.25 * N / (N - 1) * (s - ss / fmax(s, 1e-15)), 1e-10));
    if (no[g] >= 2)
      buf[ns++] = se[g];
  }
  double med = ns ? median_small(buf, ns) : .30;
  for (int g = 0; g < G; g++)
    se[g] = v2_clip(se[g], .05 * med, 15 * med);
  free(buf);
  free(bins);
  return 0;
}
int ice_blind_c(int M, int G, int N, const int *st, const int *en,
                const double *y, const double *s2, const int *obs,
                const double *eta, const double *ki, const double *rho,
                double miss, const double *dpc, const double *off,
                const double *ov, double *se, double *ave, double *vt) {
    return ice_blind_c_impl(0,M,G,N,st,en,y,s2,obs,eta,ki,rho,miss,dpc,off,ov,se,ave,vt,NULL);
}
int ice_blind_c_ion(int M, int G, int N, const int *st, const int *en,
                const double *y, const double *s2, const int *obs,
                const double *eta, const double *ki, const double *rho,
                double miss, const double *dpc, const double *off,
                const double *ov, double *se, double *ave, double *vt) {
    return ice_blind_c_impl(1,M,G,N,st,en,y,s2,obs,eta,ki,rho,miss,dpc,off,ov,se,ave,vt,NULL);
}

/* Empirical condition noise. Compare projector rows via their inner products,
   so no coding of a condition or contrast enters the pooling rule. */
static double v2_hat(const double *q, int n, int p, int i, int j) {
  double h = 0;
  for (int k = 0; k < p; k++)
    h += q[(size_t)k * n + i] * q[(size_t)k * n + j];
  return h;
}
typedef struct {
  const double *x;
  int p, index;
} ice_design_row;
static int ice_design_compare(const void *a,const void *b){
  const ice_design_row *u=a, *v=b;
  for(int i=0;i<u->p;i++)
    if(u->x[i]!=v->x[i]) return u->x[i]<v->x[i]?-1:1;
  return 0;
}
int ice_phi_c(int G, int N, int P, const double *X, const double *eta,
              const int *obs, const int *k, double *phi) {
  for (int s = 0; s < N; s++)
    phi[s] = 1;
  if (N < 8 || G < 80 || P < 3)
    return 0;
  size_t n = N;
  double *mem = calloc(n * (G + (size_t)P + 7) + G, sizeof(double));
  if (!mem)
    return -2;
  double *Q = mem, *diag = Q + n * P, *res = diag + n, *u = res + n,
         *bar = u + n * G, *cell = bar + n, *count = cell + n, *v = count + n,
         *buf = v + n;
  int rank = orthonormal_col_space_mgs_c(X, N, P, N, Q), rc = 0;
  if (rank < 0) {
    rc = -2;
    goto done;
  }
  if (rank < 1 || N - rank < 4)
    goto done;
  for (int j = 0; j < N; j++) {
    diag[j] = v2_hat(Q, N, rank, j, j);
    if (1 - diag[j] < .15)
      goto done;
  }
  int multi = 0, ng = 0;
  for (int pass = 0; pass < 2; pass++)
    for (int g = 0; g < G; g++) {
      if (k[g] < 2 && (!pass || multi >= 60))
        continue;
      const double *y = eta + n * g;
      int j = 0;
      for (; j < N; j++)
        if (!obs[n * g + j] || !isfinite(y[j]))
          break;
      if (j < N)
        continue;
      if (!pass) {
        multi++;
        continue;
      }
      memcpy(res, y, n * sizeof(double));
      for (int a = 0; a < rank; a++) {
        double d = ice_wb_dot(N, Q + n * a, y);
        for (j = 0; j < N; j++)
          res[j] -= d * Q[n * a + j];
      }
      for (j = 0; j < N; j++)
        buf[j] = res[j] * res[j] / (1 - diag[j]);
      sort_double_buf(buf, n);
      int lo = (int)fmax(1, .15 * N), hi = (int)fmin(N - 1, ceil(.75 * N));
      double scale = 0;
      for (j = lo; j < hi; j++)
        scale += buf[j];
      scale /= hi - lo;
      if (!(scale > 1e-7 && isfinite(scale)))
        continue;
      for (j = 0; j < N; j++)
        u[(size_t)j * G + ng] = res[j] * res[j] / (1 - diag[j]) / scale;
      ng++;
    }
  if (ng < 50)
    goto done;
  for (int j = 0; j < N; j++) {
    double *col = u + (size_t)j * G;
    sort_double_buf(col, ng);
    for (int i = 0; i < ng; i++)
      bar[j] += v2_clip(col[i], col[(int)(.05 * (ng - 1))],
                        col[(int)(.92 * (ng - 1))]);
    bar[j] /= ng;
  }
  if(N>128) {
    /* In a full-rank design equal rows have equal projected profiles.
       Group exact replicates once, avoiding a pairwise scan of the hat matrix. */
    ice_design_row *order=malloc(n*sizeof(*order));
    if(!order){rc=-2;goto done;}
    for(int i=0;i<N;i++) order[i]=(ice_design_row){X+(size_t)i*P,P,i};
    qsort(order,n,sizeof(*order),ice_design_compare);
    for(int i=0;i<N;){
      int j=i;
      do {buf[j-i]=bar[order[j].index];j++;}
      while(j<N && !ice_design_compare(order+i,order+j));
      double avg=sorted_mean_buf(buf,j-i);
      for(int l=i;l<j;l++){
        int col=order[l].index;
        count[col]=j-i;
        cell[col]=avg;
      }
      i=j;
    }
    free(order);
  } else for (int j = 0; j < N; j++) {
    int m = 0;
    for (int i = 0; i < N; i++)
      if (fabs(diag[i] - diag[j]) <= 1e-10 &&
          fabs(v2_hat(Q, N, rank, i, j) - diag[j]) <= 1e-10)
        buf[m++] = bar[i];
    count[j] = m;
    cell[j] = sorted_mean_buf(buf, m);
  }
  memcpy(buf, cell, n * sizeof(double));
  double mean = sorted_mean_buf(buf, n);
  for (int i = 0; i < N; i++) {
    double eff = count[i] * fmin(250, .25 * ng);
    buf[i] = v[i] =
        v2_clip((40 + eff * cell[i] / fmax(mean, 1e-12)) / (40 + eff), .4, 3);
  }
  mean = sorted_mean_buf(buf, n);
  for (int i = 0; i < N; i++)
    buf[i] = v[i] = log(v[i] / mean);
  mean = sorted_mean_buf(buf, n);
  double ss = 0;
  for (int i = 0; i < N; i++)
    ss += (buf[i] - mean) * (buf[i] - mean);
  double gate = (sqrt(ss / N) - .045) / .055;
  if (gate <= 1e-4)
    goto done;
  for (int i = 0; i < N; i++)
    buf[i] = exp(v2_smooth(gate) * v[i]);
  mean = sorted_mean_buf(buf, n);
  for (int i = 0; i < N; i++)
    phi[i] = exp(v2_smooth(gate) * v[i]) / mean;
done:
  free(mem);
  return rc;
}

/* Input columns listed in row order. The GLM projection supplies df_bf;
   binary comparisons have a closed form in their observed arm sizes. */
typedef struct {
  double df, bf, ok, na, nb, satt, d, prior, tau0, rep, raw, vt, vh, vo, oh,
      hom;
} ice_hc_row;
int ice_hc_c(int G, int two, double high, double gam, double floor_tau,
             const double *data, double *out) {
  int combine = 0;
  for (int i = 0; i < G && !two; i++) {
    const double *x = data + 16u * (size_t)i;
    if (x[2] && x[0] - x[1] >= 1.5)
      combine = 1;
  }
  for (int i = 0; i < G; i++) {
    ice_hc_row a;
    memcpy(&a, data + 16u * (size_t)i, sizeof a);
    double df = a.df, f = df, s = a.hom, t = a.vt, o = a.vo;
    if (a.ok) {
      if (two) {
        double x = 1 / a.na, y = 1 / a.nb;
        a.bf = v2_clip((x + y) * (x + y) /
                           (x * x / (a.na - 1) + y * y / (a.nb - 1)),
                       1, df);
      }
      double b = a.bf, r = fmax(0, df - b), h = a.tau0 + gam * a.vh + a.oh,
             eb = (a.d * h + b * a.raw) / (a.d + b);
      if (combine) {
        double ss =
            fmax(df * (isfinite(a.rep) ? a.rep : a.prior) - b * a.raw, 0);
        double z = fabs(log(fmax((2 * a.prior + ss) / (2 + r), 1e-12)) -
                        log(fmax(eb, 1e-12))) /
                   sqrt(2 / fmax(b + a.d, 1) + 2 / (r + 2));
        double e = r >= 1.5 ? r / (1 + pow(z / 1.75, 4)) : r;
        f = b + e;
        s = (a.d * h + b * a.raw + e * (r > 1e-9 ? ss / r : a.prior)) /
            (a.d + f);
        t = (b * a.vh + e * t) / f;
        o = (b * a.oh + e * o) / f;
      } else if (two ? a.na != a.nb : r >= .25) {
        double z = (log(fmax(a.raw, 1e-12)) - log(fmax(s, 1e-12))) /
                   sqrt(2 / b + 2 / (df + a.d));
        double lo = .85 * (1 - .85 * high),
               w = v2_smooth((z - lo) /
                             fmax(2.10 * (1 - .65 * high) - lo, .15));
        double old = (a.d * h + df * a.raw) / (a.d + df);
        s = (1 - w) * s + w * fmax(s, (1 - high) * eb + high * fmax(eb, old));
        t = (1 - w) * t + w * a.vh;
        o = (1 - w) * o + w * a.oh;
        f -= two && high > 0 ? high * w * (df - a.satt) : .5 * w * (df - b);
      }
    }
    out[i] = s;
    out[G + i] = fmin(s, fmax(s - gam * t - o, fmax(a.tau0 * .25, floor_tau)));
    out[2u * (size_t)G + i] = f;
  }
  return 0;
}

/* Cross-fitted half-normal scale mixture. Six physical scales per sign,
   28 boundary knots. The feature set has at most eight QC covariates
   plus log blind SE and an intercept, independent of the GLM dimension. */
enum { NP_D = 12, NP_K = 28 };
typedef struct {
  int g, fold;
  double raw[NP_D], z[NP_D], f[12], null, pi, target, w[2];
  double odds[2][NP_K], weight[NP_K];
} np_row;
typedef struct {
  uint64_t key;
  int g;
} np_rank;
static int np_cmp(const void *l, const void *r) {
  uint64_t x = ((const np_rank *)l)->key, y = ((const np_rank *)r)->key;
  return (x > y) - (x < y);
}
static double np_dot(int n, const double *x, const double *y) {
  double s = 0;
  for (int i = 0; i < n; i++)
    s += x[i] * y[i];
  return s;
}
static double np_logistic(double x, double limit) {
  return 1 / (1 + exp(-v2_clip(x, -limit, limit)));
}
static double np_pdf(double x, double df, double c) {
  return exp(c - .5 * (df + 1) * log1p(x * x / df));
}
static double np_density(double x, double df, double scale, double *f) {
  double c = lgamma_pos_c(.5 * (df + 1)) - lgamma_pos_c(.5 * df) -
             .5 * (log(df) + 1.1447298858494002);
  for (int j = 0; j < 6; j++, scale *= 2) {
    double h = 1 + scale * scale, s = sqrt(h),
           base = 2 / s * np_pdf(x / s, df, c);
    double arg = scale * x * sqrt((df + 1) / (df * h + x * x)),
           p = .5 * t_sf_two_sided_c(arg, df + 1);
    if (arg >= 0)
      p = 1 - p;
    f[j] = base * p;
    f[j + 6] = base * (1 - p);
  }
  return np_pdf(x, df, c);
}

#define V3_FOR(i, n) for (size_t i = 0; i < (n); ++i)
/* Symmetric Jacobi, eigenvectors returned as rows in descending order. */
static inline void om_eig(double *a, double *v, double *e, size_t n) {
  memset(v, 0, n * n * sizeof *v);
  V3_FOR(i, n) v[i * n + i] = 1;
  V3_FOR(it, 60) {
    int changed = 0;
    V3_FOR(i, n) V3_FOR(j, i) {
      double t = a[i * n + j], x = a[i * n + i], y = a[j * n + j];
      if (fabs(t) < 1e-14 * (1 + fabs(x) + fabs(y)))
        continue;
      changed = 1;
      double u = (x - y) / (2 * t),
             r = copysign(1., u) / (fabs(u) + hypot(1, u)),
             c = 1 / sqrt(1 + r * r), s = r * c;
      V3_FOR(k, n) {
        if (k != i && k != j) {
          double h = a[i * n + k], l = a[j * n + k];
          a[k * n + i] = a[i * n + k] = c * h + s * l;
          a[k * n + j] = a[j * n + k] = c * l - s * h;
        }
        double h = v[i * n + k], l = v[j * n + k];
        v[i * n + k] = c * h + s * l;
        v[j * n + k] = c * l - s * h;
      }
      a[i * n + i] = x + r * t;
      a[j * n + j] = y - r * t;
      a[i * n + j] = a[j * n + i] = 0;
    }
    if (!changed)
      break;
  }
  V3_FOR(i, n) e[i] = a[i * n + i];
  V3_FOR(i, n) V3_FOR(j, i) if (e[i] > e[j]) {
    double t = e[j];
    e[j] = e[i];
    e[i] = t;
    V3_FOR(k, n) {
      t = v[j * n + k];
      v[j * n + k] = v[i * n + k];
      v[i * n + k] = t;
    }
  }
}

#undef V3_FOR
/* Orthogonal basis in run space. Column-major Q. */
static int om_push(int n, int d, double *Q) {
  double *x = Q + (size_t)d * n;
  for (int pass = 0; pass < 2; pass++)
    for (int j = 0; j < d; j++) {
      double *u = Q + (size_t)j * n;
      double s = ice_wb_dot(n, u, x);
      for (int i = 0; i < n; i++)
        x[i] -= s * u[i];
    }
  double s = sqrt(ice_wb_dot(n, x, x));
  if (s < 1e-9)
    return d;
  for (int i = 0; i < n; i++)
    x[i] /= s;
  return d + 1;
}

/* The canonical null columns are orthonormal. Within-arm differences of
   their rows identify crossed nuisance effects (e.g. plex). Restrict
   the nuisance and full spaces to off-target runs before taking ranks. */
static int om_basis(int n, int p, const double *X, const double *v, double *Q,
                    int *nz, int *over) {
  double norm = sqrt(ice_wb_dot(n, v, v));
  int first[2] = {-1, -1}, z = 1;
  /* Reject repeated nuisance directions in coefficient space before
     multiplying by X. This avoids a run-by-run projector. */
  double *span = calloc((size_t)p*p,sizeof(double));
  if (!span) return -1;
  for (int i = 0; i < n; i++)
    Q[i] = 1 / sqrt((double)n);
  for (int i = 0; i < n && z < p; i++)
    if (fabs(v[i]) > 1e-8 * norm) {
      int arm = v[i] > 0;
      if (first[arm] < 0) {
        first[arm] = i;
        continue;
      }
      const double *a = X + (size_t)i * p, *b = X + (size_t)first[arm] * p;
      double *x = Q + (size_t)z * n;
      int diff = 0;
      for (int k = 0; k < p; k++)
        diff |= fabs(a[k] - b[k]) > 1e-10;
      if (!diff)
        continue;
      for (int k = 0; k < p; k++)
        span[(size_t)(z-1)*p+k] = a[k]-b[k];
      if (om_push(p,z-1,span) == z-1) continue;
      for (int j = 0; j < n; j++) {
        x[j] = 0;
        for (int k = 0; k < p; k++)
          x[j] += X[(size_t)j * p + k] * (a[k] - b[k]);
      }
      z = om_push(n, z, Q);
    }
  free(span);
  if (z >= p)
    return 0;
  int disjoint = p - z > 1;
  int d = 0;
  for (int k = 0; k < z + p; k++) {
    if (k == z)
      *nz = d;
    double *x = Q + (size_t)d * n;
    for (int i = 0; i < n; i++)
      x[i] = disjoint && fabs(v[i]) > 1e-8 * norm ? 0
             : k < z                              ? Q[(size_t)k * n + i]
                                                  : X[(size_t)i * p + k - z];
    d = om_push(n, d, Q);
  }
  *over = !disjoint;
  if (d <= *nz || d > p)
    return 0;
  if (!disjoint)
    for (int i = 0; i < n; i++)
      Q[(size_t)d * n + i] = v[i] / norm;
  return d - *nz;
}

/* Use one factor stream batch. Profile nuisance columns out of the
   precision. In the three-condition case the conditional auxiliary
   score excludes the target, and the final orthogonalised column is
   its standardised target map. */
int ice_om_project_c(int layout, int G, int n, int p, int singleton,
                     const double *X, const double *v, const double *eta,
                     const int *obs, const double *V, const double *phi,
                     const double *df, const double *prior, const double *a,
                     const double *b, const double *ov, double *out,
                     double *meta) {
  if (n < 3 || p < 2 || p >= n || G < 1)
    return -1;
  size_t size = (size_t)(p + 2) * n;
  double *Q = calloc(size, sizeof(double));
  if (!Q)
    return -2;
  int z = 0, over = 0, r = om_basis(n, p, X, v, Q, &z, &over), d = z + r + over;
  if (r < 0) { free(Q); return -2; }
  meta[0] = r;
  meta[1] = over;
  if (!r) {
    free(Q);
    return 0;
  }
  double tol = 1e-8 * sqrt(ice_wb_dot(n, v, v));
  int err = 0;
#ifdef _OPENMP
#pragma omp parallel for reduction(| : err)
#endif
  for (int g = 0; g < G; g++) {
    size_t o = (size_t)g * n;
    double *u = out + (size_t)g * (p + 1);
    memset(u, 0, (p + 1) * sizeof(double));
    size_t rr = (size_t)r * r;
    double *buf =
        calloc(2 * size + 6 * (size_t)n + 2 * rr + (layout ? 0 : (size_t)n * n),
               sizeof(double));
    int *idx = malloc(n * sizeof(int));
    ice_wb_Dual inv = {0};
    if (!buf || !idx) {
      free(buf);
      free(idx);
      err = 1;
      continue;
    }
    double *D = buf, *F = D + size, *lat = F + size, *y = lat + n,
           *skew = y + n, *tmp = skew + n, *eig = tmp + n, *val = eig + n,
           *H = val + n, *R = H + rr, *A = R + rr;
    int m = 0, rank = layout ? factor_width(V, g, layout) : 0;
    const double *vg = V + factor_offset(V, g, G, n, layout);
    double mult =
               singleton ? 0 : 1 + df[g] * (fmax(phi[g], 1) - 1) / (8 + df[g]),
           mean = 0;
    for (int j = 0; j < n; j++)
      if (obs[o + j] && isfinite(eta[o + j]) && (over || fabs(v[j]) <= tol)) {
        mean += eta[o + j];
        idx[m++] = j;
      }
    if (m < d)
      goto cleanup;
    mean /= m;
    double ss = 0, avg = 0, count = 0;
    for (int i = 0; i < m; i++) {
      int j = idx[i];
      y[i] = eta[o + j];
      lat[j] = prior[g] + (ov && isfinite(ov[o + j]) ? ov[o + j] : 0);
      if (over) {
        double tech = mult * (rank ? factor_entry(vg, n, rank, j, j)
                                   : vg[(size_t)j * n + j]);
        double w = lat[j] + tech, den = sqrt(1 + b[j] * b[j] * w),
               t = b[j] / den;
        double h = (a[j] + b[j] * mean) / (sqrt(.39269908169872414) * den);
        double pr = 1 / (1 + exp(-h)), q = 1 / (1 + exp(h)), l = sqrt(w) * t;
        double k2 = w * (1 - l * l * pr * q);
        y[i] -= w * t * q;
        /* t has inverse response units. Standardise the third
           cumulant -(w*t)^3 pr q (1-2 pr) by k2^(3/2). */
        double h3 = w * t / sqrt(k2);
        skew[i] = -h3 * h3 * h3 * pr * q * (1 - 2 * pr);
        eig[i] = sqrt(k2);
        lat[j] = k2 - tech;
      }
      if (fabs(v[j]) <= tol) {
        double diff = y[i] - avg;
        avg += diff / (++count);
        ss += diff * (y[i] - avg);
      }
      for (int j0 = 0; j0 < d; j0++)
        D[(size_t)j0 * m + i] = Q[(size_t)j0 * n + j];
    }
    if (layout) {
      if (factor_sigma(factor_blocked(V, g, layout), &inv, vg, rank, n, m, idx,
                       lat, mult, tmp))
        goto cleanup;
    } else {
      for (int i = 0; i < m; i++)
        for (int j = 0; j < m; j++)
          A[(size_t)i * m + j] = mult * vg[(size_t)idx[i] * n + idx[j]] +
                                 (i == j ? lat[idx[i]] : 0);
      double ld;
      if (ice_wb_chol(m, A, &ld))
        goto cleanup;
    }
    for (int j = 0; j < d; j++) {
      double *x = D + (size_t)j * m, *f = F + (size_t)j * m;
      if (layout)
        ice_wb_apply(&inv, x, f);
      else
        ice_wb_triangular(m, A, x, f);
      for (int k = 0; k < (j == d - 1 && over ? j : (j < z ? j : z)); k++) {
        double *xx = D + (size_t)k * m, *ff = F + (size_t)k * m;
        double h = ice_wb_dot(m, x, ff);
        for (int i = 0; i < m; i++) {
          x[i] -= h * xx[i];
          f[i] -= h * ff[i];
        }
      }
      double norm = sqrt(ice_wb_dot(m, x, f));
      if (!(norm > 1e-9))
        goto cleanup;
      if (j < z || over)
        for (int i = 0; i < m; i++) {
          x[i] /= norm;
          f[i] /= norm;
        }
    }
    if (over) {
      double gam = 0, *ac = F + (size_t)(d - 1) * m, *f = F + (size_t)z * m;
      /* F maps raw responses. In standardised coordinates the
         weights are F_i sqrt(k2_i), including technical variance. */
      double nc = 0, nf = 0;
      for (int i = 0; i < m; i++) {
        double wc = ac[i] * eig[i], wf = f[i] * eig[i];
        nc += wc * wc;
        nf += wf * wf;
        gam += wc * wc * skew[i] * wf;
      }
      if (!(nc > 0 && nf > 0))
        goto cleanup;
      gam /= nc * sqrt(nf);
      double s = (6 * prior[g] + ss) / (6 + fmax(0, count - 1));
      u[0] = ice_wb_dot(m, f, y) * sqrt(prior[g] / (s * (1 + 4 * fabs(gam))));
    } else {
      for (int i = 0; i < m; i++)
        y[i] -= avg;
      for (int j = 0; j < r; j++) {
        val[j] = ice_wb_dot(m, F + (size_t)(z + j) * m, y);
        for (int k = 0; k < r; k++)
          H[(size_t)j * r + k] =
              ice_wb_dot(m, D + (size_t)(z + j) * m, F + (size_t)(z + k) * m);
      }
      om_eig(H, R, eig, r);
      if (!(eig[r - 1] > 1e-15))
        goto cleanup;
      for (int j = 0; j < r; j++) {
        double *row = R + (size_t)j * r;
        double h = ice_wb_dot(r, row, val) / sqrt(eig[j]);
        for (int k = 0; k < r; k++)
          u[k] += row[k] * h;
      }
    }
    u[p] = 1;
  cleanup:
    free(inv.d);
    free(idx);
    free(buf);
  }
  free(Q);
  return -err;
}

/* Embedded after Block 1 np_row. In-place modified Gram-Schmidt on
   training rows, apply each projection to both partitions. */
static void om_residual(np_row *rows, size_t m, int fold, size_t D,
                        const double *cov) {
  for (size_t i = 0; i < m; i++) {
    np_row *r = rows + i;
    double x = r->raw[D];
    r->raw[D - 1] = cov[(size_t)r->g * D + D - 2];
    r->z[1] = 1;
    r->z[2] = x;
    r->z[3] = fmin(x * x, 16);
  }
  for (size_t j = 1; j <= 3; j++) {
    double ss = 0;
    for (size_t i = 0; i < m; i++)
      if (rows[i].fold != fold)
        ss += rows[i].z[j] * rows[i].z[j];
    if (ss < 1e-20 * m)
      continue;
    for (size_t l = j + 1; l <= 4; l++) {
      double s = 0;
      for (size_t i = 0; i < m; i++)
        if (rows[i].fold != fold)
          s += rows[i].z[j] * (l == 4 ? rows[i].raw[D - 1] : rows[i].z[l]);
      for (size_t i = 0; i < m; i++) {
        double *v = l == 4 ? rows[i].raw + D - 1 : rows[i].z + l;
        *v -= s / ss * rows[i].z[j];
      }
    }
  }
}
static double om_norm(size_t d, const double *x) {
  double s = 0;
  for (size_t j = 1; j < d; j++)
    s += x[j] * x[j];
  return sqrt(s);
}
static double om_objective(np_row **tr, size_t n, size_t d, const double *b,
                           double reg) {
  double s = 0;
  for (size_t i = 0; i < n; i++) {
    double z = np_dot((int)d, tr[i]->z, b);
    s += fmax(z, 0) - z * tr[i]->target + log1p(exp(-fabs(z)));
  }
  for (size_t j = 0; j < d; j++)
    s += .5 * (j ? reg : .05) * b[j] * b[j];
  return s;
}
/* Solve the constrained Newton quadratic, leaving the intercept free.
   Newton on 1/||x|| - 1/B, with a radial roundoff/iteration guard. */
static int om_ball(size_t d, double *H, double *rhs, double *x) {
  double mu = 0;
  for (size_t it = 0; it <= 6; it++) {
    double A[NP_D * NP_D], v[NP_D], q[NP_D];
    memcpy(A, H, d * d * sizeof(double));
    for (size_t j = 1; j < d; j++)
      A[j * d + j] += mu;
    memcpy(v, rhs, d * sizeof(double));
    if (solve_small_sym((int)d, A, v, x))
      return -1;
    double r = om_norm(d, x);
    if (r <= 2.5)
      return 0;
    if (r < 2.5 + 1e-12 || it == 6)
      break;
    memcpy(A, H, d * d * sizeof(double));
    for (size_t j = 1; j < d; j++)
      A[j * d + j] += mu;
    memcpy(v, x, d * sizeof(double));
    v[0] = 0;
    if (solve_small_sym((int)d, A, v, q))
      return -1;
    double t = np_dot((int)d - 1, x + 1, q + 1);
    if (!(t > 0))
      return -1;
    mu += (r / 2.5 - 1) * r * r / t;
  }
  double scale = (2.5 - 1e-14) / om_norm(d, x);
  for (size_t j = 1; j < d; j++)
    x[j] *= scale;
  x[0] = (rhs[0] - np_dot((int)d - 1, H + 1, x + 1)) / H[0];
  return 0;
}
static void om_regress(np_row **tr, int count, int dim, double *b) {
  size_t n = count, d = dim;
  double m = 0, reg = fmax(4, .015 * n);
  for (size_t i = 0; i < n; i++)
    m += tr[i]->target;
  m = fmax(.005, fmin(.95, m / n));
  memset(b, 0, d * sizeof(double));
  b[0] = log(m / (1 - m));
  for (size_t it = 0; it < 50; it++) {
    double H[NP_D * NP_D] = {0}, g[NP_D] = {0}, rhs[NP_D], x[NP_D], y[NP_D];
    for (size_t i = 0; i < n; i++) {
      np_row *r = tr[i];
      double p = np_logistic(np_dot(dim, r->z, b), 30);
      for (size_t j = 0; j < d; j++) {
        g[j] += r->z[j] * (p - r->target);
        for (size_t l = 0; l < d; l++)
          H[j * d + l] += r->z[j] * p * (1 - p) * r->z[l];
      }
    }
    for (size_t j = 0; j < d; j++) {
      double lam = j ? reg : .05;
      H[j * d + j] += lam;
      g[j] += lam * b[j];
      rhs[j] = np_dot(dim, H + j * d, b) - g[j];
    }
    if (om_ball(d, H, rhs, x))
      break;
    double slope = 0, old = om_objective(tr, n, d, b, reg);
    for (size_t j = 0; j < d; j++)
      slope += g[j] * (x[j] - b[j]);
    if (slope >= -1e-12)
      break;
    int ok = 0;
    for (double t = 1; t >= 1. / 1024; t *= .5) {
      for (size_t j = 0; j < d; j++)
        y[j] = (1 - t) * b[j] + t * x[j];
      if (om_norm(d, y) <= 2.5 &&
          om_objective(tr, n, d, y, reg) <= old + 1e-4 * t * slope) {
        memcpy(b, y, d * sizeof(double));
        ok = 1;
        break;
      }
    }
    if (!ok)
      break;
  }
}
/* Learn only on other folds, including the sign of the direction. */
static int om_direction(np_row *rows, int m, int fold, const double *U,
                        int pitch, int r, const double *t, int D) {
  size_t rr = (size_t)r * r;
  double *A = calloc(2 * rr + r, sizeof(double));
  if (!A)
    return -1;
  double *R = A + rr, *e = R + rr, mean = 0, n = 0;
  for (int i = 0; i < m; i++) {
    int g = rows[i].g;
    const double *u = U + (size_t)g * pitch;
    if (rows[i].fold == fold || !u[pitch - 1])
      continue;
    mean += t[g];
    n++;
    for (int j = 0; j < r; j++)
      for (int k = 0; k < r; k++)
        A[(size_t)j * r + k] += u[j] * u[k];
  }
  double orient = 0;
  om_eig(A, R, e, r);
  if (n >= 2 && (r == 1 || e[0] - e[1] > 1e-12 * e[0])) {
    for (int i = 0; i < m; i++) {
      int g = rows[i].g;
      const double *u = U + (size_t)g * pitch;
      if (rows[i].fold != fold && u[pitch - 1])
        orient += ice_wb_dot(r, u, R) * (t[g] - mean / n);
    }
  }
  double sign = ((orient > 0) - (orient < 0)) / sqrt((double)r);
  for (int i = 0; i < m; i++)
    rows[i].raw[D] =
        v2_clip(sign * ice_wb_dot(r, U + (size_t)rows[i].g * pitch, R), -6, 6);
  free(A);
  return 0;
}

static void np_regress(np_row **tr, int n, int d, double *beta) {
  double m = 0;
  for (int i = 0; i < n; i++)
    m += tr[i]->target;
  m = v2_clip(m / n, .005, .95);
  memset(beta, 0, d * sizeof(double));
  beta[0] = log(m / (1 - m));
  for (int it = 0; it < 8; it++) {
    double H[NP_D * NP_D] = {0}, g[NP_D] = {0}, step[NP_D];
    for (int i = 0; i < n; i++) {
      np_row *r = tr[i];
      double p = np_logistic(np_dot(d, r->z, beta), 18),
             v = fmax(1e-6, p * (1 - p));
      for (int j = 0; j < d; j++) {
        g[j] += r->z[j] * (p - r->target);
        for (int l = 0; l <= j; l++)
          H[j * d + l] += r->z[j] * v * r->z[l];
      }
    }
    for (int j = 0; j < d; j++) {
      double reg = j ? 4 : .05;
      H[j * d + j] += reg;
      g[j] += reg * beta[j];
      for (int l = 0; l < j; l++)
        H[l * d + j] = H[j * d + l];
    }
    if (solve_small_sym(d, H, g, step))
      break;
    double norm = 0;
    for (int j = 0; j < d; j++) {
      beta[j] -= step[j];
      norm = fmax(norm, fabs(step[j]));
    }
    if (norm < 1e-5)
      break;
  }
}
static void np_em(np_row **tr, int n, int d, double high, int ortho, double *omega,
                  double *beta) {
  for (int j = 0; j < 12; j++)
    omega[j] = 1. / 12;
  for (int i = 0; i < n; i++)
    tr[i]->pi = .08;
  for (int it = 0; it < 18; it++) {
    double sums[12] = {0}, total = 0, old = 0;
    for (int i = 0; i < n; i++) {
      np_row *r = tr[i];
      double a = r->pi * np_dot(12, r->f, omega),
             den = fmax(1e-300, a + (1 - r->pi) * r->null);
      total += (r->target = a / den);
      old += r->pi;
      for (int j = 0; j < 12; j++)
        sums[j] += r->pi * r->f[j] * omega[j] / den;
    }
    double sum = 0;
    for (int j = 0; j < 12; j++)
      sum += (sums[j] += .05);
    for (int j = 0; j < 12; j++)
      omega[j] = sums[j] / sum;
    double prior = fmax(0, total - fmax(10, .012 * n * (1 + 2.5 * high))) / n;
    if (prior <= 1e-4) {
      for (int i = 0; i < n; i++)
        tr[i]->pi = 1e-4;
      memset(beta, 0, d * sizeof(double));
      beta[0] = log(1e-4 / .9999);
      if (it >= 4)
        break;
    } else if (it % 3 == 2) {
      for (int i = 0; i < n; i++)
        tr[i]->target = v2_clip(tr[i]->target * (prior * n / total), 1e-4, .98);
      if(ortho) om_regress(tr,n,d,beta);
      else np_regress(tr, n, d, beta);
      for (int i = 0; i < n; i++)
        tr[i]->pi =
            v2_clip(np_logistic(np_dot(d, tr[i]->z, beta), 12), 1e-4, .95);
    } else
      for (int i = 0; i < n; i++)
        tr[i]->pi = v2_clip(tr[i]->pi * (prior * n / old), 1e-4, .95);
  }
}
static double np_inverse(const np_row *r, int sign, double lambda, double low,
                         double high) {
  const double *h = r->odds[sign];
  int j = 0;
  while (j < NP_K && h[j] < lambda)
    j++;
  if (!j)
    return high;
  if (j == NP_K)
    return low;
  double f =
      h[j] - h[j - 1] > 1e-12 ? (lambda - h[j - 1]) / (h[j] - h[j - 1]) : 0;
  return v2_clip(r->weight[j - 1] + f * (r->weight[j] - r->weight[j - 1]), low,
                 high);
}
static void np_boundary(np_row **te, int m, int d, const double *df,
                        const double *se, double med, double u,
                        const double *omega, const double *beta, double low,
                        double high, double *buf) {
  double left = INFINITY, right = -INFINITY;
  for (int i = 0; i < m; i++) {
    np_row *r = te[i];
    int g = r->g;
    double p = v2_clip(np_logistic(np_dot(d, r->z, beta), 10), 1e-4, .95);
    for (int j = 0; j < NP_K; j++) {
      double x = .75 * exp(j * log(9.5 / .75) / (NP_K - 1)), f[12];
      double f0 = np_density(x, df[g], .5 * med / se[g], f);
      r->weight[j] = t_sf_two_sided_c(x, df[g]) / u;
      for (int s = 0; s < 2; s++) {
        double alt =
            np_dot(6, omega, f + 6 * s) + np_dot(6, omega + 6, f + 6 * (1 - s));
        double v = log(fmax(1e-12, p / (1 - p) * (alt / fmax(f0, 1e-300))));
        if (j)
          v = fmax(v, r->odds[s][j - 1]);
        r->odds[s][j] = v;
        left = fmin(left, v - 2);
        right = fmax(right, v + 2);
      }
    }
  }
  for (int it = 0; it <= 52; it++) {
    double mid = .5 * (left + right), total = 0;
    for (int s = 0; s < 2; s++)
      for (int i = 0; i < m; i++)
        total += (buf[s * m + i] = np_inverse(te[i], s, mid, low, high));
    if (total > 2 * m)
      left = mid;
    else
      right = mid;
  }
  project_box_simplex_mean1_v7_c(buf, 2 * m, low, high, buf);
  for (int i = 0; i < m; i++) {
    te[i]->w[0] = buf[i];
    te[i]->w[1] = buf[i + m];
  }
}
static int np_missing_bin(double m) {
  if (!isfinite(m))
    return 0;
  m = v2_clip(m, 0, 1);
  return (int)fmin(2, 3 * m);
}

int ice_ortho_np_receipt(int G, int D, const double *t, const double *df, const double *p,
             const double *se, const double *cov, const int *cap, double high,
             double *w, double *pw, double *stage, double *q, double *budget, const double *U, int pitch, int r_aux, double *max_norm,int N,const double *missing, double *receipt);

int ice_ortho_np(int G, int D, const double *t, const double *df, const double *p,
             const double *se, const double *cov, const int *cap, double high,
             double *w, double *pw, double *stage, double *q, double *budget, const double *U, int pitch, int r_aux, double *max_norm,int N,const double *missing) {
  return ice_ortho_np_receipt(
      G, D, t, df, p, se, cov,
      cap, high, w, pw, stage, q, budget,
      U, pitch, r_aux, max_norm, N, missing, NULL);
}

int ice_ortho_np_receipt(int G, int D, const double *t, const double *df, const double *p,
             const double *se, const double *cov, const int *cap, double high,
             double *w, double *pw, double *stage, double *q, double *budget, const double *U, int pitch, int r_aux, double *max_norm,int N,const double *missing, double *receipt) {
  if (G <= 0 || G > INT_MAX / 2 || D < 1 || D > NP_D - 2 ||
      (U && (D < 3 || r_aux < 1 || pitch <= r_aux || !max_norm)))
    return -1;
  np_row *rows = calloc(G, sizeof(*rows)),
         **tr = calloc((size_t)G * 2, sizeof(*tr));
  np_rank *rank = calloc(G, sizeof(*rank));
  double *buf = calloc((size_t)G * 2, sizeof(double));
  int rc = -2;
  if (!rows || !tr || !rank || !buf)
    goto done;
  np_row **te = tr + G;
  for (int i = 0; i < G; i++) {
    uint64_t state = (uint64_t)i + 42;
    rank[i] = (np_rank){splitmix64_next_c(&state), i};
  }
  qsort(rank, G, sizeof(*rank), np_cmp);
  for (int i = 0; i < G; i++)
    rows[rank[i].g].fold = i % 5;
  int m = 0, d = D + 2;
  *budget = 1;
  for (int i = 0; i < G; i++) {
    if (receipt) receipt[i] = NAN;
    w[i] = pw[i] = NAN;
    if (!isfinite(t[i]) || !isfinite(df[i]) || df[i] <= 0 || !isfinite(p[i]))
      continue;
    np_row *r = rows + m++;
    r->fold = rows[i].fold;
    r->g = i;
    if (receipt) receipt[i] = 1;
    r->w[0] = r->w[1] = r->z[0] = 1;
    for (int j = 0; j < D; j++)
      r->raw[j + 1] = cov[(size_t)i * D + j];
    r->raw[D + 1] = log(fmax(se[i], 1e-5));
    w[i] = 1;
  }
  if (m < 50) {
    memcpy(pw, p, G * sizeof(double));
    rc = bh_adjust_v7_c(p, G, stage);
    memcpy(q, stage, G * sizeof(double));
    goto done;
  }
  for (int j = 1; j < d; j++) {
    int n = 0;
    for (int i = 0; i < m; i++)
      if (isfinite(rows[i].raw[j]))
        buf[n++] = rows[i].raw[j];
    if (n == m)
      continue;
    double v = n ? median_small(buf, n) : 0;
    for (int i = 0; i < m; i++)
      if (!isfinite(rows[i].raw[j]))
        rows[i].raw[j] = v;
  }
  for (int i = 0; i < m; i++)
    buf[i] = se[rows[i].g];
  double med = median_small(buf, m);
  for (int i = 0; i < m; i++)
    buf[i] = df[rows[i].g];
  double ref = fmax(.6745, t_isf_c(.25, fmax(2, median_small(buf, m))));
  for (int fold = 0; fold < 5; fold++) {
    int n = 0, h = 0;
    for (int i = 0; i < m; i++)
      if (rows[i].fold == fold)
        te[h++] = rows + i;
      else
        tr[n++] = rows + i;
    if (U) {
      if(om_direction(rows,m,fold,U,pitch,r_aux,t,D))goto done;
      om_residual(rows,m,fold,D,cov);
    }
    if (n < 30 || !h)
      continue;
    for (int i = 0; i < n; i++)
      buf[i] = t[tr[i]->g];
    sort_double_buf(buf, n);
    double center = quantile_sorted_c(buf, n, .5),
           spread = fmin(center - quantile_sorted_c(buf, n, .25),
                         quantile_sorted_c(buf, n, .75) - center);
    for (int i = 0; i < n; i++)
      buf[i] = fabs(buf[i]);
    double core = v2_clip(
        fmax(spread / ref, .5 * (1 + median_small(buf, n) / ref)), 1, 1.60);
    if (core <= 1.015)
      core = 1;
    double bins[3]={core,core,core};
    if(missing && G>=500 && N>=100){
      for(int b=0;b<3;b++){
        int count=0;
        for(int i=0;i<n;i++){
          int id=tr[i]->g;
          if(np_missing_bin(missing[id])==b)buf[count++]=t[id];
        }
        if(count<30)continue;
        sort_double_buf(buf,count);
        double cen=quantile_sorted_c(buf,count,.5);
        double sp=fmin(cen-quantile_sorted_c(buf,count,.25),quantile_sorted_c(buf,count,.75)-cen);
        for(int i=0;i<count;i++)buf[i]=fabs(buf[i]);
        bins[b]=v2_clip(fmax(sp/ref,.5*(1+median_small(buf,count)/ref)),1,1.6);
        if(bins[b]<=1.015)bins[b]=1;
      }
    }
    for (int i = 0; i < n; i++) {
      np_row *r = tr[i];
      int g = r->g;
      if(missing && G>=500 && N>=100)core=bins[np_missing_bin(missing[g])];
      r->null = np_density(t[g] / core, df[g], .5 * med / se[g] / core, r->f);
    }
    for (int j = 1; j < d; j++) {
      double mu = 0, ss = 0;
      for (int i = 0; i < n; i++)
        mu += tr[i]->raw[j];
      mu /= n;
      for (int i = 0; i < n; i++) {
        double v = tr[i]->raw[j] - mu;
        ss += v * v;
      }
      double sd = fmax(sqrt(ss / n), 1e-6);
      for (int i = 0; i < m; i++)
        rows[i].z[j] = v2_clip((rows[i].raw[j] - mu) / sd, -5, 5);
    }
    double omega[12], beta[NP_D] = {0};
    np_em(tr, n, d, high, U!=NULL, omega, beta);
    if(U)*max_norm=fmax(*max_norm,om_norm(d,beta));
    double gain = 0;
    int lf = 0, bh = 0;
    for (int i = 0; i < n; i++) {
      np_row *r = tr[i];
      double null = (1 - r->pi) * r->null,
             mix = fmax(1e-300, null + r->pi * np_dot(12, omega, r->f));
      gain += log(mix) - log(fmax(1e-300, r->null));
      lf += null / mix <= .20;
      buf[i] = p[r->g];
    }
    double act = v2_smooth((gain - 4 - 6 * high) / (14 + 8 * high));
    if (act <= 1e-4)
      continue;
    sort_double_buf(buf, n);
    for (int i = 0; i < n; i++)
      if (buf[i] <= .05 * (i + 1) / n)
        bh = i + 1;
    double u = v2_clip(.05 * fmax(2, fmax(bh, .5 * lf)) / n, 5e-5, .025);
    np_boundary(te, h, d, df, se, med, u, omega, beta,
                1 - act * (.95 - .15 * high), 1 + act * (3.5 - 1.5 * high),
                buf);
    /* Regularise directional weights when few tests populate each
       held-out sign and missingness cell. One expected 5% tail count
       in each of six cells contributes 120 equally weighted tests. */
    if (missing && G >= 500 && N >= 100) {
      double reliability = h / (h + 6.0 / .05);
      for (int i = 0; i < h; i++)
        for (int sign = 0; sign < 2; sign++)
          te[i]->w[sign] = 1 + reliability * (te[i]->w[sign] - 1);
    }
  }
  int nc = 0;
  double fixed = 0, other = 0;
  for (int i = 0; i < m; i++) {
    np_row *r = rows + i;
    if (cap && cap[r->g]) {
      nc++;
      for (int s = 0; s < 2; s++)
        fixed += .5 * (r->w[s] = fmin(1, r->w[s]));
    } else
      other += .5 * (r->w[0] + r->w[1]);
  }
  double scale = nc && m - nc >= 10 && other > 1e-9 ? (m - fixed) / other : 1;
  double total = 0;
  for (int i = 0; i < m; i++) {
    np_row *r = rows + i;
    if (!cap || !cap[r->g])
      for (int s = 0; s < 2; s++)
        r->w[s] = v2_clip(r->w[s] * scale, .05, 4.5);
    total += (w[r->g] = .5 * (r->w[0] + r->w[1]));
  }
  double norm = total / m > 1 + 1e-12 ? total / m : 1, maxw = 0;
  int tail = 0;
  for (int i = 0; i < m; i++) {
    np_row *r = rows + i;
    int g = r->g;
    w[g] /= norm;
    maxw = fmax(maxw, w[g]);
    if (p[g] > .5)
      buf[tail++] = w[g];
    /* Effective sign-specific divisor, including the exact-zero rule. */
    if (receipt) receipt[g] = t[g] == 0 ? 1 : r->w[t[g] < 0] / norm;
    pw[g] = t[g] == 0 ? 1 : v2_clip(p[g] / (r->w[t[g] < 0] / norm), 0, 1);
  }
  sort_double_buf(buf, tail);
  double sum = 0;
  for (int i = 0; i < tail; i++)
    sum += buf[i];
  /* Shared-run auxiliary statistics can couple the weights to null p.
     Keep directional ranking, but estimate the tail mass by counting. */
  double mass = U ? 1. + tail : maxw + sum;
  *budget = v2_clip(m / fmax(2 * mass, .60 * m), 1, 1 + .35 * (1 - high));
  rc = bh_adjust_v7_c(pw, G, stage);
  if (!rc)
    for (int i = 0; i < G; i++)
      q[i] = stage[i] / *budget;
done:
  free(buf);
  free(rank);
  free(tr);
  free(rows);
  return rc;
}

int ice_np_multi_c(int G, int D, const double *t, const double *df, const double *p,
             const double *se, const double *cov, const int *cap, double high,
             double *w, double *pw, double *stage, double *q, double *budget, const double *U, int pitch, int r_aux, double *max_norm) {
  return ice_ortho_np(G,D,t,df,p,se,cov,cap,high,w,pw,stage,q,budget,U,pitch,r_aux,max_norm,0,NULL);
}
int ice_om_prior_c(int per,int m,int g,int n,const int *st,const int *en,const double *y,
    const double *s2,const int *obs,const double *eta,const double *off,const double *ov,double *prior){
 double *buf=calloc(4*(size_t)g,sizeof(double)),dpc[3]={0};
 if(!buf)return -2;
 int rc=ice_blind_c_impl(per,m,g,n,st,en,y,s2,obs,eta,buf,buf,0,dpc,off,ov,buf+g,buf+2*(size_t)g,buf+3*(size_t)g,prior);
 free(buf);return rc;
}

int ice_np_c(int G, int D, const double *t, const double *df, const double *p,
             const double *se, const double *cov, const int *cap, double high,
             double *w, double *pw, double *stage, double *q, double *budget) {
  return ice_np_multi_c(G,D,t,df,p,se,cov,cap,high,w,pw,stage,q,budget,NULL,0,0,NULL);
}
