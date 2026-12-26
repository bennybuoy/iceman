#ifndef ICEMAN_LMM_V2_H
#define ICEMAN_LMM_V2_H
#include <stdint.h>
#ifndef ICE_LMM_API
#define ICE_LMM_API static inline
#endif
/* Left-censored Gaussian random intercept model. One call per protein. Columns:
   intercept, treatment, time. y is shifted by the known detection limit, NaN
   denotes censoring. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
typedef struct {
  int n, q, random;
  double *r;
  const int *id;
  const double *X, *y, *nodes, *weights;
} ice_lmm_Data;
typedef struct {
  double ll, g[5], H[25];
} ice_lmm_Eval;

static double ice_lmm_mills(double z, double *logcdf) {
  if (z < -30) {
    double u = 1 / (z * z);
    double a =
        1 - u * (1 - u * (3 - u * (15 - u * (105 - u * (945 - 10395 * u)))));
    *logcdf = -.5 * z * z - .91893853320467274 - log(-z) + log(a);
    return -z / a;
  }
  *logcdf = log(.5 * erfc(-z * .7071067811865475244));
  return .398942280401432678 * exp(-.5 * z * z - *logcdf);
}
/* Integrate u conditional on uncensored values. The uncensored marginal
   uses the rank-one block determinant and inverse. Adapt GH to the
   conditional mode and curvature after adding the censored visits.
   Accumulate E[H_complete]+Cov(score_complete) for observed curvature. */
static ice_lmm_Eval ice_lmm_evaluate(ice_lmm_Data d, const double *b,
                                     const double *prior, double pen) {
  ice_lmm_Eval e = {0};
  double ve = exp(b[3]), s = sqrt(ve), vu = d.random ? exp(b[4]) : 0;
  for (int lo = 0, hi; lo < d.n; lo = hi) {
    hi = lo + 1;
    if (d.random)
      while (hi < d.n && d.id[hi] == d.id[lo])
        hi++;
    double *r = d.r, sum = 0, ss = 0;
    int m = 0;
    for (int i = lo; i < hi; i++) {
      const double *x = d.X + 3u * (size_t)i;
      double v = (isnan(d.y[i]) ? 0 : d.y[i]) - x[0] * b[0] - x[1] * b[1] -
                 x[2] * b[2];
      r[i - lo] = v;
      if (!isnan(d.y[i])) {
        m++;
        sum += v;
        ss += v * v;
      }
    }
    double h = vu / (ve + m * vu), mean = h * sum, var = ve * h;
    e.ll -= .5 * (m * log(ve) + log1p(m * vu / ve) + (ss - h * sum * sum) / ve);
    double mode = mean, scale = sqrt(var);
    if (d.random && m < hi - lo) {
      for (int it = 0; it < 7; it++) {
        double grad = (mean - mode) / var, info = 1 / var;
        for (int i = lo; i < hi; i++)
          if (isnan(d.y[i])) {
            double z = (r[i - lo] - mode) / s, logcdf,
                   l = ice_lmm_mills(z, &logcdf);
            grad -= l / s;
            info += l * (l + z) / ve;
          }
        mode += grad / info;
        scale = 1 / sqrt(info);
        if (fabs(grad / info) < 1e-8)
          break;
      }
    }
    double peak = -INFINITY, mass = 0, S[5] = {0}, T[25] = {0};
    int Q = d.random ? (m == hi - lo ? 3 : d.q) : 1;
    for (int k = 0; k < Q; k++) {
      /* GH3 integrates complete-score moments up to degree 4 exactly. */
      double node = Q == 1 ? 0 : Q == 3 ? (k - 1) * sqrt(3.) : d.nodes[k];
      double u = mode + scale * node;
      double logwt =
          Q == 1   ? 0
          : Q == 3 ? log(k == 1 ? 2. / 3 : 1. / 6)
                   : d.weights[k] + log(scale / sqrt(var)) +
                         .5 * (node * node - (u - mean) * (u - mean) / var);
      double g[5] = {0}, H[25] = {0};
      if (d.random) {
        g[4] = .5 * (u * u / vu - 1);
        H[24] = -.5 * u * u / vu;
      }
      for (int i = lo; i < hi; i++) {
        double z = (r[i - lo] - u) / s, mu, mm, me;
        const double *x = d.X + 3u * (size_t)i;
        if (isnan(d.y[i])) {
          double logcdf, l = ice_lmm_mills(z, &logcdf), t = l * (z + l);
          logwt += logcdf;
          mu = -l / s;
          mm = -t / ve;
          me = .5 * (l - t * z) / s;
          g[3] -= .5 * z * l;
          H[18] += .25 * z * (l - t * z);
        } else {
          mu = z / s;
          mm = -1 / ve;
          me = -mu;
          g[3] += .5 * (z * z - 1);
          H[18] -= .5 * z * z;
        }
        for (int a = 0; a < 3; a++) {
          g[a] += mu * x[a];
          H[15 + a] += me * x[a];
          for (int j = 0; j <= a; j++)
            H[a * 5 + j] += mm * x[a] * x[j];
        }
      }
      if (logwt == -INFINITY)
        continue;
      if (logwt > peak) {
        double f = exp(peak - logwt);
        mass *= f;
        for (int a = 0; a < 5; a++)
          S[a] *= f;
        for (int a = 0; a < 25; a++)
          T[a] *= f;
        peak = logwt;
      }
      double wt = exp(logwt - peak);
      mass += wt;
      for (int a = 0; a < 5; a++) {
        S[a] += wt * g[a];
        for (int j = 0; j <= a; j++)
          T[a * 5 + j] += wt * (H[a * 5 + j] + g[a] * g[j]);
      }
    }
    if (!(mass > 0) || !isfinite(mass)) {
      e.ll = -INFINITY;
      return e;
    }
    e.ll += peak + log(mass);
    for (int a = 0; a < 5; a++) {
      e.g[a] += S[a] / mass;
      for (int j = 0; j <= a; j++)
        e.H[a * 5 + j] += S[a] * S[j] / (mass * mass) - T[a * 5 + j] / mass;
    }
  }
  for (int j = 3; j < 4 + d.random; j++) {
    double z = b[j] - prior[j - 3];
    e.ll -= .5 * pen * z * z;
    e.g[j] -= pen * z;
    e.H[5 * j + j] += pen;
  }
  return e;
}
static int ice_lmm_inverse(const double *H, int p, double ridge, double *V) {
  double L[25] = {0};
  for (int i = 0; i < p; i++)
    for (int j = 0; j <= i; j++) {
      double t = H[i * 5 + j] + (i == j ? ridge : 0);
      for (int k = 0; k < j; k++)
        t -= L[i * 5 + k] * L[j * 5 + k];
      if (!isfinite(t) || (i == j && !(t > 1e-10)))
        return 1;
      L[i * 5 + j] = i == j ? sqrt(t) : t / L[j * 5 + j];
    }
  for (int j = 0; j < p; j++) {
    for (int i = 0; i < p; i++) {
      double t = i == j;
      for (int k = 0; k < i; k++)
        t -= L[i * 5 + k] * V[k * 5 + j];
      V[i * 5 + j] = t / L[i * 5 + i];
    }
    for (int i = p - 1; i >= 0; i--) {
      double t = V[i * 5 + j];
      for (int k = i + 1; k < p; k++)
        t -= L[k * 5 + i] * V[k * 5 + j];
      V[i * 5 + j] = t / L[i * 5 + i];
    }
  }
  return 0;
}
static int ice_lmm_optimise(ice_lmm_Data d, double *b, const double *pr,
                            double pen, double *out) {
  int p = 4 + d.random;
  ice_lmm_Eval e = ice_lmm_evaluate(d, b, pr, pen);
  double V[25] = {0};
  for (int it = 0;; it++) {
    if (!isfinite(e.ll) || it >= 40)
      return 1;
    double ridge = 0;
    while (ice_lmm_inverse(e.H, p, ridge, V)) {
      ridge = ridge == 0 ? .01 : ridge * 10;
      if (ridge > 1e6)
        return 2;
    }
    double step[5] = {0}, max = 0;
    for (int j = 0; j < p; j++) {
      for (int k = 0; k < p; k++)
        step[j] += V[j * 5 + k] * e.g[k];
      if (!isfinite(step[j]))
        return 1;
      max = fmax(max, fabs(step[j]));
    }
    if (max < 1e-6 && !ridge)
      break;
    double f = 1 / fmax(max, 1);
    for (;;) {
      double t[5] = {0};
      for (int j = 0; j < p; j++)
        t[j] = b[j] + f * step[j];
      ice_lmm_Eval trial = ice_lmm_evaluate(d, t, pr, pen);
      if (trial.ll >= e.ll - 1e-7) {
        memcpy(b, t, sizeof t);
        e = trial;
        break;
      }
      f *= .5;
      if (f < 1e-8)
        return 3;
    }
  }
  if (!out)
    return 0;
  /* Local Satterthwaite approximation. Differentiate the marginal
     beta variance w.r.t. each log variance holding beta fixed. */
  double grad[2][2] = {{0}};
  for (int j = 3; j < p; j++) {
    double saved = b[j];
    for (int side = -1; side <= 1; side += 2) {
      b[j] = saved + .0001 * side;
      ice_lmm_Eval a = ice_lmm_evaluate(d, b, pr, pen);
      double W[25];
      b[j] = saved;
      if (!isfinite(a.ll) || ice_lmm_inverse(a.H, p, 0, W))
        return 4;
      for (int k = 0; k < 2; k++)
        grad[k][j - 3] += side * W[6 * (k + 1)] / .0002;
    }
  }
  for (int k = 0; k < 2; k++) {
    double var = V[6 * (k + 1)], vv = 0;
    for (int i = 3; i < p; i++)
      for (int j = 3; j < p; j++)
        vv += grad[k][i - 3] * grad[k][j - 3] * V[i * 5 + j];
    if (!(var > 0) || !(vv > 0) || !isfinite(vv))
      return 4;
    out[3 * k] = b[k + 1];
    out[3 * k + 1] = sqrt(var);
    out[3 * k + 2] = 2 * var * var / vv;
  }
  return 0;
}

/* Normalised standard normal GH rule. */
static const double ice_lmm_node32[] = {
    -10.077422674229467,  -9.064399210702407,  -8.219728765382246,
    -7.46075575412152,    -6.755930830540705,  -6.088964309076988,
    -5.450033273623429,   -4.832604613244489,  -4.23202110999541,
    -3.6447812498808334,  -3.0681351690131216, -2.4998404151873954,
    -1.9380049059257174,  -1.3809801992721442, -0.8272849037797652,
    -0.27554641923027584, 0.27554641923027584, 0.8272849037797652,
    1.3809801992721442,   1.9380049059257174,  2.4998404151873954,
    3.0681351690131216,   3.6447812498808334,  4.23202110999541,
    4.832604613244489,    5.450033273623429,   6.088964309076988,
    6.755930830540705,    7.46075575412152,    8.219728765382246,
    9.064399210702407,    10.077422674229467};

/* Normalised standard normal GH rule. */
static const double ice_lmm_logw32[] = {
    -51.54248627778125,  -42.09883453852515,  -34.93103555314162,
    -29.067319137780416, -24.12022185398507,  -19.884928684595618,
    -16.236733846935675, -13.092988036673619, -10.395825038029116,
    -8.10324078316239,   -6.184054135542594,  -4.614870916059746,
    -3.378169146762893,  -2.4610556602727796, -1.8544501386470675,
    -1.5525587909348075, -1.5525587909348075, -1.8544501386470675,
    -2.4610556602727796, -3.378169146762893,  -4.614870916059746,
    -6.184054135542594,  -8.10324078316239,   -10.395825038029116,
    -13.092988036673619, -16.236733846935675, -19.884928684595618,
    -24.12022185398507,  -29.067319137780416, -34.93103555314162,
    -42.09883453852515,  -51.54248627778125};

/* Normalised standard normal GH rule. */
static const double ice_lmm_node64[] = {
    -14.886186143339454, -13.994049908876471,  -13.255649357397287,
    -12.596752480605721, -11.989036605128156,  -11.417918056820673,
    -10.874651988398705, -10.353475921269004,  -9.85033845788215,
    -9.362252546252307,  -8.88693390583818,    -8.422584092328588,
    -7.967752981941222,  -7.521247661787309,   -7.0820698308048415,
    -6.649371456341721,  -6.222422532626456,   -5.80058710182921,
    -5.383305061164614,  -4.970078111602427,   -4.5604587281440505,
    -4.154041371340909,  -3.750455385225611,   -3.349359179752495,
    -2.9504354015399628, -2.553386870984083,   -2.1579331167626106,
    -1.7638073769428102, -1.3707539637008053,  -0.9785259089850292,
    -0.5868828233052925, -0.19558891056727554, 0.19558891056727554,
    0.5868828233052925,  0.9785259089850292,   1.3707539637008053,
    1.7638073769428102,  2.1579331167626106,   2.553386870984083,
    2.9504354015399628,  3.349359179752495,    3.750455385225611,
    4.154041371340909,   4.5604587281440505,   4.970078111602427,
    5.383305061164614,   5.80058710182921,     6.222422532626456,
    6.649371456341721,   7.0820698308048415,   7.521247661787309,
    7.967752981941222,   8.422584092328588,    8.88693390583818,
    9.362252546252307,   9.85033845788215,     10.353475921269004,
    10.874651988398705,  11.417918056820673,   11.989036605128156,
    12.596752480605721,  13.255649357397287,   13.994049908876471,
    14.886186143339454};

/* Normalised standard normal GH rule. */
static const double ice_lmm_logw64[] = {
    -111.68781529286414, -99.06488016539353,  -89.14321032213846,
    -80.7198314534595,   -73.31912754914657,  -66.6902772030377,
    -60.680147147150244, -55.18641067561786,  -50.136353483554814,
    -45.47594887058648,  -41.16367960555234,  -37.16679339358885,
    -33.458907624613445, -30.018409612118152, -26.827349689755074,
    -23.870652450681288, -21.1355405663444,   -18.611104907809665,
    -16.287977971147843, -14.158081909362982, -12.2144315397359,
    -10.450978604514805, -8.86248751002938,   -7.4444354648966,
    -6.1929318163448555, -5.10465271724856,   -4.1767882201588185,
    -3.4069996031827254, -2.7933852628099176, -2.334453913145156,
    -2.029104146004913,  -1.8766096579903908, -1.8766096579903908,
    -2.029104146004913,  -2.334453913145156,  -2.7933852628099176,
    -3.4069996031827254, -4.1767882201588185, -5.10465271724856,
    -6.1929318163448555, -7.4444354648966,    -8.86248751002938,
    -10.450978604514805, -12.2144315397359,   -14.158081909362982,
    -16.287977971147843, -18.611104907809665, -21.1355405663444,
    -23.870652450681288, -26.827349689755074, -30.018409612118152,
    -33.458907624613445, -37.16679339358885,  -41.16367960555234,
    -45.47594887058648,  -50.136353483554814, -55.18641067561786,
    -60.680147147150244, -66.6902772030377,   -73.31912754914657,
    -80.7198314534595,   -89.14321032213846,  -99.06488016539353,
    -111.68781529286414};
/* Canonical reduction order. Compare complete blocks by content so even
   arbitrary renumbering of subject IDs gives identical reductions. */
typedef struct {
  int id;
  double x[3], y;
} ice_lmm_row;
typedef struct {
  ice_lmm_row *first;
  int n;
} ice_lmm_block;
static int ice_lmm_values(const ice_lmm_row *a, const ice_lmm_row *b) {
  for (int j = 0; j < 3; j++)
    if (a->x[j] != b->x[j])
      return a->x[j] < b->x[j] ? -1 : 1;
  if (isnan(a->y))
    return isnan(b->y) ? 0 : -1;
  if (isnan(b->y))
    return 1;
  return (a->y > b->y) - (a->y < b->y);
}
static int ice_lmm_rows(const void *l, const void *r) {
  const ice_lmm_row *a = l, *b = r;
  return a->id == b->id ? ice_lmm_values(a, b) : (a->id > b->id ? 1 : -1);
}
static int ice_lmm_blocks(const void *l, const void *r) {
  const ice_lmm_block *a = l, *b = r;
  if (a->n != b->n)
    return a->n - b->n;
  for (int i = 0; i < a->n; i++) {
    int v = ice_lmm_values(a->first + i, b->first + i);
    if (v)
      return v;
  }
  return 0;
}
typedef struct {
  double theta[5]; /* intercept, treatment, time, log residual variance, log
                      subject variance (unused for IID) */
  double contrast[2][3]; /* treatment then time: estimate, SE, local df */
  int order;             /* 1 IID, 32 adaptive, 64 retry or forced */
} ice_lmm_result;

/* X is n x 3 row-major including intercept. Supply standardised y minus
   the fixed limit, with NaN for left censoring. id may be NULL for IID.
   prior[2] centres independent log variance penalties of precision pen.
   Optional start[5]. order=0 retries failed GH32 fits from zero at GH64.
   request_df=0 skips inference for pilot fits. Read result only on success.
   -1 invalid, -2 memory, -3 no observations, 1..4 numerical failure. */
ICE_LMM_API int ice_lmm_fit_c(int n, const int *id, const double *X,
                              const double *y, int random,
                              const double prior[2], double pen,
                              const double *start, int order, int request_df,
                              ice_lmm_result *out) {
  if (n < 3 || !X || !y || !prior || !out || (random != 0 && random != 1) ||
      (random && !id) || (order && order != 32 && order != 64) || !(pen >= 0) ||
      !isfinite(pen) || !isfinite(prior[0]) || !isfinite(prior[1]))
    return -1;
  if (start)
    for (int i = 0; i < 5; i++)
      if (!isfinite(start[i]))
        return -1;
  if ((size_t)n > SIZE_MAX / sizeof(ice_lmm_row) ||
      (size_t)n > SIZE_MAX / (5 * sizeof(double)) ||
      (size_t)n > SIZE_MAX / sizeof(ice_lmm_block))
    return -2;
  ice_lmm_row *rows = calloc(n, sizeof *rows);
  ice_lmm_block *blocks = calloc(n, sizeof *blocks);
  double *buf = calloc(n, 5 * sizeof(double));
  int *ids = calloc(n, sizeof(int)), rc = -2;
  if (!buf || !rows || !ids || !blocks)
    goto done;
  int m = 0, nb = 0;
  rc = -1;
  for (int i = 0; i < n; i++) {
    rows[i].id = random ? id[i] : 0;
    for (size_t j = 0; j < 3; j++)
      if (!isfinite(rows[i].x[j] = X[3 * (size_t)i + j]))
        goto done;
    if (isinf(y[i]) || y[i] < 0)
      goto done;
    rows[i].y = y[i];
    m += !isnan(y[i]);
  }
  if (!m) {
    rc = -3;
    goto done;
  }
  qsort(rows, n, sizeof *rows, ice_lmm_rows);
  for (int i = 0; i < n;) {
    int j = i + 1;
    while (j < n && rows[j].id == rows[i].id)
      j++;
    blocks[nb++] = (ice_lmm_block){rows + i, j - i};
    i = j;
  }
  qsort(blocks, nb, sizeof *blocks, ice_lmm_blocks);
  double *resp = buf + 3 * (size_t)n;
  size_t t = 0;
  for (int c = 0; c < nb; c++)
    for (int j = 0; j < blocks[c].n; j++, t++) {
      ice_lmm_row *row = blocks[c].first + j;
      memcpy(buf + 3 * t, row->x, sizeof row->x);
      resp[t] = row->y;
      ids[t] = c;
    }
  for (int trial = 0; trial < 2; trial++) {
    int q = order ? order : (trial ? 64 : 32);
    ice_lmm_Data d = {n,
                      q,
                      random,
                      resp + n,
                      ids,
                      buf,
                      resp,
                      q == 32 ? ice_lmm_node32 : ice_lmm_node64,
                      q == 32 ? ice_lmm_logw32 : ice_lmm_logw64};
    ice_lmm_result res = {.order = random ? q : 1};
    if (start && !trial)
      memcpy(res.theta, start, sizeof res.theta);
    double stat[6] = {0};
    rc = ice_lmm_optimise(d, res.theta, prior, pen, request_df ? stat : NULL);
    if (!rc) {
      for (int j = 0; j < 6; j++)
        if (!isfinite(stat[j]))
          rc = 4;
      if (!rc) {
        memcpy(res.contrast, stat, sizeof stat);
        *out = res;
        break;
      }
    }
    if (order || !random)
      break;
  }
done:
  free(rows);
  free(blocks);
  free(buf);
  free(ids);
  return rc;
}
#endif
