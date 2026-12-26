#define ICE_GLMM_GRID_AUDIT
#ifndef _OPENMP
#include <stdlib.h>
/* Independent allocation accounting, even when process inspection is denied. */
static size_t outstanding;
static void *checked_calloc(size_t n, size_t size) {
  void *p = calloc(n, size);
  if (p)
    outstanding++;
  return p;
}
static void checked_free(void *p) {
  if (p)
    outstanding--;
  free(p);
}
#define calloc checked_calloc
#define free checked_free
#endif
#include "../native/iceman_glmm_v3.h"
#include <assert.h>
#include <stdio.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif
static unsigned long rss(void) {
  char line[256];
  unsigned long v = 0;
  FILE *f = fopen("/proc/self/status", "r");
  if (!f)
    return 0;
  while (fgets(line, sizeof line, f))
    if (sscanf(line, "VmHWM: %lu", &v) == 1)
      break;
  fclose(f);
  return v;
}
static uint64_t state = 41781;
static double uniform(void) {
  state = state * UINT64_C(6364136223846793005) + 1;
  return (double)(state >> 11) * 0x1p-53;
}
static double normal(void) {
  return sqrt(-2 * log(1 - uniform())) * cos(6.283185307179586 * uniform());
}
static void scale_test(int G) {
  enum { N = 5000, P = 8 };
  double *y = calloc((size_t)G * N, sizeof(double)),
         *x = calloc(N * P, sizeof(double)), *z = calloc(N * 2, sizeof(double)),
         *pv = calloc(8 * (size_t)G, sizeof(double)),
         *base = calloc(8 * (size_t)G, sizeof(double));
  int *steps = calloc(G, sizeof(int));
  assert(steps && base);
  int id[N];
  double c[P] = {0, 1}, b[N];
  size_t miss = 0;
  assert(x && y && z && pv);
  for (size_t i = 0; i < N; i++) {
    id[i] = (int)i / 5;
    x[i * P] = z[i * 2] = 1;
    z[i * 2 + 1] = ((int)(i % 5) - 2) * .5;
    b[i] = 1.5;
    for (size_t j = 1; j < P; j++)
      x[i * P + j] = normal();
  }
  for (size_t j = 0; j < (size_t)G * N; j += 5) {
    double a = .6 * normal(), s = .35 * normal();
    for (size_t i = j; i < j + 5; i++) {
      double v = .3 + a + s * z[2 * (i % N) + 1] + .5 * normal();
      y[i] = uniform() < 1 / (1 + exp(-1.5 * v)) ? v : NAN;
      miss += isnan(y[i]) != 0;
    }
  }
  ig_input in = {.G = G,
                 .N = N,
                 .P = P,
                 .q = 2,
                 .n_clusters = N / 5,
                 .cluster_id = id,
                 .X = x,
                 .Z = z,
                 .c_vec = c,
                 .eta_obs = y,
                 .dpc_beta = b};
#ifdef _OPENMP
  double start = omp_get_wtime();
#else
  double start = (double)time(NULL);
#endif
  in.iterations = steps;
  int rc = ice_glmm_proteome_fit_v31_c(&in, pv, pv + G, pv + 2 * G, pv + 3 * G,
                                       pv + 4 * G, pv + 5 * G, NULL);
#ifdef _OPENMP
  double elapsed = omp_get_wtime() - start;
#else
  double elapsed = (double)time(NULL) - start;
#endif

  int finite = 0, within = 0, sum = 0;
  for (int i = 0; i < G; i++) {
    int valid = 1;
    for (int j = 0; j < 5; j++)
      valid = valid && isfinite(pv[j * G + i]);
    finite += valid;
    within += steps[i] >= 3 && steps[i] <= 5;
    sum += steps[i];
  }
  memcpy(base, pv, 8 * G * sizeof(double));
  for (int i = 0; i < N / 2; i++) {
    int j = N - 1 - i;
    for (int k = 0; k < P; k++) {
      double t = x[i * P + k];
      x[i * P + k] = x[j * P + k];
      x[j * P + k] = t;
    }
    for (int k = 0; k < 2; k++) {
      double t = z[i * 2 + k];
      z[i * 2 + k] = z[j * 2 + k];
      z[j * 2 + k] = t;
    }
  }
  for (int i = 0; i < N; i++)
    id[i] = 31 + 7 * (i / 5);
  for (int g = 0; g < G; g++)
    for (int i = 0; i < N / 2; i++) {
      double t = y[g * N + i];
      y[g * N + i] = y[(g + 1) * N - 1 - i];
      y[(g + 1) * N - 1 - i] = t;
    }
  int ret = ice_glmm_proteome_fit_v31_c(&in, pv, pv + G, pv + 2 * G, pv + 3 * G,
                                        pv + 4 * G, pv + 5 * G, NULL);
  int same = ret == rc && !memcmp(pv, base, 8 * G * sizeof(double));
  printf("{\"G\":%d,\"N\":5000,\"P\":8,\"q\":2,\"seconds\":%.9g,\"VmHWM_kib\":%"
         "lu,\"masked\":%d,\"missing\":%zu,\"finite\":%d,\"bit_equal\":%d,"
         "\"avg_evaluations\":%.8g,\"evaluations_3_to_5\":%d}\n",
         G, elapsed, rss(), rc, miss, finite, same, (double)sum / G, within);
  assert(same && !rc && finite == G);
  free(steps);
  free(base);
  free(pv);
  free(z);
  free(x);
  free(y);
}
enum { N0 = 24 };
static void example(int q, int top, int kind, int retry, int frozen) {
  double x[N0 * 2], z[N0 * 3], c[] = {0, 1}, alpha[N0], pi[N0], beta[N0], v[N0],
                               y[N0], ions[2 * N0];
  int id[N0], batch[N0], lo = 0, hi = 2;
  for (int i = 0; i < N0; i++) {
    double time = (i % 4 - 1.5) * .5;
    x[2 * i] = z[q * i] = 1;
    x[2 * i + 1] = time;
    if (q >= 2)
      z[q * i + 1] = time;
    if (q == 3)
      z[q * i + 2] = time * time;
    id[i] = i / 4;
    batch[i] = top == 1 ? id[i] / 2 : i % 3;
    alpha[i] = kind == 3 ? 5 : .1;
    pi[i] = kind == 3 ? .8 : 1;
    beta[i] = 1.3;
    v[i] = .15;
    y[i] = kind == 2 || (kind && i % 4 == 0) ? NAN : .3 * cos(i) + .15 * id[i];
    ions[i] = y[i];
    ions[i + N0] = kind && i % 3 == 0 ? NAN : y[i];
  }
  ig_input h = {.G = 1,
                .N = N0,
                .P = 2,
                .q = q,
                .topology = top,
                .n_clusters = 6,
                .n_batches = 3,
                .cluster_id = id,
                .batch_id = batch,
                .X = x,
                .Z = z,
                .c_vec = c,
                .eta_obs = y,
                .v_tech = v,
                .M = 2,
                .Y_norm = ions,
                .prot_starts = &lo,
                .prot_ends = &hi,
                .dpc_alpha = alpha,
                .dpc_beta = beta,
                .dpc_pi0_asym = pi,
                .gh_order = retry};
  ig_data a = {0};
  if (kind == 2) {
    y[0] = 0;
    y[1] = .1;
  }
  assert(!ig_setup(&a, &h, 0));
  if (kind == 2) { /* bypass output guard for the pure-dropout likelihood */
    ig_free(&a);
    y[0] = y[1] = NAN;
    assert(ig_setup(&a, &h, 0) == 1);
  }
  double b[10] = {.23, .14, -.65, -1.5, .08, -2, .04, .02, -2.2}, g[10], H[100],
         s[10], M[100], gp[10];
  size_t d = a.d;
  if (top)
    b[d - 1] = -2;
  double grid[N0 * 12];
  if (frozen)
    a.grid = grid;
  double ll = ig_eval(&a, b, g, H, 0), dg = 0, dh = 0,
         step = top == 2 ? .001 : 1e-5;
  assert(isfinite(ll));
  a.frozen = frozen;
  for (size_t i = 0; i < d; i++) {
    double saved = b[i];
    b[i] = saved + step;
    double plus = ig_eval(&a, b, gp, M, 0);
    b[i] = saved - step;
    double minus = ig_eval(&a, b, s, M, 0);
    b[i] = saved;
    assert(isfinite(plus) && isfinite(minus) && isfinite(g[i]));
    dg = fmax(dg, fabs((plus - minus) / (2 * step) - g[i]));
    for (size_t j = 0; j < d; j++) {
      assert(isfinite(H[i * d + j]) && isfinite(gp[j]) && isfinite(s[j]));
      dh = fmax(dh, fabs((gp[j] - s[j]) / (2 * step) + H[i * d + j]));
    }
  }
  printf("{\"q\":%d,\"topology\":%d,\"frozen\":%d,\"case\":%d,\"retry\":%d,"
         "\"gradient\":%."
         "11g,\"hessian\":%.11g}\n",
         q, top, frozen, kind, retry, dg, dh);
  fflush(stdout);
  if (frozen)
    assert(dg < 1e-8 && dh < 1e-8);
  ig_free(&a);
}
static void invariant(int top, int q) {
  enum { G = 16, N = 48 };
  double x[2 * N], z[3 * N], c[] = {0, 1}, y[G * N], base[G * N], beta[N],
                             out[2][G * 10 + 27];
  int id[N], batch[N], rc[2];
  memset(out, 0, sizeof out);
  for (int j = 0; j < G * N; j += 4) {
    double u = normal();
    for (int i = j; i < j + 4; i++)
      base[i] = uniform() < .15 ? NAN : u + .7 * normal();
  }
  for (int rep = 0; rep < 2; rep++) {
    for (int i = 0; i < N; i++) {
      int k = rep ? (7 * i + 11) % N : i;
      double time = (k % 4 - 1.5) * .5;
      x[2 * i] = z[q * i] = 1;
      x[2 * i + 1] = time;
      if (q > 1)
        z[q * i + 1] = time;
      if (q > 2)
        z[q * i + 2] = time * time;
      id[i] = rep ? 200 - 13 * (k / 4) : k / 4;
      int plate = top == 1 ? k / 16 : k % 3;
      batch[i] = rep ? 90 - plate : plate;
      beta[i] = .8 + .01 * k;
      for (int j = 0; j < G; j++)
        y[j * N + i] = base[j * N + k];
    }
    ig_input h = {.G = top ? 1 : G,
                  .N = N,
                  .P = 2,
                  .q = q,
                  .topology = top,
                  .n_clusters = N / 4,
                  .n_batches = 3,
                  .cluster_id = id,
                  .batch_id = batch,
                  .X = x,
                  .Z = z,
                  .c_vec = c,
                  .eta_obs = y,
                  .dpc_beta = beta};
    double *a = out[rep];
    rc[rep] = ice_glmm_proteome_fit_v31_c(&h, a, a + G, a + 2 * G, a + 3 * G,
                                          a + 4 * G, a + 5 * G, a + 10 * G);
  }
  int same = rc[0] == rc[1] && !memcmp(out[0], out[1], sizeof out[0]);
  printf(
      "{\"permutation\":%d,\"q\":%d,\"bit_equal\":%d,\"masked\":%d,\"G\":%d}\n",
      top, q, same, rc[0], top ? 1 : G);
  fflush(stdout);
  assert(same && rc[0] >= 0 && rc[0] < (top ? 1 : G));
}

static void guards(void) {
  enum { K = 400, N = 8 };
  int lo = 0, hi = K, ids[N];
  double x[2 * N], z[N], y[N], Y[N * K], alpha[K], contrast[] = {0, 1};
  for (int i = 0; i < N; i++) {
    ids[i] = i / 2;
    x[2 * i] = z[i] = 1;
    x[2 * i + 1] = i % 2;
    y[i] = i % 2 ? NAN : i;
  }
  for (int i = 0; i < K; i++) {
    alpha[i] = K - 1 - i;
    for (int j = 0; j < N; j++)
      Y[i * N + j] = j % 2 ? NAN : j;
  }
  ig_input h = {.G = 1,
                .M = K,
                .P = 2,
                .q = 1,
                .N = N,
                .X = x,
                .Z = z,
                .prot_starts = &lo,
                .prot_ends = &hi,
                .eta_obs = y,
                .c_vec = contrast,
                .n_clusters = 4,
                .cluster_id = ids,
                .alpha_ion = alpha,
                .Y_norm = Y};
  ig_data a = {0};
  assert(!ig_setup(&a, &h, 0) && a.ray && a.ridge == .01);
  for (int i = 0; i < N; i++)
    if (isnan(a.r[i].y)) {
      assert(a.r[i].k == 4);
      for (int j = 0; j < 4; j++)
        assert(a.r[i].ion[j].a == 49.5 + 100 * j && a.r[i].ion[j].m == 100);
    }
  ig_free(&a);
  h.require_obs_estimable = 1;
  assert(ig_setup(&a, &h, 0) == 1);
  ig_free(&a);
  for (int j = 0; j < N; j++)
    x[2 * j + 1] = 1;
  assert(ig_setup(&a, &h, 0) == -1);
  ig_free(&a);
  double u, v, pi;
  ig_probit(-2, 1, .1, &u, &v, &pi);
  assert(u == -2 * v && pi == .9);
  assert(fabs(ig_t_sf_two_sided(1, 1) - .5) < 1e-12);
  printf("{\"compression\":400,\"recession\":true,\"rank_rejected\":true}\n");
}
static int wide_check(void) {
  size_t n = 50000;
  int *id = calloc(n, sizeof(int));
  double *x = calloc(2 * n, sizeof(double)), *z = calloc(n, sizeof(double)),
         *y = calloc(n, sizeof(double)), c[] = {0, 1};
  assert(id && x && z && y);
  for (size_t i = 0; i < n; i++) {
    id[i] = (int)(i / 5);
    x[i * 2] = z[i] = 1;
    x[i * 2 + 1] = ((double)(i % 5) - 2) / 2;
    y[i] = sin((double)id[i]) + .15 * x[i * 2 + 1] + .4 * cos(i * 2.153);
  }
  double out[5];
  ig_input h = {.G = 1,
                .N = (int)n,
                .P = 2,
                .q = 1,
                .n_clusters = (int)n / 5,
                .cluster_id = id,
                .X = x,
                .Z = z,
                .c_vec = c,
                .eta_obs = y};
  int rc = ice_glmm_proteome_fit_v31_c(&h, out, out + 1, out + 2, out + 3,
                                       out + 4, NULL, NULL);
  assert(!rc && fabs(out[0] - .15) < .001);
  printf("{\"N\":%zu,\"G\":1,\"q\":1,\"delta\":%.15g,\"se\":%.15g,\"df\":%.15g,"
         "\"masks\":%d}\n",
         n, out[0], out[1], out[2], rc);
  free(y);
  free(z);
  free(x);
  free(id);
  return 0;
}

/* Appending plate indicators tests joint fixed/batch scores at fixed
   batch values, independently of how those modes are estimated. */
static void additional(void) {
  enum { N = 30, P = 4 };
  double X[N * P], Z[2 * N], y[N], beta[N], pi[N], limit[N], c[] = {0, 1, 0, 0};
  int id[N];
  for (int i = 0; i < N; i++) {
    id[i] = i / 5;
    X[i * P] = Z[2 * i] = 1;
    X[i * P + 1] = Z[2 * i + 1] = .5 * (i % 5 - 2);
    X[i * P + 2] = i % 3 == 1;
    X[i * P + 3] = i % 3 == 2;
    y[i] = (i % 4 == 0 || i % 7 == 0) ? NAN : .7 + .3 * cos(i);
    beta[i] = 1.5;
    pi[i] = 1;
    limit[i] = .05 * (i % 5);
  }
  for (int test = 0; test < 4; test++) {
    ig_input in = {.G = 1,
                   .P = P,
                   .N = N,
                   .q = 2,
                   .n_clusters = 6,
                   .cluster_id = id,
                   .X = X,
                   .Z = Z,
                   .eta_obs = y,
                   .c_vec = c};
    if (test < 2)
      in.dpc_beta = beta;
    else {
      in.limit = limit;
      in.n_limit = test == 2 ? 1 : N;
    }
    ig_data a = {0};
    assert(ig_setup(&a, &in, 0) == 0);
    double grid[12 * N], b[] = {.4, -.1, .2, -.2, -1, -.8, .12, -1.4}, g[8],
                         H[64], s[8], t[8], V[64], dg = 0, dh = 0, delta = 1e-5;
    a.grid = grid;
    a.coarse = test == 1;
    double f = ig_eval(&a, b, g, H, 0);
    assert(isfinite(f));
    a.frozen = 1;
    for (int j = 0; j < 8; j++) {
      double z = b[j];
      b[j] = z + delta;
      double l = ig_eval(&a, b, s, V, 0);
      b[j] = z - delta;
      double r = ig_eval(&a, b, t, V, 0);
      b[j] = z;
      assert(isfinite(l) && isfinite(r));
      dg = fmax(dg, fabs((l - r) / (2 * delta) - g[j]));
      for (int k = 0; k < 8; k++) {
        assert(isfinite(s[k]) && isfinite(t[k]) && isfinite(H[j * 8 + k]));
        dh = fmax(dh, fabs((s[k] - t[k]) / (2 * delta) + H[8 * j + k]));
      }
    }
    assert(dg < 1e-8 && dh < 1e-8);
    printf("{\"joint_offsets\":%d,\"q\":2,\"frozen\":1,\"gradient\":%.10g,"
           "\"hessian\":%.10g}\n",
           test, dg, dh);
    ig_free(&a);
    if (test < 2) {
      for (int pilot = 0; pilot < 2; pilot++) {
        in.dpc_pi0_asym = NULL;
        assert(!ig_setup(&a, &in, 0));
        a.pilot = pilot;
        a.coarse = test;
        f = ig_eval(&a, b, g, H, 0);
        ig_free(&a);
        in.dpc_pi0_asym = pi;
        assert(!ig_setup(&a, &in, 0));
        a.pilot = pilot;
        a.coarse = test;
        double err = fabs(f - ig_eval(&a, b, s, V, 0));
        ig_free(&a);
        for (int i = 0; i < 8; i++)
          err = fmax(err, fabs(g[i] - s[i]));
        for (int i = 0; i < 64; i++)
          err = fmax(err, fabs(H[i] - V[i]));
        assert(err < 1e-10);
        printf("{\"tensor_vs_generic\":%.10g,\"pilot\":%d,\"coarse\":%d}\n",
               err, pilot, test);
      }
    }
  }
}

/* Exercise the public summary ABI and the input checks in the shared core.
   Allocation counters above track only GLMM-owned allocations. */
#ifndef _OPENMP
#undef calloc
#undef free
#endif
#undef ICE_GLMM_API
#include "../native/iceman_ice.c"

static void shared_checks(void) {
  enum { N = 12 };
  double y[N], x[N * 3] = {0}, c[] = {-1, 1, 0}, z[N * 15], out[8],
         meta[9], curves[N * 3], fitted[N * 3], io[N] = {0}, bg[N],
         omega[N * N], kappa, one[N];
  int start = 0, end = 1, pep = 2, ctl = 1, plex[N] = {0}, id[N], steps;
  for (int i = 0; i < N; i++) {
    id[i] = i / 3;
    x[3 * i + i / 4] = one[i] = 1;
    y[i] = i / 4;
    curves[3 * i] = curves[3 * i + 1] = 0;
    curves[3 * i + 2] = 1;
  }
  double v = .0001;
  assert(!ice_csva_c(1, N, 3, 0, 0, 2, 0, 1, 0, NULL, y, x, c, &v,
                     curves, &pep, &ctl, z, out, meta, fitted));
  assert(fabs(out[0] - 1) < 1e-12);
  for (int i = 0; i < N; i++) {
    y[i] += .1 * sin(i);
    curves[i] = curves[N + i] = curves[2 * N + i] = 1;
  }
  assert(!ice_glmm_c(1, N, 3, 1, 4, 0, 0, 15, 0, 0, id, NULL, y, x, c,
                     one, curves, NULL, out, meta, fitted, &steps));
  assert(isfinite(out[0]) && out[4] == out[5]);
  y[0] = 1025;
  assert(ice_iso_prepare_c(1, 1, N, &start, &end, plex, y, io, NULL, NULL,
                           bg, omega, &kappa) < 0);
  y[0] = 1;
  io[0] = NAN;
  assert(ice_iso_prepare_c(1, 1, N, &start, &end, plex, y, io, NULL, NULL,
                           bg, omega, &kappa) < 0);
  for (int i = 0; i < N; i++) y[i] = NAN;
  assert(ice_csva_c(1, N, 3, 0, 0, 1, 0, 1, 0, NULL, y, x, c, &v,
                    curves, &pep, &ctl, z, out, meta, fitted) == -3);
}

int main(int argc, char **argv) {
  if (argc > 1 && !strcmp(argv[1], "wide"))
    return wide_check();
  if (argc > 1) {
    scale_test(atoi(argv[1]));
    return 0;
  }
  shared_checks();
  guards();
  double g, k;
  assert(fabs(ig_missing(1000, 1, &g, &k) + 1000) < 1e-14 && g == -1);
  assert(isfinite(ig_missing(8, .9, &g, &k)) && k < 0);
  for (int q = 1; q <= 3; q++)
    for (int i = 0; i < 4; i++) {
      example(q, 0, i, 0, 0);
      if (i)
        example(q, 0, i, 0, 1);
      if (i)
        example(q, 0, i, 1, 0);
    }
  example(1, 1, 1, 0, 0);
  example(2, 2, 1, 0, 0);
  invariant(0, 1);
  invariant(0, 2);
  invariant(0, 3);
  invariant(1, 1);
  invariant(2, 1);
  invariant(2, 2);
  invariant(2, 3);
  additional();
#ifndef _OPENMP
  assert(outstanding == 0);
  printf("{\"outstanding_allocations\":%zu}\n", outstanding);
#endif
  return 0;
}
