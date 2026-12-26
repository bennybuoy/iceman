/* Standalone native checks for the streaming covariance and marginalisation.
 * Run under ASan + UBSan. Includes the implementation for internal test
 * oracles. */
#include "../native/iceman_ice.c"
#include <assert.h>
#include <stdio.h>

static void check_beta(void) {
  double err = 0;
  for (int pass = 0; pass < 6; pass++) {
    int n = pass % 2 ? 300 : 5000, m = pass % 2 ? 300 : 12;
    double ell[300], g[300], ref[300], H[144], B[8], X[600];
    bb_miss_item_t items[300];
    for (int i = 0; i < m; i++) {
      items[i].run_s = i;
      items[i].gc = .1 * i - 1;
      X[2 * i] = 1;
      X[2 * i + 1] = i % 2;
      ell[i] = pass < 2   ? -12. + .03 * i
               : pass < 4 ? -.001 * i
                          : -200. + .1 * i;
    }
    double a = pass < 4 ? .1 : 3, b = pass < 4 ? .7 : 8;
    int deriv = m == 12;
    double l0 =
        eval_beta_binom_miss_dp_c(m, n, a, b, ell, deriv, deriv, ref, H);
    double l1 = bb_marginal(m, n, a, b, items, ell, deriv, deriv, g, B, 2, X);
    assert(isfinite(l0) && isfinite(l1));
    err = fmax(err, fabs(l0 - l1));
    if (!deriv)
      continue;
    for (int i = 0; i < m; i++)
      err = fmax(err, fabs(g[i] - ref[i]));
    for (int k = 0; k < 2; k++)
      for (int l = 0; l < 2; l++) {
        double sum = 0;
        for (int i = 0; i < m; i++)
          for (int j = 0; j < m; j++)
            sum += X[2 * i + k] * X[2 * j + l] * items[i].gc * items[j].gc *
                   H[i * m + j];
        err = fmax(err, fabs(B[k * 2 + l] - sum));
      }
  }
  printf("beta_max_abs=%.17g\n", err);
  assert(err < 1e-6);
}
static void check_plex(void) {
  enum { N = 144, K = 3, W = 2 + 3 * K, MN = K * N };
  int p[N], obs[N], keep[K] = {1, 1, 1}, zero = 0, end = K;
  double aux[2 * MN], raw[MN], s2[MN], prior[K], df[K], a[2][K] = {{0}};
  double E[2][N], D[2][N], phi[2], rho = .08, dfg = N * 2 - 2;
  double *dense = calloc(N * N, sizeof(double)),
         *packed = calloc(2 + (W + ICE_EXTRA) * N, sizeof(double));
  double *omega = calloc(N * N, sizeof(double)),
         *small = calloc(N * 32, sizeof(double));
  assert(dense && packed && omega && small);
  packed[1] = W + ICE_EXTRA;
  for (int i = 0; i < K; i++) {
    prior[i] = .15;
    df[i] = N - 1;
  }
  for (int r = 0; r < N; r++) {
    p[r] = r % 9;
    obs[r] = r % 17 != 0;
    E[0][r] = E[1][r] = 13 + .1 * sin(r);
    for (int j = 0; j < N; j++)
      if (p[r] == j % 9)
        small[r * 32 + j / 9] = omega[r * N + j] = .003 * (1 + (r == j));
    for (int j = r; j < MN; j += N) {
      raw[j] = E[0][r] + .15 * cos(j * 3.) + .2 * (j / N);
      aux[2 * j] = .18 + .15 * sin(j);
      aux[2 * j + 1] = 1 + .02 * cos(j);
      s2[j] = .1;
    }
  }
  for (int c = 0; c <= 1; c++)
    assert(!curved_huber_schur_isopure_layout_c(
        c, 1, N, &zero, &end, p, aux, c ? small : omega, raw, raw, s2, prior,
        df, obs, keep, &zero, &zero, 3, &rho, &dfg, a[c], E[c], D[c],
        c ? packed : dense, &phi[c]));
  double err = fabs(phi[0] - phi[1]), *v = packed + 2, *rows = v + W * N;
  double lat[N], work[N], x[N], y[N];
  int idx[N], m = 0;
  for (int i = 0; i < N; i++)
    if (obs[i]) {
      lat[i] = .12;
      x[m] = cos(i);
      idx[m++] = i;
      err = fmax(err, fabs(E[0][i] - E[1][i]));
      err = fmax(err, fabs(D[0][i] - D[1][i]));
      for (int j = 0; j < N; j++)
        if (obs[j]) {
          double u = factor_entry(v, N, W, i, j);
          for (int t = 0; t < 32; t++)
            if (rows[i * 64 + 2 * t] == j + 1)
              u += rows[i * 64 + 2 * t + 1];
          err = fmax(err, fabs(dense[i * N + j] - u));
        }
    }
  ice_wb_Dual inv = {0};
  assert(!factor_sigma(1, &inv, v, W, N, m, idx, lat, .8, work));
  ice_wb_apply(&inv, x, y);
  for (int i = 0; i < m; i++) {
    double u = .12 * y[i];
    for (int j = 0; j < m; j++)
      u += .8 * dense[idx[i] * N + idx[j]] * y[j];
    err = fmax(err, fabs(x[i] - u));
  }
  printf("plex_max_abs=%.17g\n", err);
  assert(err < 1e-10);
  free(inv.d);
  free(dense);
  free(packed);
  free(omega);
  free(small);
}
static void check_consensus(void) {
  enum { N = 201, G = 1100 };
  double *Y = malloc((size_t)G * N * sizeof(double)), u[N], v[N], a[2 * G],
         b[G];
  assert(Y);
  for (int i = 0; i < G; i++) {
    for (int j = 0; j < N; j++)
      Y[i * N + j] = cos(.01 * i + j) + sin(.02 * i * j);
    a[i] = b[i] = sin(i) * (i % 7);
  }
  for (int i = 1; i <= G; i += 9) {
    memcpy(a, b, i * sizeof(double));
    double t = consensus_median(a, i);
    assert(t == median_small(a, i));
  }
  memcpy(a, b, sizeof(b));
  consensus_sort(a, G);
  sort_double_buf(b, G);
  for (int i = 0; i < G; i++)
    assert(a[i] == b[i]);
  assert(!consensus_shorth(Y, NULL, NULL, G, N, 1, 50, .35, u));
  for (int i = 0; i < G; i++)
    for (int j = 0; j < N / 2; j++) {
      double tmp = Y[i * N + j];
      Y[i * N + j] = Y[i * N + N - 1 - j];
      Y[i * N + N - 1 - j] = tmp;
    }
  assert(!consensus_shorth(Y, NULL, NULL, G, N, 1, 50, .35, v));
  for (int j = 0; j < N; j++)
    assert(u[j] == v[N - 1 - j]);
  free(Y);
  puts("consensus_reversed=identical");
}
static void check_ritz(void) {
  enum { N = 90, M = 127 };
  double R[M * N], V[N * N], A[N * N] = {0}, u[N], v[N], bulk, bulk_ref;
  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++)
      R[i * N + j] = cos(.007 * i * j) + sin(.055 * j) * sin(.375 * i);
  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++)
      for (int k = 0; k < N; k++)
        A[j * N + k] += R[i * N + j] * R[i * N + k];
  double top = wp_ritz(M, N, R, u, &bulk), ref = wp_eig(N, A, V, v, &bulk_ref);
  double err = fmax(fabs(top - ref), fabs(bulk - bulk_ref));
  printf("ritz_max_abs=%.17g\n", err);
  assert(err < 1e-10);
}

static void check_host(void) {
  enum { N = 500, M = 2 };
  double host[N * M], eta[N], v[N], curve[3];
  int st = 0, en = M, ke;
  for (int i = 0; i < N; i++) {
    host[i] = 12 + .8 * sin(i) + cos(i * .17);
    host[i + N] = 13 + .8 * sin(i) + sin(i * .19);
    if (!(i % 11))
      host[i] = NAN;
  }
  assert(!ice_joint_summary_c(M, 1, N, 0, &st, &en, host, NULL, eta, v, &ke,
                              curve));
  assert(ke == M);
  for (int i = 0; i < N; i++)
    assert(isfinite(eta[i]) && v[i] > 0);
  puts("paired_host=finite");
}

int main(void) {
  setbuf(stdout, NULL);
  check_consensus();
  check_ritz();
  check_host();
  check_beta();
  check_plex();
  return 0;
}
