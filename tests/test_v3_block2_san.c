/* Build standalone with -fsanitize=address,undefined,leak. */
#include "../native/iceman_ice.c"
#include <assert.h>
#include <stdio.h>

static void check_bridge(void) {
  enum { G = 100, B = 3, C = 4 };
  double y[G * B * C], out[G * 12], curves[3 * (B + 1)];
  int arm[B * C] = {0, 0, 1, -3, 0, 1, 1, -1, 0, 0, 1, -1};
  for (size_t i = 0; i < G * B * C; i++)
    y[i] = sin((double)i);
  for (int i = 0; i < C; i++)
    y[i] = NAN;
  assert(!ice_bridge_tmt_c(G, B, C, y, arm, NULL, curves, out));
  assert(out[10 * G] == 1 && out[8 * G] == 6 && out[G] > 0);
  assert(!ice_bridge_tmt_c(G, B, C, y, arm, curves, curves, out));
  assert(ice_bridge_tmt_c(G, B, 19, y, arm, NULL, curves, out));
}

static void check_iso(void) {
  enum { N = 6, K = 2 };
  int plex[N] = {0, 0, 0, 1, 1, 1}, st = 0, en = 2, keep[K] = {1, 1},
      obs[N] = {1, 1, 1, 1, 1, 1}, zero = 0;
  double raw[K * N], aux[2 * K * N], s2[K * N], fac[K * N], prior[K] = {1, 1},
                                                            idf[K] = {5, 5};
  double alpha[K] = {0}, eta[N] = {0}, vd[N], omega[N * N] = {0},
         V[N * N] = {0}, lever[K * N] = {0};
  double rho = 0, df = 5, phi = 0, mode[N];
  for (int j = 0; j < N; j++) {
    omega[j * N + j] = 1;
    mode[j] = .1;
  }
  for (int i = 0; i < K * N; i++) {
    raw[i] = sin(i);
    aux[2 * i] = .2;
    aux[2 * i + 1] = 1;
    s2[i] = .1;
    fac[i] = 1;
  }
  assert(!curved_huber_schur_isopure_split_c(
      0, 1, N, &st, &en, plex, aux, omega, raw, raw, s2, prior, idf, obs, keep,
      &zero, &zero, 3, &rho, &df, alpha, eta, vd, V, &phi, fac, lever));
  double old = V[3];
  assert(!ice_iso_add_c(0, 1, N, &st, &en, plex, keep, lever, omega, mode, NULL,
                        .5, V));
  assert(fabs(V[3] - old -
              .01 * (lever[0] + lever[N]) * (lever[3] + lever[3 + N])) < 1e-12);
  assert(V[3] > old);
}

static void check_multi(void) {
  enum { G = 100, N = 9, P = 2 };
  double x[N * P], v[N], y[G * N], V[G * N * N] = {0}, a[N] = {0}, b[N] = {0};
  double prior[G], phi[G], df[G], U[G * (P + 1)], meta[2], cov[G * 4] = {0};
  double t[G], p[G], w[G], pw[G], stage[G], q[G], budget, norm = 0;
  int obs[G * N];
  for (int j = 0; j < N; j++) {
    v[j] = j / 3 - 1;
    x[2 * j] = 1. / 3;
    x[2 * j + 1] = (j / 3 == 1 ? -2 : 1) / sqrt(18.);
    b[j] = 1;
  }
  for (int g = 0; g < G; g++) {
    prior[g] = .1;
    df[g] = 6;
    phi[g] = 1;
    t[g] = sin(g);
    p[g] = .5;
    for (int j = 0; j < N; j++) {
      obs[g * N + j] = 1;
      y[g * N + j] = sin(g * N + j);
    }
  }
  assert(!ice_om_project_c(0, G, N, P, 1, x, v, y, obs, V, phi, df, prior, a, b,
                           NULL, U, meta));
  assert(meta[0] == 1 && meta[1] == 1 && U[P] == 1 && isfinite(U[0]));
  for (int g = 0; g < G; g++)
    cov[g * 4 + 2] = log1p(U[g * 3] * U[g * 3]);
  assert(!ice_np_multi_c(G, 4, t, df, p, prior, cov, NULL, 0, w, pw, stage, q,
                         &budget, U, P + 1, 1, &norm));
  assert(norm <= 2.5);
}
/* Compare dense and packed W using a nonzero shared direction and
   unequal duplicate counts. There is no Fisher term in this oracle. */
static void check_compact(void) {
  enum { N = 6, K = 2, S = 2 + 3 * K };
  int plex[N] = {0, 0, 0, 1, 1, 1}, keep[K] = {1, 2}, st = 0, en = K;
  double omega[N * N] = {0}, block[N * ICE_PLEX] = {0}, mode[N], lever[N * K];
  double dense[N * N] = {0},
                   packed[2 + (S + ICE_EXTRA) * N] = {0, S + ICE_EXTRA};
  for (int j = 0; j < N; j++) {
    mode[j] = .2 * (j % 3 - 1);
    lever[j] = 1 + j;
    lever[N + j] = .3;
    double *row = packed + 2 + S * N + j * ICE_EXTRA;
    for (int k = 0; k < N; k++)
      if (plex[j] == plex[k]) {
        block[j * ICE_PLEX + k % 3] = omega[j * N + k] = j == k ? 1 : .2;
        if (j != k) {
          *row++ = k + 1;
          row++;
        }
      }
  }
  assert(!ice_iso_add_c(0, 1, N, &st, &en, plex, keep, lever, omega, mode, NULL,
                        .7, dense));
  assert(!ice_iso_add_c(1, 1, N, &st, &en, plex, keep, lever, block, mode, NULL,
                        .7, packed));
  for (int j = 0; j < N; j++)
    for (int k = 0; k < N; k++) {
      double val = factor_entry(packed + 2, N, S, j, k);
      double *row = packed + 2 + S * N + j * ICE_EXTRA;
      for (; row[0]; row += 2)
        if (row[0] == k + 1)
          val += row[1];
      assert(fabs(val - dense[j * N + k]) < 1e-12);
    }
}
int main(void) {
  check_compact();
  check_bridge();
  check_iso();
  check_multi();
  puts("Block 2 native checks passed");
  return 0;
}
