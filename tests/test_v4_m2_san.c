/* Extend the common native inference harness with the Turbo kernel cases. */
#define main inference_checks
#include "test_v2_block1_san.c"
#undef main
static void check_arm(int n, int robust, int layout) {
  int st = 0, en = 3, keep[3] = {1, 1, 1}, obs[180], status;
  double y[540], var[540], alpha[3] = {0, .1, -.1}, tau = .1;
  double eta[180], diag[180], a[180], b[180], pi[180], one[180], grp[180],
      vc[180];
  double s = .15, df = n - 2;
  for (int j = 0; j < n; j++) {
    one[j] = 1;
    grp[j] = j % 2;
    vc[j] = grp[j] - .5;
    eta[j] = 18 + .25 * grp[j] + .3 * sin(j);
    a[j] = -13;
    b[j] = .82;
    pi[j] = .02;
    obs[j] = j % 8 != 0;
    diag[j] = .01 + .04 * (j % 4);
    for (int u = 0; u < 3; u++) {
      y[u * n + j] = obs[j] && (u == 0 || (u == 1 ? j % 4 == 1 : j == 3))
                         ? eta[j] + alpha[u]
                         : NAN;
      var[u * n + j] = .05;
    }
    if (!obs[j])
      eta[j] = NAN;
  }
  assert(!ortho_disp(1, n, grp, obs, eta, a, b, &s));
  double z[] = {-sqrt(3.), 0, sqrt(3.)},
         w[] = {log(1. / 6), log(2. / 3), log(1. / 6)};
  double delta, se, lrt;
  double factors[2 + 5 * 180] = {0, 5};
  assert(!ice_ortho_lrt(layout, y, NULL, alpha, NULL, var, keep, &st, &en, 3,
                        eta, diag, factors, 0, 1, 0, NULL, obs, &tau, 1, a, b,
                        pi, NULL, NULL, one, 1, vc, 6, NULL, NULL, 0, 1, z, w,
                        3, 1, n, &delta, &se, &lrt, &status,
                        robust ? &df : NULL));
  printf("n=%d robust=%d status=%d estimate=%.7g se=%.7g lrt=%.7g\n", n, robust,
         status, delta, se, lrt);
  fflush(stdout);
  assert(!status && isfinite(delta) && se > 0 && isfinite(lrt));
}
static void check_norm(void) {
  enum { N = 160, G = 28 };
  double x[N * 2], t[N * 2], y[N * G], a[N], b[N];
  int k[G];
  for (int j = 0; j < N; j++) {
    x[2 * j] = 1;
    x[2 * j + 1] = j % 2;
    t[2 * j] = 2 + j % 2;
    t[2 * j + 1] = 1 + 3 * (j % 2);
    a[j] = b[j] = sin(j) * .05 + .1 * (j % 2);
    for (int g = 0; g < G; g++) {
      k[g] = 2;
      y[g * N + j] = g + .2 * cos(g + j) + .3 * (j % 2);
      if ((g + j) % 10 == 1)
        y[g * N + j] = NAN;
    }
  }
  assert(!ice_ortho_norm(G, N, 2, y, k, x, a));
  assert(!ice_ortho_norm(G, N, 2, y, k, t, b));
  for (int j = 0; j < N; j++)
    assert(fabs(a[j] - b[j]) < 1e-10);

  /* With only singletons, all profiles must enter the same modal fit. */
  for (int g = 0; g < G; g++)
    k[g] = 1;
  for (int j = 0; j < N; j++)
    b[j] = sin(j) * .05 + .1 * (j % 2);
  assert(!ice_ortho_norm(G, N, 2, y, k, x, b));
  assert(!memcmp(a, b, sizeof a));

  /* One multi-precursor row restores the filter, leaving too few to fit. */
  k[0] = 2;
  memset(b, 0, sizeof b);
  assert(!ice_ortho_norm(G, N, 2, y, k, x, b));
  for (int j = 0; j < N; j++)
    assert(b[j] == 0);
}
static void check_bins(void) {
  enum { G = 501 };
  double t[G], df[G], p[G], se[G], c[G], w[G], pw[G], stage[G], q[G], budget;
  for (int g = 0; g < G; g++) {
    t[g] = 1.5 * sin(g);
    df[g] = 48;
    p[g] = .5;
    se[g] = .2;
    c[g] = (g % 3) * .4;
  }
  double scales[5];
  assert(!ortho_sparse(G, 100, c, t, se, p, scales));
  assert(!ice_ortho_np(G, 1, t, df, p, se, c, NULL, 1, w, pw, stage, q, &budget,
                       NULL, 0, 0, NULL, 100, c));
  for (int g = 0; g < G; g++)
    assert(q[g] >= 0 && q[g] <= 1);
}
static void check_score(void) {
  double influence[2] = {0}, hat[2] = {0}, work[2], inv[] = {1, 0, 0, .5};
  ortho_info o = {2, influence, hat, work, inv};
  const double row[] = {1, 1}, curvature[] = {.25, .5};
  ortho_meat(&o, 0, row, curvature, 4);
  assert(influence[0] == 2 && hat[0] == .5);
  /* Sandwich = 4/(1-.5) = 8. At 75 df the excess gets half weight. */
  assert(ortho_variance(&o, 2, 75, 2) == 5);
  assert(ortho_variance(&o, 2, 75, 9) == 9);
  assert(ortho_variance(&o, 2, 25, 2) == 2);
}
int main(int argc, char **argv) {
  check_score();
  check_norm();
  check_bins();
  check_arm(16, 0, 0);
  check_arm(64, 1, 0);
  check_arm(160, 0, 0);
  check_arm(160, 1, 0);
  check_arm(160, 1, -3);
  enum { N = 300, K = 5, R = 4096 };
  double y[N * K], base[N * K], inv[N * K], w[N * K],
      alpha[K] = {0}, eta[N] = {0}, a[K], d[N], next[N];
  for (int i = 0; i < N * K; i++) {
    y[i] = sin(i) + .1 * (i / N);
    inv[i] = 1;
    w[i] = base[i] = (i % 7 != 0);
  }
  assert(huber_edges(K, N, y, base, inv, 1.345, w, alpha, eta, d, next, a));
  for (int i = 0; i < N; i++)
    assert(isfinite(eta[i]));
  xr_pair_t pairs[R], check[R];
  for (int i = 0; i < R; i++)
    pairs[i] = (xr_pair_t){i % 4 ? sin(i % 241) : i % 8 ? 0. : -0., i % 2, i};
  memcpy(check, pairs, sizeof pairs);
  sort_run_events(pairs, R);
  qsort(check, R, sizeof(*check), cmp_xr_pair);
  for (int i = 0; i < R; i++)
    assert(check[i].idx == pairs[i].idx);
  return inference_checks(argc, argv);
}
