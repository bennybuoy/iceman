#define main block1_main
#include "test_v2_block1_san.c"
#undef main

static void check_gradient(void) {
  const double X[] = {1, 0, 1, 1, 1, 0, 1, 1}, H[] = {1, NAN, 1.5, NAN},
               S[] = {2, 2.4, NAN, NAN};
  const double v[] = {.1, .2, .15, .23}, curve[] = {-2, 1.2, .93};
  jp_site site = {4, 2, X, H, S, v, v, curve, curve, .4, .2, .6};
  double x[] = {1, .1, .6, .3}, grad[4], tmp[4], err = 0;
  jp_nll(&site, 4, x, grad);
  for (int j = 0; j < 4; j++) {
    double z = x[j], eps = 1e-5;
    x[j] = z + eps;
    double hi = jp_nll(&site, 4, x, tmp);
    x[j] = z - eps;
    double lo = jp_nll(&site, 4, x, tmp);
    x[j] = z;
    double diff = fabs((hi - lo) / (2 * eps) - grad[j]);
    assert(diff < 1e-7);
    err = fmax(err, diff);
  }
  printf("max_gradient_error=%.17g\n", err);
}

static void check_assays(void) {
  enum { G = 100, N = 8, M = 4 * G };
  int st[G], en[G], k[G], ke[G], map[G], keep[M], obs[G * N], plex[N],
      flags[G * 9];
  int zero[G] = {0}, cap[G], stats[4];
  double y[M * N], io[M * N], s2[M * N], aux[2 * M * N], meta[3 * M],
      psi[M * N], bg[M * N];
  double omega[N * N], kappa, alpha[M], eta[G * N], vd[G * N],
      V[G * N * N] = {0};
  double df[G], rho[G] = {0}, phi[G], prior[M], idf[M], a[G], b[G], pi[G];
  double X[N * 2], c[] = {0, 1}, curve[3], res[G * 5], cov[G * 7], diag[10 + N];
  double t[G], p[G], w[G], pw[G], q1[G], q[G], gamma, hc[16], post[3];
  unsigned seed = 521;
  for (int j = 0; j < N; j++) {
    plex[j] = j / 4;
    X[2 * j] = 1;
    X[2 * j + 1] = j % 2;
  }
  for (int g = 0; g < G; g++) {
    st[g] = 4 * g;
    en[g] = 4 * g + 4;
    map[g] = g;
    k[g] = 4;
    df[g] = 6;
    a[g] = -14;
    b[g] = 1;
    pi[g] = .98;
    cap[g] = g % 2;
    t[g] = g % 3 ? sin(g) : 9;
    p[g] = g % 3 ? .6 : .0001;
    for (int j = 0; j < N; j++) {
      int l = g * N + j;
      obs[l] = j != N - 1 || g % 3;
      eta[l] = 14 + sin(g + j);
      vd[l] = .04;
    }
    for (int i = st[g]; i < en[g]; i++) {
      keep[i] = 1;
      alpha[i] = .1 * ((i % 4) - 1.5);
      prior[i] = .04;
      idf[i] = 4;
      meta[i] = i * .1;
      meta[M + i] = uniform(&seed);
      meta[2 * M + i] = 2 + i % 2;
      for (int j = 0; j < N; j++) {
        int u = i * N + j;
        s2[u] = .04;
        io[u] = (i % 4) * .2;
        y[u] = obs[g * N + j] && (i % 7 || j)
                   ? eta[g * N + j] + alpha[i] + .25 * uniform(&seed) +
                         .1 * j * (i % 4)
                   : NAN;
      }
    }
  }
  assert(!ice_wposs_c(M, G, N, 2, st, en, y, meta, psi, diag));
  assert(diag[4] && diag[5] > 1);
  assert(!ice_shock_lrt_c(G, N, 2, X, diag, k, cap, t, df, p));
  assert(!ice_iso_prepare_c(M, G, N, st, en, plex, y, io, meta, NULL, bg, omega,
                            &kappa));
  for (int i = 0; i < M * N; i++) {
    aux[2 * i] = io[i];
    aux[2 * i + 1] = bg[i];
  }
  assert(!curved_huber_schur_isopure_v2_c(G, N, st, en, plex, aux, omega, y, y,
                                          s2, prior, idf, obs, keep, zero, zero,
                                          .1, rho, df, alpha, eta, vd, V, phi));
  assert(!ice_polish_c(M, G, N, st, en, y, s2, obs, vd, keep, k, zero, zero,
                       rho, a, b, pi, alpha, eta));
  assert(!ice_iso_polish_c(M, G, N, st, en, y, s2, obs, vd, keep, k, zero, zero,
                           rho, a, b, pi, alpha, eta));
  for (int j = 0; j < 16; j++)
    hc[j] = 1;
  hc[0] = 6;
  hc[3] = 3;
  hc[4] = 5;
  assert(!ice_hc_c(1, 1, .3, .7, .01, hc, post) && isfinite(post[0]));
  assert(!ice_joint_summary_c(M, G, N, 1, st, en, y, NULL, eta, vd, ke, curve));
  assert(!ice_joint_c(G, G, N, 2, 1, 0, X, c, eta, vd, ke, k, eta, vd, ke, map,
                      curve, curve, res, cov, flags, diag));
  assert(!dcov_bh_v8_c(t, df, p, cov, k, cap, NULL, G, 7, .05, .35, 2.4, 25, 35,
                       42, 0, 0, 0, w, pw, q1, q, stats, stats + 1, stats + 2,
                       &gamma, stats + 3));
  for (int i = 0; i < G; i++)
    assert(!cap[i] || pw[i] >= p[i]);
  for (int i = 0; i < G * N; i++)
    bg[i] = i % 2 ? NAN : eta[i];
  double compact[G * (N / 2)], work[3 * G], full[3], reduced[3];
  for (int i = 0; i < G * N / 2; i++)
    compact[i] = bg[2 * i];
  jp_dpc(4, N, bg, full, work);
  assert(full[0] == -50 && full[1] == 1 && full[2] == 0);
  jp_dpc(G, N, bg, full, work);
  jp_dpc(G, N / 2, compact, reduced, work);
  for (int j = 0; j < 3; j++)
    assert(full[j] == reduced[j]);
  for (int site = 0; site < 2; site++) {
    assert(!ice_joint_c(G, G, N, 2, 1, 0, X, c, site ? bg : eta, vd, ke, k,
                        site ? eta : bg, vd, ke, map, curve, curve, res, cov,
                        flags, diag));
    for (int i = 0; i < G; i++)
      assert(flags[9 * i + 8] == -1 && isnan(res[5 * i + 4]));
  }
}
int main(int argc, char **argv) {
  (void)argc;
  assert(!block1_main(1, argv));
  check_gradient();
  check_assays();
  puts("OK censored alpha, EB-HC2, IsoPure, WPOSS, joint PTM, GRW cap");
  return 0;
}
