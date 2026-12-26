#include "../native/iceman_unified_v4.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
  enum { G = 96, N = 48, K = 2, P = 2, D = K + P };
  double y[G * N], x[N * P], var[G], c[P] = {0, 1}, z[N * ICE_CS_K], out[G * 2];
  size_t pep[G];
  unsigned char mask[G];
  ice_cs_dpc curves[N];
  ice_cs_meta meta;
  ice_cs_row *rows = calloc(G, sizeof *rows);
  assert(rows);
  for (int i = 0; i < N; i++) {
    x[i * P] = 1;
    x[i * P + 1] = i % 2;
    curves[i] = (ice_cs_dpc){40, 0, 1};
  }
  for (int g = 0; g < G; g++) {
    mask[g] = g < 64;
    pep[g] = 2;
    var[g] = .01;
    for (int i = 0; i < N; i++)
      y[g * N + i] = cos(.23 * g) * (sin(.91 * i) + .7 * (i % 2)) +
                     .1 * sin((g + 1) * (i + 7));
  }
  ice_cs_input in = {G, N, P, K, y, x, c, var, curves, pep, mask, 1, NULL, 0};
  assert(ice_cs_fit_options(&in, z, rows, NULL, &meta, NULL, 1, NULL,
                            ice_cs_anchor_factors) == 1);
  assert(!ice_cs_adjust(&in, rows, &meta, ice_cs_anchor_factors, 0, out));
  assert(meta.va[0] > 0 && meta.absorption_risk && meta.core == 64);
  double f[N];
  for (int i = 0; i < N; i++)
    f[i] = z[i * ICE_CS_K] / sqrt(N);
  c1_alignment m[2] = {{.omega = 1}};
  m[0].alpha[0] = meta.alpha[0];
  ice_cs_meta risk;
  assert(!c1_absorption(N, P, 1, x, c, f, m, &risk));
  assert(fabs(risk.max_r2_x - meta.max_r2_x) < 1e-12);
  assert(ice_cs_fit_options(&in, z, rows, NULL, &meta, NULL, 1, NULL,
                            ice_cs_pa_eb) > 0);
  assert(!ice_cs_adjust(&in, rows, &meta, ice_cs_pa_eb, 0, out));
  double b[G * D], S[G * D * D] = {0}, L[4] = {1, 0, 0, 1}, va[16], t[G * P],
                             V[G * 4], test[G * 4];
  for (int g = 0; g < G; g++) {
    for (int j = 0; j < D; j++) {
      b[g * D + j] = sin(.17 * (g + 1) * (j + 1));
      S[g * D * D + j * D + j] = .01;
    }
  }
  assert(!c1_debias_masked(G, P, K, P, L, b, S, NULL, 20, 1, m, va, t, V, test,
                           mask));
  assert(test[1] == 1 && isfinite(test[4 * 80 + 1]) && va[0] > 0);
  /* Screen repeated visits on controls and refit every target. */
  int plate[N], offsets[N / 2 + 1], status[G], used;
  double intercept[N], factors[N * K], diag[K + 5], re[G * 5];
  c1_curve curve[G];
  for (int i = 0; i < N; i++) {
    plate[i] = (i / 2) % 6;
    intercept[i] = 1;
  }
  for (int j = 0; j <= N / 2; j++)
    offsets[j] = 2 * j;
  for (int g = 0; g < G; g++)
    curve[g] = (c1_curve){-6, .2};
  c1_design design = {N, N / 2, 6, 1, P, offsets, plate, intercept, x};
  assert(c1_unified_masked(design, G, y, curve, NULL, K, 3, 3, &used, factors,
                           diag, b, S, re, status, mask) >= 0);
  assert(diag[K + 3] == 64 && used >= 1);
  assert(!c1_debias_masked(G, P, used, 1, c, b, S, status, 5, 1, m, va, t, V,
                           test, mask));
  assert(!c1_absorption(N, P, used, x, c, factors, m, &risk));
  memset(mask, 0, sizeof mask);
  assert(c1_debias_masked(G, P, K, P, L, b, S, NULL, 20, 1, m, va, t, V, test,
                          mask) == -3);
  assert(ice_cs_fit_options(&in, z, rows, NULL, &meta, NULL, 1, NULL,
                            ice_cs_anchor_factors) == -3);
  free(rows);
  puts("2C anchored, PA, risk, joint and empty mask passed");
  return 0;
}
