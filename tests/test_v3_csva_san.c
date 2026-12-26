#include "../native/iceman_ice.c"
#include <assert.h>
#include <stdio.h>
static void check_score(void) {
  ice_cs_table tab;
  ice_cs_grid *grid = malloc(sizeof *grid);
  assert(grid);
  ice_cs_init_grid(grid, 1);
  double worst = 0, err = 0;
  ICE_V3_FOR(a, 3) {
    double v = .6, sd = sqrt(v);
    ice_cs_dpc d = {.03, a == 0 ? 1.4 : a == 1 ? .7 : 3.2, a == 0 ? .97 : 1};
    ice_cs_tabulate(&tab, d.b * sd, d.pi);
    if (a) {
      tab.grid = grid;
      tab.b = -1;
    }
    ICE_V3_FOR(i, 61) {
      double m = .1 * ((double)i - 30), u;
      double w = ice_cs_score(NAN, m, v, d, &tab, &u, 0);
      double q = 0, mean = 0, var = 0;
      for (int j = -9000; j <= 9000; j++) {
        double t = j * .001, h = exp(-t * t / 2) * .00039894228040143268;
        double p = d.pi / (1 + exp(-d.a - d.b * (m + t * sd)));
        q += h * (1 - p);
        mean += h * p * t / sd;
        var += h * p * t * t / v;
      }
      mean = (mean + q * u) / sqrt(w);
      var = (var + q * u * u) / w - mean * mean;
      worst = fmax(worst, fabs(mean));
      err = fmax(err, fabs(1 - var));
    }
  }
  printf("score max_abs_mean=%.12g max_abs_var_error=%.12g\n", worst, err);
  assert(worst < 1e-4 && err < 1e-2);
  free(grid);
}
static void check_cov(void) {
  enum { N = 12 };
  double q[N], z[N * ICE_CS_K] = {0}, y[N], v[N], b[2] = {.12, .21};
  ice_cs_dpc d[N];
  ice_cs_row r = {0};
  double A = 0, B = 0, D = 0;
  ICE_V3_FOR(i, N) {
    q[i] = 1 / sqrt(N);
    z[i * ICE_CS_K] = i % 2 ? 1 : -1;
    v[i] = .6;
    d[i] = (ice_cs_dpc){i % 2 ? 1 : -2, 1, .97};
    y[i] = i % 3 ? .3 : NAN;
    double u, w = ice_cs_score(y[i], q[i] * b[0] + z[i * ICE_CS_K] * b[1], v[i],
                               d[i], NULL, &u, 0);
    A += w / N;
    B += w * q[i] * z[i * ICE_CS_K];
    D += w;
  }
  ice_cs_input in = {1, N, 1, 1, y, q, b, v, d, NULL, NULL, N, NULL, 0};
  assert(ice_cs_step(&in, 0, q, z, 1, b, NULL, &r, 100, .4, NULL, NULL));
  double det = A * D - B * B;
  assert(fabs(r.se * r.se - .16 * D / det) < 1e-12 &&
         fabs(r.cross[0] + .4 * B / det) < 1e-12);
  assert(fabs(B) > 1 && fabs(r.cov[0] - A / det) < 1e-12);
  double old = r.cross[0], ratio = r.cov[0] / r.cross[0];
  r.phi = 4;
  ice_cs_moderate(&r, 1, 1);
  assert(fabs(old - r.cross[0]) > 1e-4 &&
         fabs(r.cov[0] / r.cross[0] - ratio) < 1e-12);
}
static void check_cs(size_t n) {
  size_t G = 240;
  double y[G * n], var[G * n], x[n * 2], x2[n * 2], z[n * ICE_CS_K],
      z2[n * ICE_CS_K], c[] = {0, 1}, c2[] = {1, 3};
  size_t count[G];
  unsigned char ctl[G];
  ice_cs_dpc d[n];
  ice_cs_row *rows = calloc(G, sizeof *rows), *base = calloc(G, sizeof *base);
  assert(rows && base);
  ICE_V3_FOR(i, n) {
    x[2 * i] = 1;
    x[2 * i + 1] = i % 2;
    x2[2 * i] = 2 + i % 2;
    x2[2 * i + 1] = 1 + 3 * (i % 2);
    d[i] = (ice_cs_dpc){2, .7, .98};
  }
  ICE_V3_FOR(g, G) {
    count[g] = 2;
    ctl[g] = g < 100;
    ICE_V3_FOR(i, n) {
      y[g * n + i] = sin(.23 * g) * cos(.71 * i) + .15 * sin((g + 1) * (i + 3));
      if (ice_cs_mix(g * n + i) % 11 == 0)
        y[g * n + i] = NAN;
      var[g * n + i] = .3;
    }
  }
  ice_cs_input in = {G, n, 2, 3, y, x, c, var, d, count, ctl, n, NULL, 0};
  ice_cs_meta M;
  z[0] = 42;
  in.N = 6;
  assert(ice_cs_fit(&in, z, rows, NULL, &M) == 0 && z[0] == 42);
  in.N = n;
  in.G = 49;
  assert(ice_cs_fit(&in, z, rows, NULL, &M) == 0 && z[0] == 42);
  in.G = G;
  int k = ice_cs_fit(&in, z, rows, base, &M);
  assert(k > 0);
  ICE_V3_FOR(j, M.k) {
    double a = 0, b = 0;
    ICE_V3_FOR(i, n) {
      a += z[i * ICE_CS_K + j];
      b += z[i * ICE_CS_K + j] * (i % 2);
    }
    assert(fabs(a) + fabs(b) < 1e-10);
    ICE_V3_FOR(l, M.k) {
      double t = 0;
      ICE_V3_FOR(i, n) t += z[i * ICE_CS_K + j] * z[i * ICE_CS_K + l];
      assert(fabs(t - (l == j ? n - 2 : 0)) < 1e-8);
    }
  }
  double out[2 * G];
  ICE_V3_FOR(mode, 3) {
    assert(!ice_cs_adjust(&in, rows, &M, (ice_cs_mode)mode, .1, out));
    if (mode == ice_cs_auto && M.omega > 0)
      assert(M.modal >= .55 && M.T2 > 6.634);
    ICE_V3_FOR(g, G) {
      assert(isfinite(out[2 * g]) && out[2 * g + 1] >= 0);
      assert(rows[g].edf <= k && rows[g].nu >= 0);
    }
  }
  in.x = x2;
  in.contrast = c2;
  assert(ice_cs_fit(&in, z2, base, NULL, &M) == k);
  double err = 0;
  ICE_V3_FOR(g, G) err = fmax(err, fabs(rows[g].delta - base[g].delta));
  printf("QR n=%zu k=%d max contrast error %.12g\n", n, k, err);
  assert(err < 1e-8);
  free(rows);
  free(base);
}
static void check_zero(void) {
  enum { G = 64, N = 8 };
  double y[G * N], var[G * N], x[2 * N], z[N * ICE_CS_K], c[] = {0, 1};
  ice_cs_dpc d[N];
  size_t pep[G];
  ice_cs_meta m;
  ICE_V3_FOR(i, N) {
    x[2 * i] = 1;
    x[2 * i + 1] = i % 2;
    d[i] = (ice_cs_dpc){0, 0, 1};
  }
  ICE_V3_FOR(g, G) {
    pep[g] = 2;
    ICE_V3_FOR(i, N) {
      y[g * N + i] = .5 * (g % N == i);
      var[g * N + i] = 1;
    }
  }
  ice_cs_input in = {G, N, 2, 1, y, x, c, var, d, pep, NULL, N, NULL, 0};
  z[0] = 42;
  assert(ice_cs_fit(&in, z, NULL, NULL, &m) == 0 && z[0] == 42 &&
         m.screen == G && m.eig[0] > 0);
}
static void check_api(void) {
  enum { G = 120, N = 40 };
  double y[G * N], x[2 * N], c[] = {0, 1}, z[N * ICE_CS_K], out[8 * G], meta[9],
                             dpc[3 * N];
  int pep[G], ctl[G];
  ICE_V3_FOR(i, N) {
    x[2 * i] = 1;
    x[2 * i + 1] = i % 2;
  }
  ICE_V3_FOR(g, G) {
    pep[g] = 2;
    ctl[g] = g < 50;
    ICE_V3_FOR(i, N)
    y[g * N + i] = sin((double)g) * cos(.4 * i) + .1 * sin(g * i);
  }
  ICE_V3_FOR(mode, 3) {
    assert(!ice_csva_c(G, N, 2, 10, 20, (int)mode, 0, 1, 0, NULL, y, x, c, NULL,
                       NULL, pep, ctl, z, out, meta, dpc));
    assert(meta[0] > 0 && meta[4] == 0);
    assert(!ice_csva_c(G, N, 2, 10, 39, (int)mode, 0, 1, 0, NULL, y, x, c, NULL,
                       NULL, pep, ctl, z, out, meta, dpc));
    assert(meta[0] == 0 && meta[4] == 1 && isfinite(out[0]));
  }
}
int main(void) {
  check_api();
  check_score();
  check_cov();
  check_zero();
  check_cs(12);
  check_cs(80);
  puts("checks passed");
  return 0;
}
