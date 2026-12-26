#include "../native/iceman_ice.c"
#include <assert.h>
#include <stdio.h>
#include <time.h>

static double uniform(unsigned *s) {
  *s = 1664525u * (*s) + 1013904223u;
  return (double)(*s & 0xffffffffu) / 4294967296.;
}
static double check_gls(int n, int p, int G) {
  int k = 6;
  double *mem = calloc((size_t)n * (k + p + 3), sizeof(double));
  int *grp = calloc(2u * n, sizeof(int));
  assert(mem && grp);
  int *id = grp + n;
  double *X = mem + (size_t)n * k, *y = X + (size_t)n * p, *lat = y + n,
         *b = lat + n;
  unsigned seed = 179;
  for (int i = 0; i < n; i++) {
    X[i] = 1;
    X[i + n] = grp[i] = i % 2;
    lat[i] = .25;
    id[i] = i / 3;
  }
  for (int j = 2; j < p; j++)
    for (int i = 0; i < n; i++)
      X[(size_t)n * j + i] = uniform(&seed);
  ice_wb_input a = {.n = n,
                    .k = k,
                    .p = p,
                    .scale = 1,
                    .w = mem,
                    .lat = lat,
                    .X = X,
                    .y = y,
                    .group = grp};
  if (G == 1) {
    a.id = id;
    a.tau = .3;
  }
  double checksum = 0, se, stats[4];
  for (int g = 0; g < G; g++) {
    for (int i = 0; i < n * k; i++) {
      double z = uniform(&seed);
      mem[i] = i >= n && z < .2 ? 0 : 1 + 4 * z;
    }
    for (int i = 0; i < n; i++)
      y[i] = uniform(&seed);
    assert(!ice_woodbury_gls_c(&a, b, &se, stats));
    checksum += b[p - 1] + se;
    for (int j = 0; j < 4; j++)
      checksum += stats[j];
    assert(isfinite(checksum));
  }
  if (G == 1) {
    mem[0] = -1;
    assert(ice_woodbury_gls_c(&a, b, &se, stats));
    mem[0] = 1;
    memcpy(X + n, X, n * sizeof(double));
    assert(ice_woodbury_gls_c(&a, b, &se, stats));
    a.p = n + 1;
    assert(ice_woodbury_gls_c(&a, b, &se, stats));
  }
  free(mem);
  free(grp);
  return checksum;
}
static void check_lmm(int n, int mixed) {
  int *id = calloc(n, sizeof *id);
  double *x = calloc(4u * n, sizeof *x), *y;
  assert(x && id);
  y = x + 3 * n;
  double pr[2] = {-1, -1};
  unsigned seed = 190;
  for (int i = 0; i < n; i++) {
    id[i] = i / 3;
    x[i * 3] = 1;
    x[i * 3 + 1] = (i / 3) % 2 - .5;
    x[i * 3 + 2] = (i % 3 - 1) * .5;
    y[i] = .6 + .45 * sin(id[i]) + 1.2 * (uniform(&seed) - .5) +
           mixed * (.7 * x[i * 3 + 1] + .4 * x[i * 3 + 2]);
    if (y[i] <= 0 || (n > 6 && id[i] == 1))
      y[i] = NAN;
  }
  if (n == 6)
    for (int i = 0; i < n; i++)
      y[i] = 1 + uniform(&seed) + mixed * x[3 * i + 1];
  /* Split a subject to exercise singleton and irregular cluster sizes. */
  if (n > 6)
    id[n - 1] = -7;
  ice_lmm_result res;
  for (int r = 0; r <= 1; r++) {
    int rc = ice_lmm_fit_c(n, id, x, y, r, pr, 4, NULL, 0, 1, &res);
    assert(!rc && res.contrast[0][2] > 0 && res.contrast[1][2] > 0);
  }
  if (n > 6) {
    for (int i = 0; i < n; i++)
      id[i] = i;
    assert(!ice_lmm_fit_c(n, id, x, y, 1, pr, 4, NULL, 64, 1, &res));
  }
  for (int i = 0; i < n; i++)
    y[i] = NAN;
  assert(ice_lmm_fit_c(n, id, x, y, 1, pr, 4, NULL, 0, 1, &res) == -3);
  y[0] = INFINITY;
  assert(ice_lmm_fit_c(n, id, x, y, 1, pr, 4, NULL, 0, 1, &res) == -1);
  free(x);
  free(id);
}
static void check_inference(void) {
  enum { G = 120, N = 10 };
  double t[G], df[G], p[G], se[G], cov[G], w[G], pw[G], stage[G], q[G], b;
  double x[N * 3], eta[G * N], phi[N];
  int obs[G * N], k[G];
  for (int j = 0; j < N; j++) {
    x[3*j] = 1;
    x[3*j+1] = j % 2;
    x[3*j+2] = j / 4;
  }
  for (int i = 0; i < G; i++) {
    k[i] = 3;
    t[i] = i % 3 ? sin(i) : 9;
    df[i] = 8;
    p[i] = i % 3 ? .6 : .0001;
    se[i] = .1 + .01*(i % 4);
    cov[i] = cos(i);
    for (int j = 0; j < N; j++) {
      eta[i*N+j] = sin(i*j+1) + cos(i+j);
      obs[i*N+j] = 1;
    }
  }
  assert(!ice_phi_c(G,N,3,x,eta,obs,k,phi));
  assert(!ice_np_c(G,1,t,df,p,se,cov,NULL,0,w,pw,stage,q,&b));
  assert(b >= 1 && b <= 1.35);
  for (int i = 0; i < G; i++) assert(q[i] >= 0 && q[i] <= 1);
  assert(!ice_np_c(G,1,t,df,p,se,cov,NULL,1,w,pw,stage,q,&b));
  assert(b == 1);
}
int main(int argc, char **argv) {
  if (argc == 2 && !strcmp(argv[1], "bench")) {
    clock_t t = clock();
    double checksum = check_gls(2000, 2, 15000);
    printf("{\"G\":15000,\"N\":2000,\"P\":2,\"K\":6,\"cpu_seconds\":%.9g,"
           "\"checksum\":%.17g}\n",
           (double)(clock() - t) / CLOCKS_PER_SEC, checksum);
    return 0;
  }
  check_inference();
  int ns[] = {6, 90, 500, 2000}, ps[] = {2, 17, 61};
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 3; j++)
      if (ps[j] <= ns[i])
        check_gls(ns[i], ps[j], 1);
    for (int mix = 0; mix < 2; mix++)
      check_lmm(ns[i], mix);
  }
  puts("OK NP, phi, GLS and LMM, including singular design and censoring cases");
  return 0;
}
