/* Link with native/iceman_v4.c and native/iceman_ice.c. */
#include "iceman_v4.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

#include "iceman_unified_v4.h"
#include "iceman_aft_v4.h"

/* Exercise the solver below the 40-event cohort gate as well as the
   guarded endpoint. Keep the sparse-row rule independent of the solver. */
static void separation(void) {
  af_row row[75];
  double x[150], y[75], X[75], T[75], E[75];
  for (int fam = AF_LOGNORMAL; fam <= AF_WEIBULL; fam++)
    for (int d = 15; d <= 45; d++)
      for (int sign = -1; sign <= 1; sign += 2) {
        int n = d + 30;
        for (int i = 0; i < n; i++) {
          double t = i < d ? .25 * sin(i * 1.7) : 2 + .2 * cos(i);
          row[i] = (af_row){.i = i, .e = i < d, .t = t};
          T[i] = exp(t);
          E[i] = i < d;
          X[i] = x[2 * i] = x[2 * i + 1] = 1;
          y[i] = i < d ? -sign : sign;
        }
        af_data a = {.n = n, .p = 1, .family = fam, .x = x, .row = row, .y = y};
        double b[3] = {0}, v[2], rhs[] = {0, 1};
        af_eval l;
        assert(af_start(&a, b, 1) && af_newton(&a, b, AF_TIME, &l));
        assert(af_solve(2, l.h, rhs, v, 0));
        a.centre = b[1];
        a.anchor = 10. / (d * v[1]);
        af_result z = {0};
        af_info info;
        assert(!af_direct(&a, AF_COMPLETE, b, &z, NULL));
        assert(z.information > 0 && isfinite(z.beta) && z.beta * sign > 0);
        assert(z.p_raw < 1e-6);
        int rc = ice_aft_v4(1, n, 1, fam, y, T, E, X, NULL, &z, &info);
        if (d < 40)
          assert(rc == AF_EVENTS);
        else
          assert(!rc && !z.status && z.p < 1e-6 && z.beta * sign > 0);
      }
  puts("separation and cohort guards passed");
}

static void alignment_guard(void) {
  ice_cs_row rows[12] = {0};
  c1_alignment m;
  double influence[12];
  for (int i = 0; i < 12; i++) {
    rows[i].delta = i < 7 ? -3 : 9;
    rows[i].gamma[0] = rows[i].se = 1;
    rows[i].cov[0] = .6;
  }
  assert(!c1_irls(12, 1, rows, 1, &m, influence));
  assert(m.converged && m.fallback && m.step < 1e-12);
  assert(fabs(m.alpha[0] - (-3 + 5 * 1.345 / 7)) < 1e-11);
  /* A full EIV step increases the residual here. Halving recovers
     a corrected fixed point without changing the estimating equation. */
  for (int i = 0; i < 12; i++) {
    rows[i].delta = i < 7 ? -3 : 8;
    rows[i].cov[0] = .96;
  }
  assert(!c1_irls(12, 1, rows, 1, &m, influence));
  assert(m.converged && !m.fallback && m.step < 1e-12);
  for (int i = 0; i < 12; i++) {
    rows[i].delta = i < 2 ? -3 : 15;
    rows[i].cov[0] = .01;
  }
  assert(!c1_irls(12, 1, rows, 1, &m, influence));
  assert(m.converged && m.fallback && m.step < 1e-12);
  assert(fabs(m.alpha[0] - 14.731) < 1e-11);
  puts("alignment damping and fallback passed");
}

int main(void) {
  separation();
  alignment_guard();
  enum { G = 24, N = 100, J = 25 };
  int dims[] = {G, N, 2, J, 5, 2, 1, 2};
  int off[J + 1], plate[N], status[G], k, family;
  double y[G*N], x[2*N], z[2*N], L[] = {0,1}, curves[2*G], c[3*N];
  double beta[G], se[G], stats[3*G], re[5*G], alignment[3], df;
  double t[N], e[N], out[10*G];
  for (int i = 0; i <= J; ++i)
    off[i] = 4*i;
  for (int i = 0; i < N; ++i) {
    plate[i] = i % 5;
    x[2*i] = z[2*i] = 1;
    x[2*i+1] = (i/4) % 2;
    z[2*i+1] = (i%4 - 1.5)/1.5;
    c[3*i] = .5;
    c[3*i+1] = c[3*i+2] = 1;
    e[i] = i % 5 != 0;
    for (int g = 0; g < G; ++g) {
      curves[2*g] = -.5;
      curves[2*g+1] = .5;
      double v = sin(1.32*i + .71*g) + cos(.091*(i+1)*(g+2));
      if (!g)
        t[i] = exp(.6*v + .65*sin(i*2.1));
      y[g*N+i] = v + .5*cos(2.7*i + g) < -.5 ? NAN : v;
    }
  }
  assert(!ice_unified_v4_c(dims,y,x,off,plate,z,L,curves,beta,se,stats,re,
                           alignment,status,&k,&df));
  assert(k > 0 && df == 4 && status[0] >= 0 && se[0] > 0);
  printf("unified k=%d df=%g p=%g\n", k, df, stats[G]);
  dims[7] = 0;
  assert(!ice_unified_v4_c(dims,y,x,off,plate,z,L,curves,beta,se,stats,re,
                           alignment,status,&k,&df));
  assert(k == 0);
  assert(!ice_survival_v4_c(G,N,2,1,y,t,e,x,c,out,status,&family));
  assert(status[0] == 0 && out[5*G] < .05 && out[6*G] < .05);
  printf("survival rescue passed\n");
  for (int i = 0; i < N; ++i)
    t[i] = exp(.4*(sin(1.32*i) + cos(.182*(i+1))) + .65*sin(i*2.1));
  assert(!ice_survival_v4_c(G,N,2,1,y,t,e,x,c,out,status,&family));
  assert(status[0] == 0 && out[9*G] == 1 && out[6*G] < .05);
  printf("survival family=%d refined=%g q=%g\n", family, out[9*G], out[6*G]);
  for (int i = 0; i < N; ++i)
    e[i] = i < 39;
  assert(ice_survival_v4_c(G,N,2,0,y,t,e,x,c,out,status,&family) == -3);
  puts("AF_EVENTS passed");
  return 0;
}
