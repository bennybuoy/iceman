/* Compile standalone with address, undefined behaviour and leak sanitizers.
   Fail a single worker's consensus allocation, including in OpenMP builds. */
#include <stdlib.h>
#ifdef _OPENMP
#include <omp.h>
#endif
static size_t fail_size;
static void *qa_alloc(size_t size) {
  if (size == fail_size && fail_size
#ifdef _OPENMP
      && omp_get_thread_num() == 0
#endif
  ) return NULL;
  return malloc(size);
}
#define malloc qa_alloc
#define main block2_checks
#include "test_v3_block2_san.c"
#undef main
#undef malloc

static void check_oom(void) {
  double y[32 * 8] = {0}, out[8];
  fail_size = (8 + 2 * 32) * sizeof(double);
  assert(consensus_shorth(y, NULL, NULL, 32, 8, 1, 10, .35, out) == -2);
  fail_size = 0;
  assert(!consensus_shorth(y, NULL, NULL, 32, 8, 1, 10, .35, out));
}
static void check_arms(void) {
  int arms[] = {0, 1, 0, 1};
  double y[] = {2, NAN, NAN, NAN, 2, 1, NAN, NAN}, d[9], out[24];
  assert(!ice_bridge_tmt_c(2, 2, 2, y, arms, NULL, d, out));
  assert(out[20] == 1 && out[22] == 1 && out[23] == 0);
}
static void check_singleton(void) {
  int st = 0, en = 1, plex[] = {0, 0, 1, 1}, keep = 1;
  double lever[] = {.1, .2, .3, .4}, mode[] = {.1, .1, .1, .1};
  double om[16] = {0}, w[16] = {0};
  for (int i = 0; i < 4; i++) om[i * 5] = 1;
  assert(!ice_iso_add_c(0, 1, 4, &st, &en, plex, &keep, lever, om, mode,
                        NULL, 1, w));
  assert(fabs(w[5] - .04) < 1e-14 && fabs(w[2] - .0003) < 1e-14);
}
static void check_units(void) {
  double X[18], v[9], y[9], V[81] = {0}, a[9], b[9], one = 1, ref = 0;
  int obs[9];
  for (double s = .5; s <= 2; s *= 2) {
    double prior = .2*s*s, result[3], meta[2];
    for (int i = 0; i < 9; i++) {
      X[2*i] = 1./3;
      X[2*i+1] = (i < 6 ? 1 : -2)/sqrt(18.);
      v[i] = i/3 == 0 ? -1 : i/3 == 1;
      y[i] = s*((i < 3 ? .5 : i < 6 ? 1 : -.8) + .1*((2*i)%3));
      V[10*i] = .05*s*s;
      obs[i] = 1;
      a[i] = .7;
      b[i] = .6/s;
    }
    assert(!ice_om_project_c(0, 1, 9, 2, 0, X, v, y, obs, V, &one, &one,
                             &prior, a, b, NULL, result, meta));
    if (s == .5) ref = result[0];
    assert(ref > 0 && fabs(result[0] - ref) < 1e-12);
  }
}
static void check_glmm_qr(void) {
  enum { G = 20, N = 40 };
  int id[N], steps[G];
  double x[2*N], z[N], c[2], y[G*N], dpc[3*N], fit[3*N], out[8*G], meta[6];
  double ref[6*G];
  for (int t = 0; t < 2; t++) {
    double scale = t ? .001 : 1;
    c[0] = 0;
    c[1] = scale;
    for (int i = 0; i < N; i++) {
      id[i] = i/2;
      x[2*i] = z[i] = 1;
      x[2*i+1] = (i%2)*scale;
      dpc[i] = 0;
      dpc[N+i] = dpc[2*N+i] = 1;
      for (int j = 0; j < G; j++)
        y[j*N+i] = 5 + i%2 + sin(i*(j+.5)) + cos(i*.4);
    }
    int rc = ice_glmm_c(G,N,2,1,N/2,0,0,15,0,0,id,NULL,y,x,c,z,dpc,NULL,
                        out,meta,fit,steps);
    assert(rc == 0);
    if (!t) memcpy(ref,out,sizeof ref);
    else for (int i = 0; i < 6*G; i++) assert(fabs(out[i]-ref[i]) < 1e-11);
  }
}
static void check_retained(void) {
  enum { G = 100, N = 60 };
  double x[3*N] = {0}, c[] = {-1,1,0}, y[G*N], var[G*N], d[3*N], fit[3*N];
  double z[N*ICE_CS_K], out[8*G], meta[9], weights[] = {.2,1,1,.2,.2,1};
  int pep[G], ctl[G] = {0};
  for (int i = 0; i < N; i++) {
    x[3*i+i/20] = 1;
    d[3*i] = d[3*i+1] = 0;
    d[3*i+2] = 1;
    for (int g = 0; g < G; g++) {
      y[g*N+i] = i/20 + (2.*g/99-1)*(i%2);
      var[g*N+i] = weights[i%6];
      pep[g] = 2;
    }
  }
  assert(!ice_csva_c(G,N,3,10,20,0,0,N,0,NULL,y,x,c,var,d,pep,ctl,z,out,meta,fit));
  assert(meta[0] == 1);
  /* Eliminate the three group intercepts, then regress within groups. */
  double sw[3] = {0}, sy[3] = {0}, sz[3] = {0}, num = 0, den = 0;
  for (int i = 0; i < N; i++) {
    sw[i/20] += 1/var[i];
    sy[i/20] += y[i]/var[i];
    sz[i/20] += z[i*ICE_CS_K]/var[i];
  }
  for (int i = 0; i < N; i++) {
    int j = i/20;
    double u = z[i*ICE_CS_K] - sz[j]/sw[j];
    num += u*(y[i]-sy[j]/sw[j])/var[i];
    den += u*u/var[i];
  }
  double ref = (sy[1]-sz[1]*num/den)/sw[1] - (sy[0]-sz[0]*num/den)/sw[0];
  assert(fabs(out[0]-ref) < 1e-12);
  for (int i = 0; i < G*N; i += 7) y[i] = NAN;
  assert(!ice_csva_c(G,N,3,10,20,0,0,N,0,NULL,y,x,c,var,NULL,pep,ctl,z,out,meta,fit));
  double raw[3*N], globals[4];
  int ix[G+1], sat;
  for (int i = 0; i <= G; i++) ix[i] = i;
  assert(!fit_dpc_12start_v7_c(y,ix,ix+1,y,G,G,N,1.3,raw,raw+N,raw+2*N,globals,&sat));
  for (int i = 0; i < N; i++) {
    assert(fit[3*i] == raw[i]*sqrt(8/acos(-1.)));
    assert(fit[3*i+1] == raw[N+i]*sqrt(8/acos(-1.)));
  }
}
int main(void) {
  check_oom();
  check_arms();
  check_singleton();
  check_units();
  check_glmm_qr();
  check_retained();
  assert(block2_checks() == 0);
  puts("v3 final QA native checks passed");
  return 0;
}
