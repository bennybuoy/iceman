/* Build with native/iceman_v4.c. Reuse the existing integration checks. */
#define main csva_checks
#include "test_v3_csva_san.c"
#undef main
#include "../native/iceman_unified_v4.h"
#include "../native/iceman_v4.h"

static void measured_covariance(void) {
  ice_cs_row row = {.gamma = {2, -1}, .measured = {4, .2, 1, -.1, .3, 2}};
  double alpha[] = {.3, -.5}, va[] = {.4, .1, .1, .5};
  double a[] = {1, -.15, .25};
  double matrix[] = {4,.2,-.1, .2,1,.3, -.1,.3,2};
  double ref = 0;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      ref += a[i] * a[j] * matrix[i * 3 + j];
      if (i && j)
        ref += .25 * va[2*(i-1)+j-1] *
               (row.gamma[i-1] * row.gamma[j-1] + matrix[i*3+j]);
    }
  assert(fabs(ref - ice_cs_measured_var(&row, 2, alpha, va, .5)) < 1e-12);
  assert(ice_cs_measured_var(&row, 2, alpha, va, 0) == 4);
  double y[] = {1, 2, 3, NAN}, q[] = {1,1,1,1}, z[4 * ICE_CS_K] = {0};
  double var[] = {1}, u[2], v[3];
  ice_cs_dpc d[4] = {{0,1,1},{0,1,1},{0,1,1},{0,1,1}};
  ice_cs_input in = {.G=1,.N=4,.P=1,.y=y,.dpc=d,.var=var,.var_stride=1};
  int linear;
  z[3 * ICE_CS_K] = 1;
  assert(!ice_cs_wls(&in, 0, q, z, 1, u, &linear, 2, v));
  z[ICE_CS_K] = 1;
  assert(ice_cs_wls(&in, 0, q, z, 1, u, &linear, 2, v));
  assert(fabs(v[0]-2) < 1e-12 && fabs(v[1]+1) < 1e-12 && fabs(v[2]-1.5) < 1e-12);
}

static void crossed(void) {
  enum { G=40, N=80, J=40, B=16 };
  int dims[]={G,N,2,J,B,1,1,0}, off[J+1], plate[N], status[G], k;
  double x[2*N], z[N], y[G*N], curves[2*G], L[]={0,1};
  double beta[G], se[G], stats[3*G], re[2*G], align[1], df, rows[G];
  for (int i=0; i<=J; ++i) off[i]=2*i;
  for (int i=0; i<N; ++i) {
    x[2*i]=z[i]=1;
    x[2*i+1]=(i/2)%2;
    plate[i]=(i/2+7*(i%2))%B;
  }
  for (int g=0; g<G; ++g) {
    curves[2*g]=0;
    curves[2*g+1]=.45;
    for (int i=0; i<N; ++i)
      y[g*N+i]=(g < 2 && i >= (g ? 4 : 20)) ? NAN :
                sin((g+1.1)*(i+1.3)) + .15*cos(.1*(g+2)*(i/2));
  }
  c1_design d={N,J,B,1,2,off,plate,z,x};
  assert(c1_support_df(d,y,2)==6 && c1_support_df(d,y+N,0)==0);
  assert(ice_unified_v4_rows_c(dims,y,x,off,plate,z,L,curves,beta,se,stats,
                              re,align,status,&k,&df,rows)==0);
  assert(df==15 && rows[0]==8 && rows[1]==0 && rows[2]==15);
  assert(status[1]==-8 && stats[G+1]==1 && isnan(beta[1]));
  assert(fabs(stats[G]-ig_t_sf_two_sided(stats[0],8))<1e-14);
  double p=stats[G];
  assert(ice_unified_v4_c(dims,y,x,off,plate,z,L,curves,beta,se,stats,
                         re,align,status,&k,&df)==0 && stats[G]==p);
}
int main(void) {
  measured_covariance();
  crossed();
  return csva_checks();
}
