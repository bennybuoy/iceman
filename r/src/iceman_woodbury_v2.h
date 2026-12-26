#ifndef ICEMAN_WOODBURY_V2_H
#define ICEMAN_WOODBURY_V2_H
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
/* Sparse symmetric off-diagonal rows, at most 31 neighbours per channel.
   Each pair is a one-based column and the covariance, terminated by zero.
   The diagonal stays in the ordinary CSR diagonal row. */
#define ICE_PLEX 32
#define ICE_EXTRA (2*ICE_PLEX)
/* Column-major factors. Inverse represented as block inverse plus
   sum sign[j] z[j] z[j]'. Each update is one elimination in the
   small Woodbury system. Put positive updates first for signed inputs. */
typedef struct {
  int n, r, capacity;
  const int *id;
  double *d, *coef, *sum, *z, *sign, ld, *blocks;
} ice_wb_Dual;

static inline int ice_wb_base(ice_wb_Dual *a, int n, int r, const double *d,
                              const int *id, double tau) {
  if (!a || !d || n <= 0 || r < 0 || !(tau >= 0) || !isfinite(tau))
    return 1;
  *a = (ice_wb_Dual){.n = n, .id = id, .capacity = r};
  if ((size_t)r > SIZE_MAX / sizeof(double) ||
      (size_t)n > (SIZE_MAX / sizeof(double) - r) / (3u + (size_t)r))
    return -2;
  a->d = calloc((size_t)n * (3u + (size_t)r) + r, sizeof(double));
  if (!a->d)
    return -2;
  a->coef = a->d + n;
  a->sum = a->coef + n;
  a->sign = a->sum + n;
  a->z = a->sign + r;
  for (int i = 0; i < n; i++) {
    if (!(d[i] > 0) || !isfinite(d[i]) || (id && (id[i] < 0 || id[i] >= n))) {
      free(a->d);
      a->d = NULL;
      return 1;
    }
    a->ld += log(d[i]);
    a->d[i] = 1 / d[i];
    if (id)
      a->sum[id[i]] += a->d[i];
  }
  if (id)
    for (int i = 0; i < n; i++) {
      a->ld += log1p(tau * a->sum[i]);
      a->coef[i] = tau / (1 + tau * a->sum[i]);
    }
  return 0;
}
static inline double ice_wb_dot(int n, const double *x, const double *y) {
  double s = 0;
#ifndef ICE_WB_PLAIN
  double c = 0;
  for (int i = 0; i < n; i++) {
    double a = x[i] * y[i] - c, t = s + a;
    c = (t - s) - a;
    s = t;
  }
#else
  for (int i = 0; i < n; i++)
    s += x[i] * y[i];
#endif
  return s;
}
/* Small systems only. Retain legacy Cholesky for relatively high rank.
   Set strict=0 for the baseline dense crossover. */
static inline int ice_wb_dense_preferred(int n, int k, int strict) {
  return k >= (n / 2 + n % 2) ||
         (strict && n <= 128 && k > 1 && 2.0 * k * k >= n);
}
/* For integration into the legacy likelihood only. Preserve its dense
   Schur and projection arithmetic for bounded systems before shared EB.
   The final likelihood inverse can still use low-rank factors. */
static inline int ice_wb_legacy_calibration(int n) { return n <= 128; }
static inline int ice_wb_legacy_sigma(int n, int k) {
  return ice_wb_dense_preferred(n, k, n > 8);
}
static inline void ice_wb_apply(ice_wb_Dual *a, const double *x, double *y) {
  int n = a->n;
  for (int i = 0; i < n; i++)
    y[i] = x[i] * a->d[i];
  if (a->blocks) for (int i=0;i<n;i++){
    const double *r=a->blocks+(size_t)i*ICE_EXTRA;
    for(int j=0;j<ICE_PLEX && r[2*j];j++) y[i]+=r[2*j+1]*x[(int)r[2*j]-1];
  }
  if (a->id) {
    memset(a->sum, 0, n * sizeof(double));
    for (int i = 0; i < n; i++)
      a->sum[a->id[i]] += y[i];
    for (int i = 0; i < n; i++) {
      int c = a->id[i];
      y[i] -= a->d[i] * a->coef[c] * a->sum[c];
    }
  }
  for (int j = 0; j < a->r; j++) {
    double *u = a->z + (size_t)j * n;
    double b = ice_wb_dot(n, u, x);
    b *= a->sign[j];
    for (int i = 0; i < n; i++)
      y[i] += b * u[i];
  }
}
static inline int ice_wb_update(ice_wb_Dual *a, const double *x, double sign) {
  if (a->r >= a->capacity || !x || (sign != 1 && sign != -1))
    return 1;
  double *y = a->z + (size_t)a->r * a->n, q = 0;
  ice_wb_apply(a, x, y);
  q = ice_wb_dot(a->n, x, y);
  double h = 1 + sign * q;
  if (!(h > 0) || !isfinite(h))
    return 1;
  a->ld += log(h);
  double f = 1 / sqrt(h);
  for (int i = 0; i < a->n; i++)
    y[i] *= f;
  a->sign[a->r++] = -sign;
  return 0;
}
static inline double ice_wb_entry(const ice_wb_Dual *a, int i, int j) {
  double v = i == j ? a->d[i] : 0;
  if(a->blocks && i!=j){
    const double *r=a->blocks+(size_t)i*ICE_EXTRA;
    for(int l=0;l<ICE_PLEX && r[2*l];l++) if(r[2*l]==j+1.) v=r[2*l+1];
  }
  if (a->id && a->id[i] == a->id[j])
    v -= a->d[i] * a->d[j] * a->coef[a->id[i]];
  for (int k = 0; k < a->r; k++) {
    const double *u = a->z + (size_t)k * a->n;
    v += a->sign[k] * u[i] * u[j];
  }
  return v;
}

/* Cholesky for the dynamic GLS normal equations. */
static inline int ice_wb_chol(int n, double *m, double *ld) {
  *ld = 0;
  for (int i = 0; i < n; i++)
    for (int j = 0; j <= i; j++) {
      double t = m[(size_t)i * n + j];
      for (int k = 0; k < j; k++)
        t -= m[(size_t)i * n + k] * m[(size_t)j * n + k];
      if (i == j) {
        if (!(t > 0) || !isfinite(t))
          return 1;
        *ld += log(t);
        m[(size_t)i * n + j] = sqrt(t);
      } else
        m[(size_t)i * n + j] = t / m[(size_t)j * n + j];
    }
  return 0;
}
static inline void ice_wb_triangular(int n, const double *m, const double *x,
                                     double *y) {
  for (int i = 0; i < n; i++) {
    double t = x[i];
    for (int j = 0; j < i; j++)
      t -= m[(size_t)i * n + j] * y[j];
    y[i] = t / m[(size_t)i * n + i];
  }
  for (int i = n - 1; i >= 0; i--) {
    double t = y[i];
    for (int j = i + 1; j < n; j++)
      t -= m[(size_t)j * n + i] * y[j];
    y[i] = t / m[(size_t)i * n + i];
  }
}
static inline int ice_wb_blocks(ice_wb_Dual *a, int n, int rank,
        const double *diag, const double *rows, int N, const int *obs, double scale) {
  if (rank>INT_MAX-ICE_EXTRA || ice_wb_base(a,n,rank+ICE_EXTRA,diag,NULL,0)) return 1;
  a->capacity=rank;
  a->blocks=a->z+(size_t)n*rank;
  a->ld=0;
  int *index=calloc((size_t)N,sizeof(int));
  if(!index) return 1;
  for(int i=0;i<n;i++) index[obs?obs[i]:i]=i+1;
  for(int i=0;i<n;i++){
    int id[ICE_PLEX]={i}, count=1;
    int s=obs?obs[i]:i;
    if(!index[s]) continue;
    const double *r=rows+(size_t)s*ICE_EXTRA;
    for(int j=0;j<ICE_PLEX && r[2*j];j++){
      if(!(r[2*j]>=1 && r[2*j]<=N)) goto fail;
      int col=index[(int)r[2*j]-1];
      if(col){
        if(count==ICE_PLEX) goto fail;
        id[count++]=col-1;
      }
    }
    double B[ICE_PLEX*ICE_PLEX], x[ICE_PLEX], ld;
    for(int j=0;j<count;j++){
      int sj=obs?obs[id[j]]:id[j];
      const double *row=rows+(size_t)sj*ICE_EXTRA;
      for(int l=0;l<=j;l++){
        int sl=obs?obs[id[l]]:id[l];
        double val=j==l ? diag[id[j]] : 0;
        if(j!=l) for(int t=0;t<ICE_PLEX && row[2*t];t++)
          if(row[2*t]==sl+1.) {val=scale*row[2*t+1];break;}
        B[j*count+l]=val;
      }
      index[sj]=0;
    }
    if(ice_wb_chol(count,B,&ld)) goto fail;
    a->ld+=ld;
    for(int j=0;j<count;j++){
      double *row=a->blocks+(size_t)id[j]*ICE_EXTRA;
      memset(x,0,sizeof(x));
      x[j]=1;
      ice_wb_triangular(count,B,x,x);
      a->d[id[j]]=x[j];
      for(int l=0;l<count;l++) if(l!=j){
        *row++=id[l]+1.;
        *row++=x[l];
      }
    }
  }
  free(index);
  return 0;
fail:
  free(index);
  return 1;
}

/* Residual traces for observed runs only. Technical covariance excludes
   both biological components. grp is a binary indicator. */
static inline void ice_wb_project(int n, int r, const double *v,
                                  const double *u, const int *grp, double *out,
                                  const double *sign) {
  double tr[3] = {0}, q[3] = {0}, m[3] = {0};
  for (int i = 0; i < n; i++) {
    int b = grp[i] != 0;
    m[b]++;
    tr[b] += v[i];
    q[b] += v[i];
  }
  m[2] = n;
  q[2] = q[0] + q[1];
  for (int j = 0; j < r; j++, u += n) {
    double s[2] = {0}, weight = sign ? sign[j] : 1;
    for (int i = 0; i < n; i++) {
      int b = grp[i] != 0;
      s[b] += u[i];
      tr[b] += weight * u[i] * u[i];
    }
    q[0] += weight * s[0] * s[0];
    q[1] += weight * s[1] * s[1];
    q[2] += weight * pow(s[0] + s[1], 2);
  }
  tr[2] = tr[0] + tr[1];
  for (int b = 0; b < 3; b++)
    if (m[b] > 1)
      tr[b] = fmax(0, tr[b] - q[b] / m[b]);
    else if (b < 2)
      tr[b] = 0;
  double df = fmax(0, m[0] - 1) + fmax(0, m[1] - 1);
  out[0] = df ? (tr[0] + tr[1]) / df : NAN;
  out[1] = n > 1 ? tr[2] / (n - 1) : tr[2];
  out[2] = m[0] > 1 && m[1] > 1
               ? (tr[0] / (m[0] * (m[0] - 1)) + tr[1] / (m[1] * (m[1] - 1))) /
                     (1 / m[0] + 1 / m[1])
               : out[0];
}

/* One observed protein. All matrices are column-major, including w (n by k)
   and optional extra covariance factors (n by extra_rank, pre-scaled).
   pi=NULL means unit ion slopes. bridge>0 adds ion ridge and omits
   the common-mean gauge. scale includes variance and collinearity inflation.
   lat is the positive or zero latent variance vector. Optional id values
   are in [0,n), and tau is subject variance. No input is retained on return.
   Return 0 on success, nonzero on invalid dimensions, allocation failure,
   non-positive pivot, or nonfinite fit. Undefined projections are NaN. All
   buffers must be disjoint. */
typedef struct {
  int n, k, p, extra_rank;
  const double *w, *pi, *extra, *lat, *X, *y;
  const int *group, *id;
  double bridge, scale, tau;
} ice_wb_input;

/* Construct regularised Schur inverse from final robust weights.
   de is the final diagonal and x is n-element scratch. Free a->d even on error
   (zero-init a). */
static inline int ice_wb_schur(ice_wb_Dual *a, int n, int k, const double *w,
                               const double *pi, double bridge,
                               const double *de, double mean, double *x) {
  for (int i = 0; i < n; i++)
    x[i] = de[i] + 1e-13 * mean;
  int rc = ice_wb_base(a, n, k + 1, x, NULL, 0);
  if (rc)
    return rc;
  if (!bridge) {
    for (int i = 0; i < n; i++)
      x[i] = sqrt(mean / n);
    if (ice_wb_update(a, x, 1))
      return 1;
  }
  for (int j = 0; j < k; j++) {
    const double *v = w + (size_t)j * n;
    double da = bridge;
    for (int i = 0; i < n; i++)
      da += v[i];
    if (da <= 1e-15)
      continue;
    for (int i = 0; i < n; i++)
      x[i] = v[i] * (pi ? pi[j] : 1) / sqrt(da);
    if (ice_wb_update(a, x, -1))
      return 1;
  }
  return 0;
}

/* Second inverse. Positive updates precede the negative gauge. */
static inline int ice_wb_cov(ice_wb_Dual *s, const ice_wb_Dual *a,
                             int extra_rank, const double *extra, double scale,
                             double extra_scale, const double *lat,
                             const int *idx, const int *id, double tau,
                             double *x) {
  int n = a->n;
  for (int i = 0; i < n; i++)
    x[i] = lat[idx ? idx[i] : i] + scale * a->d[i];
  if (ice_wb_base(s, n, a->r + extra_rank, x, id, tau))
    return 1;
  for (int pass = 0; pass < 2; pass++)
    for (int j = 0; j < a->r + extra_rank; j++) {
      int pc = j >= a->r;
      double sign = pc ? 1 : a->sign[j];
      if ((sign < 0) != pass || (pc && !extra_scale))
        continue;
      const double *u =
          pc ? extra + (size_t)(j - a->r) * n : a->z + (size_t)j * n;
      double f = sqrt(pc ? extra_scale : scale);
      for (int i = 0; i < n; i++)
        x[i] = f * u[i];
      if (ice_wb_update(s, x, sign))
        return 1;
    }
  return 0;
}
#ifndef ICE_WB_API
#define ICE_WB_API static inline
#endif
/* Outputs beta[p], se of final column, and diagnostics[4] = within-arm,
   global and HC2 technical projections, then logdet(total covariance).
   Cost O(n*(k+extra_rank+p)^2 + p^3), heap O(n*(k+extra_rank+1)+p^2).
   Invoke once per protein. No shared state, including under OpenMP. */
ICE_WB_API int ice_woodbury_gls_c(const ice_wb_input *in, double *beta,
                                  double *se, double *diagnostics) {
  if (!in || !beta || !se || !diagnostics)
    return 1;
  int n = in->n, k = in->k, p = in->p, r = in->extra_rank;
  if (n < 2 || k < 1 || p < 1 || p > n || r < 0 || k >= INT_MAX - r || !in->w ||
      !in->X || !in->y || !in->group || !in->lat || (r && !in->extra) ||
      !(in->bridge >= 0) || !isfinite(in->bridge) || !(in->scale >= 0) ||
      !isfinite(in->scale) || (!in->id && in->tau != 0))
    return 1;
  size_t limit = SIZE_MAX / sizeof(double);
  if ((size_t)n > limit / 8 || (size_t)(k + r + 1) > limit / n ||
      (size_t)p > limit / n || (size_t)p > (limit - 6 * (size_t)n) / p)
    return 1;
  size_t pp = (size_t)p * p;
  double *d = calloc(6 * (size_t)n + pp, sizeof *d);
  if (!d)
    return 1;
  double *x = d + n, *z = x + n, *rhs = z + n, *e = rhs + n, *diag = e + n,
         *A = diag + n;
  ice_wb_Dual a = {0}, s = {0};
  int rc = 1;
  for (int j = 0; j < k; j++) {
    double slope = in->pi ? in->pi[j] : 1;
    for (int i = 0; i < n; i++) {
      double w = in->w[(size_t)j * n + i];
      if (!(w >= 0))
        goto done;
      d[i] += w * (slope * slope);
    }
  }
  double mean = 0;
  for (int i = 0; i < n; i++) {
    if (!(d[i] > 0) || !(in->lat[i] >= 0))
      goto done;
    mean += d[i];
  }
  mean /= n;
  if (!isfinite(mean) ||
      ice_wb_schur(&a, n, k, in->w, in->pi, in->bridge, d, mean, x))
    goto done;
  if (ice_wb_cov(&s, &a, r, in->extra, in->scale, 1, in->lat, NULL, in->id,
                 in->tau, x))
    goto done;
  /* Solve the GLS normal equations before reusing the inverse workspace. */
  ice_wb_apply(&s, in->y, rhs);
  for (int j = 0; j < p; j++) {
    const double *v = in->X + (size_t)j * n;
    beta[j] = ice_wb_dot(n, v, rhs);
    ice_wb_apply(&s, v, z);
    for (int i = 0; i <= j; i++)
      A[(size_t)j * p + i] = ice_wb_dot(n, in->X + (size_t)i * n, z);
    diag[j] = A[(size_t)j * p + j];
  }
  double ld;
  if (ice_wb_chol(p, A, &ld))
    goto done;
  for (int i = 0; i < p; i++) {
    double l = A[(size_t)i * p + i];
    if (!(l * l > diag[i] * DBL_EPSILON * p))
      goto done;
  }
  ice_wb_triangular(p, A, beta, beta);
  e[p - 1] = 1;
  ice_wb_triangular(p, A, e, e);
  *se = sqrt(e[p - 1]);
  for (int j = 0; j < p; j++)
    if (!isfinite(beta[j]))
      goto done;
  if (!isfinite(*se) || !(*se > 0) || !isfinite(s.ld))
    goto done;
  for (int i = 0; i < n; i++)
    d[i] = in->scale * a.d[i];
  for (int j = 0; j < a.r + r; j++) {
    s.sign[j] = j < a.r ? a.sign[j] : 1;
    for (int i = 0; i < n; i++) {
      size_t t = (size_t)j * n + i;
      s.z[t] = j < a.r ? sqrt(in->scale) * a.z[t]
                       : in->extra[(size_t)(j - a.r) * n + i];
    }
  }
  ice_wb_project(n, a.r + r, d, s.z, in->group, diagnostics, s.sign);
  diagnostics[3] = s.ld;
  rc = 0;
done:
  free(s.d);
  free(a.d);
  free(d);
  return rc;
}
#endif
