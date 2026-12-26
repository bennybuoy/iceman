#ifndef ICEMAN_CSVA_V3_H
#define ICEMAN_CSVA_V3_H
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if SIZE_MAX < UINT64_MAX
#error Requires 64 bit size_t
#endif
#ifdef _OPENMP
#define ICE_V3_PAR _Pragma("omp parallel for schedule(static)")
#else
#define ICE_V3_PAR
#endif
#define ICE_V3_FOR(i, n) for (size_t i = 0; i < (n); ++i)
typedef struct {
  double a, b, pi;
} ice_cs_dpc;
static inline double ice_cs_dot(const double *a, const double *b, size_t n) {
  double s = 0;
  ICE_V3_FOR(i, n) s += a[i] * b[i];
  return s;
}
static inline int ice_cs_cmp(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}
static inline uint64_t ice_cs_mix(uint64_t x) {
  x += UINT64_C(0x9e3779b97f4a7c15);
  x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
  return x ^ (x >> 31);
}
/* Pivoted Gauss-Jordan. A is scratch. */
static inline int ice_cs_inv(double *a, double *v, size_t n) {
  memset(v, 0, n * n * sizeof *v);
  ICE_V3_FOR(i, n) v[i * n + i] = 1;
  ICE_V3_FOR(i, n) {
    size_t k = i;
    for (size_t j = i + 1; j < n; j++)
      if (fabs(a[j * n + i]) > fabs(a[k * n + i]))
        k = j;
    if (!(fabs(a[k * n + i]) > 1e-14))
      return 0;
    ICE_V3_FOR(j, n) {
      double t = a[i * n + j];
      a[i * n + j] = a[k * n + j];
      a[k * n + j] = t;
      t = v[i * n + j];
      v[i * n + j] = v[k * n + j];
      v[k * n + j] = t;
    }
    double f = 1 / a[i * n + i];
    ICE_V3_FOR(j, n) {
      a[i * n + j] *= f;
      v[i * n + j] *= f;
    }
    ICE_V3_FOR(l, n) if (l != i) {
      f = a[l * n + i];
      ICE_V3_FOR(j, n) {
        a[l * n + j] -= f * a[i * n + j];
        v[l * n + j] -= f * v[i * n + j];
      }
    }
  }
  return 1;
}
/* Symmetric Jacobi, eigenvectors returned as rows in descending order. */
static inline void ice_cs_eig(double *a, double *v, double *e, size_t n) {
  memset(v, 0, n * n * sizeof *v);
  ICE_V3_FOR(i, n) v[i * n + i] = 1;
  ICE_V3_FOR(it, 60) {
    int changed = 0;
    ICE_V3_FOR(i, n) ICE_V3_FOR(j, i) {
      double t = a[i * n + j], x = a[i * n + i], y = a[j * n + j];
      if (fabs(t) < 4 * DBL_EPSILON * (1 + fabs(x) + fabs(y)))
        continue;
      changed = 1;
      double u = (x - y) / (2 * t),
             r = copysign(1., u) / (fabs(u) + hypot(1, u)),
             c = 1 / sqrt(1 + r * r), s = r * c;
      ICE_V3_FOR(k, n) {
        if (k != i && k != j) {
          double h = a[i * n + k], l = a[j * n + k];
          a[k * n + i] = a[i * n + k] = c * h + s * l;
          a[k * n + j] = a[j * n + k] = c * l - s * h;
        }
        double h = v[i * n + k], l = v[j * n + k];
        v[i * n + k] = c * h + s * l;
        v[j * n + k] = c * l - s * h;
      }
      a[i * n + i] = x + r * t;
      a[j * n + j] = y - r * t;
      a[i * n + j] = a[j * n + i] = 0;
    }
    if (!changed)
      break;
  }
  ICE_V3_FOR(i, n) e[i] = a[i * n + i];
  ICE_V3_FOR(i, n) ICE_V3_FOR(j, i) if (e[i] > e[j]) {
    double t = e[j];
    e[j] = e[i];
    e[i] = t;
    ICE_V3_FOR(k, n) {
      t = v[j * n + k];
      v[j * n + k] = v[i * n + k];
      v[i * n + k] = t;
    }
  }
}
#define ICE_CS_K 15
#define ICE_CS_P 16
#define ICE_CS_D (ICE_CS_P + ICE_CS_K)
typedef struct {
  size_t G, N, P, cap;
  const double *y, *x, *contrast,
      *var; /* Design and contrast are in canonical order. */
  const ice_cs_dpc *dpc;
  const size_t *peptides;
  const unsigned char *controls;
  size_t var_stride; /* 1 for a variance per protein, N for a full matrix */
  const int *order;  /* canonical run to storage column, NULL for identity */
  int layout; /* bit 0 for column-major Y, bit 1 for column-major variance */
} ice_cs_input;
typedef struct {
  double cross[ICE_CS_K], prior_df, phi, delta, se, edf, nu, gamma[ICE_CS_K],
      cov[ICE_CS_K * ICE_CS_K];
  /* Lower triangle for the measured-only contrast and k loadings. */
  double measured[(ICE_CS_K + 1) * (ICE_CS_K + 2) / 2];
} ice_cs_row;
typedef struct {
  size_t k, screen, core;
  double alpha[ICE_CS_K], va[ICE_CS_K * ICE_CS_K], eig[ICE_CS_K], mp[ICE_CS_K],
      pa[ICE_CS_K], omega, modal, T2;
  double contrast_scale, r2_x[ICE_CS_K], max_r2_x, joint_r2_x;
  int absorption_risk;
} ice_cs_meta;
typedef enum { ice_cs_strict, ice_cs_ruv, ice_cs_auto, ice_cs_anchor_align,
               ice_cs_anchor_factors, ice_cs_pa_eb } ice_cs_mode;
static inline size_t ice_cs_index(const ice_cs_input *in, size_t g, size_t i,
                                  int column_major) {
  size_t j = in->order ? (size_t)in->order[i] : i;
  return column_major ? j * in->G + g : g * in->N + j;
}
static inline double ice_cs_y(const ice_cs_input *in, size_t g, size_t i) {
  return in->y[ice_cs_index(in, g, i, in->layout & 1)];
}
static inline double ice_cs_var(const ice_cs_input *in, size_t g, size_t i) {
  return in
      ->var[in->var_stride == 1 ? g : ice_cs_index(in, g, i, in->layout & 2)];
}
static inline void ice_cs_reflect(double *y, const double *h, size_t n,
                                  size_t p, int reverse) {
  ICE_V3_FOR(a, p) {
    size_t j = reverse ? p - 1 - a : a;
    const double *v = h + j * n + j;
    double t = 2 * ice_cs_dot(y + j, v, n - j);
    for (size_t i = j; i < n; i++)
      y[i] -= t * v[i - j];
  }
}
/* QR(X), solve R' w=c. Last protected axis Qw/|w|. Canonicalise
   nuisance axes by pivoting projected coordinate vectors, then QR again. */
static inline double ice_cs_qr(const ice_cs_input *in, double *h, double *q) {
  size_t n = in->N, p = in->P;
  double scale[ICE_CS_P] = {0}, w[ICE_CS_P], *a = calloc(n * p, sizeof *a);
  if (!a)
    return 0;
  /* Scale X and c together before the rank test, including subnormal
     column norms that would underflow in a sum of squares. */
  ICE_V3_FOR(j, p) {
    ICE_V3_FOR(i, n) scale[j] = fmax(scale[j], fabs(in->x[i * p + j]));
    if (!scale[j]) {
      free(a);
      return 0;
    }
  }
  double norm = 0;
  ICE_V3_FOR(pass, 2) {
    ICE_V3_FOR(j, p)
    ICE_V3_FOR(i, n) a[j * n + i] = pass ? q[i * p + j] : in->x[i * p + j] / scale[j];
    ICE_V3_FOR(j, p) {
      double *v = h + j * n;
      memcpy(v, a + j * n, n * sizeof *v);
      if (!pass) {
        double d = in->contrast[j] / scale[j];
        ICE_V3_FOR(l, j) d -= v[l] * w[l];
        w[j] = d;
      }
      /* A roundoff-sized diagonal must not flip the reflector (and
         hence the residual coordinates used to seed block Lanczos). */
      double b = -copysign(sqrt(ice_cs_dot(v + j, v + j, n - j)),
                           fabs(v[j]) < 1e-13 ? 1 : v[j]);
      if (!isfinite(b) || fabs(b) < 1e-13) {
        free(a);
        return 0;
      }
      if (!pass)
        w[j] /= b;
      v[j] -= b;
      double f = 1 / sqrt(ice_cs_dot(v + j, v + j, n - j));
      for (size_t i = j; i < n; i++)
        v[i] *= f;
      for (size_t k = j; k < p; k++) {
        double t = 2 * ice_cs_dot(v + j, a + k * n + j, n - j);
        for (size_t i = j; i < n; i++)
          a[k * n + i] -= t * v[i];
      }
    }
    if (pass)
      break;
    norm = sqrt(ice_cs_dot(w, w, p));
    if (!(norm > 0)) {
      free(a);
      return 0;
    }
    memset(a, 0, n * p * sizeof *a);
    ICE_V3_FOR(j, p) {
      a[j * n + j] = 1;
      ice_cs_reflect(a + j * n, h, n, p, 1);
    }
    ICE_V3_FOR(i, n) {
      double t = 0;
      ICE_V3_FOR(j, p) t += a[j * n + i] * w[j];
      q[i * p + p - 1] = t / norm;
    }
    ICE_V3_FOR(j, p - 1) {
      size_t pivot = 0;
      double best = -1;
      ICE_V3_FOR(i, n) {
        double s = -q[i * p + p - 1] * q[i * p + p - 1];
        ICE_V3_FOR(l, p) s += a[l * n + i] * a[l * n + i];
        ICE_V3_FOR(l, j) s -= q[i * p + l] * q[i * p + l];
        if (s > best + 1e-13) {
          best = s;
          pivot = i;
        }
      }
      ICE_V3_FOR(i, n) {
        double t = -q[i * p + p - 1] * q[pivot * p + p - 1];
        ICE_V3_FOR(l, p) t += a[l * n + i] * a[l * n + pivot];
        ICE_V3_FOR(l, j) t -= q[i * p + l] * q[pivot * p + l];
        q[i * p + j] = t / sqrt(best);
      }
    }
  }
  free(a);
  return norm;
}
/* Integrate on the standard normal scale. d1 and d2 are the first
   and second detected residual moments. Missing score is -d1/q,
   expected information d2 + d1^2/q (before restoring units).
   The trapezoid spacing resolves the logistic transition as well. */
typedef struct {
  double score, info, curvature, miss;
} ice_cs_moment;
static inline ice_cs_moment ice_cs_integrate(double a, double b, double pi) {
  double h = .25 / fmax(1, fabs(b) / 2), q = 0, first = 0, second = 0, miss2 = 0;
  int m = (int)ceil(9 / h);
  for (int i = -m; i <= m; i++) {
    double t = h * i, w = .398942280401432678 * h * exp(-.5 * t * t),
           z = a + b * t;
    double e = exp(-fabs(z)), p = pi * (z < 0 ? e : 1) / (1 + e);
    double miss = w * ((1 - pi) + pi * (z < 0 ? 1 : e) / (1 + e));
    q += miss;
    miss2 += miss * t * t;
    first += w * (a > 0 ? -pi * (z < 0 ? 1 : e) / (1 + e) : p) * t;
    second += w * p * t * t;
  }
  double u = -first / fmax(q, 1e-100);

  /* Missing log likelihood has observed information
     (E[I_detect Z^2] - P(detect))/q + score^2. */
  double curv = 1 - miss2 / fmax(q, 1e-100) + u * u;
  return (ice_cs_moment){u, fmax(1e-15, second - u * first), curv, q};
}
#define ICE_CS_GRID 64
#define ICE_CS_LENGTH (32 * ICE_CS_GRID + 1)
/* Optional caller-owned immutable interpolation grid for run-specific
   logistic slopes with a common detection ceiling. */
#define ICE_CS_WIDTH 1025
#define ICE_CS_HEIGHT 257
typedef struct {
  double ceiling;
  ice_cs_moment t[ICE_CS_HEIGHT][ICE_CS_WIDTH];
} ice_cs_grid;
static inline void ice_cs_init_rows(ice_cs_grid *grid, double ceiling,
                                    size_t height) {
  grid->ceiling = ceiling;
  ICE_V3_PAR
  ICE_V3_FOR(j, height)
  ICE_V3_FOR(i, ICE_CS_WIDTH)
  grid->t[j][i] =
      ice_cs_integrate((double)i / 32 - 16, (double)j / 32, ceiling);
}
static inline void ice_cs_init_grid(ice_cs_grid *grid, double ceiling) {
  ice_cs_init_rows(grid, ceiling, ICE_CS_HEIGHT);
}
typedef struct {
  const ice_cs_grid *grid;
  const double *retention;
  double b, pi, constant_a;
  ice_cs_moment constant, val[ICE_CS_LENGTH];
} ice_cs_table;
static inline void ice_cs_tabulate(ice_cs_table *tab, double b, double pi) {
  tab->grid = NULL;
  tab->retention = NULL;
  tab->constant_a = NAN;
  tab->b = b;
  tab->pi = pi;
  ICE_V3_FOR(i, ICE_CS_LENGTH)
  tab->val[i] = ice_cs_integrate((double)i / ICE_CS_GRID - 16, b, pi);
}
static inline ice_cs_moment ice_cs_lookup(const ice_cs_table *tab, double a,
                                          double b, double pi) {
  if (tab && tab->b == b && tab->pi == pi && fabs(a) < 16) {
    double ix = (a + 16) * ICE_CS_GRID;
    size_t i = (size_t)ix;
    if (i >= ICE_CS_LENGTH - 1)
      i = ICE_CS_LENGTH - 2;
    double f = ix - i;
    ice_cs_moment l = tab->val[i], r = tab->val[i + 1];
    return (ice_cs_moment){
        l.score + f * (r.score - l.score), l.info + f * (r.info - l.info),
        (l.score - r.score) * ICE_CS_GRID * b, l.miss + f * (r.miss - l.miss)};
  }
  if (tab && tab->grid && pi == tab->grid->ceiling && b >= 0 && b < 8 &&
      fabs(a) < 16) {
    double x = 32 * a + 512, y = 32 * b;
    size_t i = (size_t)x, j = (size_t)y;
    if (i >= ICE_CS_WIDTH - 1)
      i = ICE_CS_WIDTH - 2;
    x -= i;
    y -= j;
    const ice_cs_moment *u = tab->grid->t[j] + i, *v = tab->grid->t[j + 1] + i;
    return (ice_cs_moment){(1 - y) * (u[0].score * (1 - x) + u[1].score * x) +
                               y * (v[0].score * (1 - x) + v[1].score * x),
                           (1 - y) * (u[0].info * (1 - x) + u[1].info * x) +
                               y * (v[0].info * (1 - x) + v[1].info * x),
                           32 * b *
                               ((1 - y) * (u[0].score - u[1].score) +
                                y * (v[0].score - v[1].score)),
                           (1 - y) * (u[0].miss * (1 - x) + u[1].miss * x) +
                               y * (v[0].miss * (1 - x) + v[1].miss * x)};
  }
  if (tab && b == 0 && a == tab->constant_a && pi == tab->pi)
    return tab->constant;
  return ice_cs_integrate(a, b, pi);
}
/* For R=detected and logistic ceiling pi, E[R(1+exp(-a-bY))-pi|Y]=0.
   Multiply by powers of the detection fraction among OTHER runs.
   They avoid estimating latent means from truncated observations.
   Fit the common curve by Newton. Reject impossible, singular and
   non-converged roots. No phenotype or technical labels enter here. */
static inline int ice_cs_balance(const ice_cs_input *in, ice_cs_dpc *d) {
  size_t n = in->N, G = in->G;
  double a = 0, b = d[0].b, pi = d[0].pi;
  ICE_V3_FOR(i, n) a += d[i].a / n;
  if (n < 3 || !(b > 0))
    return 0;
  ICE_V3_FOR(it, 24) {
    double jac[9] = {0}, res[3] = {0}, iv[9], step[3];
    ICE_V3_FOR(g, G) {
      double s = 0, t = 0, c = 0;
      ICE_V3_FOR(i, n) {
        double y = ice_cs_y(in, g, i);
        if (!isfinite(y))
          continue;
        double e = exp(-a - b * y);
        s += e;
        t += e * y;
        c++;
      }
      if (!isfinite(s + t))
        return 0;
      double f = (c - 1) / (n - 1), u = c / (n - 1), v = f, w = u;
      ICE_V3_FOR(j, 3) {
        double z = c * v + (n - c) * w;
        res[j] += v * (c + s) - pi * z;
        jac[3 * j] -= v * s;
        jac[3 * j + 1] -= v * t;
        jac[3 * j + 2] -= z;
        v *= f;
        w *= u;
      }
    }
    if (!ice_cs_inv(jac, iv, 3))
      return 0;
    double mx = 0;
    ICE_V3_FOR(j, 3) {
      step[j] = ice_cs_dot(iv + 3 * j, res, 3);
      if (!isfinite(step[j]))
        return 0;
      mx = fmax(mx, fabs(step[j]));
    }
    a -= step[0];
    b -= step[1];
    pi -= step[2];
    if (!(b > 0 && pi > 0 && isfinite(a + b + pi)))
      return 0;
    if (mx < 1e-10) {
      if (pi > 1)
        return 0;
      ICE_V3_FOR(i, n) d[i] = (ice_cs_dpc){a, b, pi};
      return 1;
    }
  }
  return 0;
}
/* If no common physical solution exists, retain the run fits and
   estimate a protein-specific detection ceiling multiplier by the
   inverse-probability identity. Clamp to the physical interval. */
static inline void ice_cs_thin(const ice_cs_input *in, double *tau) {
  ICE_V3_FOR(g, in->G) {
    double s = 0, ss = 0;
    ICE_V3_FOR(i, in->N) {
      ice_cs_dpc d = in->dpc[i];
      double y = ice_cs_y(in, g, i);
      if (isfinite(y)) {
        double w = (1 + exp(-d.a - d.b * y)) / d.pi;
        s += w;
        ss += w * w;
      }
    }
    /* Soft threshold the estimated deficit at the universal noise
       level for G simultaneous estimates. This avoids interpreting
       negative sampling fluctuations as extra dropout. */
    double n = in->N, se = sqrt(fmax(0, ss - s * s / n) / (n * (n - 1)));
    tau[g] = s > 0 ? fmin(1, s / n + sqrt(2 * log((double)in->G)) * se) : 1;
  }
}

/* Independent extra loss with retention tau. With q=P(missing)
   under the run model, h=tau*q/(1-tau+tau*q) is the conditional
   fraction of missing scores retained. Transform both derivatives
   and the Fisher information at this same likelihood. */
static inline ice_cs_moment ice_cs_thinned(ice_cs_moment m, double tau) {
  if (tau == 1)
    return m;
  double q = 1 - tau + tau * m.miss, h = tau * m.miss / q;
  m.info = fmax(1e-15, tau * (m.info - (1 - h) * m.miss * m.score * m.score));
  m.curvature = h * (m.curvature - (1 - h) * m.score * m.score);
  m.score *= h;
  m.miss = q;
  return m;
}
static inline double ice_cs_score(double y, double m, double v, ice_cs_dpc d,
                                  const ice_cs_table *tab, double *u,
                                  size_t g) {
  double s = sqrt(v);
  ice_cs_moment a = ice_cs_lookup(tab, d.a + d.b * m, d.b * s, d.pi);
  if (tab && tab->retention)
    a = ice_cs_thinned(a, tab->retention[g]);
  *u = isfinite(y) ? (y - m) / v : a.score / s;
  return a.info / v;
}
/* Fully reorthogonalised block Lanczos on S' S. Q and AQ stored by
   block. Fixed Krylov budget, Ritz values are approximations. */
static inline int ice_cs_spectrum(double *S, size_t g, size_t d, size_t k,
                                  double *e, double *vec) {
  size_t m = (d < 3 * k ? d : 3 * k);
  double *A = calloc(m * m, sizeof(double)), *V = calloc(m * m, sizeof(double)),
         *E = calloc(m, sizeof(double)), *Q = calloc(m * d, sizeof(double)),
         *W = calloc(m * d, sizeof(double)),
         *tmp = calloc(g * k, sizeof(double));
  int ok = 0;
  if (!A || !V || !E || !Q || !W || !tmp)
    goto end;
  {
    for (size_t a = 0; a < m; a += k) {
      size_t b = m - a < k ? m - a : k;
      ICE_V3_FOR(j, b) {
        double *q = Q + (a + j) * d;
        if (a)
          memcpy(q, W + (a + j - k) * d, d * sizeof(double));
        else
          ICE_V3_FOR(i, d)
        q[i] = (double)(ice_cs_mix(j * d + i) >> 11) * 0x1p-53 - .5;
        ICE_V3_FOR(t, 2) ICE_V3_FOR(l, a + j) {
          double f = ice_cs_dot(q, Q + l * d, d);
          ICE_V3_FOR(i, d) q[i] -= f * Q[l * d + i];
        }
        double r = sqrt(ice_cs_dot(q, q, d));
        if (r > 1e-14) {
          ICE_V3_FOR(i, d) q[i] /= r;
        } else
          memset(q, 0, d * sizeof(double));
      }
      ICE_V3_PAR
      ICE_V3_FOR(l, g)
      ICE_V3_FOR(j, b)
      tmp[l * k + j] = ice_cs_dot(S + l * d, Q + (a + j) * d, d);
      ICE_V3_PAR
      ICE_V3_FOR(t, b * ((d + 127) / 128)) {
        size_t j = t % b, i0 = t / b * 128, i1 = i0 + 128 < d ? i0 + 128 : d;
        double *w = W + (a + j) * d;
        ICE_V3_FOR(l, g) {
          double f = tmp[l * k + j];
          for (size_t i = i0; i < i1; i++)
            w[i] += f * S[l * d + i];
        }
      }
    }
    ICE_V3_FOR(i, m)
    ICE_V3_FOR(j, i + 1)
    A[i * m + j] = A[j * m + i] = ice_cs_dot(Q + i * d, W + j * d, d);
  }
  ice_cs_eig(A, V, E, m);
  memcpy(e, E, k * sizeof *e);
  if (vec) {
    memset(vec, 0, k * d * sizeof(double));
    ICE_V3_FOR(j, k)
    ICE_V3_FOR(l, m)
    ICE_V3_FOR(i, d) vec[j * d + i] += V[j * m + l] * Q[l * d + i];
  }
  ok = 1;
end:
  free(A);
  free(V);
  free(E);
  free(Q);
  free(W);
  free(tmp);
  return ok;
}
static inline double ice_cs_eta(const ice_cs_input *in, const double *q,
                                const double *z, const double *b, size_t r,
                                size_t k) {
  return ice_cs_dot(q + r * in->P, b, in->P) +
         ice_cs_dot(z + r * ICE_CS_K, b + in->P, k);
}
/* Solve the observed-cell normal equations in [Q,Z]. When requested,
   keep the joint covariance for the target and loadings. The nuisance
   columns are marginalised in the full inverse before taking this block. */
static inline int ice_cs_wls(const ice_cs_input *in, size_t g, const double *q,
                            const double *z, size_t k, double *u, int *linear,
                            double norm, double *measured) {
  size_t p = in->P, l = p + k;
  double a[ICE_CS_D * ICE_CS_D] = {0}, inv[ICE_CS_D * ICE_CS_D],
         rhs[ICE_CS_D] = {0}, x[ICE_CS_D];
  size_t obs = 0;
  *linear = 1;
  ICE_V3_FOR(i, in->N) {
    double y = ice_cs_y(in, g, i);
    if (!isfinite(y)) {
      if (in->dpc[i].b != 0)
        *linear = 0;
      continue;
    }
    obs++;
    double w = 1 / ice_cs_var(in, g, i);
    ICE_V3_FOR(j, p) x[j] = q[i * p + j];
    ICE_V3_FOR(j, k) x[p + j] = z[i * ICE_CS_K + j];
    ICE_V3_FOR(j, l) {
      double f = w * x[j];
      rhs[j] += f * y;
      ICE_V3_FOR(t, j + 1) a[j * l + t] += f * x[t];
    }
  }
  ICE_V3_FOR(j, l) ICE_V3_FOR(t, j) a[t * l + j] = a[j * l + t];
  double diag[ICE_CS_D];
  /* Check the measured design before inversion. Round-off can make a
     missingness indicator look independent on the observed visits.
     Reuse inv for L so the accepted solve keeps its original arithmetic. */
  ICE_V3_FOR(j, l) {
    double *row = inv + j * l;
    double d0 = diag[j] = a[j * l + j];
    ICE_V3_FOR(t, j)
      row[t] = (a[j * l + t] - ice_cs_dot(row, inv + t * l, t)) / inv[t * l + t];
    double rem = d0 - ice_cs_dot(row, row, j);
    if (!(rem > 1e-10 * fmax(d0, 1.0)))
      return 0;
    row[j] = sqrt(rem);
  }
  if (!ice_cs_inv(a, inv, l))
    return 0;
  if (k && obs < in->N) {
    /* Reject rank loss at working precision, including near-zero
       pivots that survived the absolute tolerance in ice_cs_inv. */
    ICE_V3_FOR(j, l) {
      double vif = diag[j] * inv[j * l + j];
      if (!(vif > 0 && vif * l * DBL_EPSILON < 1))
        return 0;
    }
    if (measured) {
      size_t t = 0;
      for (size_t i = p - 1; i < l; ++i)
        for (size_t j = p - 1; j <= i; ++j)
          measured[t++] = inv[i * l + j] * (i == p - 1 ? norm : 1) *
                          (j == p - 1 ? norm : 1);
    }
  }
  ICE_V3_FOR(j, l) u[j] = ice_cs_dot(inv + j * l, rhs, l);
  return 1;
}
/* Joint, unpenalised Fisher scoring. All design columns (including
   nuisance terms) enter the same inverse before marginalisation. */
static inline int ice_cs_update(const ice_cs_input *in, size_t g, const double *q,
                              const double *z, size_t k, const double *old,
                              double *out, ice_cs_row *row, size_t screen,
                              double norm, double *scores,
                              const ice_cs_table *tab, int correct) {
  size_t n = in->N, p = in->P, l = p + k, obs = 0;
  double a[ICE_CS_D * ICE_CS_D] = {0}, v[ICE_CS_D * ICE_CS_D],
                      rhs[ICE_CS_D] = {0}, x[ICE_CS_D], pearson = 0;
  ICE_V3_FOR(r, n) {
    double y = ice_cs_y(in, g, r), m = ice_cs_eta(in, q, z, old, r, k), u;
    double var = ice_cs_var(in, g, r), w;
    if (correct) {
      /* Correct the Fisher step with the observed score Jacobian.
         Expected information can overshoot on sparsely detected rows.
         The final covariance always uses the expected information. */
      if (isfinite(y)) {
        w = 1 / var;
        u = (y - m) * w;
      } else {
        ice_cs_dpc d = in->dpc[r];
        ice_cs_moment mom =
            ice_cs_lookup(tab, d.a + d.b * m, d.b * sqrt(var), d.pi);
        if (tab && tab->retention)
          mom = ice_cs_thinned(mom, tab->retention[g]);
        u = mom.score / sqrt(var);
        w = fmax(0, mom.curvature) / var;
      }
    } else
      w = ice_cs_score(y, m, var, in->dpc[r], tab, &u, g);
    if (scores) {
      scores[r] = u / sqrt(w);
      continue;
    }
    if (row) {
      obs += !!isfinite(y);
      pearson += u * u / w;
    }
    ICE_V3_FOR(j, p) x[j] = q[r * p + j];
    ICE_V3_FOR(j, k) x[j + p] = z[r * ICE_CS_K + j];
    ICE_V3_FOR(j, l) {
      rhs[j] += u * x[j];
      double wx = w * x[j];
      ICE_V3_FOR(t, j + 1) a[j * l + t] += wx * x[t];
    }
  }
  if (scores)
    return 1;
  ICE_V3_FOR(j, l) ICE_V3_FOR(t, j) a[t * l + j] = a[j * l + t];
  if (!ice_cs_inv(a, v, l))
    return 0;
  if (out) {
    double change[ICE_CS_D], mx = 0;
    ICE_V3_FOR(j, l) change[j] = ice_cs_dot(v + j * l, rhs, l);
    ICE_V3_FOR(r, n) {
      double t =
          fabs(ice_cs_eta(in, q, z, change, r, k)) / sqrt(ice_cs_var(in, g, r));
      if (t > mx)
        mx = t;
    }
    ICE_V3_FOR(j, l) out[j] = old[j] + change[j] / fmax(1, mx / 2);
  }
  if (row) {
    row->edf = k;
    double cost = k ? (double)k * (n - p - k) / screen : 0;
    row->nu = fmax(0, (double)obs - l - cost);
    row->phi = pearson / fmax(1, (double)n - l - cost);
    row->delta = norm * old[p - 1];
    row->se = norm * sqrt(v[(p - 1) * l + p - 1]);
    ICE_V3_FOR(j, k) {
      row->gamma[j] = old[p + j];
      row->cross[j] = norm * v[(p + j) * l + p - 1];
      ICE_V3_FOR(t, k) row->cov[j * k + t] = v[(p + j) * l + p + t];
    }
  }
  return 1;
}
static inline int ice_cs_step(const ice_cs_input *in, size_t g, const double *q,
                              const double *z, size_t k, const double *old,
                              double *out, ice_cs_row *row, size_t screen,
                              double norm, double *scores,
                              const ice_cs_table *tab) {
  return ice_cs_update(in, g, q, z, k, old, out, row, screen, norm, scores, tab, 0);
}
/* Quasi-likelihood EB on the Pearson scale. Unit mean prior from the
   supplied working variance; estimate excess variation by moments.
   Never count prior precision as observed runs. */
static inline void ice_cs_moderate(ice_cs_row *r, size_t G, size_t k) {
  double excess = 0;
  size_t n = 0;
  ICE_V3_FOR(g, G) if (r[g].nu > 0) {
    double e = r[g].phi - 1;
    excess += (e * e - 2 / r[g].nu) / (1 + 2 / r[g].nu);
    n++;
  }
  double prior = 4 + 2 / fmax(1e-8, excess / (n ? n : 1));
  ICE_V3_FOR(g, G) {
    ice_cs_row *t = r + g;
    double scale = (prior - 2 + t->nu * t->phi) / (prior - 2 + t->nu);
    t->prior_df = prior;
    t->se *= sqrt(scale);
    ICE_V3_FOR(j, k) t->cross[j] *= scale;
    ICE_V3_FOR(j, k * k) t->cov[j] *= scale;
    ICE_V3_FOR(j, (k + 1) * (k + 2) / 2) t->measured[j] *= scale;
  }
}
static inline void ice_cs_rotate(const ice_cs_input *in, const double *h,
                                 double *z, double *tmp, size_t k, double *b) {
  size_t n = in->N, p = in->P, d = n - p;
  double a[ICE_CS_K * ICE_CS_K], v[ICE_CS_K * ICE_CS_K], e[ICE_CS_K],
      rmat[ICE_CS_K * ICE_CS_K];
  ICE_V3_FOR(j, k) {
    double *x = tmp + j * n;
    ice_cs_reflect(x, h, n, p, 0);
    memset(x, 0, p * sizeof *x);
    ice_cs_reflect(x, h, n, p, 1);
    ICE_V3_FOR(i, j + 1)
    a[i * k + j] = a[j * k + i] = ice_cs_dot(tmp + i * n, x, n);
  }
  ice_cs_eig(a, v, e, k);
  ICE_V3_FOR(j, k) {
    double scale = sqrt(d / fmax(1e-24, e[j]));
    ICE_V3_FOR(i, n) {
      double s = 0;
      ICE_V3_FOR(t, k) s += v[j * k + t] * tmp[t * n + i];
      z[i * ICE_CS_K + j] = s * scale;
    }
    size_t pivot = 0;
    ICE_V3_FOR(i, n)
    if (fabs(z[i * ICE_CS_K + j]) > fabs(z[pivot * ICE_CS_K + j]))
      pivot = i;
    if (z[pivot * ICE_CS_K + j] < 0) {
      scale = -scale;
      ICE_V3_FOR(i, n) z[i * ICE_CS_K + j] *= -1;
    }
    ICE_V3_FOR(t, k) rmat[j * k + t] = v[j * k + t] / scale;
  }
  ICE_V3_FOR(g, in->G) {
    double t[ICE_CS_K], *u = b + g * ICE_CS_D + p;
    ICE_V3_FOR(j, k) t[j] = ice_cs_dot(u, rmat + j * k, k);
    memcpy(u, t, k * sizeof *u);
  }
}
/* Direct GH15 probability for comparing separated stationary points.
   Integrate the missing tail itself to preserve small probabilities. */
static inline double ice_cs_miss15(double a, double b, double pi) {
  static const double x[] = {0, .7991290683245481, 1.6067100690287297,
      2.432436827009758, 3.289082424398767, 4.1962077112690155,
      5.190093591304782, 6.3639478888298395};
  static const double w[] = {.3182595182595182, .2324622936097323,
      .08941779539984439, .017365774492137616, .0015673575035499558,
      .00005642146405189015, 5.975419597920582e-7, 8.589649899633293e-10};
  double q = 0;
  for (int j = -7; j <= 7; j++) {
    double z = a + b * (j < 0 ? -x[-j] : x[j]), e = exp(-fabs(z));
    q += w[abs(j)] * (z < 0 ? 1 : e) / (1 + e);
  }
  return (1 - pi) + pi * q;
}
/* The missing score for slope b is bounded by 0 and -b. With at
   least one observation this brackets a root about the weighted mean.
   Safeguard Newton with bisection. Use direct quadrature for convergence,
   observed curvature for steps and expected information for the SE.
   A common curve and variance need only one integration per iteration. */
static inline int ice_cs_cell(const ice_cs_input *in, size_t g, size_t cell,
                              const double *groups, int common, double tau,
                              double *mu, double *info) {
  double precision = 0, sum = 0, lower = 0, upper = 0;
  double convexity = 0, transition = 0;
  int partial = 0;
  size_t missing = 0, count = 0;
  ICE_V3_FOR(i, in->N) {
    if ((size_t)groups[i] != cell) continue;
    count++;
    double y = ice_cs_y(in, g, i);
    if (isfinite(y)) {
      double w = common ? 1 : 1 / ice_cs_var(in, g, i);
      precision += w;
      sum += w * y;
    } else {
      missing++;
      ice_cs_dpc d = in->dpc[i];
      partial |= tau * d.pi < 1;
      convexity += .25 * d.b * d.b;
      transition -= .25 * d.a * d.b;
      lower -= fmax(0, d.b);
      upper -= fmin(0, d.b);
    }
  }
  if (!precision) return 0; /* empty arm */
  if (common) {
    sum /= ice_cs_var(in, g, 0);
    precision /= ice_cs_var(in, g, 0);
  }
  double mean = sum / precision;
  /* A dropout floor can introduce a second mode. The log of a mixture
     of logistic tails and a constant has second derivative at most b^2/4
     (variance of component scores in an interval of width |b|). Skip
     multi-start when the observed Gaussian precision dominates this. */
  int scan = partial && convexity > precision;
  double best = -INFINITY;
  *mu = *info = NAN;
  ICE_V3_FOR(start, (scan ? 7u : 1u)) {
    double lo = mean + lower / precision, hi = mean + upper / precision;
    double u = mean;
    if (start == 1) {
      /* The score bounds can be very wide. Seed the censoring branch
         at the slope-squared weighted mean of the logistic midpoints. */
      u = transition / convexity;
      if (!(u > lo && u < hi)) continue;
    } else if (start > 1) {
      u = lo + .25 * (start - 2) * (hi - lo);
      if (u == mean) continue;
    }
    ICE_V3_FOR(it, 80) {
      double score = precision * (mean - u), h = precision;
      double fisher = 0;
      ICE_V3_FOR(i, (common ? 1 : in->N)) {
        if (!common && (size_t)groups[i] != cell) continue;
        double var = ice_cs_var(in, g, i), sd = sqrt(var);
        ice_cs_dpc d = in->dpc[i];
        ice_cs_moment m = ice_cs_thinned(
            ice_cs_integrate(d.a + d.b * u, d.b * sd, d.pi), tau);
        fisher += (common ? count : 1) * m.info / var;
        if (common || !isfinite(ice_cs_y(in, g, i))) {
          double mult = common ? missing : 1;
          score += mult * m.score / sd;
          h += mult * m.curvature / var;
        }
      }
      if (!isfinite(score)) break;
      if (fabs(score) <= 1e-12 * sqrt(precision) + 16 * DBL_EPSILON * fabs(sum)) {
        if (!(fisher > 0 && isfinite(fisher)) || h < 0) break;
        if (!scan) {
          *mu = u;
          *info = fisher;
          return 1;
        }
        /* Observed Gaussian terms up to a constant plus log P(missing). */
        double ll = -.5 * precision * (mean - u) * (mean - u);
        ICE_V3_FOR(i, (common ? 1 : in->N)) {
          if (!common && ((size_t)groups[i] != cell || isfinite(ice_cs_y(in, g, i))))
            continue;
          ice_cs_dpc d = in->dpc[i];
          double sd = sqrt(ice_cs_var(in, g, i));
          ll += (common ? missing : 1) *
                log(ice_cs_miss15(d.a + d.b * u, d.b * sd, tau * d.pi));
        }
        if (ll > best) {
          best = ll;
          *mu = u;
          *info = fisher;
        }
        break;
      }
      if (score > 0)
        lo = u;
      else
        hi = u;
      double next = h > 0 ? u + score / h : lo;
      /* A full Newton step from a flat tail can jump over a mode. */
      if (scan && fabs(next - u) > .5 * (hi - lo)) next = lo;
      u = next > lo && next < hi ? next : lo + (hi - lo) / 2;
    }
  }
  return isfinite(best) ? 1 : -1;
}
/* Parallel analysis. Maximum leading Ritz root of 19 independent
   row-normalised Gaussian nulls with the same dimensions and Krylov cap.
   Reuse S after extracting the observed roots. */
static inline double ice_cs_parallel(double *S, size_t m, size_t d, size_t cap) {
  double top = 0, e[ICE_CS_K];
  uint64_t seed = 18203;
  ICE_V3_FOR(rep, 19) {
    ICE_V3_FOR(i, m) {
      double *s = S + i*d;
      for (size_t j = 0; j < d; j += 2) {
        double u = ((ice_cs_mix(seed++) >> 12) + .5) * 0x1p-52;
        double v = (ice_cs_mix(seed++) >> 11) * 0x1p-53;
        double a = sqrt(-2*log(u)), b = 6.283185307179586*v;
        s[j] = a*cos(b);
        if (j+1 < d)
          s[j+1] = a*sin(b);
      }
      double scale = sqrt(d/ice_cs_dot(s, s, d));
      ICE_V3_FOR(j, d) s[j] *= scale;
    }
    if (!ice_cs_spectrum(S, m, d, cap, e, NULL))
      return NAN;
    top = fmax(top, e[0]);
  }
  return top;
}

/* On a no-op, neither Z nor the caller's final inference is modified.
   base is a separate optional diagnostic for the unadjusted screen. */
static inline int ice_cs_fit_options_receipt(const ice_cs_input *in, double *zout,
                                  ice_cs_row *rows, ice_cs_row *base,
                                  ice_cs_meta *M, const ice_cs_grid *grid,
                                  int premoderated, const double *retention,
                                  ice_cs_mode anchor_mode, double *receipt);

static inline int ice_cs_fit_options(const ice_cs_input *in, double *zout,
                                  ice_cs_row *rows, ice_cs_row *base,
                                  ice_cs_meta *M, const ice_cs_grid *grid,
                                  int premoderated, const double *retention,
                                  ice_cs_mode anchor_mode) {
  return ice_cs_fit_options_receipt(
      in, zout, rows, base, M, grid, premoderated,
      retention, anchor_mode, NULL);
}

static inline int ice_cs_fit_options_receipt(const ice_cs_input *in, double *zout,
                                  ice_cs_row *rows, ice_cs_row *base,
                                  ice_cs_meta *M, const ice_cs_grid *grid,
                                  int premoderated, const double *retention,
                                  ice_cs_mode anchor_mode, double *receipt) {
  size_t G = in->G, n = in->N, p = in->P;
  memset(M, 0, sizeof *M);
  if (!p || p > ICE_CS_P || p > n || !G ||
      G > SIZE_MAX / (sizeof(double) * ICE_CS_D) ||
      n > SIZE_MAX / (sizeof(double) * ICE_CS_D) ||
      G > SIZE_MAX / sizeof(double) / n)
    return -1;
  size_t d = n - p;
  size_t cap = d < 6 ? 0 : (d - 4) / 2;
  if (cap > in->cap)
    cap = in->cap;
  if (cap > ICE_CS_K)
    cap = ICE_CS_K;
  ICE_V3_FOR(i, n) {
    ice_cs_dpc a = in->dpc[i];
    if (!isfinite(a.a) || !isfinite(a.b) || !(a.pi > 0 && a.pi <= 1))
      return -1;
  }
  ICE_V3_FOR(g, G) ICE_V3_FOR(i, n) {
    double variance = ice_cs_var(in, g, i);
    if (!(variance > 0) || !isfinite(variance) ||
        fabs(in->dpc[i].b) * sqrt(variance) > 128)
      return -1;
  }
  int result = -1;
  double *h = calloc(n * p, sizeof(double)), *q = calloc(n * p, sizeof(double)),
         *b = calloc(G * ICE_CS_D, sizeof(double)),
         *next = calloc(G * ICE_CS_D, sizeof(double)),
         *z = calloc(n * ICE_CS_K, sizeof(double)),
         *tmp = calloc(n * (cap + 1), sizeof(double)), *S = NULL;
  size_t *idx = calloc(G, sizeof(size_t));
  unsigned char *valid = calloc(G, 1);
  if (!h || !q || !b || !next || !z || !tmp || !idx || !valid)
    goto end;
  double norm = ice_cs_qr(in, h, q);
  if (!isfinite(norm) || !norm)
    goto end;
  M->contrast_scale = norm * sqrt((double)d);
  size_t m = 0;
  ICE_V3_FOR(g, G) {
    if (anchor_mode == ice_cs_anchor_factors && (!in->controls || !in->controls[g]))
      continue;
    size_t obs = 0;
    ICE_V3_FOR(i, n) obs += !!isfinite(ice_cs_y(in, g, i));
    if (in->peptides[g] >= 2 && obs >= p + 4 && obs * 20 >= 7 * n)
      idx[m++] = g;
  }
  if (m < 50)
    cap = 0;
  /* Uniform reservoir over screened proteins. Stable protein order. */
  if (n > 256 && m > 1024) {
    for (size_t i = 1024; i < m; i++) {
      size_t j = ice_cs_mix(i) % (i + 1);
      if (j < 1024)
        idx[j] = idx[i];
    }
    m = 1024;
  }
  ice_cs_table table;
  ice_cs_tabulate(&table, in->dpc[0].b * sqrt(ice_cs_var(in, m ? idx[0] : 0, 0)),
                  in->dpc[0].pi);
  /* Complete synthetic and spike-in profiles often supply a constant
     detection probability beyond the interpolation grid. Cache its
     exact quadrature once. */
  if (in->dpc[0].b == 0 && fabs(in->dpc[0].a) >= 16) {
    table.constant_a = in->dpc[0].a;
    table.constant = ice_cs_integrate(table.constant_a, 0, table.pi);
  }
  if (receipt) {
    receipt[0] = table.b;
    receipt[1] = grid != NULL;
    receipt[5+G*(n+2)] = table.pi;
    ICE_V3_FOR(g, G) {
      double *dest = receipt + 5 + g*(n+2);
      dest[0] = retention ? retention[g] : 1;
      ICE_V3_FOR(i, n) dest[2+i] = ice_cs_var(in, g, i);
    }
  }
  table.grid = grid;
  table.retention = retention;
  /* A saturated design has one independent mean per distinct row,
     regardless of the coding of those rows. */
  size_t first[ICE_CS_P], cells = 0;
  int common = 1;
  ICE_V3_FOR(i, n) {
    if (in->dpc[i].a != in->dpc[0].a || in->dpc[i].b != in->dpc[0].b ||
        in->dpc[i].pi != in->dpc[0].pi)
      common = 0;
    size_t j = 0;
    for (; j < cells; j++) {
      size_t t = 0;
      while (t < p && in->x[i*p + t] == in->x[first[j]*p + t]) t++;
      if (t == p) break;
    }
    if (j == cells) {
      if (cells == p) {
        cells = 0;
        break;
      }
      first[cells++] = i;
    }
    tmp[i] = (double)j;
  }
  ice_cs_table exact = {.b = NAN, .retention = retention};
  if (cap)
    S = calloc(m * n, sizeof(double));
  if (cap && !S)
    goto end;
  ICE_V3_PAR
  ICE_V3_FOR(g, G) {
    double *u = b + g * ICE_CS_D, *v = next + g * ICE_CS_D;
    if (base)
      memset(base + g, 0, sizeof *base);
    if (cells == p) {
      double counts[ICE_CS_P] = {0}, obs = 0, vv = 0, rank = 0;
      int uniform = common;
      ICE_V3_FOR(i, n) {
        counts[(size_t)tmp[i]]++;
        obs += !!isfinite(ice_cs_y(in, g, i));
        uniform &= ice_cs_var(in, g, i) == ice_cs_var(in, g, 0);
      }
      int ok = 1;
      ICE_V3_FOR(j, p) {
        const double *axis = q + first[j] * p;
        double weight = counts[j] * axis[p - 1], mu, info;
        int fit = ice_cs_cell(in, g, j, tmp, uniform, retention ? retention[g] : 1,
                              &mu, &info);
        if (fit <= 0) {
          /* An empty nuisance arm need not invalidate a different mean. */
          if (fit < 0 || fabs(weight) > 1e-12 * sqrt(counts[j]))
            ok = 0;
          continue;
        }
        rank++;
        ICE_V3_FOR(t, p) u[t] += axis[t] * counts[j] * mu;
        vv += weight * weight / info;
      }
      if (ok && base) {
        base[g].delta = u[p - 1] * norm;
        base[g].se = norm * sqrt(vv);
        base[g].nu = obs - rank;
      }
      valid[g] = ok;
      continue;
    }
    /* Observed WLS supplies a finite starting point and catches separated
       cells before a vanishing tail score can mimic convergence. Use the
       clipped observed Hessian and limit the step to two residual SDs.
       Switch off interpolation before checking the final Newton step. */
    int linear;
    if (!ice_cs_wls(in, g, q, z, 0, u, &linear, norm, NULL))
      continue;
    int converged = linear, direct = 0;
    for (int it = 0; !converged && it < 100; it++) {
      if (!ice_cs_update(in, g, q, z, 0, u, v, NULL, m, norm, NULL,
                         direct ? &exact : &table, 1))
        break;
      double mx = 0;
      ICE_V3_FOR(j, p) {
        double step = fabs(v[j] - u[j]);
        mx = isfinite(step) ? fmax(mx, step) : INFINITY;
        u[j] = v[j];
      }
      if (!isfinite(mx))
        break;
      converged = direct && mx < 1e-11;
      if (mx < 1e-4 || it >= 10)
        direct = 1;
    }
    if (converged && (!base || ice_cs_step(in, g, q, z, 0, u, NULL, base + g,
                                           m, norm, NULL, &table)))
      valid[g] = 1;
  }
  size_t kept = 0;
  ICE_V3_FOR(i, m) if (valid[idx[i]]) idx[kept++] = idx[i];
  m = kept;
  M->screen = m;
  if (anchor_mode == ice_cs_anchor_factors && m < 50) {
    result = -3;
    goto end;
  }
  if (m < 50)
    cap = 0;
  if (!cap) {
    result = 0;
    goto end;
  }
  /* Reuse the spectrum buffer for full-length Householder work rows. */
  ICE_V3_PAR
  ICE_V3_FOR(l, m) {
    size_t g = idx[l];
    double *s = S + l * n;
    ice_cs_step(in, g, q, z, 0, b + g * ICE_CS_D, NULL, NULL, m, norm, s,
                &table);
    ice_cs_reflect(s, h, n, p, 0);
    double f = sqrt(d / fmax(1e-30, ice_cs_dot(s + p, s + p, d)));
    ICE_V3_FOR(i, d) s[i] = s[p + i] * f;
  }
  ICE_V3_FOR(l, m) memmove(S + l * d, S + l * n, d * sizeof(double));
  double total = ice_cs_dot(S, S, m * d);
  if (!ice_cs_spectrum(S, m, d, cap, M->eig, tmp))
    goto end;
  if (anchor_mode == ice_cs_pa_eb) {
    M->pa[0] = ice_cs_parallel(S, m, d, cap);
    if (!isfinite(M->pa[0]))
      goto end;
  }
  free(S);
  S = NULL;
  size_t k = 0;
  /* Compare to the edge under a row-normalised isotropic null.
     Retain total variance in the edge (conservative after deflation). */
  double edge = 1 + sqrt((double)d / m);
  ICE_V3_FOR(j, cap) {
    M->mp[j] = (1 + 2 * pow(m, -2. / 3)) * total / d * edge * edge;
    if (M->eig[j] > (anchor_mode == ice_cs_pa_eb ? M->pa[0] : 1.05 * M->mp[j]))
      k++;
  }
  M->k = k;
  if (!k) {
    result = 0;
    goto end;
  }
  if (!rows || !zout)
    goto end;
  for (size_t j = k; j-- > 0;) {
    memmove(tmp + j * n + p, tmp + j * d, d * sizeof(double));
    memset(tmp + j * n, 0, p * sizeof(double));
    ice_cs_reflect(tmp + j * n, h, n, p, 1);
    ICE_V3_FOR(i, n) z[i * ICE_CS_K + j] = sqrt(d) * tmp[j * n + i];
  }
  ICE_V3_FOR(it, 4) {
    ICE_V3_PAR
    ICE_V3_FOR(ii, m) {
      size_t g = idx[ii];
      if (!ice_cs_step(in, g, q, z, k, b + g * ICE_CS_D, next + g * ICE_CS_D,
                       NULL, m, norm, NULL, &table))
        memcpy(next + g * ICE_CS_D, b + g * ICE_CS_D,
               ICE_CS_D * sizeof(double));
    }
    ICE_V3_PAR
    ICE_V3_FOR(r, n) {
      double a[ICE_CS_K * ICE_CS_K] = {0}, v[ICE_CS_K * ICE_CS_K],
                          rhs[ICE_CS_K] = {0};
      ICE_V3_FOR(j, k) a[j * k + j] = 1;
      ICE_V3_FOR(l, m) {
        size_t g = idx[l];
        double eta = ice_cs_eta(in, q, z, b + g * ICE_CS_D, r, k), u,
               w = ice_cs_score(ice_cs_y(in, g, r), eta, ice_cs_var(in, g, r),
                                in->dpc[r], &table, &u, g);
        double *coef = next + g * ICE_CS_D,
               t = u + w * (eta - ice_cs_dot(coef, q + r * p, p));
        ICE_V3_FOR(j, k) {
          rhs[j] += t * coef[p + j];
          ICE_V3_FOR(s, k) a[j * k + s] += w * coef[p + j] * coef[p + s];
        }
      }
      int ok = ice_cs_inv(a, v, k);
      ICE_V3_FOR(j, k) tmp[j * n + r] = ok ? ice_cs_dot(v + j * k, rhs, k) : 0;
    }
    double *swap = b;
    b = next;
    next = swap;
    ice_cs_rotate(in, h, z, tmp, k, b);
  }
  ICE_V3_PAR
  ICE_V3_FOR(g, G) {
    double *u = b + g * ICE_CS_D, *v = next + g * ICE_CS_D;
    int linear;
    memset(rows + g, 0, sizeof *rows);
    /* Selective Theorem 4 variance floor: apply measured-design floor when
       protein-specific thinning (retention[g] < 1) is active, preserving MNAR
       censoring Fisher information on unthinned (retention[g] == 1) rows. */
    double *bound = retention && retention[g] < 1 ? rows[g].measured : NULL;
    if (!valid[g] || !ice_cs_wls(in, g, q, z, k, u, &linear, norm, bound))
      continue;
    int converged = linear;
    for (int it = 0; !linear && it < (retention ? 100 : 25); it++) {
      if (!ice_cs_update(in, g, q, z, k, u, v, NULL, m, norm, NULL, &table, it > 0))
        break;
      double step = 0;
      ICE_V3_FOR(j, p + k) {
        step = fmax(step, fabs(v[j] - u[j]));
        u[j] = v[j];
      }
      if (step < 1e-11) {
        converged = 1;
        break;
      }
    }
    if (!converged)
      continue;
    ice_cs_step(in, g, q, z, k, u, NULL, rows + g, m, norm, NULL, &table);
  }
  if (!premoderated)
    ice_cs_moderate(rows, G, k);
  memcpy(zout, z, n * ICE_CS_K * sizeof(double));
  result = (int)k;
end:
  free(h);
  free(q);
  free(b);
  free(next);
  free(z);
  free(tmp);
  free(idx);
  free(valid);
  free(S);
  return result;
}
static inline int ice_cs_fit_grid(const ice_cs_input *in, double *zout,
                                  ice_cs_row *rows, ice_cs_row *base,
                                  ice_cs_meta *M, const ice_cs_grid *grid,
                                  int premoderated, const double *retention) {
  return ice_cs_fit_options(in, zout, rows, base, M, grid, premoderated,
                            retention, ice_cs_auto);
}
static inline int ice_cs_fit(const ice_cs_input *in, double *zout,
                             ice_cs_row *rows, ice_cs_row *base,
                             ice_cs_meta *M) {
  return ice_cs_fit_grid(in, zout, rows, base, M, NULL, 0, NULL);
}
/* Known-null controls. Solve corrected, fixed-weight normal equations.
   inv is the inverse corrected Gram. Hold Fisher blocks and factors fixed.
   Control rows must be independent across proteins for this delta covariance.
   An unidentified direction is an error, never permission to fall back to auto. */
static inline int ice_cs_anchor(size_t G, size_t k, const ice_cs_row *rows,
                                const unsigned char *control_mask,
                                ice_cs_meta *m, double *inv) {
  double A[ICE_CS_K * ICE_CS_K] = {0}, rhs[ICE_CS_K] = {0},
         V[ICE_CS_K * ICE_CS_K], e[ICE_CS_K];
  if (!control_mask || !k || k > ICE_CS_K)
    return -3;
  m->core = 0;
  ICE_V3_FOR(g, G) {
    const ice_cs_row *r = rows + g;
    if (!control_mask[g] || !(r->se > 0 && r->nu > 0))
      continue;
    double w = 1 / (r->se * r->se);
    ++m->core;
    ICE_V3_FOR(i, k) {
      rhs[i] += w * (r->gamma[i] * r->delta - r->cross[i]);
      ICE_V3_FOR(j, k)
      A[i*k+j] += w * (r->gamma[i] * r->gamma[j] - r->cov[i*k+j]);
    }
  }
  if (m->core < k + 2)
    return -3;
  memcpy(V, A, k*k*sizeof(double));
  double U[ICE_CS_K * ICE_CS_K];
  ice_cs_eig(V, U, e, k);
  if (!(e[0] > 0 && e[k-1] > 1e-10 * e[0]) || !ice_cs_inv(A, inv, k))
    return -3;
  m->modal = 0;
  m->omega = 1;
  ICE_V3_FOR(i, k) {
    m->alpha[i] = ice_cs_dot(inv + i*k, rhs, k);
    if (!isfinite(m->alpha[i]))
      return -3;
  }
  memset(m->va, 0, sizeof m->va);
  ICE_V3_FOR(g, G) {
    const ice_cs_row *r = rows + g;
    if (!control_mask[g] || !(r->se > 0 && r->nu > 0))
      continue;
    double u = r->delta - ice_cs_dot(r->gamma, m->alpha, k);
    m->modal += fabs(u) <= 2.5 * r->se;
    /* J_i = [v_i, u w inv_i - v_i alpha'], v = w inv gamma.
       Contract J C J' including both off-diagonal Fisher blocks. */
    double v[ICE_CS_K], B[ICE_CS_K * ICE_CS_K], w = 1 / (r->se * r->se);
    ICE_V3_FOR(i, k) {
      v[i] = w * ice_cs_dot(inv + i*k, r->gamma, k);
      ICE_V3_FOR(j, k)
      B[i*k+j] = u*w*inv[i*k+j] - v[i]*m->alpha[j];
    }
    ICE_V3_FOR(i, k) {
      double t[ICE_CS_K];
      ICE_V3_FOR(j, k) t[j] = ice_cs_dot(B+i*k, r->cov+j*k, k);
      ICE_V3_FOR(j, i+1) {
        m->va[i*k+j] += v[i]*v[j]/w + v[i]*ice_cs_dot(B+j*k, r->cross, k)
                        + v[j]*ice_cs_dot(B+i*k, r->cross, k)
                        + ice_cs_dot(t, B+j*k, k);
        m->va[j*k+i] = m->va[i*k+j];
      }
    }
  }
  m->modal /= m->core;
  memcpy(V, m->va, k*k*sizeof(double));
  if (!ice_cs_inv(V, U, k))
    return -3;
  m->T2 = 0;
  ICE_V3_FOR(i, k) m->T2 += m->alpha[i]*ice_cs_dot(U+i*k, m->alpha, k);
  return isfinite(m->T2) && m->T2 >= 0 ? 0 : -3;
}

/* Z'Z=dI, Z'X=0. For the unit contrast axis q the aligned column is
   Z_j + q omega alpha_j / norm, norm^2=c'(X'X)^-1 c. Partial R^2
   conditions on nuisance columns. The joint measure is rotation invariant. */
static inline void ice_cs_risk(ice_cs_meta *m) {
  double sum = 0;
  m->max_r2_x = 0;
  ICE_V3_FOR(j, m->k) {
    double a = m->omega * m->alpha[j] / m->contrast_scale;
    m->r2_x[j] = a*a / (1 + a*a);
    m->max_r2_x = fmax(m->max_r2_x, m->r2_x[j]);
    sum += a*a;
  }
  m->joint_r2_x = sum / (1 + sum);
  m->absorption_risk = m->joint_r2_x >= .10;
}
/* Theorem 8(c), unit weights on testable targets. Condition on the
   fitted alignment. A non-positive baseline cannot support a ratio. */
typedef struct {
  double baseline, removed;
  size_t count;
} ice_cs_energy;

static inline void ice_cs_accumulate(ice_cs_energy *e, double delta, double var,
                                     double shift, double cross, double noise) {
  e->baseline += delta * delta - var;
  e->removed += 2 * (delta * shift - cross) - (shift * shift - noise);
  ++e->count;
}

static inline double ice_cs_attenuation(ice_cs_energy e) {
  if (!e.count || !(e.baseline >= 1e-30 * e.count) ||
      !isfinite(e.baseline) || !isfinite(e.removed))
    return NAN;
  return 1 - sqrt(1 - fmin(1, fmax(0, e.removed / e.baseline)));
}

/* The expected Fisher matrix averages over detection patterns. Under
   dropout misspecification a censored visit can contribute almost no
   local curvature yet carry substantial expected precision. Bound the
   final variance below by the same delta method on measured rows.
   For C = cov(delta,gamma) this is a' C a + omega^2 times
   (gamma' Va gamma + tr(Va Cgg)), a = (1,-omega alpha). */
static inline double ice_cs_measured_var(const ice_cs_row *r, size_t k,
                                         const double *alpha, const double *va,
                                         double omega) {
  double a[ICE_CS_K + 1] = {1}, s = 0;
  ICE_V3_FOR(i, k) a[i + 1] = -omega * alpha[i];
  size_t t = 0;
  ICE_V3_FOR(i, k + 1) ICE_V3_FOR(j, i + 1) {
    double c = r->measured[t++], v = c * a[i] * a[j];
    if (j && omega > 0)
      v += omega * omega * va[(i - 1) * k + j - 1] *
           (c + r->gamma[i - 1] * r->gamma[j - 1]);
    s += i == j ? v : 2 * v;
  }
  return s;
}

/* Shorth: select the elemental fit with narrowest centred half-sample
   residual interval. Finite deterministic search, no breakdown guarantee. */
static inline int ice_cs_adjust(const ice_cs_input *in, const ice_cs_row *rows,
                                ice_cs_meta *M, ice_cs_mode mode,
                                double random_scale, double *out) {
  static const double chi[] = {0,         6.634897,  9.210340,  11.344867,
                               13.276704, 15.086272, 16.811894, 18.475307,
                               20.090235, 21.665994, 23.209251, 24.724970,
                               26.216967, 27.688250, 29.141238, 30.577914};
  size_t G = in->G, k = M->k, n = in->N, m = 0;
  if (!k)
    return 0;
  int anchored = mode == ice_cs_anchor_align || mode == ice_cs_anchor_factors;
  size_t *id = calloc(G, sizeof(size_t));
  double *res = calloc(G, sizeof(double));
  if (!id || !res) {
    free(id);
    free(res);
    return -1;
  }
  double alpha[ICE_CS_K] = {0}, cov[ICE_CS_K * ICE_CS_K] = {0},
         a[ICE_CS_K * ICE_CS_K], inv[ICE_CS_K * ICE_CS_K], rhs[ICE_CS_K],
         omega = 0;
  if (anchored) {
    int err = ice_cs_anchor(G, k, rows, in->controls, M, inv);
    if (err) {
      free(id);
      free(res);
      return err;
    }
    omega = 1;
    memcpy(alpha, M->alpha, sizeof alpha);
    memcpy(cov, M->va, sizeof cov);
    goto finish;
  }
  ICE_V3_FOR(g, G) {
    size_t count = 0;
    ICE_V3_FOR(i, n) count += !!isfinite(ice_cs_y(in, g, i));
    if (rows[g].se > 0 && rows[g].nu > 0 &&
        (mode == ice_cs_ruv ? (in->controls && in->controls[g])
                            : (count * 10 >= 7 * n && in->peptides[g] >= 2)))
      id[m++] = g;
  }
  if (mode == ice_cs_ruv && m < k + 2) {
    free(id);
    free(res);
    return -3;
  }
  M->core = m;
  M->T2 = M->modal = 0;
  if (mode != ice_cs_strict && m > k) {
    if (mode == ice_cs_auto || mode == ice_cs_pa_eb) {
      double best = DBL_MAX;
      ICE_V3_FOR(rep, 129) {
        double trial[ICE_CS_K] = {0};
        if (rep) {
          ICE_V3_FOR(j, k) {
            const ice_cs_row *r = rows + id[ice_cs_mix(rep * k + j) % m];
            memcpy(a + j * k, r->gamma, k * sizeof(double));
            rhs[j] = r->delta;
          }
          if (!ice_cs_inv(a, inv, k))
            continue;
          ICE_V3_FOR(j, k) trial[j] = ice_cs_dot(inv + j * k, rhs, k);
        }
        ICE_V3_FOR(i, m) {
          const ice_cs_row *r = rows + id[i];
          res[i] = fabs(r->delta - ice_cs_dot(r->gamma, trial, k)) / r->se;
        }
        qsort(res, m, sizeof(double), ice_cs_cmp);
        if (res[(m - 1) / 2] < best) {
          best = res[(m - 1) / 2];
          memcpy(alpha, trial, k * sizeof(double));
        }
      }
    }
    double meat[ICE_CS_K * ICE_CS_K], eig[ICE_CS_K], vec[ICE_CS_K * ICE_CS_K];
    ICE_V3_FOR(it, 60) {
      memset(a, 0, sizeof a);
      memset(rhs, 0, sizeof rhs);
      memset(meat, 0, sizeof meat);
      ICE_V3_FOR(i, m) {
        const ice_cs_row *r = rows + id[i];
        double u = r->delta - ice_cs_dot(r->gamma, alpha, k), s = r->se,
               t = fabs(u / s), f = fmax(0, 1 - t * t / (4.685 * 4.685)),
               w = (mode == ice_cs_ruv ? fmin(1, 1.345 / fmax(1e-15, t))
                                       : f * f) /
                   (s * s);
        double score[ICE_CS_K];
        ICE_V3_FOR(j, k) {
          rhs[j] += w * (r->delta * r->gamma[j] - r->cross[j]);
          score[j] = w * (u * r->gamma[j] - r->cross[j] +
                          ice_cs_dot(r->cov + j * k, alpha, k));
        }
        ICE_V3_FOR(j, k) ICE_V3_FOR(l, k) {
          a[j * k + l] += w * (r->gamma[j] * r->gamma[l] - r->cov[j * k + l]);
          meat[j * k + l] += score[j] * score[l];
        }
      }
      ice_cs_eig(a, vec, eig, k);
      if (eig[0] <= 0)
        goto finish;
      /* Corollary 8.1 applies to the control Gram in pooled RUV.
         Blind alignment retains its original rank rule. */
      double cutoff = mode == ice_cs_ruv ? eig[0] * pow((double)m, -0.25)
                                         : eig[0] / sqrt((double)m);
      ICE_V3_FOR(j, k) ICE_V3_FOR(l, k) {
        double t = 0;
        ICE_V3_FOR(s, k)
        if (eig[s] > cutoff)
          t += vec[s * k + j] * vec[s * k + l] / eig[s];
        inv[j * k + l] = t;
      }
      double diff = 0;
      ICE_V3_FOR(j, k) {
        double t = ice_cs_dot(inv + j * k, rhs, k);
        diff = fmax(diff, fabs(t - alpha[j]));
        alpha[j] = t;
      }
      if (diff < 1e-12)
        break;
    }
    ICE_V3_FOR(j, k)
    ICE_V3_FOR(l, k) a[j * k + l] = ice_cs_dot(inv + j * k, meat + l * k, k);
    ICE_V3_FOR(j, k)
    ICE_V3_FOR(l, k) cov[j * k + l] = ice_cs_dot(a + j * k, inv + l * k, k);
    ICE_V3_FOR(i, m) {
      const ice_cs_row *r = rows + id[i];
      if (fabs(r->delta - ice_cs_dot(r->gamma, alpha, k)) <= 2.5 * r->se)
        M->modal++;
    }
    M->modal /= m;
    memcpy(a, cov, k * k * sizeof(double));
    /* Use a pseudoinverse for the active loading space. */
    ice_cs_eig(a, vec, eig, k);
    if (eig[0] > 0) {
      memset(inv, 0, sizeof inv);
      ICE_V3_FOR(j, k)
      ICE_V3_FOR(l, k)
      ICE_V3_FOR(t, k)
      if (eig[t] > 1e-10 * eig[0]) inv[j * k + l] +=
          vec[t * k + j] * vec[t * k + l] / eig[t];
      ICE_V3_FOR(j, k) M->T2 += alpha[j] * ice_cs_dot(inv + j * k, alpha, k);
    }
    if (mode == ice_cs_ruv)
      omega = 1;
    else if (M->modal >= .55 && M->T2 > chi[k]) {
      double t = fmin(1, M->T2 / chi[k] - 1);
      omega = t * t * (3 - 2 * t);
    }
  }
finish:
  if (mode == ice_cs_ruv && !omega) {
    free(id);
    free(res);
    return -3;
  }
  /* Positive-part moment EB in the whitened alignment coordinates,
     on top of the modal gate. Hold the shrinkage fixed for inference. */
  if (mode == ice_cs_pa_eb && M->T2 > 0)
    omega *= fmax(0, 1 - k/M->T2);
  M->omega = omega;
  memcpy(M->alpha, alpha, sizeof alpha);
  memcpy(M->va, cov, sizeof cov);
  ice_cs_risk(M);
  ICE_V3_FOR(g, G) {
    const ice_cs_row *r = rows + g;
    double s = r->se * r->se;
    if (mode == ice_cs_strict)
      s += random_scale * ice_cs_dot(r->gamma, r->gamma, k);
    if (omega > 0) {
      ICE_V3_FOR(j, k) {
        s -= 2 * omega * r->cross[j] * alpha[j];
        s += omega * omega *
             (alpha[j] * ice_cs_dot(r->cov + j * k, alpha, k) +
              r->gamma[j] * ice_cs_dot(cov + j * k, r->gamma, k) +
              ice_cs_dot(cov + j * k, r->cov + j * k, k));
      }
    }
    if (r->measured[0] > 0 && r->nu > 0) {
      double floor_var = ice_cs_measured_var(r, k, alpha, cov, omega);
      if (mode == ice_cs_strict)
        floor_var += random_scale * ice_cs_dot(r->gamma, r->gamma, k);
      if (!(floor_var > 0) || !isfinite(floor_var))
        s = NAN;
      else if (floor_var > s)
        s = floor_var;
    }
    out[2 * g] = r->delta - omega * ice_cs_dot(r->gamma, alpha, k);
    out[2 * g + 1] = r->nu > 0 && r->se > 0 ? sqrt(s) : 0;
    if (anchored && in->controls[g])
      out[2*g] = out[2*g+1] = NAN;
  }
  free(id);
  free(res);
  return 0;
}
/* Do not credit more independent residual runs than a fully observed
   design could supply. Retain the unmoderated df separately in row.nu. */
static inline double ice_cs_test_df(const ice_cs_input *in,
                                    const ice_cs_meta *m,
                                    const ice_cs_row *row) {
  if (!(row->nu > 0))
    return 0;
  double full = (double)in->N - in->P - m->k;
  size_t used = in->N > 256 && m->screen > 1024 ? 1024 : m->screen;
  double cost = used ? full * m->k / used : 0;
  return fmax(0, fmin(full - cost, row->nu + row->prior_df));
}

#ifdef ICE_CSVA_NATIVE
/* Each row is already a protein. Fit one leave-one-out curve per run. */
static int ice_cs_curves(const double *y, size_t G, size_t n, ice_cs_dpc *d) {
  int *ix = malloc((G + 1) * sizeof(int));
  double *buf = malloc(3 * n * sizeof(double)), globals[4];
  int saturated, rc = -1;
  if (ix && buf) {
    for (size_t i = 0; i <= G; i++)
      ix[i] = (int)i;
    rc = fit_dpc_12start_v7_c(y, ix, ix + 1, y, (int)G, (int)G, (int)n, 1.3,
                              buf, buf + n, buf + 2 * n, globals, &saturated);
    if (!rc) {
      /* The leave-one-out fitter returns probit parameters. Both
         downstream engines use a logistic detection curve. */
      const double scale = sqrt(8 / 3.14159265358979323846);
      ICE_V3_FOR(i, n)
      d[i] = (ice_cs_dpc){scale * buf[i], scale * buf[n + i], 1 - buf[2 * n + i]};
    }
  }
  free(buf);
  free(ix);
  return rc;
}

/* Variance width is 1 or N. The existing DPC fitter requires canonical
   row-major Y. With supplied curves, read either layout in canonical
   order without allocating reordered protein matrices. Outputs are N x 15
   factors, eight G-vectors, nine scalars and N x 3 detection parameters. */
/* Optional extra[260]: max, joint, risk, PA cutoff, contrast scale,
   then 15 R^2, 15 unshrunk alpha and packed k by k Va at offset 35. */
int ice_csva_v41_c_receipt(size_t G, size_t n, size_t p, size_t cap, size_t min_df,
               int mode, int premoderated, size_t width, int layout,
               const int *order, const double *y, const double *x,
               const double *contrast, const double *variance,
               const double *curves, const int *peptides, const int *controls,
               double *z, double *out, double *meta, double *dpc, double *extra,
               double *attenuation, double *receipt);

int ice_csva_v41_c(size_t G, size_t n, size_t p, size_t cap, size_t min_df,
               int mode, int premoderated, size_t width, int layout,
               const int *order, const double *y, const double *x,
               const double *contrast, const double *variance,
               const double *curves, const int *peptides, const int *controls,
               double *z, double *out, double *meta, double *dpc, double *extra,
               double *attenuation) {
  return ice_csva_v41_c_receipt(
      G, n, p, cap, min_df, mode, premoderated,
      width, layout, order, y, x, contrast, variance,
      curves, peptides, controls, z, out, meta, dpc,
      extra, attenuation, NULL);
}

int ice_csva_v41_c_receipt(size_t G, size_t n, size_t p, size_t cap, size_t min_df,
               int mode, int premoderated, size_t width, int layout,
               const int *order, const double *y, const double *x,
               const double *contrast, const double *variance,
               const double *curves, const int *peptides, const int *controls,
               double *z, double *out, double *meta, double *dpc, double *extra,
               double *attenuation, double *receipt) {
  if (!G || G > INT_MAX || n < 2 || n > INT_MAX || !p || p > ICE_CS_P ||
      p > n || cap > ICE_CS_K || G > SIZE_MAX / sizeof(double) / n ||
      mode < 0 || mode > ice_cs_pa_eb || (width != 1 && width != n) || !y || !x ||
      !contrast || !peptides || !controls || !out || !z || !meta || !dpc)
    return -1;
  if (layout < 0 || layout > 3 || (!curves && ((layout & 1) || order)))
    return -1;
  if (order) {
    ICE_V3_FOR(i, n) if (order[i] < 0 || (size_t)order[i] >= n) return -1;
  }
  ICE_V3_FOR(i, n * p) if (!isfinite(x[i])) return -1;
  ICE_V3_FOR(i, p) if (!isfinite(contrast[i])) return -1;
  int rc = -1, variable = 0;
  ice_cs_dpc *d = calloc(n, sizeof *d);
  ice_cs_row *rows = calloc(G, sizeof *rows), *base = calloc(G, sizeof *base);
  size_t *pep = calloc(G, sizeof *pep);
  unsigned char *ctl = calloc(G, 1);
  double *buf = calloc(4 * G, sizeof(double)), *var = buf,
         *scratch = buf ? buf + G : NULL;
  ice_cs_grid *grid = NULL;
  ice_cs_meta m;
  if (!d || !rows || !base || !pep || !ctl || !buf)
    goto done;
  int guard = n - p < min_df;
  ice_cs_input in = {
      G, n,   p,   guard ? 0 : cap, y,     x,     contrast, variance,
      d, pep, ctl, width,           order, layout};
  size_t used = 0, nc = 0;
  ICE_V3_FOR(g, G) {
    if (peptides[g] < 0 || (controls[g] != 0 && controls[g] != 1))
      goto done;
    pep[g] = (size_t)peptides[g];
    ctl[g] = (unsigned char)controls[g];
    size_t count = 0;
    double mean = 0, ss = 0;
    ICE_V3_FOR(i, n) {
      double v = ice_cs_y(&in, g, i);
      if (isinf(v))
        goto done;
      if (isnan(v))
        continue;
      count++;
      if (!variance) {
        double dx = v - mean;
        mean += dx / count;
        ss += dx * (v - mean);
      }
    }
    nc += ctl[g] && count;
    out[6 * G + g] = (double)count;
    if (!variance && count > 1)
      scratch[used++] = var[g] = ss / (count - 1);
  }
  int anchored = mode == ice_cs_anchor_align || mode == ice_cs_anchor_factors;
  if ((mode == ice_cs_ruv || anchored) && !nc) {
    rc = -3;
    goto done;
  }
  if (!variance) {
    /* Five prior df on the median observed variance. No second Pearson EB. */
    double prior = used ? median_buf_size(scratch, used) : 1;
    ICE_V3_FOR(g, G) {
      double df = fmax(0, out[6 * G + g] - 1);
      var[g] = fmax(1e-6, (df * var[g] + 5 * prior) / (df + 5));
    }
    in.var = variance = var;
    in.var_stride = width = 1;
    premoderated = 1;
  }
  if (curves) {
    ICE_V3_FOR(i, n)
    d[i] = (ice_cs_dpc){curves[3 * i], curves[3 * i + 1], curves[3 * i + 2]};
  } else if (ice_cs_curves(y, G, n, d))
    goto done;
  double *retention = NULL;
  if (!curves && !ice_cs_balance(&in, d)) {
    retention = scratch;
    ice_cs_thin(&in, retention);
  }
  ICE_V3_FOR(i, n) {
    dpc[3 * i] = d[i].a;
    dpc[3 * i + 1] = d[i].b;
    dpc[3 * i + 2] = d[i].pi;
    if (d[i].b != d[0].b)
      variable = 1;
  }
  ICE_V3_FOR(i, G * width) if (variance[i] != variance[0]) {
    variable = 1;
    break;
  }
  if (variable && d[0].pi > 0 && d[0].pi <= 1) {
    grid = malloc(sizeof *grid);
    if (!grid)
      goto done;
    double max_slope = 0, max_var = 0;
    ICE_V3_FOR(i, n) max_slope = fmax(max_slope, fabs(d[i].b));
    ICE_V3_FOR(i, G * width) max_var = fmax(max_var, variance[i]);
    size_t height =
        (size_t)fmin(ICE_CS_HEIGHT, 2 + floor(32 * max_slope * sqrt(max_var)));
    ice_cs_init_rows(grid, d[0].pi, height);
  }
  int k = ice_cs_fit_options_receipt(&in, z, rows, base, &m, grid, premoderated,
                             retention, (ice_cs_mode)mode, receipt);
  if (k < 0) {
    rc = k;
    goto done;
  }
  if (k) {
    rc = ice_cs_adjust(&in, rows, &m, (ice_cs_mode)mode, 0, scratch);
    if (rc)
      goto done;
  }
  ice_cs_energy energy = {0};
  ICE_V3_FOR(g, G) {
    if (receipt) receipt[6+g*(n+2)] = k ? rows[g].prior_df : 0;
    double delta = k ? scratch[2 * g] : base[g].delta;
    double se = k ? scratch[2 * g + 1] : base[g].se;
    double df = k ? ice_cs_test_df(&in, &m, rows + g) : base[g].nu;
    int ok = df > 0 && se > 0 && isfinite(delta) && isfinite(se);
    /* The independent-target covariance does not apply to calibration rows. */
    if (anchored && ctl[g])
      ok = 0;
    if (ok && k && attenuation) {
      const ice_cs_row *r = rows + g;
      double noise = 0;
      ICE_V3_FOR(i, m.k)
        noise += m.alpha[i] * ice_cs_dot(r->cov + i*m.k, m.alpha, m.k);
      ice_cs_accumulate(&energy, r->delta, r->se * r->se,
                        m.omega * ice_cs_dot(r->gamma, m.alpha, m.k),
                        m.omega * ice_cs_dot(r->cross, m.alpha, m.k),
                        m.omega * m.omega * noise);
    }
    out[g] = ok ? delta : NAN;
    out[G + g] = ok ? se : NAN;
    out[2 * G + g] = df;
    out[3 * G + g] = ok ? delta / se : NAN;
    /* Keep untestable rows in the multiplicity denominator. */
    out[4 * G + g] = ok ? t_sf_two_sided_c(delta / se, df) : 1;
    out[7 * G + g] = !ok;
  }
  if (receipt) {
    receipt[2] = energy.baseline;
    receipt[3] = energy.removed;
    receipt[4] = energy.count;
  }
  if (attenuation)
    *attenuation = k ? ice_cs_attenuation(energy) : 0;
  meta[0] = k;
  meta[1] = m.omega;
  meta[2] = m.T2;
  meta[3] = m.modal;
  meta[4] = guard;
  meta[5] = m.screen;
  meta[6] = m.core;
  meta[7] = m.eig[0];
  meta[8] = m.mp[0];
  if (extra) {
    extra[0] = m.max_r2_x;
    extra[1] = m.joint_r2_x;
    extra[2] = m.absorption_risk;
    extra[3] = m.pa[0];
    extra[4] = m.contrast_scale;
    memcpy(extra+5, m.r2_x, sizeof m.r2_x);
    memcpy(extra+20, m.alpha, sizeof m.alpha);
    memcpy(extra+35, m.va, sizeof m.va);
  }
  rc = bh_adjust_v7_c(out + 4 * G, (int)G, out + 5 * G);
done:
  free(grid);
  free(buf);
  free(ctl);
  free(pep);
  free(base);
  free(rows);
  free(d);
  return rc;
}

int ice_csva_ex_c(size_t G, size_t n, size_t p, size_t cap, size_t min_df,
               int mode, int premoderated, size_t width, int layout,
               const int *order, const double *y, const double *x,
               const double *contrast, const double *variance,
               const double *curves, const int *peptides, const int *controls,
               double *z, double *out, double *meta, double *dpc, double *extra) {
  return ice_csva_v41_c(G, n, p, cap, min_df, mode, premoderated, width,
                         layout, order, y, x, contrast, variance, curves, peptides,
                         controls, z, out, meta, dpc, extra, NULL);
}

int ice_csva_c(size_t G, size_t n, size_t p, size_t cap, size_t min_df,
               int mode, int premoderated, size_t width, int layout,
               const int *order, const double *y, const double *x,
               const double *contrast, const double *variance,
               const double *curves, const int *peptides, const int *controls,
               double *z, double *out, double *meta, double *dpc) {
  if (mode > ice_cs_auto)
    return -1;
  return ice_csva_ex_c(G, n, p, cap, min_df, mode, premoderated, width,
                       layout, order, y, x, contrast, variance, curves, peptides,
                       controls, z, out, meta, dpc, NULL);
}
#endif
#endif
