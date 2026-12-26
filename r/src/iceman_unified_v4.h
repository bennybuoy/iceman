#ifndef ICEMAN_UNIFIED_V4_H
#define ICEMAN_UNIFIED_V4_H
/* C1-v2. Use c1_unified then c1_debias. All dense arrays row-major. Include the ICEMAN v3.2 native/
   directory on the include path. No ownership transfer except c1_white_init.
   Patient blocks contiguous, offset[0]=0, offset[patients]=n. */
#include "iceman_csva_v3.h"
#include "iceman_glmm_v3.h"
#include "iceman_omnibus_v31.h"
#define C1_FOR(i, n) for (int i = 0; i < (n); ++i)
#define C1_MAX 32
typedef struct {
  int n, patients, b, q, p;
  const int *offset, *plate;
  const double *z, *x;
} c1_design;
static inline int c1_valid(c1_design d) {
  if (d.n < 2 || d.n > 1000000 || d.p < 1 || d.p > C1_MAX || d.q < 1 ||
      d.q > 3 || d.b < 1 || d.b > 256 || d.patients < 1 || d.patients > d.n ||
      !d.x || !d.z || !d.offset || !d.plate || d.offset[0] ||
      d.offset[d.patients] != d.n)
    return 0;
  C1_FOR(j, d.patients) if (d.offset[j + 1] <= d.offset[j]) return 0;
  C1_FOR(i, d.n) if (d.plate[i] < 0 || d.plate[i] >= d.b) return 0;
  return 1;
}
static inline double c1_median(double *x, int n) {
  qsort(x, n, sizeof *x, ig_double);
  return .5 * (x[n / 2] + x[(n - 1) / 2]);
}
/* U=Z chol(Sigma). For (I+UU')^a store the small symmetric multiplier
   ((1+s)^a-1)/s in the eigenbasis of U'U. */
typedef struct {
  c1_design d;
  double *u, *small, tau, *vec, *eig;
} c1_white;
static inline void c1_patient(c1_white w, double *x, int undo) {
  c1_design d = w.d;
  int q = d.q;
  C1_FOR(j, d.patients) {
    double t[3] = {0}, v[3];
    for (int i = d.offset[j]; i < d.offset[j + 1]; ++i)
      C1_FOR(a, q) t[a] += w.u[i * q + a] * x[i];
    ig_mv(q, w.small + (2 * j + undo) * q * q, t, v);
    for (int i = d.offset[j]; i < d.offset[j + 1]; ++i)
      x[i] += ig_dot(q, w.u + i * q, v);
  }
}
static inline int c1_white_init(c1_white *w, c1_design d, const double *sigma,
                                double tau) {
  if (!w || !sigma || !c1_valid(d) || !(tau >= 0) || !isfinite(tau))
    return -1;
  int n = d.n, b = d.b, q = d.q;
  double l[9], gram[b * b];
  memcpy(l, sigma, q * q * sizeof(double));
  if (!isfinite(ig_chol(q, l)))
    return -1;
  double *m =
      calloc((size_t)n * q + 2 * d.patients * q * q + b * b + b, sizeof *m);
  if (!m)
    return -2;
  w->d = d;
  w->u = m;
  w->small = m + n * q;
  w->tau = tau;
  w->vec = w->small + 2 * d.patients * q * q;
  w->eig = w->vec + b * b;
  C1_FOR(i, n)
  C1_FOR(a, q)
  for (int h = a; h < q; h++)
    m[i * q + a] += d.z[i * q + h] * l[h * q + a];
  C1_FOR(j, d.patients) {
    double g[9] = {0}, v[9], e[3];
    for (int i = d.offset[j]; i < d.offset[j + 1]; i++)
      C1_FOR(a, q) C1_FOR(h, q) g[a * q + h] += m[i * q + a] * m[i * q + h];
    ice_cs_eig(g, v, e, q);
    C1_FOR(r, q) {
      double s = sqrt(1 + e[r]);
      C1_FOR(a, q) C1_FOR(h, q) {
        double t = v[r * q + a] * v[r * q + h] / (1 + s);
        w->small[(2 * j) * q * q + a * q + h] -= t / s;
        w->small[(2 * j + 1) * q * q + a * q + h] += t;
      }
    }
  }
  memset(gram, 0, sizeof gram);
  C1_FOR(j, d.patients) {
    double h[9] = {0}, inv[9];
    C1_FOR(a, q) h[a * q + a] = 1;
    for (int i = d.offset[j]; i < d.offset[j + 1]; i++)
      C1_FOR(a, q) C1_FOR(k, q) h[a * q + k] += m[i * q + a] * m[i * q + k];
    if (!ig_inv(q, h, inv, 0)) {
      free(m);
      w->u = NULL;
      return -3;
    }
    for (int i = d.offset[j]; i < d.offset[j + 1]; i++) {
      double u[3];
      ig_mv(q, inv, m + i * q, u);
      for (int k = d.offset[j]; k < d.offset[j + 1]; k++)
        gram[d.plate[i] * b + d.plate[k]] +=
            tau * ((i == k) - ig_dot(q, u, m + k * q));
    }
  }
  ice_cs_eig(gram, w->vec, w->eig, b);
  return 0;
}
/* W = W_plate W_patient is a whitening factor, generally non-symmetric.
   Sparse applications of B and B' around the patient transform. */
static inline void c1_apply(c1_white w, double *x, int undo, double *work) {
  c1_design d = w.d;
  int b = d.b, n = d.n;
  double v[b], t[b];
  if (!undo)
    c1_patient(w, x, 0);
  memset(v, 0, sizeof v);
  memset(t, 0, sizeof t);
  memcpy(work, x, n * sizeof(double));
  c1_patient(w, work, 0);
  C1_FOR(i, n) t[d.plate[i]] += work[i];
  C1_FOR(r, b) {
    double s = sqrt(1 + w.eig[r]), z = w.tau * ig_dot(b, w.vec + r * b, t) *
                                       (undo ? 1. : -1. / s) / (1 + s);
    C1_FOR(a, b) v[a] += w.vec[r * b + a] * z;
  }
  C1_FOR(i, n) work[i] = v[d.plate[i]];
  c1_patient(w, work, 0);
  C1_FOR(i, n) x[i] += work[i];
  if (undo)
    c1_patient(w, x, 1);
}
static inline void c1_project(double *x, const double *rows, int rank, int n) {
  C1_FOR(pass, 2) C1_FOR(a, rank) {
    const double *u = rows + a * n;
    double t = ig_dot(n, x, u);
    C1_FOR(i, n) x[i] -= t * u[i];
  }
}
static inline int c1_add(double *rows, int rank, int n) {
  double *x = rows + n * rank;
  double r = sqrt(ig_dot(n, x, x));
  c1_project(x, rows, rank, n);
  double s = sqrt(ig_dot(n, x, x));
  if (!(s > r * 1e-11))
    return 0;
  C1_FOR(i, n) x[i] /= s;
  return 1;
}
/* Thin QR. Map original coefficients from orthonormal coefficients by R^-1. */
static inline int c1_qr(int n, int p, const double *x, double *out,
                        double *map) {
  if (n < p || p < 1 || p > C1_MAX || !map || !x || !out)
    return -1;
  memset(map, 0, p * p * sizeof(double));
  C1_FOR(a, p) {
    map[a * p + a] = 1;
    double norm = 0;
    C1_FOR(i, n) {
      out[i * p + a] = x[i * p + a];
      norm = hypot(norm, x[i * p + a]);
    }
    C1_FOR(pass, 2) C1_FOR(h, a) {
      double t = 0;
      C1_FOR(i, n) t += out[i * p + h] * out[i * p + a];
      C1_FOR(i, n) out[i * p + a] -= t * out[i * p + h];
      C1_FOR(i, p) map[i * p + a] -= t * map[i * p + h];
    }
    double s = 0;
    C1_FOR(i, n) s += out[i * p + a] * out[i * p + a];
    s = sqrt(s);
    if (!(s > norm * 1e-11))
      return -1;
    C1_FOR(i, n) out[i * p + a] /= s;
    C1_FOR(i, p) map[i * p + a] /= s;
  }
  return 0;
}
/* Protein observation: Y ~ N(eta,1). Observe iff Y + N(0,noise^2) >= lim.
   Return score, negative second and negative third derivatives. */
typedef struct {
  double lim, noise;
} c1_curve;
static inline void c1_obs(double y, double eta, c1_curve c, double *s,
                          double *h, double *t) {
  if (!isnan(y)) {
    *s = y - eta;
    *h = 1;
    *t = 0;
    return;
  }
  double sd = hypot(1, c.noise), z = (c.lim - eta) / sd, m, v;
  ig_cdf(z, &m, &v);
  *s = -m / sd;
  *h = v / (sd * sd);
  *t = (v * (2 * m + z) - m) / (sd * sd * sd);
}
static inline double c1_bartlett(double eta, c1_curve c) {
  double sd = hypot(1, c.noise), z = (c.lim - eta) / sd, m, v;
  ig_cdf(z, &m, &v);
  return .5 * erfc(z / sqrt(2.)) + .5 * erfc(-z / sqrt(2.)) * v / (sd * sd);
}
/* Per-feature null location score. Estimate covariance of standardised scores
   from within-patient off-diagonal products and between-patient plate means. */
static inline int c1_scores(c1_design d, int g, const double *y,
                            const c1_curve *curve, double *S,
                            double *coverage) {
  int n = d.n;
  int bad = 0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : bad)
#endif
  C1_FOR(a, g) {
    const double *r = y + (size_t)a * n;
    double mu = 0;
    int m = 0;
    C1_FOR(i, n) if (isfinite(r[i])) {
      mu += r[i];
      m++;
    }
    coverage[a] = (double)m / n;
    if (m < 2) {
      bad++;
      continue;
    }
    mu /= m;
    c1_curve c = curve[a];
    for (int it = 0; it < 12; it++) {
      double sum = 0, h = 0, s, k, t;
      c1_obs(NAN, mu, c, &s, &k, &t);
      sum = (n - m) * s;
      h = m + (n - m) * k;
      C1_FOR(i, n) if (isfinite(r[i])) sum += r[i] - mu;
      mu += sum / h;
      if (fabs(sum) < 1e-10 * n)
        break;
    }
    double v = sqrt(c1_bartlett(mu, c)), s, k, t;
    c1_obs(NAN, mu, c, &s, &k, &t);
    if (!(v > 0)) {
      bad++;
      continue;
    }
    C1_FOR(i, n) S[(size_t)a * n + i] = (isnan(r[i]) ? s : r[i] - mu) / v;
  }
  return bad;
}
static inline int c1_pilot(c1_design d, int g, const double *S,
                           const double *coverage, double *sig, double *tau) {
  int q = d.q, n = d.n, b = d.b, r = q * (q + 1) / 2;
  double A[36] = {0}, V[36], counts[b], same = 0, trace[6] = {0};
  double *med = malloc((size_t)(r + 2) * g * sizeof *med);
  if (!med)
    return -2;
  memcpy(med, coverage, g * sizeof(double));
  double cut = c1_median(med, g);
  memset(counts, 0, sizeof counts);
  C1_FOR(i, n) {
    counts[d.plate[i]]++;
    int k = 0;
    C1_FOR(a, q)
    C1_FOR(h, a + 1)
    trace[k++] += (1 + (a != h)) * d.z[i * q + a] * d.z[i * q + h] / n;
  }
  C1_FOR(j, d.patients)
  for (int i = d.offset[j]; i < d.offset[j + 1]; i++)
    for (int l = d.offset[j]; l < i; l++) {
      double u[6];
      int k = 0;
      C1_FOR(a, q)
      C1_FOR(h, a + 1)
      u[k++] = d.z[i * q + a] * d.z[l * q + h] +
               (a != h) * d.z[i * q + h] * d.z[l * q + a];
      C1_FOR(a, r) C1_FOR(h, r) A[a * r + h] += u[a] * u[h];
      same += 2 * (d.plate[i] == d.plate[l]);
    }
  double pairs = ig_dot(b, counts, counts) - n - same;
  if (!(pairs > 0) || !ig_inv(r, A, V, 0)) {
    free(med);
    return -3;
  }
  int m = 0;
  C1_FOR(f, g) if (coverage[f] >= cut) {
    const double *x = S + (size_t)f * n;
    double sums[b], v = ig_dot(n, x, x) / n, adj = 0, u[6] = {0}, a0[6] = {0};
    memset(sums, 0, sizeof sums);
    C1_FOR(i, n) sums[d.plate[i]] += x[i];
    C1_FOR(j, d.patients)
    for (int i = d.offset[j]; i < d.offset[j + 1]; i++)
      for (int l = d.offset[j]; l < i; l++) {
        int k = 0, eq = d.plate[i] == d.plate[l];
        adj += 2 * eq * x[i] * x[l];
        C1_FOR(a, q) C1_FOR(h, a + 1) {
          double e = d.z[i * q + a] * d.z[l * q + h] +
                     (a != h) * d.z[i * q + h] * d.z[l * q + a];
          u[k] += e * x[i] * x[l];
          a0[k++] += e * eq;
        }
      }
    double plate = fmax(0., (ig_dot(b, sums, sums) - n * v - adj) / pairs);
    C1_FOR(a, r) u[a] -= plate * a0[a];
    double tmp[6];
    ig_mv(r, V, u, tmp);
    double resid = fmax(.15 * v, v - plate - ig_dot(r, trace, tmp));
    if (!(resid > 0))
      continue;
    C1_FOR(a, r) med[a * g + m] = tmp[a] / resid;
    med[r * g + m++] = plate / resid;
  }
  if (!m) {
    free(med);
    return -3;
  }
  double v[9], e[3], a[9];
  int k = 0;
  C1_FOR(i, q) C1_FOR(h, i + 1) {
    a[i * q + h] = a[h * q + i] = c1_median(med + k * g, m);
    k++;
  }
  *tau = c1_median(med + r * g, m);
  free(med);
  ice_cs_eig(a, v, e, q);
  memset(sig, 0, q * q * sizeof(double));
  C1_FOR(l, q)
  C1_FOR(i, q)
  C1_FOR(h, q) sig[i * q + h] += v[l * q + i] * v[l * q + h] * fmax(.001, e[l]);
  return m;
}
/* Fully reorthogonalised block Lanczos on S'S/G. Seed with combinations
   of features for equivariance to visit permutations. */
static inline double c1_uniform(uint64_t *seed) {
  *seed = ice_cs_mix(*seed);
  return ((*seed >> 11) + .5) * 0x1p-53;
}
static inline int c1_lanczos(int g, int n, const double *S, int k,
                             double *roots, double *out) {
  int r = 4 * k;
  if (r > g)
    r = g;
  if (r > n)
    r = n;
  if (k < 1 || k > 12 || r < k)
    return -1;
  double *Q = calloc((size_t)n * (2 * r + 1), sizeof(double));
  if (!Q)
    return -2;
  double *A = Q + n * r, T[r * r], V[r * r], e[r];
  uint64_t seed = 393;
  int m = 0;
  C1_FOR(a, r) {
    double *v = Q + a * n, *y = A + a * n;
    if (a < k) {
      C1_FOR(f, g) {
        double u = c1_uniform(&seed) - .5;
        const double *x = S + (size_t)f * n;
        C1_FOR(i, n) v[i] += u * x[i];
      }
    } else
      memcpy(v, A + (a - k) * n, n * sizeof(double));
    if (!c1_add(Q, a, n))
      break;
    m++;
    C1_FOR(f, g) {
      const double *x = S + (size_t)f * n;
      double u = ig_dot(n, x, v) / g;
      C1_FOR(i, n) y[i] += u * x[i];
    }
  }
  if (m < k) {
    free(Q);
    return -3;
  }
  C1_FOR(i, m)
  C1_FOR(j, i + 1)
  T[i * m + j] = T[j * m + i] = ig_dot(n, Q + i * n, A + j * n);
  ice_cs_eig(T, V, e, m);
  C1_FOR(a, k) {
    roots[a] = e[a];
    if (out) {
      memset(out + a * n, 0, n * sizeof(double));
      C1_FOR(h, m) C1_FOR(i, n) out[a * n + i] += V[a * m + h] * Q[h * n + i];
    }
  }
  free(Q);
  return 0;
}
/* Parallel analysis: maximum first root over independent Gaussian nulls
   after trace normalisation. Use the same Krylov budget as for observed S. */
static inline double c1_pa(int g, int n, int k, int runs, uint64_t seed) {
  if (g < k || k < 1 || k > 12 || n < k || runs < 1)
    return NAN;
  double top = 0;
  int errors = 0;
#ifdef _OPENMP
#pragma omp parallel for reduction(max : top) reduction(+ : errors)
#endif
  C1_FOR(a, runs) {
    uint64_t u = ice_cs_mix(seed + a);
    double *s = malloc((size_t)g * n * sizeof(double)), e[12];
    if (!s) {
      errors++;
      continue;
    }
    C1_FOR(f, g) {
      double *x = s + (size_t)f * n;
      for (int i = 0; i < n; i += 2) {
        double t = sqrt(-2 * log(c1_uniform(&u))),
               b = 6.283185307179586 * c1_uniform(&u);
        x[i] = t * cos(b);
        if (i + 1 < n)
          x[i + 1] = t * sin(b);
      }
      double z = sqrt(n / ig_dot(n, x, x));
      C1_FOR(i, n) x[i] *= z;
    }
    if (c1_lanczos(g, n, s, k, e, NULL))
      errors++;
    else
      top = fmax(top, e[0]);
    free(s);
  }
  return errors ? NAN : top;
}
/* S overwritten with projected, trace-standardised rows. factors is cap x N
   in original visit coordinates. Naive mode protects only X, with W=I. */
static inline int c1_factors(c1_design d, int g, double *S, int naive,
                             const double *sig, double tau, int cap,
                             double threshold, double *factors, double *diag) {
  if (!c1_valid(d) || g < cap || cap < 1 || cap > 12 || !S || !diag || !factors)
    return -1;
  int n = d.n, rank = 0;
  c1_white w = {0};
  if (!naive && c1_white_init(&w, d, sig, tau))
    return -2;
  double *Q = malloc((size_t)n * (d.p + d.b + 1) * sizeof(double));
  if (!Q) {
    free(w.u);
    return -2;
  }
  double *tmp = Q + n * (d.p + d.b);
  C1_FOR(a, d.p + (naive ? 0 : d.b)) {
    double *v = Q + rank * n;
    C1_FOR(i, n) v[i] = a < d.p ? d.x[i * d.p + a] : (d.plate[i] == a - d.p);
    if (!naive)
      c1_apply(w, v, 0, tmp);
    rank += c1_add(Q, rank, n);
  }
  int dim = n - rank, rc = -3;
  if (dim < cap)
    goto end;
  double bulk = 0, leak = 0;
  C1_FOR(a, g) {
    double *x = S + (size_t)a * n;
    if (!naive)
      c1_apply(w, x, 0, tmp);
    c1_project(x, Q, rank, n);
    double z = ig_dot(n, x, x) / dim;
    if (!(z > 1e-16))
      goto end;
    bulk += z / g;
    z = 1 / sqrt(z);
    C1_FOR(i, n) x[i] *= z;
    C1_FOR(j, rank) leak = fmax(leak, fabs(ig_dot(n, x, Q + j * n)));
  }
  if (c1_lanczos(g, n, S, cap, diag + 3, factors))
    goto end;
  diag[0] = dim;
  diag[1] = bulk;
  diag[2] = leak;
  rc = 0;
  C1_FOR(a, cap) {
    if (diag[3 + a] > threshold)
      rc++;
    if (!naive)
      c1_apply(w, factors + a * n, 1, tmp);
  }
end:
  free(w.u);
  free(Q);
  return rc;
}
/* Huber IRLS on observed ion offsets. Four weighted moments (w, wy, wy^2,
   w^2), followed by a Schur reduction of the shared visit residual.
   Missing ions contribute a C2 quintic Hermite interpolant of the joint
   log censoring probability. The knots are centre + {-span,0,span}. */
typedef struct {
  double m[4], jet[3][3], centre, span, var;
} c1_cell;
static inline int c1_compress(int k, int stride, const double *y,
                              const double *off, const double *sd,
                              const double *lim, double visit_var,
                              double centre, double span, c1_cell *a) {
  if (k < 1 || stride < 1 || !(span > 0) || !(visit_var >= 0) || !a || !y ||
      !off || !sd || !lim)
    return -1;
  memset(a, 0, sizeof *a);
  a->centre = centre;
  a->span = span;
  a->var = visit_var;
  double mu = centre;
  C1_FOR(it, 6) {
    memset(a->m, 0, sizeof a->m);
    C1_FOR(i, k) {
      if (!(sd[i] > 0) || !isfinite(off[i]) || !isfinite(lim[i]))
        return -1;
      double x = y[(size_t)i * stride] - off[i];
      if (isnan(x))
        continue;
      double u = fabs(x - mu) / sd[i],
             w = (u > 1.345 ? 1.345 / u : 1) / (sd[i] * sd[i]);
      a->m[0] += w;
      a->m[1] += w * x;
      a->m[2] += w * x * x;
      a->m[3] += w * w;
    }
    if (a->m[0] > 0)
      mu = a->m[1] / a->m[0];
  }
  /* Conditional Gaussian visit after the observed Huber-Schur reduction.
     Integrate a common residual across missing siblings at each knot. */
  double r = 1 / (1 + visit_var * a->m[0]);
  int missing = 0;
  C1_FOR(i, k) missing += isnan(y[(size_t)i * stride]) != 0;
  if (!missing)
    return 0;
  if (visit_var > 0 && missing > 1) {
    double sigma = sqrt(visit_var * r);
    C1_FOR(j, 3) {
      double mean = r * (centre + (j - 1) * span + visit_var * a->m[1]),
             mode = 0, width = 1;
      C1_FOR(it, 20) {
        double s = -mode, h = 1;
        C1_FOR(i, k) if (isnan(y[(size_t)i * stride])) {
          double m, v;
          ig_cdf((lim[i] - off[i] - mean - sigma * mode) / sd[i], &m, &v);
          s -= m * sigma / sd[i];
          h += v * sigma * sigma / (sd[i] * sd[i]);
        }
        mode += s / h;
        width = 1 / sqrt(h);
        if (fabs(s / h) < 1e-12)
          break;
      }
      double logw[32], score[32], info[32], max = -INFINITY;
      C1_FOR(l, 32) {
        double u = mode + width * ig_x32[l], s = 0, h = 0,
               t = ig_w32[l] - .5 * u * u;
        C1_FOR(i, k) if (isnan(y[(size_t)i * stride])) {
          double m, v;
          t += ig_cdf((lim[i] - off[i] - mean - sigma * u) / sd[i], &m, &v);
          s -= m / sd[i];
          h += v / (sd[i] * sd[i]);
        }
        logw[l] = t;
        score[l] = s * r;
        info[l] = h * r * r;
        max = fmax(max, t);
      }
      double mass = 0, s = 0, h = 0;
      C1_FOR(l, 32) {
        double w = exp(logw[l] - max);
        mass += w;
        s += w * score[l];
        h += w * (score[l] * score[l] - info[l]);
      }
      s /= mass;
      a->jet[j][0] = max + log(width * mass);
      a->jet[j][1] = s;
      a->jet[j][2] = h / mass - s * s;
      if (!isfinite(a->jet[j][0] + s + a->jet[j][2]))
        return -3;
    }
    return 0;
  }
  C1_FOR(i, k) if (isnan(y[(size_t)i * stride])) {
    double den = sqrt(sd[i] * sd[i] + visit_var * r);
    C1_FOR(j, 3) {
      double eta = centre + (j - 1) * span, m, v;
      double z = (lim[i] - off[i] - r * (eta + visit_var * a->m[1])) / den;
      a->jet[j][0] += ig_cdf(z, &m, &v);
      a->jet[j][1] -= m * r / den;
      a->jet[j][2] -= v * r * r / (den * den);
    }
  }
  return 0;
}
static inline double c1_spline(const c1_cell *a, double eta, double *s,
                               double *h, double *t) {
  double dx = eta - a->centre, w = a->span, l;
  if (fabs(dx) >= w) {
    const double *j = a->jet[dx > 0 ? 2 : 0];
    double u = dx - copysign(w, dx);
    l = j[0] + u * (j[1] + .5 * u * j[2]);
    *s = j[1] + u * j[2];
    *h = -j[2];
    *t = 0;
  } else {
    int i = dx >= 0;
    const double *j = a->jet[i], *k = a->jet[i + 1];
    double u = dx / w + 1 - i, b = j[1] * w, c = .5 * j[2] * w * w;
    double x = k[0] - j[0] - b - c, y = k[1] * w - b - 2 * c,
           z = k[2] * w * w - 2 * c;
    double d = 10 * x - 4 * y + .5 * z, e = 7 * y - 15 * x - z,
           f = 6 * x - 3 * y + .5 * z;
    l = j[0] + u * (b + u * (c + u * (d + u * (e + u * f))));
    *s = (b + u * (2 * c + u * (3 * d + u * (4 * e + u * 5 * f)))) / w;
    *h = -(2 * c + u * (6 * d + u * (12 * e + u * 20 * f))) / (w * w);
    *t = -(6 * d + u * (24 * e + u * 60 * f)) / (w * w * w);
  }
  double v = 1 / (1 + a->var * a->m[0]);
  *s += v * (a->m[1] - eta * a->m[0]);
  *h += v * a->m[0];
  return l + v * eta * (a->m[1] - .5 * eta * a->m[0]);
}
/* Crossed Laplace iteration. Eliminate q patient coefficients at a time,
   retaining only active fixed and plate columns. Keep their back-solves for
   posterior moments and the selected diagonal of the fitted predictor.
   Lagged log-determinant score adjustment: -h'(eta) Var(eta)/2.
   Variance updates are approximate restricted EM, then freeze for polishing. */
static inline int c1_fit_one(c1_design d, const double *y, c1_curve curve,
                             const c1_cell *cell, const double *init,
                             double tau, int updates, double *coef, double *cov,
                             double *re) {
  int n = d.n, p = d.p, q = d.q, D = p + d.b, J = d.patients, max = 0;
  C1_FOR(j, J)
  if (max < d.offset[j + 1] - d.offset[j])
    max = d.offset[j + 1] - d.offset[j];
  int R = p + (max < d.b ? max : d.b), stride = q * (q + 1 + R);
  double *buf =
      calloc((size_t)J * (stride + q) + n + 2 * D * D + 3 * D + 3 * R * q,
             sizeof(double));
  if (!buf)
    return -2;
  double *post = buf + J * stride, *var = post + J * q, *H = var + n,
         *V = H + D * D, *b = V + D * D, *g = b + D, *step = g + D,
         *U = step + D, *W = U + R * q;
  double sig[9], prec[9], old[9], last = 0, ld = 0;
  memcpy(sig, init, q * q * sizeof(double));
  int rc = -3, it = 0;
  if (!(tau > 0))
    goto done;
  for (it = 0; it < updates + 60; it++) {
    if (!ig_inv(q, sig, prec, 0))
      goto done;
    memset(H, 0, D * D * sizeof(double));
    memset(g, 0, D * sizeof(double));
    C1_FOR(a, d.b) {
      H[(p + a) * D + p + a] = 1 / tau;
      g[p + a] = -b[p + a] / tau;
    }
    ld = 0;
    C1_FOR(j, J) {
      int ix[R], r = p;
      C1_FOR(a, p) ix[a] = a;
      double A[9], h[3], *m = post + j * q, *I = buf + j * stride,
                         *u = I + q * q, *C = u + q;
      memcpy(A, prec, q * q * sizeof(double));
      ig_mv(q, prec, m, h);
      C1_FOR(a, q) h[a] *= -1;
      memset(U, 0, q * R * sizeof(double));
      for (int i = d.offset[j]; i < d.offset[j + 1]; i++) {
        int k = p + d.plate[i], l = p;
        while (l < r && ix[l] != k)
          l++;
        if (l == r)
          ix[r++] = k;
        const double *x = d.x + i * p, *z = d.z + i * q;
        double eta = ig_dot(p, b, x) + b[k] + ig_dot(q, z, m), s, w, t;
        if (cell)
          c1_spline(cell + i, eta, &s, &w, &t);
        else
          c1_obs(y[i], eta, curve, &s, &w, &t);
        if (!isfinite(s + w + t) || w < -1e-9)
          goto done;
        s -= .5 * t * var[i];
        g[k] += s;
        H[k * D + k] += w;
        C1_FOR(a, p) {
          double v = w * x[a];
          g[a] += s * x[a];
          H[k * D + a] += v;
          C1_FOR(c, a + 1) H[a * D + c] += v * x[c];
        }
        C1_FOR(a, q) {
          double v = w * z[a];
          h[a] += s * z[a];
          U[l * q + a] += v;
          C1_FOR(c, p) U[c * q + a] += v * x[c];
          C1_FOR(c, q) A[a * q + c] += v * z[c];
        }
      }
      if (!ig_inv(q, A, I, 0))
        goto done;
      ld += ig_chol(q, A);
      ig_mv(q, I, h, u);
      C1_FOR(a, r) {
        ig_mv(q, I, U + a * q, C + a * q);
        g[ix[a]] -= ig_dot(q, U + a * q, u);
        C1_FOR(c, a + 1) {
          int s = ix[a], t = ix[c];
          if (s < t) {
            int temp = s;
            s = t;
            t = temp;
          }
          H[s * D + t] -= ig_dot(q, C + a * q, U + c * q);
        }
      }
    }
    C1_FOR(a, D) C1_FOR(c, a) H[c * D + a] = H[a * D + c];
    if (!ig_inv(D, H, V, 0))
      goto done;
    ld += ig_chol(D, H);
    ig_mv(D, V, g, step);
    last = 0;
    C1_FOR(a, D) {
      b[a] += step[a];
      last = fmax(last, fabs(step[a]) / (a < p ? sqrt(n) : 1));
    }
    double next[9] = {0}, nt = 0;
    C1_FOR(a, d.b) nt += (b[p + a] * b[p + a] + V[(p + a) * D + p + a]) / d.b;
    C1_FOR(j, J) {
      int ix[R], r = p;
      C1_FOR(a, p) ix[a] = a;
      for (int i = d.offset[j]; i < d.offset[j + 1]; i++) {
        int k = p + d.plate[i], l = p;
        while (l < r && ix[l] != k)
          l++;
        if (l == r)
          ix[r++] = k;
      }
      double *m = post + j * q, *I = buf + j * stride, *u = I + q * q,
             *C = u + q;
      C1_FOR(a, q) {
        C1_FOR(c, r) u[a] -= C[c * q + a] * step[ix[c]];
        m[a] += u[a];
        last = fmax(last, fabs(u[a]));
      }
      /* W = V_active C, I <- posterior covariance of patient effects. */
      memset(W, 0, r * q * sizeof(double));
      C1_FOR(a, r) C1_FOR(c, r) {
        double v = V[ix[a] * D + ix[c]];
        C1_FOR(h, q) W[a * q + h] += v * C[c * q + h];
      }
      C1_FOR(a, q) C1_FOR(h, q) {
        C1_FOR(c, r) I[a * q + h] += C[c * q + a] * W[c * q + h];
        next[a * q + h] += (m[a] * m[h] + I[a * q + h]) / J;
      }
      for (int i = d.offset[j]; i < d.offset[j + 1]; i++) {
        const double *x = d.x + i * p, *z = d.z + i * q;
        int k = p + d.plate[i], l = p;
        while (ix[l] != k)
          l++;
        double v = V[k * D + k] - 2 * ig_dot(q, W + l * q, z);
        C1_FOR(a, p)
        v += x[a] * (ig_dot(p, V + a * D, x) +
                     2 * (V[a * D + k] - ig_dot(q, W + a * q, z)));
        C1_FOR(a, q) v += z[a] * ig_dot(q, I + a * q, z);
        if (!isfinite(v) || v < -1e-7)
          goto done;
        last = fmax(last, fabs(var[i] - v));
        var[i] = v;
      }
    }
    if (it < updates) {
      memcpy(old, sig, q * q * sizeof(double));
      C1_FOR(a, q * q) sig[a] = .9 * next[a] + .1 * old[a];
      tau = .9 * nt + .1 * tau;
    } else if (last < 1e-7) {
      rc = 0;
      break;
    }
  }
  if (rc && last < 1e-6)
    rc = 1;
  if (rc >= 0) {
    memcpy(coef, b, p * sizeof(double));
    C1_FOR(a, p) memcpy(cov + a * p, V + a * D, p * sizeof(double));
    memcpy(re, sig, q * q * sizeof(double));
    re[q * q] = tau;
    re[q * q + 1] = it + (it < updates + 60);
    re[q * q + 2] = last;
    re[q * q + 3] = ld;
  }
done:
  free(buf);
  return rc;
}
/* Count independent clusters represented by a measured visit. Censored
   visits still enter the likelihood. They do not add residual clusters
   to this conservative reference distribution. Requires a valid design. */
static inline int c1_support_df(c1_design d, const double *y, int k) {
  unsigned char seen[256] = {0};
  int patients = 0, plates = 0;
  C1_FOR(j, d.patients) {
    int measured = 0;
    for (int i = d.offset[j]; i < d.offset[j + 1]; ++i) {
      if (!isfinite(y[i]))
        continue;
      measured = 1;
      int b = d.plate[i];
      plates += !seen[b];
      seen[b] = 1;
    }
    patients += measured;
  }
  int residual = patients - d.p - k;
  return residual < plates - 1 ? residual : plates - 1;
}

static inline double c1_tail(int r, double stat, double df) {
  return r == 1 ? ig_t_sf_two_sided(stat, df) : i31b_sf(stat, r, df);
}

/* Joint covariance includes factor loading rows and columns. Transformed
   contrasts must be passed in the same coordinates as beta. */
static inline int c1_test(int p, int r, const double *L, const double *beta,
                          const double *cov, double df, double *out) {
  if (r < 1 || r > p || p > C1_MAX || !(df > 0))
    return -1;
  double H[r * r], V[r * r], a[r], b[r], T[r * p];
  C1_FOR(i, r) {
    a[i] = ig_dot(p, L + i * p, beta);
    ig_mv(p, cov, L + i * p, T + i * p);
    C1_FOR(j, i + 1)
    H[i * r + j] = H[j * r + i] = ig_dot(p, T + i * p, L + j * p);
  }
  if (!ig_inv(r, H, V, 0))
    return -2;
  ig_mv(r, V, a, b);
  double f = ig_dot(r, a, b) / r;
  out[0] = r == 1 ? a[0] / sqrt(H[0]) : f;
  out[1] = c1_tail(r, out[0], df);
  out[2] = a[0];
  out[3] = sqrt(H[0]);
  return isfinite(out[1]) ? 0 : -3;
}
/* Fit all features in the same augmented design. re has q*q+4 columns.
   Each curve describes one protein in residual-SD units. When using cells,
   y and curves are ignored. Status <0 masks a feature. */
static inline int c1_fit(c1_design d, int g, const double *y,
                         const c1_curve *curves, const c1_cell *cells,
                         const double *sig, double tau, int updates,
                         double *beta, double *cov, double *re, int *status) {
  if (!c1_valid(d) || g < 1 || (!cells && (!y || !curves)) || !sig || !beta ||
      !cov || !re || !status || updates < 0 || updates > 1000)
    return -1;
  int p = d.p, n = d.n, fail = 0;
  double *Q = malloc((size_t)n * p * sizeof(double)), map[p * p];
  if (!Q)
    return -2;
  if (c1_qr(n, p, d.x, Q, map)) {
    free(Q);
    return -3;
  }
  d.x = Q;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+ : fail)
#endif
  C1_FOR(i, g) {
    double b[p], V[p * p], T[p * p];
    size_t a = (size_t)i * p;
    status[i] = c1_fit_one(d, cells ? NULL : y + (size_t)i * n,
                           cells ? (c1_curve){0, 0} : curves[i],
                           cells ? cells + (size_t)i * n : NULL, sig, tau,
                           updates, b, V, re + (size_t)i * (d.q * d.q + 4));
    if (status[i] < 0) {
      fail++;
      continue;
    }
    ig_mv(p, map, b, beta + a);
    C1_FOR(j, p) ig_mv(p, V, map + j * p, T + j * p);
    C1_FOR(j, p) ig_mv(p, map, T + j * p, cov + a * p + j * p);
  }
  free(Q);
  return fail;
}
/* Convenience entry point. y and curves supply the screening summaries, even
   for compressed precursor data. Provide room for cap*n factors, cap+5
   diagnostics, g*(p+cap) coefficients, g*(p+cap)^2 covariance entries,
   g*(q*q+4) RE diagnostics and g status codes. Outputs packed at p+*k.
   diag = residual dimension, pre-normalisation trace/d, max leakage, cap
   Ritz roots, anchor count, PA cutoff. Positive return counts masked rows. */
static inline int c1_unified_masked_receipt(c1_design d, int g, const double *y,
                             const c1_curve *curves, const c1_cell *cells,
                             int cap, int reps, int updates, int *k,
                             double *factors, double *diag, double *beta,
                             double *cov, double *re, int *status,
                             const unsigned char *control_mask, double *receipt);

static inline int c1_unified_masked(c1_design d, int g, const double *y,
                             const c1_curve *curves, const c1_cell *cells,
                             int cap, int reps, int updates, int *k,
                             double *factors, double *diag, double *beta,
                             double *cov, double *re, int *status,
                             const unsigned char *control_mask) {
  return c1_unified_masked_receipt(
      d, g, y, curves, cells, cap, reps,
      updates, k, factors, diag, beta, cov, re,
      status, control_mask, NULL);
}

static inline int c1_unified_masked_receipt(c1_design d, int g, const double *y,
                             const c1_curve *curves, const c1_cell *cells,
                             int cap, int reps, int updates, int *k,
                             double *factors, double *diag, double *beta,
                             double *cov, double *re, int *status,
                             const unsigned char *control_mask, double *receipt) {
  if (!c1_valid(d) || g < cap || cap < 1 || cap > 12 || d.p + cap > C1_MAX ||
      reps < 1 || !k || !y || !curves || !diag || !factors)
    return -1;
  int n = d.n, rc = -2;
  double *s = malloc((size_t)g * n * sizeof(double)),
         *coverage = malloc((size_t)g * sizeof(double)),
         *x = malloc((size_t)n * (d.p + cap) * sizeof(double));
  double sig[9], tau;
  if (!s || !coverage || !x)
    goto end;
  if (c1_scores(d, g, y, curves, s, coverage)) {
    rc = -4;
    goto end;
  }
  int used = g;
  if (control_mask) {
    used = 0;
    C1_FOR(a, g) if (control_mask[a]) {
      memmove(s+(size_t)used*n, s+(size_t)a*n, n*sizeof(double));
      coverage[used++] = coverage[a];
    }
    if (used < cap + 2) {
      rc = -3;
      goto end;
    }
  }
  rc = c1_pilot(d, used, s, coverage, sig, &tau);
  if (rc < 0)
    goto end;
  if (receipt) {
    memcpy(receipt, sig, d.q*d.q*sizeof(double));
    receipt[d.q*d.q] = fmax(.005, tau);
  }
  diag[cap + 3] = rc;
  rc = c1_factors(d, used, s, 0, sig, tau, cap, INFINITY, factors, diag);
  if (rc < 0)
    goto end;
  free(s);
  s = NULL;
  double cutoff = c1_pa(used, (int)diag[0], cap, reps, 17433);
  if (!isfinite(cutoff)) {
    rc = -5;
    goto end;
  }
  diag[cap + 4] = cutoff;
  *k = 0;
  C1_FOR(a, cap) *k += diag[3 + a] > cutoff;
  int P = d.p + *k;
  C1_FOR(i, n) {
    memcpy(x + i * P, d.x + i * d.p, d.p * sizeof(double));
    C1_FOR(a, *k) x[i * P + d.p + a] = sqrt(n) * factors[a * n + i];
  }
  d.x = x;
  d.p = P;
  rc = c1_fit(d, g, y, curves, cells, sig, fmax(.005, tau), updates, beta, cov,
              re, status);
end:
  free(x);
  free(coverage);
  free(s);
  return rc;
}
static inline int c1_unified(c1_design d, int g, const double *y,
                             const c1_curve *curves, const c1_cell *cells,
                             int cap, int reps, int updates, int *k,
                             double *factors, double *diag, double *beta,
                             double *cov, double *re, int *status) {
  return c1_unified_masked(d, g, y, curves, cells, cap, reps, updates, k,
                           factors, diag, beta, cov, re, status, NULL);
}
/* Optional native v3 patient AGHQ + crossed plate Laplace polish for a
   single hard-censored summary in residual-SD units. Keep Sigma and tau
   fixed at the pilot or fitted values. Includes all augmented fixed effects.
   Returns -3 if the native conditional score iteration fails to converge. */
static inline int c1_aghq(c1_design d, const double *y, double limit,
                          const double *sig, double tau, double *beta,
                          double *cov) {
  if (!c1_valid(d) || !y || !sig || !beta || !cov || !isfinite(limit) ||
      !(tau > 0))
    return -1;
  int p = d.p, q = d.q, n = d.n, D = p + 2 + q * (q + 1) / 2;
  double L[9], map[p * p], b[D], g[D], H[D * D], A[p * p], V[p * p], tmp[p * p],
      step[p];
  memcpy(L, sig, q * q * sizeof(double));
  if (!isfinite(ig_chol(q, L)))
    return -1;
  int *id = malloc(n * sizeof(int)), rc = -2;
  double *Q = malloc((size_t)n * p * sizeof(double));
  ig_data a = {0};
  if (!id || !Q)
    goto end;
  if (c1_qr(n, p, d.x, Q, map)) {
    rc = -1;
    goto end;
  }
  C1_FOR(j, d.patients)
  for (int i = d.offset[j]; i < d.offset[j + 1]; i++) id[i] = j;
  ig_input h = {.G = 1,
                .N = n,
                .P = p,
                .q = q,
                .n_clusters = d.patients,
                .n_batches = d.b,
                .topology = 2,
                .cluster_id = id,
                .batch_id = d.plate,
                .X = Q,
                .Z = d.z,
                .eta_obs = y,
                .limit = &limit,
                .n_limit = 1,
                .gh_order = 1,
                .require_obs_estimable = 1};
  rc = -3;
  if (ig_setup(&a, &h, 0))
    goto end;
  memset(b, 0, sizeof b);
  C1_FOR(i, n) {
    double eta = ig_dot(p, d.x + i * p, beta);
    C1_FOR(j, p) b[j] += eta * Q[i * p + j];
  }
  int r = p + 1;
  C1_FOR(i, q)
  C1_FOR(j, i + 1) b[r++] = i == j ? 2 * log(L[i * q + i]) : L[i * q + j];
  b[r] = log(tau);
  C1_FOR(it, 20) {
    if (!isfinite(ig_eval(&a, b, g, H, 1)))
      goto end;
    C1_FOR(i, p) memcpy(A + i * p, H + i * D, p * sizeof(double));
    if (!ig_inv(p, A, V, 0))
      goto end;
    ig_mv(p, V, g, step);
    C1_FOR(i, p) b[i] += step[i];
    if (ig_dot(p, step, step) < 1e-16 * n) {
      ig_mv(p, map, b, beta);
      C1_FOR(i, p) ig_mv(p, V, map + i * p, tmp + i * p);
      C1_FOR(i, p) ig_mv(p, map, tmp + i * p, cov + i * p);
      rc = 0;
      break;
    }
  }
end:
  ig_free(&a);
  free(Q);
  free(id);
  return rc;
}

/* C1-v2. The RUV score equation in ice_cs_adjust includes errors in
   loadings. Its auto branch supplies the gate, but uses different weights.
   All estimable proteins are the core here. The literal Huber objective
   (correct=0) is also exposed for a sensitivity comparison. */
typedef struct {
  double alpha[ICE_CS_K], omega, modal, T2, step;
  int iterations, rank, converged, fallback;
} c1_alignment;
/* Partial R^2 in original visit coordinates for one contrast. The
   mixed-model factors need not be Euclidean-orthogonal to X after
   unwhitening. Restore the sqrt(n) scaling used by c1_unified. */
static inline int c1_absorption(int n, int p, int k, const double *x,
                                const double *L, const double *factors,
                                const c1_alignment *m, ice_cs_meta *risk) {
  if (p < 1 || p > C1_MAX || k < 0 || k > ICE_CS_K || n < p+k || !x ||
      !L || !risk || !m || (k && !factors))
    return -1;
  memset(risk, 0, sizeof *risk);
  risk->k = k;
  if (!k)
    return 0;
  double *q = malloc((size_t)n*(p+k)*sizeof(double));
  if (!q)
    return -2;
  double map[p*p], w[p], a[k], gram[k*k], inv[k*k];
  int rc = -3;
  if (c1_qr(n, p, x, q, map))
    goto end;
  C1_FOR(i, p) {
    w[i] = 0;
    C1_FOR(j, p) w[i] += L[j]*map[j*p+i];
  }
  double norm = sqrt(ig_dot(p, w, w));
  if (!(norm > 0))
    goto end;
  double *z = q+(size_t)n*p;
  C1_FOR(j, k) {
    double *u = z+(size_t)j*n;
    C1_FOR(i, n) u[i] = sqrt(n)*factors[(size_t)j*n+i];
    a[j] = m->omega*m->alpha[j]/norm;
    C1_FOR(l, p) {
      double b = 0;
      C1_FOR(i, n) b += q[i*p+l]*u[i];
      a[j] += b*w[l]/norm;
      C1_FOR(i, n) u[i] -= b*q[i*p+l];
    }
    C1_FOR(l, j+1) gram[j*k+l] = gram[l*k+j] = ig_dot(n, u, z+(size_t)l*n);
    risk->r2_x[j] = a[j]*a[j]/(gram[j*k+j]+a[j]*a[j]);
    risk->max_r2_x = fmax(risk->max_r2_x, risk->r2_x[j]);
  }
  if (!ice_cs_inv(gram, inv, k))
    goto end;
  double s = 0;
  C1_FOR(i, k) s += a[i]*ig_dot(k, inv+i*k, a);
  if (!(s >= 0) || !isfinite(s))
    goto end;
  risk->joint_r2_x = s/(1+s);
  risk->absorption_risk = risk->joint_r2_x >= .10;
  rc = 0;
end:
  free(q);
  return rc;
}

static inline double c1_gate(int k, double modal, double T2) {
  static const double chi[] = {0,         6.634897,  9.210340,  11.344867,
                               13.276704, 15.086272, 16.811894, 18.475307,
                               20.090235, 21.665994, 23.209251, 24.724970,
                               26.216967, 27.688250, 29.141238, 30.577914};
  if (k < 1 || k > 15 || modal < .55 || !(T2 > chi[k]))
    return 0;
  double t = fmin(1, T2 / chi[k] - 1);
  return t * t * (3 - 2 * t);
}
/* Inverse on the active subspace. Jacobi eigenvectors are rows. */
static inline int c1_active(int k, double *a, double cutoff, double *inv) {
  double vec[ICE_CS_K * ICE_CS_K], eig[ICE_CS_K];
  ice_cs_eig(a, vec, eig, k);
  memset(inv, 0, k * k * sizeof(double));
  int rank = 0;
  if (!(eig[0] > 0))
    return 0;
  C1_FOR(s, k) if (eig[s] > cutoff * eig[0]) {
    rank++;
    C1_FOR(i, k)
    C1_FOR(j, k) inv[i * k + j] += vec[s * k + i] * vec[s * k + j] / eig[s];
  }
  return rank;
}
/* Evaluate the undamped fixed-point residual at alpha. Leave both the
   inverse and the influence rows at this same iterate. */
static inline int c1_residual(int G, int k, int n, const ice_cs_row *rows,
                              int correct, const double *alpha, double *inv,
                              double *influence, double *delta, double *norm) {
  double a[k * k], rhs[k];
  memset(a, 0, sizeof a);
  memset(rhs, 0, sizeof rhs);
  C1_FOR(g, G) {
    const ice_cs_row *r = rows + g;
    if (!(r->se > 0))
      continue;
    double u = r->delta - ig_dot(k, r->gamma, alpha), s = r->se;
    double w = fmin(1, 1.345 / fmax(1e-15, fabs(u / s))) / (s * s);
    C1_FOR(j, k) {
      double c = correct ? r->cross[j] : 0;
      rhs[j] += w * (r->delta * r->gamma[j] - c);
      influence[(size_t)g * k + j] =
          w * (u * r->gamma[j] - c +
               (correct ? ig_dot(k, r->cov + j * k, alpha) : 0));
      C1_FOR(h, k)
      a[j * k + h] +=
          w * (r->gamma[j] * r->gamma[h] - (correct ? r->cov[j * k + h] : 0));
    }
  }
  int rank = c1_active(k, a, 1 / sqrt((double)n), inv);
  *norm = 0;
  C1_FOR(j, k) {
    delta[j] = ig_dot(k, inv + j * k, rhs) - alpha[j];
    if (!isfinite(delta[j]))
      return -4;
    *norm = fmax(*norm, fabs(delta[j]));
  }
  return rank;
}
/* Influence rows are retained to propagate covariance across contrast
   rows sharing the same proteins. Zero information closes the gate. */
static inline int c1_irls(int G, int k, const ice_cs_row *rows, int correct,
                          c1_alignment *m, double *influence) {
  int n = 0;
  C1_FOR(g, G) n += rows[g].se > 0;
  memset(m, 0, sizeof *m);
  if (n < k + 2)
    return -3;
  double a[k * k], inv[k * k], delta[k], *alpha = m->alpha;
  /* Retry the literal Huber equation from zero if EIV stalls. A tiny
     accepted fraction never counts as evidence of stationarity. */
  for (int attempt = 0; attempt <= !!correct; attempt++) {
    int eiv = correct && !attempt;
    memset(m, 0, sizeof *m);
    m->fallback = attempt;
    m->rank = c1_residual(G, k, n, rows, eiv, alpha, inv, influence, delta,
                          &m->step);
    if (!m->rank) {
      memset(influence, 0, (size_t)G * k * sizeof(double));
      return 0;
    }
    for (int it = 1; it <= 60 && m->rank > 0; it++) {
      m->iterations = it;
      if (m->step < 1e-12) {
        m->converged = 1;
        break;
      }
      if (it == 60)
        break;
      int accepted = 0;
      for (double f = 1; f >= 0x1p-16; f *= .5) {
        double trial[k], next[k], norm;
        C1_FOR(j, k) trial[j] = alpha[j] + f * delta[j];
        int rank = c1_residual(G, k, n, rows, eiv, trial, inv, influence,
                               next, &norm);
        if (rank <= 0 || norm >= m->step)
          continue;
        memcpy(alpha, trial, sizeof trial);
        memcpy(delta, next, sizeof next);
        m->step = norm;
        m->rank = rank;
        accepted = 1;
        break;
      }
      if (!accepted)
        break;
    }
    if (m->converged)
      break;
  }
  if (!m->converged) {
    memset(influence, 0, (size_t)G * k * sizeof(double));
    return -4;
  }
  memset(a, 0, sizeof a);
  C1_FOR(g, G) if (rows[g].se > 0) {
    const ice_cs_row *r = rows + g;
    double tmp[k], *h = influence + (size_t)g * k;
    ig_mv(k, inv, h, tmp);
    memcpy(h, tmp, sizeof tmp);
    C1_FOR(i, k) C1_FOR(j, k) a[i * k + j] += h[i] * h[j];
    m->modal += fabs(r->delta - ig_dot(k, r->gamma, alpha)) <= 2.5 * r->se;
  }
  m->modal /= n;
  c1_active(k, a, 1e-10, inv);
  C1_FOR(i, k) m->T2 += alpha[i] * ig_dot(k, inv + i * k, alpha);
  if (!isfinite(m->T2))
    return -4;
  m->omega = c1_gate(k, m->modal, m->T2);
  return 0;
}
/* Joint delta covariance for r contrasts. Each row of J differentiates
   an alignment component with respect to all p+k fitted coefficients.
   Input Fisher blocks are fixed, independent between calibration proteins. */
static inline int c1_control_delta(int G, int p, int k, int r, const double *L,
                                  const double *beta, const double *cov,
                                  const int *status, const unsigned char *mask,
                                  const c1_alignment *m, const double *inv,
                                  double *va) {
  int d = p+k, h = r*k;
  double J[h*d], tmp[d];
  memset(va, 0, h*h*sizeof(double));
  C1_FOR(g, G) if (mask[g] && (!status || status[g] >= 0)) {
    const double *b = beta+(size_t)g*d, *S = cov+(size_t)g*d*d;
    C1_FOR(i, r) {
      const double *l = L+i*p;
      double u = ig_dot(p, l, b) - ig_dot(k, b+p, m[i].alpha);
      C1_FOR(a, p) tmp[a] = ig_dot(p, S+a*d, l);
      double w = 1 / ig_dot(p, l, tmp);
      C1_FOR(j, k) {
        const double *row = inv+(i*k+j)*k;
        double v = w*ig_dot(k, row, b+p), *z = J+(i*k+j)*d;
        C1_FOR(a, p) z[a] = v*l[a];
        C1_FOR(a, k) z[p+a] = w*u*row[a] - v*m[i].alpha[a];
      }
    }
    C1_FOR(i, h) {
      ig_mv(d, S, J+i*d, tmp);
      C1_FOR(j, i+1) {
        va[i*h+j] += ig_dot(d, tmp, J+j*d);
        if (!isfinite(va[i*h+j]))
          return -4;
        va[j*h+i] = va[i*h+j];
      }
    }
  }
  return 0;
}

/* Call after c1_unified. A non-NULL mask selects known-null rows for
   corrected alignment with joint Fisher delta covariance and excludes
   them from testing. For control-only factors use c1_unified_masked.
   NULL retains the original blind sandwich estimator. p is ORIGINAL fixed rank, d=p+k. L is r by p.
   status may be NULL. Outputs: m[r], va[r,k,r,k] (unscaled sandwich,
   NULL allowed at k=0), theta[G,r], V[G,r,r], out[G,4] as in c1_test.
   Failed fits have p=1 and contribute neither scores nor information.
   Returns zero on success. No input may alias an output. */
static inline int c1_debias_masked(int G, int p, int k, int r, const double *L,
                            const double *beta, const double *cov,
                            const int *status, double df, int correct,
                            c1_alignment *m, double *va, double *theta,
                            double *V, double *out,
                            const unsigned char *control_mask) {
  if (G < 1 || p < 1 || p > C1_MAX || k < 0 || k > ICE_CS_K || p + k > C1_MAX ||
      r < 1 || r > p || !L || !beta || !cov || !m || (k && !va) || !theta ||
      !V || !out || !(df > 0) || !isfinite(df))
    return -1;
  int d = p + k, h = r * k, rc = -2;
  double M[r * d], eye[r * r];
  memset(M, 0, sizeof M);
  memset(eye, 0, sizeof eye);
  memset(m, 0, r * sizeof *m);
  C1_FOR(i, r) {
    memcpy(M + i * d, L + i * p, p * sizeof(double));
    eye[i * r + i] = 1;
  }
  ice_cs_row *rows = NULL;
  double *influence = NULL;
  if (k) {
    rows = calloc(G, sizeof *rows);
    influence = calloc((size_t)h * (control_mask ? k : G), sizeof(double));
    if (!rows || !influence)
      goto end;
    C1_FOR(i, r) {
      C1_FOR(g, G) if ((!status || status[g] >= 0) &&
                       (!control_mask || control_mask[g])) {
        ice_cs_row *a = rows + g;
        const double *b = beta + (size_t)g * d, *S = cov + (size_t)g * d * d;
        double tmp[d];
        ig_mv(d, S, M + i * d, tmp);
        a->delta = ig_dot(p, L + i * p, b);
        a->se = sqrt(ig_dot(p, L + i * p, tmp));
        if (!(a->se > 0) || !isfinite(a->se) || !isfinite(a->delta)) {
          rc = -4;
          goto end;
        }
        memcpy(a->gamma, b + p, k * sizeof(double));
        memcpy(a->cross, tmp + p, k * sizeof(double));
        C1_FOR(j, k)
        memcpy(a->cov + j * k, S + (p + j) * d + p, k * sizeof(double));
      }
      if (control_mask) {
        ice_cs_meta a = {0};
        C1_FOR(g, G) rows[g].nu = rows[g].se > 0;
        rc = ice_cs_anchor(G, k, rows, control_mask, &a, influence+i*k*k);
        if (!rc) {
          memcpy(m[i].alpha, a.alpha, k*sizeof(double));
          m[i].omega = 1;
          m[i].T2 = a.T2;
          m[i].modal = a.modal;
          m[i].rank = k;
          m[i].iterations = 1;
        }
      } else
        rc = c1_irls(G, k, rows, correct, m + i, influence + (size_t)i * G * k);
      if (rc)
        goto end;
      C1_FOR(j, k) M[i * d + p + j] = -m[i].omega * m[i].alpha[j];
    }
    if (control_mask) {
      rc = c1_control_delta(G, p, k, r, L, beta, cov, status, control_mask,
                            m, influence, va);
      if (rc)
        goto end;
    } else C1_FOR(i, h) C1_FOR(j, i + 1) {
      double a = 0;
      const double *x = influence + (size_t)(i / k) * G * k + i % k;
      const double *y = influence + (size_t)(j / k) * G * k + j % k;
      C1_FOR(g, G) a += x[(size_t)g * k] * y[(size_t)g * k];
      va[i * h + j] = va[j * h + i] = a;
    }
  }
  C1_FOR(g, G) {
    double *t = theta + (size_t)g * r, *v = V + (size_t)g * r * r,
           *o = out + (size_t)g * 4;
    if ((status && status[g] < 0) || (control_mask && control_mask[g])) {
      memset(t, 0, r * sizeof(double));
      memset(v, 0, r * r * sizeof(double));
      o[0] = o[2] = o[3] = 0;
      o[1] = 1;
      continue;
    }
    const double *b = beta + (size_t)g * d, *S = cov + (size_t)g * d * d;
    C1_FOR(i, r) {
      double tmp[d];
      t[i] = ig_dot(d, M + i * d, b);
      ig_mv(d, S, M + i * d, tmp);
      C1_FOR(j, i + 1) {
        double delta = 0;
        C1_FOR(a, k)
        C1_FOR(l, k) delta += va[(i * k + a) * h + j * k + l] *
                              (b[p + a] * b[p + l] + S[(p + a) * d + p + l]);
        v[i * r + j] = v[j * r + i] =
            ig_dot(d, tmp, M + j * d) + m[i].omega * m[j].omega * delta;
      }
    }
    if (c1_test(r, r, eye, t, v, df, o)) {
      rc = -5;
      goto end;
    }
  }
  rc = 0;
end:
  free(rows);
  free(influence);
  return rc;
}
static inline int c1_debias(int G, int p, int k, int r, const double *L,
                            const double *beta, const double *cov,
                            const int *status, double df, int correct,
                            c1_alignment *m, double *va, double *theta,
                            double *V, double *out) {
  return c1_debias_masked(G, p, k, r, L, beta, cov, status, df, correct,
                          m, va, theta, V, out, NULL);
}
#undef C1_FOR
#endif
