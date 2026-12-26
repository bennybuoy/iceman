/* Coupled within-protein spline and load-shock guard. Matrices are row major.
   The front ends put runs in canonical profile order before any reductions. */
static double ice_sorted_sum(double *x, size_t n) {
  qsort(x, n, sizeof(double), cmp_double);
  double s = 0;
  for (size_t i = 0; i < n; i++)
    s += x[i];
  return s;
}
static double wp_corr(const double *x, const double *y, int n) {
  double a = 0, b = 0, u = 0, v = 0, c = 0;
  for (int i = 0; i < n; i++) {
    a += x[i];
    b += y[i];
  }
  for (int i = 0; i < n; i++) {
    double r = x[i] - a / n, s = y[i] - b / n;
    u += r * r;
    v += s * s;
    c += r * s;
  }
  return u > 1e-24 && v > 1e-24 ? fabs(c) / sqrt(u * v) : 0;
}
/* Cubic marginal or quadratic interaction basis. Drop the final column. */
static int wp_basis(int m, const double *x, int k, int d, double *B,
                    double *tmp) {
  int n = 0;
  for (int i = 0; i < m; i++)
    if (isfinite(x[i]))
      tmp[n++] = x[i];
  if (n < 10)
    return 0;
  qsort(tmp, n, sizeof(double), cmp_double);
  double l = quantile_sorted_c(tmp, n, .005),
         h = quantile_sorted_c(tmp, n, .995),
         med = quantile_sorted_c(tmp, n, .5);
  if (h - l <= 1e-12)
    return 0;
  double t[16];
  int z = 0;
  for (int j = 0; j <= d; j++)
    t[z++] = l;
  for (int j = 1; j <= k; j++) {
    double q = quantile_sorted_c(tmp, n, (double)j / (k + 1));
    if (j == 1 || q > t[z - 1])
      t[z++] = q;
  }
  for (int j = 0; j <= d; j++)
    t[z++] = h;
  int p = z - d - 2;
  double avg[12] = {0};
  for (int i = 0; i < m; i++) {
    double u = isfinite(x[i]) ? fmin(h, fmax(l, x[i])) : med, b[16] = {0};
    for (int j = 0; j < z - 1; j++)
      b[j] =
          (t[j] <= u && u < t[j + 1]) || (u == h && t[j] < h && t[j + 1] == h);
    for (int r = 1; r <= d; r++)
      for (int j = 0; j < z - 1 - r; j++) {
        double a = t[j + r] - t[j], c = t[j + r + 1] - t[j + 1];
        b[j] = (a > 0 ? (u - t[j]) / a * b[j] : 0) +
               (c > 0 ? (t[j + r + 1] - u) / c * b[j + 1] : 0);
      }
    for (int j = 0; j < p; j++)
      avg[j] += (B[(size_t)i * p + j] = b[j]);
  }
  for (int i = 0; i < m; i++)
    for (int j = 0; j < p; j++)
      B[(size_t)i * p + j] -= avg[j] / m;
  return p;
}
static double wp_pen(int i, int j, int p) {
  double a = i == j ? (p < 3 ? 1e-3 : 1e-6) : 0;
  for (int k = 0; k < p - 2; k++)
    if (i >= k && i <= k + 2 && j >= k && j <= k + 2)
      a += (i == k + 1 ? -2 : 1) * (j == k + 1 ? -2 : 1);
  return a;
}
static void wp_weights(size_t mn, double *res, double *w, double *tmp,
                       double clip) {
  size_t z = 0;
  for (size_t i = 0; i < mn; i++)
    if (w[i])
      tmp[z++] = res[i];
  if (z <= 20)
    return;
  double med = clip == 3.5 ? 0 : median_buf_size(tmp, z);
  for (size_t i = 0; i < z; i++)
    tmp[i] = fabs(tmp[i] - med);
  double cut = clip * fmax(1e-6, 1.4826 * median_buf_size(tmp, z));
  for (size_t i = 0; i < mn; i++)
    if (w[i]) {
      if (clip == 3.5)
        res[i] = fmin(cut, fmax(-cut, res[i]));
      else
        w[i] = fabs(res[i]) > cut ? cut / fabs(res[i]) : 1;
    }
}
static int wp_spline(int m, int g, int n, const int *st, const int *en,
                     const double *y, const double *meta, double *psi,
                     double *edf) {
  size_t mn = (size_t)m * n;
  int multi = 0;
  for (int i = 0; i < g; i++)
    if (en[i] - st[i] >= 2)
      multi += en[i] - st[i];
  if (multi < 20)
    return 0;
  double *buf = calloc((size_t)m * 32 + mn, sizeof(double));
  if (!buf)
    return -1;
  double *a = buf, *b = a + 11 * m, *c = b + 8 * m, *d = c + 6 * m,
         *ch = d + 5 * m, *levels = ch + m, *tmp = levels + m;
  int na = wp_basis(m, meta, 8, 3, a, tmp),
      nb = wp_basis(m, meta + m, 5, 3, b, tmp);
  int nc = wp_basis(m, meta, 4, 2, c, tmp),
      nd = wp_basis(m, meta + m, 3, 2, d, tmp), nz = 0;
  for (int i = 0; i < m; i++)
    if (isfinite(meta[2 * m + i]))
      tmp[nz++] = meta[2 * m + i];
  int np = 0, maxcnt = 0;
  double ref = 0;
  if (nz > 10) {
    double med = median_small(tmp, nz);
    for (int i = 0; i < m; i++)
      tmp[i] = ch[i] =
          nearbyint(isfinite(meta[2 * m + i]) ? meta[2 * m + i] : med);
    qsort(tmp, m, sizeof(double), cmp_double);
    for (int i = 0, j; i < m; i = j) {
      for (j = i + 1; j < m && tmp[j] == tmp[i]; j++) {
      }
      if (j - i >= 50) {
        levels[np++] = tmp[i];
        if (j - i > maxcnt) {
          maxcnt = j - i;
          ref = tmp[i];
        }
      }
    }
  }
  int p = na + nb + nc * nd + (np > 1 ? np - 1 : 0);
  if (!p) {
    free(buf);
    return 0;
  }
  size_t pp = (size_t)p * p;
  double *work = calloc((size_t)m * p + 3 * pp + 2 * (size_t)p * n + 2 * mn +
                            m + 4 * p + n,
                        sizeof(double));
  if (!work) {
    free(buf);
    return -1;
  }
  double *B = work, *P = B + (size_t)m * p, *H = P + pp, *L = H + pp,
         *th = L + pp, *w = th + p * n, *R = w + mn, *alpha = R + mn,
         *mean = alpha + m, *row = mean + p, *sol = row + p, *ed = sol + p;
  for (int i = 0; i < m; i++) {
    double *u = B + (size_t)i * p;
    int h = 0;
    for (int j = 0; j < na; j++)
      u[h++] = a[(size_t)i * na + j];
    for (int j = 0; j < nb; j++)
      u[h++] = b[(size_t)i * nb + j];
    for (int j = 0; j < nc; j++)
      for (int k = 0; k < nd; k++)
        u[h++] = c[(size_t)i * nc + j] * d[(size_t)i * nd + k];
    for (int j = 0; j < np; j++)
      if (levels[j] != ref)
        u[h++] = ch[i] == levels[j];
    for (int j = 0; j < p; j++)
      mean[j] += u[j];
  }
  for (int i = 0; i < m; i++)
    for (int j = 0; j < p; j++)
      B[(size_t)i * p + j] -= mean[j] / m;
  for (int i = 0; i < p; i++)
    for (int j = 0; j < p; j++) {
      int u = i - na - nb, v = j - na - nb;
      double val = 0;
      if (i < na && j < na)
        val = wp_pen(i, j, na);
      else if (i >= na && j >= na && u < 0 && v < 0)
        val = wp_pen(i - na, j - na, nb);
      else if (u >= 0 && v >= 0 && u < nc * nd && v < nc * nd)
        val = 2 * ((u % nd == v % nd) * wp_pen(u / nd, v / nd, nc) +
                   (u / nd == v / nd) * wp_pen(u % nd, v % nd, nd) +
                   1e-4 * (i == j));
      else if (i == j)
        val = .05;
      P[(size_t)i * p + j] = 50 * val;
    }
  for (int h = 0; h < g; h++)
    if (en[h] - st[h] >= 2)
      for (size_t i = (size_t)st[h] * n; i < (size_t)en[h] * n; i++)
        w[i] = isfinite(y[i]);
  double df = 0;
  for (int it = 0; it < 3; it++) {
    for (int i = 0; i < m; i++) {
      int z = 0;
      for (size_t r = (size_t)i * n; r < (size_t)(i + 1) * n; r++)
        if (w[r])
          tmp[z++] = w[r] * (y[r] - psi[r]);
      double num = ice_sorted_sum(tmp, z);
      memcpy(tmp, w + (size_t)i * n, n * sizeof(double));
      alpha[i] = num / fmax(1e-30, ice_sorted_sum(tmp, n));
    }
    for (int r = 0; r < n; r++) {
      double *t = th + r * p;
      memset(t, 0, p * sizeof(double));
      memset(H, 0, pp * sizeof(double));
      int cnt = 0;
      for (int phase = 0; phase < 2; phase++) {
        for (int h = 0; h < g; h++) {
          memset(mean, 0, p * sizeof(double));
          double sw = 0, sy = 0;
          int z = 0;
          for (int i = st[h]; i < en[h]; i++) {
            size_t l = (size_t)i * n + r;
            if (!w[l])
              continue;
            z++;
            sw += w[l];
            sy += w[l] * (y[l] - alpha[i]);
            for (int j = 0; j < p; j++)
              mean[j] += w[l] * B[(size_t)i * p + j];
          }
          if (z < 2)
            continue;
          if (!phase) {
            cnt += z;
            if (it == 2)
              df += z - 1;
          }
          for (int j = 0; j < p; j++)
            mean[j] /= sw;
          for (int i = st[h]; i < en[h]; i++) {
            size_t l = (size_t)i * n + r;
            if (!w[l])
              continue;
            double v = y[l] - alpha[i] - sy / sw;
            for (int j = 0; j < p; j++) {
              row[j] = B[(size_t)i * p + j] - mean[j];
              if (phase)
                v -= row[j] * t[j];
              else {
                double f = row[j] * w[l];
                t[j] += f * v;
                for (int k = 0; k <= j; k++)
                  H[(size_t)j * p + k] += f * row[k];
              }
            }
            if (phase)
              R[l] = v;
          }
        }
        if (phase)
          break;
        if (cnt < p + 5) {
          memset(t, 0, p * sizeof(double));
          break;
        }
        for (size_t j = 0; j < pp; j++)
          L[j] = H[j] + P[j];
        double ld;
        if (ice_wb_chol(p, L, &ld)) {
          free(buf);
          free(work);
          return -2;
        }
        ice_wb_triangular(p, L, t, t);
        if (it == 2)
          for (int j = 0; j < p; j++) {
            for (int k = 0; k < p; k++)
              row[k] = k < j ? H[(size_t)j * p + k] : H[(size_t)k * p + j];
            ice_wb_triangular(p, L, row, sol);
            ed[r] += sol[j];
          }
      }
    }
    for (int j = 0; j < p; j++) {
      for (int r = 0; r < n; r++)
        tmp[r] = th[r * p + j];
      double avg = ice_sorted_sum(tmp, n) / n;
      for (int r = 0; r < n; r++)
        th[r * p + j] -= avg;
    }
    for (int i = 0; i < m; i++)
      for (int r = 0; r < n; r++) {
        double v = 0;
        for (int j = 0; j < p; j++)
          v += B[(size_t)i * p + j] * th[r * p + j];
        psi[(size_t)i * n + r] = v;
      }
    if (it < 2)
      wp_weights(mn, R, w, tmp, 1.345);
  }
  for (int r = 0; r < n; r++) {
    for (int i = 0; i < m; i++)
      tmp[i] = psi[(size_t)i * n + r];
    double med = median_small(tmp, m);
    for (int i = 0; i < m; i++)
      psi[(size_t)i * n + r] -= med;
  }
  *edf = fmax(1, df / fmax(1, df - ice_sorted_sum(ed, n)));
  free(buf);
  free(work);
  return 0;
}
/* Jacobi rotations on the centred Gram matrix. */
static double wp_eig(int n, double *A, double *V, double *ell, double *bulk) {
  memset(V, 0, (size_t)n * n * sizeof(double));
  double trace = 0;
  for (int i = 0; i < n; i++) {
    V[(size_t)i * n + i] = 1;
    trace += A[(size_t)i * n + i];
  }
  for (int iter = 0; iter < 60; iter++) {
    int changed = 0;
    for (int i = 0; i < n; i++)
      for (int j = i + 1; j < n; j++) {
        double b = A[(size_t)i * n + j];
        if (fabs(b) <= trace * 1e-16)
          continue;
        double x = (A[(size_t)j * n + j] - A[(size_t)i * n + i]) / (2 * b),
               t = copysign(1, x) / (fabs(x) + hypot(1, x)),
               c = 1 / hypot(1, t), s = t * c;
        changed = 1;
        A[(size_t)i * n + i] -= t * b;
        A[(size_t)j * n + j] += t * b;
        A[(size_t)i * n + j] = A[(size_t)j * n + i] = 0;
        for (int k = 0; k < n; k++) {
          if (k != i && k != j) {
            double u = A[(size_t)k * n + i], v = A[(size_t)k * n + j];
            A[(size_t)i * n + k] = A[(size_t)k * n + i] = c * u - s * v;
            A[(size_t)j * n + k] = A[(size_t)k * n + j] = s * u + c * v;
          }
          double u = V[(size_t)k * n + i], v = V[(size_t)k * n + j];
          V[(size_t)k * n + i] = c * u - s * v;
          V[(size_t)k * n + j] = s * u + c * v;
        }
      }
    if (!changed)
      break;
  }
  int top = 0;
  for (int i = 1; i < n; i++)
    if (A[(size_t)i * n + i] > A[(size_t)top * n + top])
      top = i;
  *bulk = 0;
  for (int i = 0; i < n; i++) {
    ell[i] = sqrt(n) * V[(size_t)i * n + top];
    if (i != top)
      *bulk += fmax(0, A[(size_t)i * n + i]);
  }
  return A[(size_t)top * n + top];
}
/* Fully reorthogonalised Krylov basis. Solve the bounded Ritz system
   with the same Jacobi rotations as the small Gram path. */
static double wp_ritz(int m,int n,const double *r,double *ell,double *bulk) {
  int k=n<96?n:96;
  double *q=calloc(((size_t)k+1)*n+2u*k*k+k,sizeof(double));
  if(!q) return NAN;
  double *a=q+((size_t)k+1)*n,*v=a+k*k,*u=v+k*k;
  double trace=0;
  for(int i=0;i<m;i++){
    const double *x=r+(size_t)i*n;
    trace+=ice_wb_dot(n,x,x);
  }
  for(int i=0;i<n;i++) q[i]=sin(1.234567*(i+1));
  double norm=sqrt(ice_wb_dot(n,q,q));
  for(int i=0;i<n;i++) q[i]/=norm;
  for(int j=0;j<k;j++){
    double *x=q+(size_t)j*n,*y=x+n;
    for(int i=0;i<m;i++){
      const double *z=r+(size_t)i*n;
      double d=0;
      for(int l=0;l<n;l++) d+=x[l]*z[l];
      for(int l=0;l<n;l++) y[l]+=d*z[l];
    }
    for(int pass=0;pass<2;pass++) for(int h=0;h<=j;h++){
      const double *b=q+(size_t)h*n;
      double d=ice_wb_dot(n,y,b);
      a[j*k+h]+=d;
      a[h*k+j]=a[j*k+h];
      for(int l=0;l<n;l++) y[l]-=d*b[l];
    }
    norm=sqrt(ice_wb_dot(n,y,y));
    if(norm<=1e-16*trace) break;
    for(int l=0;l<n;l++) y[l]/=norm;
  }
  double top=wp_eig(k,a,v,u,bulk);
  *bulk=fmax(0,trace-top);
  for(int i=0;i<n;i++){
    double d=0;
    for(int j=0;j<k;j++) d+=u[j]*q[(size_t)j*n+i];
    ell[i]=d*sqrt((double)n/k);
  }
  free(q);
  return top;
}
static int wp_mp(int m, int g, int n, const int *st, const int *en,
                 const double *y, const int *core, double *ell, double *stats) {
  size_t mn = (size_t)m * n, nn = n>64 ? 0 : (size_t)n * n;
  double *w = calloc(3 * mn + 2 * nn + m + n, sizeof(double));
  if (!w)
    return -1;
  double *R = w + mn, *tmp = R + mn, *A = tmp + mn, *V = A + nn,
         *alpha = V + nn, *mean = alpha + m;
  int complete = 0, groups = 0;
  for (int h = 0; h < g; h++)
    if (en[h] - st[h] >= 3 && (!core || core[h])) {
      int k = 0;
      for (int i = st[h]; i < en[h]; i++) {
        int z = 0;
        for (int r = 0; r < n; r++)
          z += isfinite(y[(size_t)i * n + r]);
        alpha[i] = z;
        k += z == n;
      }
      if (k >= 3) {
        groups++;
        complete += k;
      }
    }
  int rect = complete >= 250 && groups >= 50, eligible = 0, rows = 0;
  double eff = 0;
  for (int h = 0; h < g; h++)
    if (en[h] - st[h] >= 3 && (!core || core[h])) {
      int k = 0;
      for (int i = st[h]; i < en[h]; i++)
        k += alpha[i] >= (rect ? n : 2);
      if (!k || (rect && k < 3))
        continue;
      for (int i = st[h]; i < en[h]; i++) {
        if (rect && alpha[i] < n)
          continue;
        rows++;
        if (alpha[i] >= 2) {
          eligible++;
          eff += (k - 1.) / k * alpha[i] / n;
        }
        for (size_t j = (size_t)i * n; j < (size_t)i * n + n; j++)
          w[j] = isfinite(y[j]);
      }
    }
  if (eligible < 30 || eff <= 0) {
    free(w);
    return 0;
  }
  for (int it = 0; it < 2; it++) {
    const double *src = rect && it ? R : y;
    for (int i = 0; i < m; i++) {
      int z = 0;
      for (size_t j = (size_t)i * n; j < (size_t)i * n + n; j++)
        if (w[j])
          tmp[z++] = w[j] * src[j];
      double s = ice_sorted_sum(tmp, z);
      memcpy(tmp, w + (size_t)i * n, n * sizeof(double));
      alpha[i] = s / fmax(1e-30, ice_sorted_sum(tmp, n));
    }
    for (int h = 0; h < g; h++)
      for (int r = 0; r < n; r++) {
        double s = 0, z = 0;
        int count = 0;
        for (int i = st[h]; i < en[h]; i++) {
          size_t j = (size_t)i * n + r;
          if (w[j]) {
            s += w[j] * (src[j] - alpha[i]);
            z += w[j];
            count++;
          }
        }
        for (int i = st[h]; i < en[h]; i++) {
          size_t j = (size_t)i * n + r;
          R[j] = count >= 2 && w[j] ? src[j] - alpha[i] - s / z : 0;
        }
      }
    if (!rect || !it)
      wp_weights(mn, R, w, tmp, rect ? 3.5 : 1.345);
  }
  for (int i = 0; i < m; i++)
    for (int r = 0; r < n; r++)
      mean[r] += (R[(size_t)i * n + r] *= sqrt(w[(size_t)i * n + r]));
  for (int i = 0; i < m; i++) {
    int z = 0;
    double s = 0;
    for (int r = 0; r < n; r++) {
      z += w[(size_t)i * n + r] > 0;
      tmp[r] = (R[(size_t)i * n + r] -= mean[r] / rows);
    }
    s = ice_sorted_sum(tmp, n);
    if (z < 2) {
      memset(R+(size_t)i*n,0,(size_t)n*sizeof(double));
      continue;
    }
    for (int r = 0; r < n; r++)
      R[(size_t)i * n + r] -= s / n;
    if(n<=64) for (int r = 0; r < n; r++)
      for (int j = 0; j < n; j++)
        A[(size_t)r * n + j] += R[(size_t)i * n + r] * R[(size_t)i * n + j];
  }
  double bulk, top = n>64 ? wp_ritz(m,n,R,ell,&bulk) : wp_eig(n, A, V, ell, &bulk),
               edge = 1 + sqrt((n - 1) / eff);
  if(!isfinite(top)){free(w);return -2;}
  stats[2] = bulk / (n - 2) / eff;
  double mp = (1 + 2 * pow(eff, -2. / 3)) * stats[2] * eff * edge * edge;
  stats[0] = mp > 0 ? top / mp : 0;
  stats[1] = fmax(0, top - mp) / (n * eff);
  free(w);
  return 0;
}
/* Diagnostics: warning, coherence, MP ratio, missing range, active, EDF
   multiplier, shock variance, bulk noise, core ratio, alignment, ell[n]. */
int ice_wposs_c(int m, int g, int n, int mode, const int *st, const int *en,
                const double *y, const double *meta, double *psi, double *out) {
  size_t mn = (size_t)m * n;
  memset(out, 0, (10 + n) * sizeof(double));
  out[5] = 1;
  memset(psi, 0, mn * sizeof(double));
  if (n < 3 || (mode == 0 && (n < 6 || n>256)) || m < 30 || m == g)
    return 0;
  double *a = calloc(mn + (size_t)g * n + 2 * m + 4 * n + g, sizeof(double));
  int *cnt = calloc(2u * g, sizeof(int));
  if (!a || !cnt) {
    free(a);
    free(cnt);
    return -1;
  }
  int rc = 0, *core = cnt + g;
  double *prof = a + mn, *tmp = prof + (size_t)g * n, *sd = tmp + m + n,
         *med = sd + g, *miss = med + n, *sh = miss + n, *ell = out + 10;
  if (mode && meta) {
    rc = wp_spline(m, g, n, st, en, y, meta, psi, out + 5);
    if (rc)
      goto end;
  }
  for (size_t j = 0; j < mn; j++)
    a[j] = y[j] - psi[j];
  double full[3] = {0}, sub[3] = {0}, lo = 1, hi = 0;
  rc = wp_mp(m, g, n, st, en, a, NULL, ell, full);
  if (rc)
    goto end;
  for (int r = 0; r < n; r++) {
    int z = 0;
    for (int i = 0; i < m; i++)
      if (isfinite(a[(size_t)i * n + r]))
        tmp[z++] = a[(size_t)i * n + r];
    med[r] = z ? median_small(tmp, z) : 0;
    miss[r] = 1 - (double)z / m;
    lo = fmin(lo, miss[r]);
    hi = fmax(hi, miss[r]);
  }
  out[1] = wp_corr(ell, med, n) * wp_corr(ell, miss, n) * wp_corr(med, miss, n);
  out[2] = full[0];
  out[3] = hi - lo;
  double t = t_isf_c(.025, n - 2),
         threshold = fmax(.25, pow(t * t / (n - 2 + t * t), 1.5));
  if (full[1] > 0 && out[1] >= threshold && hi - lo >= .035) {
    for (int i = 0; i < g; i++)
      cnt[i] = en[i] - st[i];
    rc = prelim_profiles_c(a, st, en, m, g, n, prof);
    if (rc)
      goto end;
    rc = pairwise_mode_sync_v7_c(prof, cnt, g, n, 3, 50, sh);
    if (rc)
      goto end;
    int k = 0;
    for (int i = 0; i < g; i++) {
      int z = 0;
      sd[i] = INFINITY;
      for (int j = 0; j < n; j++)
        if (isfinite(prof[(size_t)i * n + j]))
          tmp[m + z++] = prof[(size_t)i * n + j] - sh[j];
      if (cnt[i] < 3 || z < 3 || z < n - 1)
        continue;
      double u = ice_sorted_sum(tmp + m, z) / z;
      for (int j = 0; j < z; j++) {
        double v = tmp[m + j] - u;
        tmp[m + j] = v * v;
      }
      tmp[k++] = sd[i] = sqrt(ice_sorted_sum(tmp + m, z) / (z - 1));
    }
    if (k >= 40) {
      sort_double_buf(tmp, k);
      double limit = quantile_sorted_c(tmp, k, .45);
      for (int i = 0; i < g; i++)
        core[i] = sd[i] <= limit;
      rc = wp_mp(m, g, n, st, en, a, core, sh, sub);
      if (rc)
        goto end;
      out[8] = sub[0];
      out[9] = wp_corr(sh, ell, n);
      out[0] = sub[1] > 0 && out[9] >= .5;
    }
  }
  out[4] = mode == 2 ? full[1] > 0 : mode == 1 && out[0];
  if (out[4]) {
    out[6] = full[1];
    out[7] = full[2];
  } else if (mode != 2) {
    out[5] = 1;
    memset(psi, 0, mn * sizeof(double));
  }
end:
  free(a);
  free(cnt);
  return rc;
}
int ice_shock_lrt_c(int g, int n, int p, const double *X, const double *diag,
                    const int *k, const int *obs, const double *delta,
                    double *se, double *lrt) {
  if (!diag[4])
    return 0;
  double *Q = calloc((size_t)n * p, sizeof(double));
  if (!Q)
    return -1;
  double res = n, norm = 0, dot = 0;
  for (int i = 0; i < p; i++) {
    double *u = Q + (size_t)i * n;
    for (int r = 0; r < n; r++)
      u[r] = X[r * p + i];
    for (int j = 0; j < i; j++) {
      double a = 0;
      for (int r = 0; r < n; r++)
        a += u[r] * Q[(size_t)j * n + r];
      for (int r = 0; r < n; r++)
        u[r] -= a * Q[(size_t)j * n + r];
    }
    norm = 0;
    dot = 0;
    for (int r = 0; r < n; r++) {
      norm += u[r] * u[r];
      dot += u[r] * diag[10 + r];
    }
    if (!(norm > 0)) {
      free(Q);
      return -2;
    }
    res -= dot * dot / norm;
    for (int r = 0; r < n; r++)
      u[r] /= sqrt(norm);
  }
  free(Q);
  double add = diag[6] *
               fmax(0, dot * dot / norm - fmax(0, res) / fmax(n - p, 1)) / norm;
  if (add > 0)
    for (int i = 0; i < g; i++)
      if (isfinite(se[i]) && se[i] > 0 && isfinite(lrt[i])) {
        double v = se[i] * se[i],
               b = !obs[i] && k[i] == 1 && diag[7] > 0 ? diag[7] / norm : v;
        se[i] = sqrt(v + add);
        lrt[i] *= b / (b + add);
        if (lrt[i] < 1e-4) {
          double u = delta[i] / se[i];
          lrt[i] = u * u;
        }
      }
  return 0;
}
