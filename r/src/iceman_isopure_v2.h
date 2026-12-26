/* Estimate background shares, their excess covariance and global coupling
   before normalisation. Missing cells have zero weight throughout. */
static double iso_loss(int m, int n, int g, int c, const int *col,
                       const int *st, const int *en, const int *use,
                       const double *y, const double *io, const double *b,
                       double k, double *work) {
  double *a = work, *d = a + m, *h = d + c, *grad = h + c, *tmp = grad + c,
         *res = tmp + c, *w = res + c, *J = w + c;
  double loss = 0;
  for (int l = 0; l < g; l++)
    if (use[l]) {
      for (int j = 0; j < c; j++)
        h[j] = d[j] = 0;
      for (int i = st[l]; i < en[l]; i++) {
        int z = 0;
        for (int j = 0; j < c; j++) {
          double v = y[(size_t)i * n + col[j]];
          if (isfinite(v))
            tmp[z++] = v;
        }
        a[i] = z ? ice_sorted_sum(tmp, z) / z : 0;
        for (int j = 0; j < c; j++) {
          double v = y[(size_t)i * n + col[j]];
          if (isfinite(v)) {
            d[j] += v - a[i];
            h[j]++;
          }
        }
      }
      for (int j = 0; j < c; j++)
        d[j] = h[j] ? v2_clip(d[j] / h[j], -8, 8) : 0;
      for (int it = 0; it <= 7; it++) {
        int z = 0;
        for (int j = 0; j < c; j++)
          if (h[j])
            tmp[z++] = exp2(d[j]);
        if (!z)
          break;
        double mu = log2(ice_sorted_sum(tmp, z) / z);
        for (int j = 0; j < c; j++) {
          if (h[j])
            d[j] = v2_clip(d[j] - mu, -8, 8);
          h[j] = grad[j] = 0;
        }
        for (int i = st[l]; i < en[l]; i++) {
          if (it)
            a[i] += mu;
          double sw = 0, s = 0;
          for (int j = 0; j < c; j++) {
            size_t u = (size_t)i * n + col[j];
            w[j] = 0;
            if (!isfinite(y[u]))
              continue;
            double q = fmin(.88, k * io[u]), signal = (1 - q) * exp2(d[j]),
                   mix = signal + q * b[u];
            J[j] = signal / mix;
            res[j] = y[u] - (a[i] + log2(mix));
            double r = fabs(res[j]);
            if (it == 7) {
              loss += r <= .25 ? .5 * r * r : .25 * (r - .125);
              continue;
            }
            w[j] = r <= .25 ? 1 : .25 / r;
            sw += w[j];
            s += w[j] * res[j];
          }
          if (!sw)
            continue;
          a[i] += s / sw;
          for (int j = 0; j < c; j++)
            if (w[j]) {
              grad[j] += w[j] * J[j] * (res[j] - s / sw);
              h[j] += w[j] * J[j] * J[j];
            }
        }
        double prior = .02 * k * k;
        for (int j = 0; j < c; j++)
          if (h[j] > 0)
            d[j] = v2_clip(
                d[j] + v2_clip((grad[j] - prior * d[j]) / (h[j] + prior), -1.5,
                               1.5),
                -8, 8);
      }
    }
  return loss;
}
/* Stable channel lists preserve the original within-plex reduction order. */
static int *iso_columns(int n,const int *plex,int compact) {
  int *off=calloc((size_t)n*3+1,sizeof(int));
  if(!off) return NULL;
  int *cols=off+n+1,*pos=cols+n;
  for(int i=0;i<n;i++){
    if(plex[i]<0 || plex[i]>=n) {free(off);return NULL;}
    pos[i]=off[plex[i]+1]++;
    if(compact && pos[i]>=ICE_PLEX) {free(off);return NULL;}
  }
  for(int i=0;i<n;i++) off[i+1]+=off[i];
  for(int i=0;i<n;i++) cols[off[plex[i]]+pos[i]]=i;
  return off;
}
int ice_iso_prepare_layout_c(int compact,int m, int g, int n, const int *st, const int *en,
                      const int *plex, const double *y, const double *io,
                      const double *rt, const double *sn, double *b,
                      double *omega, double *kappa) {
  /* Reject before converting log2 intensities to linear shares. */
  for (int i = 0; i < m; i++) {
    if (sn && !isfinite(sn[i])) return -1;
    for (int j = 0; j < n; j++) {
      size_t u = (size_t)i * n + j;
      if (y[u] > 500 || (isfinite(y[u]) && !isfinite(io[u]))) return -1;
    }
  }
  int *off=iso_columns(n,plex,compact);
  if(!off) return -1;
  size_t nn = (size_t)n * (compact ? ICE_PLEX : n), mn = (size_t)m * n;
  *kappa = 0;
  memset(omega, 0, nn * sizeof(double));
  for (size_t i = 0; i < mn; i++)
    b[i] = 1;
  double *S =
      calloc(mn + 3 * (size_t)m + 2 * nn + 90 * (size_t)n, sizeof(double));
  int *use=calloc(g,sizeof(int));
  if (!S || !use) {
    free(S);
    free(off); free(use);
    return -1;
  }
  double *work = S + mn, *tmp = work + m + 7u * (size_t)n, *times = tmp + m + n,
         *A = times + m, *V = A + nn, *grid = V + nn, *gm = grid + 80u * (size_t)n,
         *den = gm + n;

  double losses[21] = {0}, total = 0;
  int any = 0;
  for (int p = 0; p < n; p++) {
    int c=off[p+1]-off[p];
    const int *col=off+n+1+off[p];
    if (!c)
      continue;
    int nt = 0;
    memset(gm, 0, c * sizeof(double));
    memset(den, 0, c * sizeof(double));
    for (int i = 0; i < m; i++) {
      int z = 0;
      for (int j = 0; j < c; j++) {
        size_t u = (size_t)i * n + col[j];
        if (isfinite(y[u]))
          tmp[z++] = exp2(y[u]);
      }
      if (!z)
        continue;
      if (rt && isfinite(rt[i]))
        times[nt++] = rt[i];
      double avg = ice_sorted_sum(tmp, z) / z;
      if (!(avg > 0)) continue;
      for (int j = 0; j < c; j++) {
        size_t u = (size_t)i * n + col[j];
        if (isfinite(y[u])) {
          S[u] = exp2(y[u]) / avg;
          gm[j] += S[u];
          den[j]++;
        }
      }
    }
    for (int j = 0; j < c; j++)
      tmp[j] = gm[j] = den[j] ? gm[j] / den[j] : 1;
    double mean = ice_sorted_sum(tmp, c) / c;
    double knots[80];
    int nk = 0;
    sort_double_buf(times, nt);
    for (int t = 0; t < 80 && nt >= 5; t++) {
      double x = quantile_sorted_c(times, nt, t / 79.);
      if (nk && x == knots[nk - 1])
        continue;
      knots[nk] = x;
      double *val = grid + nk * c;
      nk++;
      for (int i = 0; i < nt; i++)
        tmp[i] = fabs(times[i] - x);
      sort_double_buf(tmp, nt);
      double h = tmp[(int)fmin(nt, fmax(15, ceil(.2 * nt))) - 1];
      h = 1.0001 * (h > 0 ? h : 1);
      for (int j = 0; j < c; j++)
        val[j] = den[j] = 0;
      for (int i = 0; i < m; i++) {
        double u = fabs(rt[i] - x) / h;
        if (!(u < 1))
          continue;
        double f = 1 - u * u * u, w = f * f * f;
        for (int j = 0; j < c; j++) {
          double s = S[(size_t)i * n + col[j]];
          if (s > 0) {
            val[j] += w * s;
            den[j] += w;
          }
        }
      }
      for (int j = 0; j < c; j++)
        tmp[j] = val[j] = den[j] ? val[j] / den[j] : gm[j];
      double avg = ice_sorted_sum(tmp, c) / c;
      for (int j = 0; j < c; j++)
        val[j] /= avg;
    }
    memset(A, 0, (size_t)c*c*sizeof(double));
    int complete = 0;
    double sw = 0;
    for (int i = 0; i < m; i++) {
      int t = 0;
      while (t + 1 < nk && knots[t + 1] < rt[i])
        t++;
      double f =
          t + 1 < nk
              ? v2_clip((rt[i] - knots[t]) / (knots[t + 1] - knots[t]), 0, 1)
              : 0;
      int ok = 1;
      for (int j = 0; j < c; j++) {
        size_t u = (size_t)i * n + col[j];
        double v =
            !nk || !isfinite(rt[i])
                ? gm[j] / mean
                : grid[(size_t)t * c + j] +
                      (f ? f * (grid[(size_t)(t + 1) * c + j] - grid[(size_t)t * c + j]) : 0);
        b[u] = v;
        if (!S[u] || v <= 1e-6)
          ok = 0;
        tmp[j] = den[j] = v2_clip(S[u] / v - 1, -2.5, 2.5);
      }
      if (!ok)
        continue;
      complete++;
      double avg = ice_sorted_sum(tmp, c) / c, w = !sn ? 1
                                                   : sn[i] > 0
                                                       ? sn[i] / (sn[i] + 25)
                                                       : .5;
      sw += w;
      for (int j = 0; j < c; j++)
        for (int k = 0; k < c; k++)
          A[(size_t)j * c + k] += w * (den[j] - avg) * (den[k] - avg);
    }
    if (complete >= 30 && c >= 3) {
      double bulk;
      wp_eig(c, A, V, den, &bulk);
      for (int j = 0; j < c; j++)
        tmp[j] = fmax(0, A[(size_t)j * c + j]);
      sort_double_buf(tmp, c);
      double floor = 1.25 * median_small(tmp + 1, c - 1);
      for (int j = 0; j < c; j++)
        for (int k = 0; k < c; k++)
          for (int l = 0; l < c; l++)
            omega[compact ? (size_t)col[j]*ICE_PLEX+k : (size_t)col[j]*n+col[k]] += V[(size_t)j * c + l] * V[(size_t)k * c + l] *
                                          fmax(0, A[(size_t)l * c + l] - floor) / sw;
    }
    int count = 0;
    for (int l = 0; l < g; l++) {
      double lo = 1, hi = 0;
      int rows = 0;
      for (int i = st[l]; i < en[l]; i++) {
        int z = 0;
        for (int j = 0; j < c; j++) {
          size_t u = (size_t)i * n + col[j];
          if (isfinite(y[u])) {
            lo = fmin(lo, io[u]);
            hi = fmax(hi, io[u]);
            z++;
          }
        }
        rows += z > 0;
      }
      use[l] = rows >= 2 ? (hi - lo >= .05 ? 2 : 1) : 0;
      count += use[l] == 2;
    }
    int eligible = 0, positive = 0;
    double cells = 0;
    for (int l = 0; l < g; l++) {
      use[l] = use[l] >= (count >= 25 ? 2 : 1);
      if (use[l])
        for (int i = st[l]; i < en[l]; i++) {
          int z = 0;
          for (int j = 0; j < c; j++) {
            size_t u = (size_t)i * n + col[j];
            if (isfinite(y[u])) {
              z++;
              positive |= io[u] > 0;
            }
          }
          eligible += z > 0;
          cells += z;
        }
    }
    if (eligible < 10)
      continue;
    any |= eligible >= 20 && positive;
    total += cells;
    for (int j = 0; j <= 20; j++)
      losses[j] +=
          iso_loss(m, n, g, c, col, st, en, use, y, io, b, j / 20., work);
  }
  int best = 0;
  for (int j = 1; j <= 20; j++)
    if (losses[j] < losses[best])
      best = j;
  if (any && best && losses[0] - losses[best] > 1e-7 * total) {
    *kappa = best / 20.;
    if (best < 20) {
      double l = losses[best - 1], r = losses[best + 1],
             d = l + r - 2 * losses[best];
      if (d > 1e-12 * total)
        *kappa += v2_clip(.025 * (l - r) / d, -.05, .05);
    }
  }
  free(S);
  free(off); free(use);
  return 0;
}
int ice_iso_prepare_c(int m, int g, int n, const int *st, const int *en,
                      const int *plex, const double *y, const double *io,
                      const double *rt, const double *sn, double *b,
                      double *omega, double *kappa) {
  return ice_iso_prepare_layout_c(0,m,g,n,st,en,plex,y,io,rt,sn,b,omega,kappa);
}
/* Six damped steps, one variance polish, then expected Fisher information.
   aux holds (effective interference, background share) after duplicate pooling.
 */
int curved_huber_schur_isopure_split_c(int compact,
    int G, int n, const int *st, const int *en, const int *plex,
    const double *aux, const double *omega, const double *raw, const double *y,
    const double *s2, const double *prior, const double *idf, const int *obs,
    const int *keep, const int *status, const int *bridge, double bridge_var,
    const double *rho, const double *df, double *alpha, double *eta, double *vd,
    double *V, double *phi, const double *fac, double *lever) {
  int err = 0;
  if (!aux)
    return 0;
  for (size_t i = 0; i < (size_t)n * (compact ? ICE_PLEX : n); i++)
    if (!isfinite(omega[i])) return -1;
  for (int g = 0; g < G; g++)
    for (size_t u = (size_t)st[g] * n; u < (size_t)en[g] * n; u++)
      if ((fac && !isfinite(fac[u])) ||
          (isfinite(y[u]) && (!isfinite(aux[2*u]) || !isfinite(aux[2*u+1]))))
        return -1;
  int *off=iso_columns(n,plex,compact);
  if(!off) return -1;
  int *cols=off+n+1,*pos=cols+n;
  int pitch=compact?ICE_PLEX:n;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8) reduction(| : err)
#endif
  for (int g = 0; g < G; g++) {
    if (status[g])
      continue;
    int start = st[g], k = en[g] - start, nc = 0;
    size_t o = (size_t)g*n;
    size_t nn = (size_t)n * pitch, kn = (size_t)k * n;
    double lo = 1, hi = 0, ku = 0;
    for (int r = 0; r < n; r++)
      nc += obs[o + r] > 0;
    for (int i = start; i < en[g]; i++)
      if (keep[i] > 0) {
        ku += 1. / keep[i];
        for (int r = 0; r < n; r++) {
          size_t u = (size_t)i * n + r;
          if (isfinite(y[u]) && obs[o + r]) {
            lo = fmin(lo, aux[2 * u]);
            hi = fmax(hi, aux[2 * u]);
          }
        }
      }
    if (!nc || !hi || !ku)
      continue;
    int multi = ku >= 1.5, gauge = multi && !bridge[g];
    double lambda = bridge[g] && multi ? 1 / bridge_var : 0;
    double *buf =
        calloc(6 * kn + nn + (compact?(size_t)n*ICE_EXTRA:0) + 3 * (size_t)k + 10 * (size_t)n, sizeof(double));
    if (!buf) {
      err = 1;
      continue;
    }
    double *b = buf, *s = b + kn, *R = s + kn, *J = R + kn, *U = J + kn,
           *C = U + kn, *H = C + kn, *a = H + nn, *D = a + k, *ga = D + k,
           *e = ga + k, *P = e + n, *tmp = P + n, *de = tmp + n, *diag = de + n,
           *den = diag + n, *z = den + n, *powd = z + n;
    double *rows=powd+3*(size_t)n;
    memcpy(e, eta + o, n * sizeof(double));
    for (int i = 0; i < k; i++)
      if (keep[start + i] > 0) {
        a[i] = multi ? alpha[start + i] : 0;
        for (int p = 0; p < n; p++) {
          int cnt = 0;
          for (int ix_r=off[p], r; ix_r<off[p+1] && ((r=cols[ix_r]),1); ix_r++)
            if (obs[o + r]) {
              size_t j = (size_t)i * n + r;
              size_t u = (size_t)start * n + j;
              if (!isfinite(y[u]))
                continue;
              s[j] = fmax(s2[u], 1e-4);
              tmp[cnt++] = b[j] =
                  aux[2 * u + 1] * exp2(v2_clip(y[u] - raw[u], -10, 10));
            }
          if (cnt) {
            double avg = ice_sorted_sum(tmp, cnt) / cnt;
            for (int ix_r=off[p], r; ix_r<off[p+1] && ((r=cols[ix_r]),1); ix_r++)
              if (s[(size_t)i * n + r])
                b[(size_t)i * n + r] /= avg;
          }
        }
      }
    for (int it = 0; it <= 8; it++) {
      int fisher = it == 8;
      memset(H, 0, nn * sizeof(double));
      memset(C, 0, kn * sizeof(double));
      memset(de, 0, n * sizeof(double));
      memset(den, 0, n * sizeof(double));
      double chi = 0;
      for (int i = 0; i < k; i++) {
        D[i] = lambda;
        ga[i] = -lambda * a[i];
      }
      for (int p = 0; p < n; p++) {
        int cnt = 0;
        double mx = -INFINITY;
        for (int ix_r=off[p], r; ix_r<off[p+1] && ((r=cols[ix_r]),1); ix_r++)
          if (obs[o + r]) {
            mx = fmax(mx, e[r]);
            tmp[cnt++] = e[r];
          }
        if (!cnt)
          continue;
        double avg = ice_sorted_sum(tmp, cnt) / cnt;
        for (int j = 0; j < cnt; j++)
          tmp[j] = exp2(fmax(tmp[j] - mx, -40));
        double mu = mx + log2(ice_sorted_sum(tmp, cnt) / cnt);
        int h = 0;
        for (int ix_r=off[p], r; ix_r<off[p+1] && ((r=cols[ix_r]),1); ix_r++)
          if (obs[o + r])
            tmp[h++] = powd[r] = exp2(v2_clip(e[r] - mu, -14, 14));
        double sum = ice_sorted_sum(tmp, cnt);
        for (int ix_r=off[p], r; ix_r<off[p+1] && ((r=cols[ix_r]),1); ix_r++) {
          P[r] = obs[o + r]
                     ? (fisher && multi ? 1. / cnt : powd[r] / sum)
                     : 0;
          z[r] = 0;
        }
        double stau = 0, wtau = 0, sv = 0;
        for (int i = 0; i < k; i++) {
          double om = 0;
          int ii = start + i;
          for (int ix_r=off[p], r; ix_r<off[p+1] && ((r=cols[ix_r]),1); ix_r++)
            if (P[r] && s[(size_t)i * n + r]) {
              size_t j = (size_t)i * n + r;
              size_t u = (size_t)ii * n + r;
              double q = aux[2 * u], sig = (1 - q) * powd[r],
                     mix = sig + q * b[j];
              R[j] = y[u] - (a[i] + mu + log2(mix));
              J[j] = sig / mix;
              double w = 1. / (keep[ii] * fmax(s2[u], 1e-4));
              stau += w * q;
              wtau += w;
              if (it == 6)
                continue;
              U[j] =
                  (multi ? fmin(1, 1.345 * sqrt(s[j]) / fmax(1e-30, fabs(R[j])))
                         : 1) /
                  (s[j] * keep[ii]);
              double jac = J[j];
              if (fisher) {
                double j0 = (1 - q) / (1 - q + q * b[j]);
                jac = multi ? j0 : fmin(j0, jac);
              }
              double v = U[j], f = v * jac;
              den[r] += v * J[j] * J[j];
              chi += v * R[j] * R[j];
              D[i] += v;
              ga[i] += v * R[j];
              om += v * (1 - jac);
              C[j] = f;
              H[(size_t)r*pitch+(compact?pos[r]:r)] += f * jac;
              z[r] += f * (1 - jac);
              sv += v * (1 - jac) * (1 - jac);
            }
          if (it != 6)
            for (int ix_r=off[p], r; ix_r<off[p+1] && ((r=cols[ix_r]),1); ix_r++)
              if (P[r]) {
                size_t j = (size_t)i * n + r;
                C[j] += om * P[r];
                de[r] += U[j] * J[j] * R[j];
              }
        }
        if (it == 6)
          continue;
        double tau = stau / fmax(wtau, 1e-30) / 1.5;
        tau *= tau;
        double gr = 0;
        for (int i = 0; i < k; i++)
          for (int ix_r=off[p], r; ix_r<off[p+1] && ((r=cols[ix_r]),1); ix_r++)
            if (P[r]) {
              size_t j = (size_t)i * n + r;
              gr += U[j] * (1 - J[j]) * R[j];
            }
        for (int ix_r=off[p], r; ix_r<off[p+1] && ((r=cols[ix_r]),1); ix_r++)
          if (P[r]) {
            de[r] += P[r] * gr - tau * (e[r] - avg);
            for (int ix_t=off[p], t; ix_t<off[p+1] && ((t=cols[ix_t]),1); ix_t++)
              if (P[t])
                H[(size_t)r*pitch+(compact?pos[t]:t)] += z[r] * P[t] + P[r] * z[t] + sv * P[r] * P[t] +
                                tau * ((r == t) - 1. / cnt);
          }
      }
      if (it == 6) {
        if (multi)
          for (int i = 0; i < k; i++) {
            int count = 0;
            double ss = 0;
            for (size_t j = (size_t)i * n; j < (size_t)i * n + n; j++)
              if (s[j]) {
                count++;
                ss += R[j] * R[j];
              }
            double df0 = idf[start + i], s0 = prior[start + i];
            if (count >= 3 && df0 > 0 && s0 > 0) {
              double upd = v2_clip(
                  (8 * s0 + df0 * ss / (count - 1)) / (8 + df0), 1e-4, 4);
              for (size_t j = (size_t)i * n; j < (size_t)i * n + n; j++)
                if (s[j])
                  s[j] += fmin(1, (hi - lo) / .15) * (fmin(upd, s[j]) - s[j]);
            }
          }
        /* Repeat the sixth evaluation once with the updated precision. */
        if (!multi)
          it++;
        continue;
      }

      double tr=0;
      for(int r=0;r<n;r++){
        diag[r]=H[(size_t)r*pitch+(compact?pos[r]:r)];
        tmp[r]=diag[r];
      }
      if(multi) for(int i=0;i<k;i++) if(D[i]>1e-15)
        for(int r=0;r<n;r++){
          double f=C[(size_t)i*n+r]/D[i];
          de[r]-=f*ga[i];
          if(compact) tmp[r]-=f*C[(size_t)i*n+r];
          else for(int t=0;t<n;t++) H[(size_t)r*n+t]-=f*C[(size_t)i*n+t];
        }
      for(int r=0;r<n;r++) tr+=fisher?diag[r]:(compact?tmp[r]:H[(size_t)r*n+r]);
      tr=fmax(tr/nc,1e-8);
      for(int r=0;r<n;r++){
        size_t j=(size_t)r*pitch+(compact?pos[r]:r);
        if(!obs[o+r]) {H[j]=1;continue;}
        H[j]+=tr*(fisher?1e-13:1e-12);
        if(!compact && gauge) for(int t=0;t<n;t++)
          if(obs[o+t]) H[(size_t)r*n+t]+=tr/nc;
      }
      /* The base is block diagonal. The shared ion intercepts and
         common gauge couple plexes through signed rank-one updates. */
      ice_wb_Dual inv={0};
      double ld;
      if(compact){
        for(int r=0;r<n;r++){
          tmp[r]=H[(size_t)r*pitch+pos[r]];
          double *row=rows+(size_t)r*ICE_EXTRA;
          for(int j=off[plex[r]];j<off[plex[r]+1];j++) if(cols[j]!=r){
            *row++=cols[j]+1.;
            *row++=H[(size_t)r*pitch+pos[cols[j]]];
          }
        }
        int bad=ice_wb_blocks(&inv,n,k+1,tmp,rows,n,NULL,1);
        if(!bad && gauge){
          for(int r=0;r<n;r++) tmp[r]=obs[o+r]?sqrt(tr/nc):0;
          bad=ice_wb_update(&inv,tmp,1);
        }
        if(multi) for(int i=0;i<k && !bad;i++) if(D[i]>1e-15){
          for(int r=0;r<n;r++) tmp[r]=C[(size_t)i*n+r]/sqrt(D[i]);
          bad=ice_wb_update(&inv,tmp,-1);
        }
        if(bad){free(inv.d);err=1;break;}
      } else if(ice_wb_chol(n,H,&ld)) break;
      if (!fisher) {
        if(compact){
          ice_wb_apply(&inv,de,tmp);
          memcpy(de,tmp,(size_t)n*sizeof(double));
          free(inv.d);
        } else ice_wb_triangular(n,H,de,de);
        double mx = 0, shift = 0;
        for (int r = 0; r < n; r++)
          mx = fmax(mx, fabs(de[r]));
        for (int r = 0; r < n; r++)
          de[r] = it == 7 ? v2_clip(de[r], -1, 1)
                          : de[r] * fmin(1, 1.25 / fmax(mx, 1e-30));
        if (multi)
          for (int i = 0; i < k; i++)
            if (keep[start + i] > 0 && D[i] > 1e-15) {
              for (int r = 0; r < n; r++)
                ga[i] -= C[(size_t)i * n + r] * de[r];
              a[i] += ga[i] / D[i];
              if (gauge)
                shift += a[i] / keep[start + i];
            }
        shift /= ku;
        for (int i = 0; i < k; i++)
          a[i] -= shift;
        for (int r = 0; r < n; r++)
          if (obs[o + r])
            e[r] += de[r] + shift;
      } else {
        double vif = 1 + (round(ku) - 1) * v2_clip(rho[g], 0, .98);
        double *Vg=compact?V+factor_offset(V,g,G,n,ICE_CSR):V+nn*g;
        if(compact){
          memset(Vg,0,(3*(size_t)k+2)*n*sizeof(double));
          int slot=2;
          for(int j=0;j<inv.r;j++){
            double *dst=Vg+(size_t)(inv.sign[j]<0?1:slot++)*n;
            for(int r=0;r<n;r++) dst[r]=sqrt(vif)*inv.z[(size_t)j*n+r];
          }
        } else memset(Vg,0,nn*sizeof(double));
        for (int i = 0; i < k; i++)
          for (int r = 0; r < n; r++) {
            size_t j = (size_t)i * n + r;
            double q = aux[2 * ((size_t)start * n + j)];
            C[j] =
                U[j] * J[j] * J[j] / fmax(den[r], 1e-12) * q / fmax(1 - q, .10);
            if (lever) {
              size_t u=(size_t)start*n+j;
              C[j]*=fac[u];
              lever[u]=C[j]*sqrt(vif/2.5)/log(2.);
            }
          }
        for (int r = 0; r < n; r++)
          if (obs[o + r]) {
            if(compact) tmp[r]=ice_wb_entry(&inv,r,r);
            else {
              memset(tmp, 0, n * sizeof(double));
              tmp[r] = 1;
              ice_wb_triangular(n, H, tmp, tmp);
            }
            double cand = gauge && nc >= 2
                              ? (tmp[r] - 1 / (tr * nc)) * nc / (nc - 1)
                              : tmp[r];
            vd[o + r] = vif * fmax(cand, 1 / fmax(diag[r], 1e-12));
            eta[o + r] = e[r];
            double *row=compact?Vg+(2u+3u*(size_t)k)*n+(size_t)r*ICE_EXTRA:NULL;
            for(int j=off[plex[r]];j<off[plex[r]+1];j++){
              int t=cols[j];
              if(!obs[o+t]) continue;
              double soup=0, om=omega[(size_t)r*pitch+(compact?pos[t]:t)];
              if(om) for(int i=0;i<k;i++)
                soup+=keep[start+i]*C[(size_t)i*n+r]*C[(size_t)i*n+t];
              soup*=vif*om/(2.5*log(2.)*log(2.));
              if(t==r) vd[o+r]+=fmax(0,soup);
              if(lever) soup=0;
              if(compact){
                if(t==r) Vg[r]=vif*inv.d[r]+soup;
                else {
                  const double *base=inv.blocks+(size_t)r*ICE_EXTRA;
                  while(base[0]!=t+1.) base+=2;
                  *row++=t+1.;
                  *row++=vif*base[1]+soup;
                }
              } else Vg[(size_t)r*n+t]+=soup;
            }
            if(!compact) for(int t=0;t<n;t++) if(obs[o+t])
              Vg[(size_t)r*n+t]+=vif*tmp[t];
          }
        free(inv.d);
        if (multi && df[g] >= 1)
          phi[g] = chi / df[g];
        for (int i = 0; i < k; i++)
          if (keep[start + i] > 0)
            alpha[start + i] = a[i];
      }
    }
    free(buf);
  }
  free(off);
  return -err;
}
int curved_huber_schur_isopure_layout_c(int compact,
    int G, int n, const int *st, const int *en, const int *plex,
    const double *aux, const double *omega, const double *raw, const double *y,
    const double *s2, const double *prior, const double *idf, const int *obs,
    const int *keep, const int *status, const int *bridge, double bridge_var,
    const double *rho, const double *df, double *alpha, double *eta, double *vd,
    double *V, double *phi) {
  return curved_huber_schur_isopure_split_c(compact,G,n,st,en,plex,aux,omega,raw,y,s2,prior,
      idf,obs,keep,status,bridge,bridge_var,rho,df,alpha,eta,vd,V,phi,NULL,NULL);
}
int curved_huber_schur_isopure_v2_c(
    int G, int n, const int *st, const int *en, const int *plex,
    const double *aux, const double *omega, const double *raw, const double *y,
    const double *s2, const double *prior, const double *idf, const int *obs,
    const int *keep, const int *status, const int *bridge, double bridge_var,
    const double *rho, const double *df, double *alpha, double *eta, double *vd,
    double *V, double *phi) {
  return curved_huber_schur_isopure_layout_c(0,G,n,st,en,plex,aux,omega,raw,y,s2,prior,
      idf,obs,keep,status,bridge,bridge_var,rho,df,alpha,eta,vd,V,phi);
}
/* Keep within-plex ratios. Only transmit the weighted baseline increment. */
int ice_iso_polish_c(int M, int G, int N, const int *st, const int *en,
                     const double *y, const double *s2, const int *obs,
                     const double *vd, const int *keep, const int *k,
                     const int *status, const int *bridge, const double *rho,
                     const double *a, const double *b, const double *pi,
                     double *alpha, double *eta) {
  double *orig = malloc((M + (size_t)G * N) * sizeof(double));
  if (!orig)
    return -1;
  memcpy(orig, alpha, M * sizeof(double));
  memcpy(orig + M, eta, (size_t)G * N * sizeof(double));
  int rc = ice_polish_c(M, G, N, st, en, y, s2, obs, vd, keep, k, status,
                        bridge, rho, a, b, pi, alpha, orig + M);
  if (!rc)
    for (int g = 0; g < G; g++)
      for (int j = 0; j < N; j++)
        if (obs[(size_t)g * N + j]) {
          double den = 0, num = 0;
          for (int i = st[g]; i < en[g]; i++) {
            size_t t = (size_t)i * N + j;
            if (!isfinite(y[t]) || keep[i] <= 0)
              continue;
            double v = fmax(s2[t], 1e-4), r = y[t] - (orig[i] + eta[(size_t)g * N + j]),
                   w = fmin(1, 1.345 * sqrt(v) / fmax(1e-30, fabs(r))) / v /
                       keep[i];
            den += w;
            num += w * (alpha[i] - orig[i]);
          }
          if (den > 1e-12)
            eta[(size_t)g * N + j] -= num / den;
        }
  free(orig);
  return rc;
}
/* Keep the co-isolation term as M by N leverages. Use the combined
   covariance for residual calibration, then add W/gamma to scaled Fisher
   for the likelihood. No per-protein dense co-isolation matrices. */
int ice_iso_add_c(int compact, int G, int n, const int *st, const int *en,
                  const int *plex, const int *keep, const double *lever,
                  const double *omega, const double *mode, const double *scale,
                  double gamma, double *V) {
  int *off = iso_columns(n, plex, compact);
  if (!off || !(gamma > 0) || !isfinite(gamma)) {
    free(off);
    return -1;
  }
  int *cols = off + n + 1, *pos = cols + n;
  int pitch = compact ? ICE_PLEX : n, err = 0;
  for (int i = 0; i < n; i++)
    if (!isfinite(mode[i])) err = 1;
  for (size_t i = 0; i < (size_t)n * pitch; i++)
    if (!isfinite(omega[i])) err = 1;
  if (scale)
    for (int g = 0; g < G; g++)
      if (!isfinite(scale[g])) err = 1;
  if (err) {
    free(off);
    return -1;
  }
#ifdef _OPENMP
#pragma omp parallel for reduction(| : err)
#endif
  for (int g = 0; g < G; g++) {
    double sc = scale ? scale[g] : 1 / gamma;
    double *base =
        V + (compact ? factor_offset(V, g, G, n, ICE_CSR) : (size_t)g * n * n);
    size_t width = 2 + 3 * (size_t)(en[g] - st[g]);
    double *u = compact ? base + (width - 1) * n : calloc(n, sizeof(double));
    if (!u) {
      err = 1;
      continue;
    }
    /* Leave the original arm factors intact for a skipped curved fit. */
    if (compact) {
      size_t i = (size_t)st[g]*n, end = (size_t)en[g]*n;
      while (i < end && lever[i] == 0) i++;
      if (i == end) continue;
    }
    double ku = 0;
    for (int i = st[g]; i < en[g]; i++)
      if (keep[i] > 0)
        ku += 1. / keep[i];
    for (int r = 0; r < n; r++) {
      double sum = 0;
      for (int i = st[g]; i < en[g]; i++)
        sum += lever[(size_t)i * n + r];
      u[r] = ku > 0 ? mode[r] * sum * sqrt(sc / ku) : 0;
    }
    for (int r = 0; r < n; r++) {
      if (compact) {
        double *row = base + width * n + (size_t)r * ICE_EXTRA;
        for (int j = -1; j < ICE_PLEX && (j < 0 || row[2 * j] > 0); j++) {
          int t = j < 0 ? r : (int)row[2 * j] - 1;
          double sum = 0;
          for (int i = st[g]; i < en[g]; i++)
            sum +=
                keep[i] * lever[(size_t)i * n + r] * lever[(size_t)i * n + t];
          double *dest = j < 0 ? base + r : row + 2 * j + 1;
          *dest += sc * omega[(size_t)r * pitch + pos[t]] * sum - u[r] * u[t];
        }
      } else {
        for (int t = 0; t < n; t++)
          if (plex[t] != plex[r])
            base[(size_t)r * n + t] += u[r] * u[t];
        for (int j = off[plex[r]]; j < off[plex[r] + 1]; j++) {
          int t = cols[j];
          double sum = 0;
          for (int i = st[g]; i < en[g]; i++)
            sum +=
                keep[i] * lever[(size_t)i * n + r] * lever[(size_t)i * n + t];
          base[(size_t)r * n + t] += sc * omega[(size_t)r * n + t] * sum;
        }
      }
    }
    if (!compact)
      free(u);
  }
  free(off);
  return -err;
}

/* Estimate cross-plex coupling from complete, within-protein centred
   share deviations. The dominant direction is oriented by skewness. */
int ice_iso_modes_c(int compact, int m, int g, int n, const int *st,
                    const int *en, const int *plex, const double *y,
                    const double *bg, const double *omega, double *mode,
                    double *rho) {
  for (size_t i = 0; i < (size_t)m * n; i++)
    if (y[i] > 500 || (isfinite(y[i]) && !isfinite(bg[i]))) return -1;
  for (size_t i = 0; i < (size_t)n * (compact ? ICE_PLEX : n); i++)
    if (!isfinite(omega[i])) return -1;
  int *off = iso_columns(n, plex, compact);
  if (!off)
    return -1;
  int *cols = off + n + 1, pitch = compact ? ICE_PLEX : n, B = 0;
  for (int j = 0; j < n; j++)
    if (plex[j] >= B)
      B = plex[j] + 1;
  memset(mode, 0, n * sizeof(double));
  *rho = 0;
  if (B == 1) {
    free(off);
    return 0;
  }
  size_t nn = (size_t)pitch * pitch;
  double *buf = calloc(2 * nn + (size_t)m * B + pitch, sizeof(double));
  if (!buf) {
    free(off);
    return -1;
  }
  double *V = buf + nn, *ell = V + nn, *scores = ell + pitch;
  for (int j = 0; j < B; j++) {
    int c = off[j + 1] - off[j], *ix = cols + off[j];
    if (!c) {
      free(off);
      free(buf);
      return -1;
    }
    for (int a = 0; a < c; a++)
      for (int b = 0; b < c; b++)
        buf[(size_t)a * c + b] =
            omega[(size_t)ix[a] * pitch + (compact ? b : ix[b])];
    double bulk, lam = wp_eig(c, buf, V, ell, &bulk), skew = 0;
    double *z = scores + (size_t)j * m;
    for (int i = 0; i < m; i++) {
      double sum = 0;
      for (int a = 0; a < c; a++)
        sum += exp2(y[(size_t)i * n + ix[a]]);
      for (int a = 0; a < c; a++) {
        size_t k = (size_t)i * n + ix[a];
        z[i] += ell[a] * (exp2(y[k]) * c / sum - bg[k]);
      }
      if (isfinite(z[i]))
        skew += z[i] * z[i] * z[i];
    }
    if (skew < 0)
      for (int i = 0; i < m; i++)
        z[i] *= -1;
    for (int a = 0; a < c; a++)
      mode[ix[a]] = ell[a] * sqrt(fmax(0, lam) / c) * (skew < 0 ? -1 : 1);
    for (int h = 0; h < j; h++) {
      double *w = scores + (size_t)h * m, xx = 0, yy = 0, xy = 0;
      int df = 0;
      for (int l = 0; l < g; l++) {
        double sx = 0, sy = 0, count = 0;
        for (int i = st[l]; i < en[l]; i++)
          if (isfinite(z[i] + w[i])) {
            double dx = z[i] - sx, dy = w[i] - sy;
            sx += dx / (++count);
            sy += dy / count;
            xx += dx * (z[i] - sx);
            yy += dy * (w[i] - sy);
            xy += dx * (w[i] - sy);
            df += count > 1;
          }
      }
      if (df >= 30 && xx > 0 && yy > 0)
        *rho += xy / sqrt(xx * yy);
    }
  }
  *rho = v2_clip(*rho / (.5 * B * (B - 1)), 0, 1);
  for (int j = 0; j < n; j++)
    mode[j] *= sqrt(*rho);
  free(buf);
  free(off);
  return 0;
}
