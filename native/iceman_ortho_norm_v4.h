#ifndef ICEMAN_ORTHO_NORM_V4_H
#define ICEMAN_ORTHO_NORM_V4_H
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
static int ortho_cmp(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double ortho_dot(const double *a, const double *b, int n) {
    double s = 0;
    for (int j = 0; j < n; j++)
        s += a[j] * b[j];
    return s;
}
static int ortho_unit(double *v, const double *q, int p, int n) {
    for (int pass = 0; pass < 2; pass++)
        for (int k = 0; k < p; k++) {
            const double *u = q + (size_t)k * n;
            double a = ortho_dot(u, v, n);
            for (int j = 0; j < n; j++)
                v[j] -= a * u[j];
        }
    double d = sqrt(ortho_dot(v, v, n));
    if (!(d > 1e-10))
        return 0;
    for (int j = 0; j < n; j++)
        v[j] /= d;
    return 1;
}
/* Shortest half recursively. Resolve the last three points by nearest pair. */
static double ortho_mode(int m, const double *z, const double *se, double *x) {
    memcpy(x, z, m * sizeof *x);
    qsort(x, m, sizeof *x, ortho_cmp);
    int n = m;
    while (n > 3) {
        int h = n / 2 + n % 2, b = 0;
        for (int i = 1; i <= n - h; i++)
            if (x[i + h - 1] - x[i] < x[b + h - 1] - x[b])
                b = i;
        x += b;
        n = h;
    }
    if (n == 3 && x[1] - x[0] != x[2] - x[1]) {
        if (x[1] - x[0] > x[2] - x[1])
            x++;
        n = 2;
    }
    double width = x[n - 1] - x[0], a = .5 * (x[n - 1] + x[0]), v = 0;
    for (int step = 0; step < 15; step++) {
        double f = 0, h = 0, meat = 0, sw = 0;
        for (int i = 0; i < m; i++) {
            double d = z[i] - a, b = fmax(width, 1.35 * se[i]), r = d / b;
            double w = exp(-.5 * r * r) / (se[i] * se[i]);
            f += w * d;
            h += w * (1 - r * r);
            meat += w * w * d * d;
            sw += w;
        }
        if (!(sw > 0))
            return 0;
        a += f / sw;
        v = meat / fmax(h * h, 1e-30);
    }
    return a * fmax(0, a * a - v) / fmax(1e-30, a * a + v);
}
/* Columns in canonical run order. The intercept is unpenalised.
   On incomplete profiles fit the observed subdesign by Cholesky. */
int ice_ortho_norm(int g, int n, int p, const double *y, const int *count, const double *x,
                   double *shift) {
    if (!y || !count || !x || !shift || g < 1 || n < 2 || p < 1 || p > n)
        return -1;
    if (p < 2 || n == p)
        return 0;
    /* (n + g) * (2p + 1) vectors and a p by (p + 3) workspace. */
    const size_t limit = SIZE_MAX / sizeof(double);
    if ((size_t)p > limit / ((size_t)p + 3))
        return -2;
    size_t work = (size_t)p * ((size_t)p + 3);
    size_t rows = (size_t)n + g, width = 2 * (size_t)p + 1;
    if (rows > (limit - work) / width)
        return -2;
    size_t np = (size_t)n * p, gp = (size_t)g * p;
    double *mem = calloc(rows * width + work, sizeof(double));
    if (!mem)
        return -2;
    double *q = mem, *u = q + np, *z = u + np, *se = z + gp, *sort = se + gp, *perp = sort + g,
           *theta = perp + n;
    int r = 1, m = 0;
    for (int j = 0; j < n; j++)
        q[j] = u[j] = 1 / sqrt(n);
    for (int k = 0; k < p && r < p; k++) {
        double *w = u + (size_t)r * n;
        for (int j = 0; j < n; j++)
            w[j] = x[(size_t)j * p + k];
        r += ortho_unit(w, u, r, n);
    }
    if (r != p)
        goto done;
    /* An intercept-free design need not contain the constant vector.
       Fall back to the original shift if any column lies outside U. */
    for (int k = 0; k < p; k++) {
        for (int j = 0; j < n; j++)
            perp[j] = x[(size_t)j * p + k];
        if (ortho_unit(perp, u, p, n))
            goto done;
    }
    /* Canonicalise by projecting coordinate axes in canonical sample order. */
    r = 1;
    for (int a = 0; a < n && r < p; a++) {
        double *w = q + (size_t)r * n;
        for (int j = 0; j < n; j++) {
            w[j] = 0;
            for (int k = 1; k < p; k++)
                w[j] += u[(size_t)k * n + a] * u[(size_t)k * n + j];
        }
        r += ortho_unit(w, q, r, n);
    }
    if (r != p)
        goto done;
    memcpy(perp, shift, n * sizeof *perp);
    for (int k = 0; k < p; k++) {
        double d = ortho_dot(shift, q + (size_t)k * n, n);
        for (int j = 0; j < n; j++)
            perp[j] -= q[(size_t)k * n + j] * d;
    }
    /* Protein tables have one row per protein. Keep the stricter filter
       whenever a multi-precursor protein is available. */
    int min_k = 1;
    for (int i = 0; i < g; i++)
        if (count[i] >= 2) {
            min_k = 2;
            break;
        }
    int failed=0;
#ifdef _OPENMP
    #pragma omp parallel if(n>128) reduction(|:failed)
#endif
    {
    double *local=malloc(work*sizeof(double));
    if(!local) failed=1;
#ifdef _OPENMP
    #pragma omp for schedule(static)
#endif
    for (int i = 0; i < g; i++) {
        double *l=local;
        if(!l) continue;
        double *b=l+(size_t)p*p,*v=b+p;
        if (count[i] < min_k)
            continue;
        const double *row = y + (size_t)i * n;
        int obs = 0;
        memset(l, 0, (size_t)p * (p + 1) * sizeof *l);
        for (int j = 0; j < n; j++)
            if (isfinite(row[j])) {
                obs++;
                for (int k = 0; k < p; k++) {
                    double t = q[(size_t)k * n + j];
                    b[k] += t * (row[j] - perp[j]);
                    for (int h = 0; h <= k; h++)
                        l[(size_t)k * p + h] += t * q[(size_t)h * n + j];
                }
            }
        if (obs <= p || obs < n / 2 + n % 2)
            continue;
        for (int k = 0; k < p; k++) {
            double *a = l + (size_t)k * p;
            for (int h = 0; h < k; h++) {
                a[h] = (a[h] - ortho_dot(a, l + (size_t)h * p, h)) / l[(size_t)h * p + h];
                b[k] -= a[h] * b[h];
            }
            double d0 = a[k], rem = d0 - ortho_dot(a, a, k);
            if (!(rem > 1e-10 * fmax(d0, 1.0)))
                goto skip;
            a[k] = sqrt(rem);
            if (!(a[k] > 1e-7))
                goto skip;
            b[k] /= a[k];
        }
        for (int k = p - 1; k >= 0; k--) {
            for (int h = k + 1; h < p; h++)
                b[k] -= l[(size_t)h * p + k] * b[h];
            b[k] /= l[(size_t)k * p + k];
        }
        double ss = 0;
        for (int j = 0; j < n; j++)
            if (isfinite(row[j])) {
                double e = row[j] - perp[j];
                for (int k = 0; k < p; k++)
                    e -= b[k] * q[(size_t)k * n + j];
                ss += e * e;
            }
        if (!(ss > 1e-14))
            continue;
        for (int k = 1; k < p; k++) {
            for (int h = 0; h < p; h++)
                v[h] = ((h == k) - ortho_dot(l + (size_t)h * p, v, h)) / l[(size_t)h * p + h];
            z[(size_t)k * g + i] = b[k];
            se[(size_t)k * g + i] = sqrt(ss / (obs - p) * ortho_dot(v, v, p));
        }
        sort[i]=1;
    skip:;
    }
    free(local);
    }
    if(failed){free(mem);return -2;}
    /* Stable compaction keeps the original modal sums in protein order. */
    for(int i=0;i<g;i++) if(sort[i]){
        for(int k=1;k<p;k++){
            z[(size_t)k*g+m]=z[(size_t)k*g+i];
            se[(size_t)k*g+m]=se[(size_t)k*g+i];
        }
        m++;
    }
    if (m < 3)
        goto done;
    for (int k = 1; k < p; k++)
        theta[k] = ortho_mode(m, z + (size_t)k * g, se + (size_t)k * g, sort);
    for (int j = 0; j < n; j++) {
        shift[j] = perp[j];
        for (int k = 1; k < p; k++)
            shift[j] += theta[k] * q[(size_t)k * n + j];
    }
done:
    free(mem);
    return 0;
}

/* Estimate the lower truncation point from the observed arm mean.
   Use the observed residual scale in the probit correlation. */
int ortho_disp(int G, int N, const double *grp, const int *obs, const double *eta,
               const double *alpha, const double *beta, double *s2) {
    if (G <= 0 || N <= 0 || !grp || !obs || !eta || !alpha || !beta || !s2)
        return -1;
#ifdef _OPENMP
#pragma omp parallel for if(N > 128 && G > 64)
#endif
    for (int g = 0; g < G; g++) {
        if (!(s2[g] > 0))
            continue;
        size_t o = (size_t)g * N;
        double sum[2] = {0}, n[2] = {0}, nu = 0;
        for (int j = 0; j < N; j++)
            if (obs[o + j]) {
                int k = grp[j] > 0;
                sum[k] += eta[o + j];
                n[k]++;
            }
        if (!n[0] || !n[1])
            continue;
        for (int j = 0; j < N; j++)
            if (obs[o + j]) {
                int k = grp[j] > 0;
                double b = beta[j], c = b * b * s2[g],
                       z = -(alpha[j] + b * sum[k] / n[k]) / sqrt(1 + c);
                double r = exp(-.5 * z * z) * .3989422804014327 /
                           fmax(1e-300, .5 * erfc(z * .7071067811865475));
                nu += fmax(.55, 1 - c / (1 + c) * r * (r - z));
            }
        s2[g] *= (n[0] + n[1]) / nu;
    }
    return 0;
}
/* Exploratory sparse-bin empirical null. Fold assignment uses only the
   canonical protein order. Pick the less contaminated half by a training
   tail imbalance test, never using the held-out outcomes. */
static int ortho_fold(uint64_t x) {
    x += UINT64_C(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return (int)((x ^ (x >> 31)) % 5);
}
int ortho_sparse(int G, int N, const double *miss, const double *delta, double *se, double *lrt,
                 double *scale) {
    if (!miss || !delta || !se || !lrt || !scale || G < 1 || N < 1)
        return -1;
    for (int i = 0; i < 5; i++)
        scale[i] = 1;
    if (G < 500 || N < 100)
        return 0;
    const double w = 3, mass = 1 + (w * w - 1) * erfc(w / sqrt(2.)) -
                               2 * w * exp(-.5 * w * w) / sqrt(2 * 3.141592653589793);
    for (int k = 0; k < 5; k++) {
        double excess = 0, tail = 0, m[2] = {0}, ss[2] = {0};
        for (int i = 0; i < G; i++) {
            if (ortho_fold(i) == k || !(se[i] > 0) || !isfinite(delta[i]) || !isfinite(lrt[i]))
                continue;
            if (lrt[i] > w * w) {
                excess += delta[i] > 0 ? 1 : -1;
                tail++;
            }
            if (miss[i] < 2. / 3 || delta[i] == 0)
                continue;
            int a = delta[i] > 0;
            m[a]++;
            ss[a] += fmin(w * w, lrt[i]);
        }
        int j = excess < 0;
        if (m[j] < 100 || fabs(excess) <= sqrt(2 * log(G) * tail))
            continue;
        /* A 5% prior SD on the scale gives about 200 normal observations. */
        scale[k] = sqrt((200 + ss[j] / mass) / (200 + m[j]));
    }
    for (int i = 0; i < G; i++)
        if (miss[i] >= 2. / 3) {
            double s = scale[ortho_fold(i)];
            se[i] *= s;
            lrt[i] /= s * s;
        }
    return 0;
}

#endif
