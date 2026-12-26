/* Compile with native/iceman_v4.c. Exercise production paths as well as bins. */
#include "../native/iceman_ice.c"
#include <assert.h>
#include <stdio.h>

static void missing_bins(void) {
    enum { G = 501 };
    double t[G], df[G], p[G], se[G], cov[G], missing[G], w[G], pw[G], stage[G], q[G], budget;
    const double raw[] = {-INFINITY, INFINITY, NAN, -DBL_MAX, DBL_MAX, 0, 1./3, 2./3, 1};
    const int expected[] = {0, 0, 0, 0, 2, 0, 1, 2, 2};
    for (int i = 0; i < G; ++i) {
        t[i] = sin(i);
        df[i] = 48;
        p[i] = .5;
        se[i] = .2;
        cov[i] = i % 3;
        missing[i] = raw[i % 9];
        assert(np_missing_bin(missing[i]) == expected[i % 9]);
    }
    assert(!ice_ortho_np(G, 1, t, df, p, se, cov, NULL, 1, w, pw, stage, q, &budget,
                         NULL, 0, 0, NULL, 100, missing));
    for (int i = 0; i < G; ++i)
        assert(q[i] >= 0 && q[i] <= 1);
}

static void observed_rank(void) {
    enum { N = 788 };
    int count[] = {1, 1, 1};
    double x[2*N], y[3*N], shift[N], original[N];
    assert(ice_ortho_norm(3, INT_MAX, INT_MAX-1, y, count, x, shift) == -2);
    assert(ice_ortho_norm(INT_MAX, INT_MAX, 1000000000, y, count, x, shift) == -2);
    for (int j = 0; j < N; ++j) {
        x[2*j] = 1;
        x[2*j+1] = (j % 2) - .5;
        original[j] = shift[j] = .1 * (j % 2) - .05;
        for (int i = 0; i < 3; ++i)
            y[i*N+j] = j % 2 ? NAN : i + sin(j);
    }
    assert(!ice_ortho_norm(3, N, 2, y, count, x, shift));
    assert(!memcmp(shift, original, sizeof shift));
    for (int j = 1; j < N; j += 2)
        for (int i = 0; i < 3; ++i)
            y[i*N+j] = i + sin(j) + .4;
    assert(!ice_ortho_norm(3, N, 2, y, count, x, shift));
    assert(fabs(shift[1] - shift[0] - .4) < .01);
}

static void measured_rank(void) {
    enum { N = 57, M = 47 };
    double y[N], q[N], z[N*ICE_CS_K] = {0}, v[3], u[2], var[] = {1};
    ice_cs_dpc d[N] = {{0}};
    ice_cs_input in = {.G=1, .N=N, .P=1, .y=y, .dpc=d, .var=var, .var_stride=1};
    int linear;
    for (int i = 0; i < N; ++i) {
        y[i] = i < M ? sin(i) : NAN;
        q[i] = 1 / sqrt(N);
        z[i*ICE_CS_K] = i < M ? sqrt((double)(N-1)*(N-M)/N/M)
                              : -sqrt((double)(N-1)*M/N/(N-M));
    }
    assert(!ice_cs_wls(&in, 0, q, z, 1, u, &linear, 1, v));
    z[0] = -1;
    assert(ice_cs_wls(&in, 0, q, z, 1, u, &linear, 1, v));
    assert(v[0] > 0 && v[0] < 100 && v[0]*v[2] > v[1]*v[1]);
}

int main(void) {
    missing_bins();
    observed_rank();
    measured_rank();
    puts("PASS missingness bins, allocation bounds, observed and measured rank");
    return 0;
}
