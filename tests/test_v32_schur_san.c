/* Standalone, serial fault injection. The last Woodbury allocation in this
 * two-ion fit is the final Schur inverse, after any iterative solves. */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int live, attempts, fail_at;
static void *track(void *p) {
    if (p) ++live;
    return p;
}
static void *inject(size_t n, size_t size, const char *caller) {
    if (!strcmp(caller, "ice_wb_base") && ++attempts == fail_at) return NULL;
    return track(calloc(n, size));
}
static void *grow(void *p, size_t size) {
    int was_null = (p == NULL);
    void *q = realloc(p, size);
    if (was_null && q) ++live;
    else if (!was_null && !size && !q) --live;
    return q;
}
static void release(void *p) {
    if (p) --live;
    free(p);
}
#define calloc(n, size) inject(n, size, __func__)
#define malloc(n) track(malloc(n))
#define realloc(p, size) grow(p, size)
#define free(p) release(p)
#include "../native/iceman_ice.c"
#undef free
#undef realloc
#undef malloc
#undef calloc

static int fit(int width, int observed, int fail) {
    enum { N = 258 };
    double y[2*N], variance[2*N], prior[] = {.1, .1}, grp[N], eta[N], diag[N];
    double v[8*N+2], alpha[2], ms[6];
    int st = 0, en = 2, obs[N], keep[2], eff, status;
    for (int i = 0; i < N; ++i) {
        grp[i] = i % 2;
        variance[i] = variance[N+i] = .1;
        y[i] = i < observed ? 12 + .05*sin(i) : NAN;
        y[N+i] = i < observed ? 13 + .1*cos(i) : NAN;
    }
    attempts = 0;
    fail_at = fail;
    int rc = huber_schur_v6_c_packed(width, y, variance, prior, NULL, &st, &en, grp,
        2, 1, N, 1.345, 0, 0, eta, diag, v, obs, alpha, keep, &eff, NULL, NULL,
        width == -3 ? NULL : v, ms, ms+1, ms+2, ms+3, ms+4, ms+5, &status, NULL, NULL);
    printf("width=%d Nc=%d fault=%d attempts=%d rc=%d status=%d live=%d\n",
           width, observed, fail, attempts, rc, status, live);
    assert(live == 0 && attempts > 0);
    if (fail) {
        assert(attempts == fail && rc == -2 && status < 0 && !obs[0]);
        for (int i = 2; i < 2 + (width == -3 ? 4 : 8)*N; ++i) assert(v[i] == 0);
    } else {
        assert(rc == 0 && status == 0 && obs[0] && v[2] > 0);
    }
    return attempts;
}

int main(void) {
    for (int width = -3; width <= -1; width += 2) {
        for (int n = 1; n <= 258; n += 257) {
            int last = fit(width, n, 0);
            fit(width, n, last);
            if (last > 1) fit(width, n, 1);
        }
    }
    return 0;
}
