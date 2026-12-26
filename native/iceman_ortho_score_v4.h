
/* The last row of inverse information profiles the nuisance coefficients.
   The leverage is the trace of the run information times the inverse.
   The shared ascertainment term contributes to the score only. */
typedef struct {
    int p;
    double *influence, *hat, *work;
    const double *inv;
    double sand;
    int collapsed;
} ortho_info;
static void ortho_meat(ortho_info *o, int s, const double *x, const double *hx, double score) {
    int p = o->p;
    for (int j = 0; j < p; j++) {
        o->influence[s] += o->inv[(p - 1) * p + j] * score * x[j];
        if (hx)
            for (int l = 0; l < p; l++)
                o->hat[s] += o->inv[l * p + j] * x[j] * hx[l];
    }
}
static double ortho_variance(const ortho_info *o, int n, double df, double v) {
    double sand = o->sand;
    if(o->collapsed) n=0;
    for (int s = 0; s < n; s++)
        sand += o->influence[s] * o->influence[s] / fmax(1e-8, 1 - fmax(0, o->hat[s]));
    return v + (df - 25) / (df + 25) * fmax(0, sand - v);
}
