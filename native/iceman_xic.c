/*
 * ICEMAN Native Pure ISO C99 + OpenMP Targeted Raw MS1 (M0 + M+1 + M+2) 3-Isotope XIC Extractor
 * Portable C99 (-std=c99 -O3 -march=x86-64 -mtune=generic -fopenmp), zero external math deps
 * (links ONLY libm, libgomp, libc; 0 lgamma/signgam symbols), 0.0-ULP OpenMP-deterministic
 * (1 vs 4 threads), explicit NO-PEAK outcome (status=0, NaN) including strict isfinite()
 * guards against Inf/NaN/negative peak intensities or non-finite scan RTs.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define ISO_C13_DIFF    1.003354835
#define PROTON_MASS     1.007276467
#define MAX_WIN_SCANS   320
#define MAX_FLANK_SCANS 128
#define MAX_CAND_APICES 12
#define N_XIC_FEATS     12

static int64_t lower_bound_d(const double *arr, int64_t lo, int64_t hi, double val) {
    while (lo < hi) {
        int64_t mid = lo + ((hi - lo) >> 1);
        if (arr[mid] < val) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static int64_t upper_bound_d(const double *arr, int64_t lo, int64_t hi, double val) {
    while (lo < hi) {
        int64_t mid = lo + ((hi - lo) >> 1);
        if (arr[mid] <= val) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

/*
 * Find maximum finite peak intensity inside [mz_center - tol_da, mz_center + tol_da].
 * #128 B1 guard: if ANY peak inside the m/z window has non-finite intensity (Inf/NaN),
 * negative intensity, or non-finite m/z, sets *out_bad = 1 and returns 0.0 so the query
 * cleanly returns explicit NO-PEAK (status = 0, log2_area = NAN).
 */
static double scan_max_peak(
    const double *all_mzs,
    const float *all_ints,
    int64_t p0,
    int64_t p1,
    double mz_center,
    double tol_da,
    double *out_mz,
    int *out_bad
) {
    int64_t a = lower_bound_d(all_mzs, p0, p1, mz_center - tol_da);
    int64_t b = upper_bound_d(all_mzs, a, p1, mz_center + tol_da);
    double best_int = 0.0;
    double best_mz = mz_center;
    for (int64_t p = a; p < b; ++p) {
        double m = all_mzs[p];
        double v = (double)all_ints[p];
        if (!isfinite(m) || !isfinite(v) || v < 0.0) {
            if (out_bad != NULL) {
                *out_bad = 1;
            }
            if (out_mz != NULL) {
                *out_mz = mz_center;
            }
            return 0.0;
        }
        if (v > best_int) {
            best_int = v;
            best_mz = m;
        }
    }
    if (out_mz != NULL) {
        *out_mz = best_mz;
    }
    return best_int;
}

static int cmp_double_asc(const void *a, const void *b) {
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static double pearson_corr_slice(const double *a, const double *b, int64_t lo, int64_t hi) {
    int64_t n = hi - lo + 1;
    if (n < 3) {
        return -1.0;
    }
    double ma = 0.0, mb = 0.0;
    for (int64_t k = lo; k <= hi; ++k) {
        if (!isfinite(a[k]) || !isfinite(b[k])) {
            return -1.0;
        }
        ma += a[k];
        mb += b[k];
    }
    ma /= (double)n;
    mb /= (double)n;
    double saa = 0.0, sbb = 0.0, sab = 0.0;
    for (int64_t k = lo; k <= hi; ++k) {
        double da = a[k] - ma;
        double db = b[k] - mb;
        saa += da * da;
        sbb += db * db;
        sab += da * db;
    }
    if (!isfinite(saa) || !isfinite(sbb) || !isfinite(sab) || saa <= 0.0 || sbb <= 0.0) {
        return -1.0;
    }
    double denom = sqrt(saa * sbb);
    if (!isfinite(denom) || denom <= 0.0) {
        return -1.0;
    }
    double r = sab / denom;
    if (!isfinite(r)) {
        return -1.0;
    }
    if (r > 1.0) r = 1.0;
    if (r < -1.0) r = -1.0;
    return r;
}

int extract_raw_xic_v8_c(
    const double *scan_rts,
    const int64_t *scan_offsets,
    int64_t n_scans,
    const double *all_mzs,
    const float *all_ints,
    int64_t n_peaks,
    const double *q_mz,
    const double *q_rt,
    const int32_t *q_chg,
    int64_t n_q,
    double ppm_tol,
    double rt_tol,
    double ppm_mad,
    double rt_mad,
    int32_t min_consec_m0,
    int32_t min_consec_m01,
    double min_corr_m01,
    double max_iso_err1,
    double min_snr,
    int32_t *out_status,
    double *out_log2_area,
    double *out_apex_mz,
    double *out_apex_rt,
    double *out_prelim_score,
    double *out_feats /* shape: n_q * 12 */
) {
    if (n_scans <= 0 || n_peaks < 0 || n_q < 0) {
        return -1;
    }
    if (scan_rts == NULL || scan_offsets == NULL || all_mzs == NULL || all_ints == NULL) {
        return -2;
    }
    if (n_q == 0) {
        return 0;
    }
    if (q_mz == NULL || q_rt == NULL || q_chg == NULL ||
        out_status == NULL || out_log2_area == NULL || out_apex_mz == NULL ||
        out_apex_rt == NULL || out_prelim_score == NULL || out_feats == NULL) {
        return -3;
    }
    if (!isfinite(ppm_tol) || !isfinite(rt_tol) || !isfinite(ppm_mad) || !isfinite(rt_mad) ||
        !isfinite(min_corr_m01) || !isfinite(max_iso_err1) || !isfinite(min_snr) ||
        ppm_tol <= 0.0 || rt_tol <= 0.0 || min_consec_m0 < 2 || min_consec_m01 < 1) {
        return -4;
    }

    const double ppm_s = (ppm_mad > 0.2) ? ppm_mad : 0.5;
    const double rt_s = (rt_mad > 0.015) ? rt_mad : 0.03;
    const double outer_pad = 0.18;

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t q = 0; q < n_q; ++q) {
        out_status[q] = 0;
        out_log2_area[q] = NAN;
        out_apex_mz[q] = NAN;
        out_apex_rt[q] = NAN;
        out_prelim_score[q] = NAN;
        double *f_out = out_feats + q * N_XIC_FEATS;
        for (int f = 0; f < N_XIC_FEATS; ++f) {
            f_out[f] = NAN;
        }

        double mz0 = q_mz[q];
        double rt0 = q_rt[q];
        int32_t chg = q_chg[q];
        if (!isfinite(mz0) || !isfinite(rt0) || mz0 <= 50.0 || chg < 1) {
            continue;
        }

        double mz1 = mz0 + ISO_C13_DIFF / (double)chg;
        double mz2 = mz0 + 2.0 * ISO_C13_DIFF / (double)chg;
        double tol0 = mz0 * (ppm_tol * 1e-6);
        double tol1 = mz1 * (ppm_tol * 1e-6);
        double tol2 = mz2 * (ppm_tol * 1e-6);

        int64_t s_lo = lower_bound_d(scan_rts, 0, n_scans, rt0 - rt_tol - outer_pad);
        int64_t s_hi = upper_bound_d(scan_rts, s_lo, n_scans, rt0 + rt_tol + outer_pad);
        int64_t nw = s_hi - s_lo;
        if (nw < min_consec_m0) {
            continue;
        }
        if (nw > MAX_WIN_SCANS) {
            int64_t mid_s = lower_bound_d(scan_rts, s_lo, s_hi, rt0);
            int64_t half = MAX_WIN_SCANS / 2;
            s_lo = (mid_s - half > 0) ? (mid_s - half) : 0;
            s_hi = s_lo + MAX_WIN_SCANS;
            if (s_hi > n_scans) {
                s_hi = n_scans;
                s_lo = (s_hi - MAX_WIN_SCANS > 0) ? (s_hi - MAX_WIN_SCANS) : 0;
            }
            nw = s_hi - s_lo;
        }

        double rts_w[MAX_WIN_SCANS];
        double tr0[MAX_WIN_SCANS];
        double tr1[MAX_WIN_SCANS];
        double tr2[MAX_WIN_SCANS];
        double mzs0[MAX_WIN_SCANS];

        int any_m01 = 0;
        int win_bad = 0;
        for (int64_t k = 0; k < nw; ++k) {
            int64_t si = s_lo + k;
            int64_t p0 = scan_offsets[si];
            int64_t p1 = scan_offsets[si + 1];
            rts_w[k] = scan_rts[si];
            if (!isfinite(rts_w[k])) {
                win_bad = 1;
                break;
            }
            if (p0 < 0 || p1 > n_peaks || p1 < p0) {
                tr0[k] = 0.0;
                tr1[k] = 0.0;
                tr2[k] = 0.0;
                mzs0[k] = mz0;
                continue;
            }
            double m_hit = mz0;
            int b0 = 0, b1 = 0, b2 = 0;
            double v0 = scan_max_peak(all_mzs, all_ints, p0, p1, mz0, tol0, &m_hit, &b0);
            double v1 = scan_max_peak(all_mzs, all_ints, p0, p1, mz1, tol1, NULL, &b1);
            double v2 = scan_max_peak(all_mzs, all_ints, p0, p1, mz2, tol2, NULL, &b2);
            if (b0 || b1 || b2) {
                win_bad = 1;
                break;
            }
            tr0[k] = v0;
            tr1[k] = v1;
            tr2[k] = v2;
            mzs0[k] = m_hit;
            if (v0 > 0.0 && v1 > 0.0 && fabs(rts_w[k] - rt0) <= rt_tol) {
                any_m01 = 1;
            }
        }
        if (win_bad || !any_m01) {
            continue; /* Explicit NO-PEAK (including corrupted/non-finite window) */
        }

        /* Estimate persistent flanking baseline M0 */
        double flank_vals[MAX_FLANK_SCANS];
        int32_t nf = 0;
        int flank_bad = 0;
        double fl_lo_rt = rt0 - rt_tol - 0.65;
        double fl_hi_rt = rt0 - rt_tol - 0.15;
        int64_t fl_a = lower_bound_d(scan_rts, 0, n_scans, fl_lo_rt);
        int64_t fl_b = upper_bound_d(scan_rts, fl_a, n_scans, fl_hi_rt);
        for (int64_t si = fl_a; si < fl_b && nf < MAX_FLANK_SCANS / 2; ++si) {
            int64_t p0 = scan_offsets[si], p1 = scan_offsets[si + 1];
            int bf = 0;
            double v = (p0 >= 0 && p1 <= n_peaks && p1 >= p0)
                ? scan_max_peak(all_mzs, all_ints, p0, p1, mz0, tol0, NULL, &bf)
                : 0.0;
            if (bf) {
                flank_bad = 1;
                break;
            }
            flank_vals[nf++] = v;
        }
        double fr_lo_rt = rt0 + rt_tol + 0.15;
        double fr_hi_rt = rt0 + rt_tol + 0.65;
        int64_t fr_a = lower_bound_d(scan_rts, 0, n_scans, fr_lo_rt);
        int64_t fr_b = upper_bound_d(scan_rts, fr_a, n_scans, fr_hi_rt);
        for (int64_t si = fr_a; si < fr_b && nf < MAX_FLANK_SCANS && !flank_bad; ++si) {
            int64_t p0 = scan_offsets[si], p1 = scan_offsets[si + 1];
            int bf = 0;
            double v = (p0 >= 0 && p1 <= n_peaks && p1 >= p0)
                ? scan_max_peak(all_mzs, all_ints, p0, p1, mz0, tol0, NULL, &bf)
                : 0.0;
            if (bf) {
                flank_bad = 1;
                break;
            }
            flank_vals[nf++] = v;
        }
        if (flank_bad) {
            continue;
        }
        double baseline = 1.0;
        if (nf >= 4) {
            qsort(flank_vals, (size_t)nf, sizeof(double), cmp_double_asc);
            baseline = flank_vals[(3 * nf) / 4];
            if (!isfinite(baseline) || baseline < 1.0) baseline = 1.0;
        }

        /* Collect distinct prominent local M0 maxima inside |rts_w[k] - rt0| <= rt_tol */
        int64_t cand_k[MAX_CAND_APICES];
        int32_t n_cand = 0;
        for (int64_t k = 0; k < nw; ++k) {
            if (tr0[k] <= 0.0 || tr1[k] <= 0.0 || fabs(rts_w[k] - rt0) > rt_tol) {
                continue;
            }
            int is_lmax = 1;
            int64_t j_lo = (k >= 2) ? (k - 2) : 0;
            int64_t j_hi = (k + 2 < nw) ? (k + 2) : (nw - 1);
            for (int64_t j = j_lo; j <= j_hi; ++j) {
                if (j == k) continue;
                if (tr0[j] > tr0[k]) { is_lmax = 0; break; }
                if (tr0[j] == tr0[k] && j < k && tr1[j] > 0.0 && fabs(rts_w[j] - rt0) <= rt_tol) {
                    is_lmax = 0; break;
                }
            }
            if (!is_lmax) {
                continue;
            }
            if (n_cand < MAX_CAND_APICES) {
                cand_k[n_cand++] = k;
            } else {
                int32_t min_j = 0;
                for (int32_t j = 1; j < MAX_CAND_APICES; ++j) {
                    if (tr0[cand_k[j]] < tr0[cand_k[min_j]]) min_j = j;
                }
                if (tr0[k] > tr0[cand_k[min_j]]) {
                    cand_k[min_j] = k;
                }
            }
        }
        if (n_cand == 0) {
            continue;
        }
        for (int32_t a = 0; a < n_cand; ++a) {
            for (int32_t b = a + 1; b < n_cand; ++b) {
                double va = tr0[cand_k[a]], vb = tr0[cand_k[b]];
                if (vb > va || (vb == va && fabs(rts_w[cand_k[b]] - rt0) < fabs(rts_w[cand_k[a]] - rt0))) {
                    int64_t tmp = cand_k[a];
                    cand_k[a] = cand_k[b];
                    cand_k[b] = tmp;
                }
            }
        }

        double neutral_mass = mz0 * (double)chg - (double)chg * PROTON_MASS;
        if (neutral_mass < 200.0) neutral_mass = 200.0;
        double lam = 0.000555 * neutral_mass;
        double exp_r10 = lam;
        double exp_r20 = 0.5 * lam * lam + 0.000041 * neutral_mass;

        int found_best = 0;
        double best_prelim = 1e30;
        double best_l2a = NAN, best_amz = NAN, best_art = NAN;
        double best_feats[N_XIC_FEATS] = {0.0};

        for (int32_t ci = 0; ci < n_cand; ++ci) {
            int64_t k_apex = cand_k[ci];
            double apex_int = tr0[k_apex];
            double snr = apex_int / baseline;
            if (!isfinite(snr) || snr < min_snr) {
                continue;
            }

            int64_t m0_l = k_apex, m0_r = k_apex;
            while (m0_l > 0 && tr0[m0_l - 1] > 0.0) m0_l--;
            while (m0_r + 1 < nw && tr0[m0_r + 1] > 0.0) m0_r++;
            if ((m0_r - m0_l + 1) < min_consec_m0) {
                continue;
            }

            int64_t c_l = k_apex, c_r = k_apex;
            while (c_l > 0 && tr0[c_l - 1] > 0.0 && tr1[c_l - 1] > 0.0) c_l--;
            while (c_r + 1 < nw && tr0[c_r + 1] > 0.0 && tr1[c_r + 1] > 0.0) c_r++;
            int64_t n_consec_m01 = c_r - c_l + 1;
            if (n_consec_m01 < min_consec_m01) {
                continue;
            }

            double v_thr = 0.05 * apex_int;
            int64_t p_l = k_apex;
            while (p_l > 0 && tr0[p_l - 1] > v_thr) {
                if (p_l < k_apex && tr0[p_l - 1] > tr0[p_l] * 1.5) break;
                p_l--;
            }
            int64_t p_r = k_apex;
            while (p_r + 1 < nw && tr0[p_r + 1] > v_thr) {
                if (p_r > k_apex && tr0[p_r + 1] > tr0[p_r] * 1.5) break;
                p_r++;
            }
            if (p_r <= p_l) {
                continue;
            }

            double area0 = 0.0, area1 = 0.0, area2 = 0.0;
            double area_left = 0.0, area_right = 0.0;
            double core_s0_1 = 0.0, core_s1 = 0.0;
            double core_s0_2 = 0.0, core_s2 = 0.0;
            int32_t n_m2_scans = 0;
            double w_mz_sum = 0.0, w_int_sum = 0.0;
            double core_thr = 0.15 * apex_int;

            for (int64_t k = p_l; k <= p_r; ++k) {
                w_mz_sum += tr0[k] * mzs0[k];
                w_int_sum += tr0[k];
                if (tr0[k] >= core_thr) {
                    if (tr1[k] > 0.0) {
                        core_s0_1 += tr0[k];
                        core_s1 += tr1[k];
                    }
                    if (tr2[k] > 0.0) {
                        core_s0_2 += tr0[k];
                        core_s2 += tr2[k];
                    }
                }
                if (tr2[k] > 0.0) {
                    n_m2_scans++;
                }
                if (k < p_r) {
                    double dt_sec = (rts_w[k + 1] - rts_w[k]) * 60.0;
                    if (dt_sec > 0.0 && dt_sec < 30.0) {
                        double seg0 = 0.5 * (tr0[k] + tr0[k + 1]) * dt_sec;
                        area0 += seg0;
                        area1 += 0.5 * (tr1[k] + tr1[k + 1]) * dt_sec;
                        area2 += 0.5 * (tr2[k] + tr2[k + 1]) * dt_sec;
                        if (k < k_apex) area_left += seg0;
                        else area_right += seg0;
                    }
                }
            }
            if (!isfinite(area0) || !isfinite(area1) || !isfinite(w_mz_sum) || !isfinite(w_int_sum) ||
                area0 <= 0.0 || area1 <= 0.0 || w_int_sum <= 0.0) {
                continue;
            }

            int64_t r_l = (p_l > 0 && tr0[p_l - 1] <= tr0[p_l]) ? (p_l - 1) : p_l;
            int64_t r_r = (p_r + 1 < nw && tr0[p_r + 1] <= tr0[p_r]) ? (p_r + 1) : p_r;
            double corr_m01 = pearson_corr_slice(tr0, tr1, r_l, r_r);
            if (!isfinite(corr_m01) || corr_m01 < min_corr_m01) {
                continue;
            }

            double obs_r10 = (core_s0_1 > 0.0 && core_s1 > 0.0) ? (core_s1 / core_s0_1) : (area1 / area0);
            double iso_err1 = fabs(log2(obs_r10 / exp_r10));
            if (!isfinite(iso_err1) || iso_err1 > max_iso_err1) {
                continue;
            }

            double has_m2 = 0.0;
            double corr_m02 = 0.0;
            double iso_err2 = 1.5;
            if (n_m2_scans >= 2 && isfinite(area2) && area2 > 0.0) {
                double c2 = pearson_corr_slice(tr0, tr2, r_l, r_r);
                if (isfinite(c2) && c2 > -0.99) {
                    has_m2 = 1.0;
                    corr_m02 = c2;
                    double obs_r20 = (core_s0_2 > 0.0 && core_s2 > 0.0) ? (core_s2 / core_s0_2) : (area2 / area0);
                    double e2 = fabs(log2(obs_r20 / exp_r20));
                    if (isfinite(e2)) {
                        iso_err2 = (e2 < 3.0) ? e2 : 3.0;
                    }
                }
            }

            double mz_apex = w_mz_sum / w_int_sum;
            double ppm_var = 0.0;
            for (int64_t k = p_l; k <= p_r; ++k) {
                if (tr0[k] > 0.0) {
                    double dp = 1e6 * (mzs0[k] - mz_apex) / mz_apex;
                    ppm_var += tr0[k] * dp * dp;
                }
            }
            double ppm_sd = sqrt(ppm_var / w_int_sum);
            if (!isfinite(ppm_sd)) continue;
            if (ppm_sd > 10.0) ppm_sd = 10.0;

            int64_t rt_l = (k_apex > p_l) ? (k_apex - 1) : k_apex;
            int64_t rt_r = (k_apex < p_r) ? (k_apex + 1) : k_apex;
            double w_rt_s = 0.0, w_rt_w = 0.0;
            for (int64_t k = rt_l; k <= rt_r; ++k) {
                w_rt_s += tr0[k] * rts_w[k];
                w_rt_w += tr0[k];
            }
            double rt_apex = (w_rt_w > 0.0) ? (w_rt_s / w_rt_w) : rts_w[k_apex];

            double abs_dppm = fabs(1e6 * (mz_apex - mz0) / mz0);
            double abs_dppm_z = abs_dppm / ppm_s;
            double abs_drt_z = fabs(rt_apex - rt0) / rt_s;
            double shape_sym = 1.0 - fabs(area_left - area_right) / (area_left + area_right + 1e-12);
            double log_snr = log2(snr);
            if (log_snr > 20.0) log_snr = 20.0;
            if (log_snr < 0.0) log_snr = 0.0;
            double log_nc01 = log2((double)n_consec_m01);
            double l2_tot = log2(area0 + area1);

            double prelim = abs_dppm_z * abs_dppm_z
                          + abs_drt_z * abs_drt_z
                          + 4.0 * (1.0 - corr_m01)
                          + 2.0 * iso_err1
                          + 0.8 * ppm_sd
                          - 0.8 * has_m2 * (corr_m02 > 0.5 ? corr_m02 : 0.0)
                          - 0.35 * log_snr;

            if (!isfinite(l2_tot) || !isfinite(mz_apex) || !isfinite(rt_apex) || !isfinite(prelim)) {
                continue;
            }

            if (!found_best) {
                found_best = 1;
                best_prelim = prelim;
                best_l2a = l2_tot;
                best_amz = mz_apex;
                best_art = rt_apex;
                best_feats[0]  = abs_dppm_z;
                best_feats[1]  = abs_drt_z;
                best_feats[2]  = ppm_sd;
                best_feats[3]  = 1.0 - corr_m01;
                best_feats[4]  = iso_err1;
                best_feats[5]  = has_m2;
                best_feats[6]  = corr_m02;
                best_feats[7]  = iso_err2;
                best_feats[8]  = shape_sym;
                best_feats[9]  = log_snr;
                best_feats[10] = log_nc01;
                best_feats[11] = abs_dppm;
                break;
            }
        }

        if (found_best) {
            out_status[q] = 1;
            out_log2_area[q] = best_l2a;
            out_apex_mz[q] = best_amz;
            out_apex_rt[q] = best_art;
            out_prelim_score[q] = best_prelim;
            for (int f = 0; f < N_XIC_FEATS; ++f) {
                f_out[f] = best_feats[f];
            }
        }
    }
    return 0;
}

/* Backwards-compatible ABI alias for v6 callers */
int extract_raw_xic_v6_c(
    const double *scan_rts, const int64_t *scan_offsets, int64_t n_scans,
    const double *all_mzs, const float *all_ints, int64_t n_peaks,
    const double *q_mz, const double *q_rt, const int32_t *q_chg, int64_t n_q,
    double ppm_tol, double rt_tol, double ppm_mad, double rt_mad,
    int32_t min_consec_m0, int32_t min_consec_m01, double min_corr_m01,
    double max_iso_err1, double min_snr,
    int32_t *out_status, double *out_log2_area, double *out_apex_mz,
    double *out_apex_rt, double *out_prelim_score, double *out_feats
) {
    return extract_raw_xic_v8_c(
        scan_rts, scan_offsets, n_scans, all_mzs, all_ints, n_peaks,
        q_mz, q_rt, q_chg, n_q, ppm_tol, rt_tol, ppm_mad, rt_mad,
        min_consec_m0, min_consec_m01, min_corr_m01, max_iso_err1, min_snr,
        out_status, out_log2_area, out_apex_mz, out_apex_rt, out_prelim_score, out_feats
    );
}
