#!/usr/bin/env python3
"""Zero-download deterministic replay of ICEMAN's headline synthetic benchmarks.

Reproduces the deterministic synthetic benchmark suites cited in README.md and
docs/HEAD_TO_HEAD_BENCHMARKS.md with SciPy explicitly blocked:
  1. scale       -- Biobank two-group panels (Scale200 / Scale2000; 5,000 proteins x 5 precursors,
                    500 planted +0.24 log2 effects, 40% logistic-threshold MNAR).
  2. csva_mnar   -- Confounded 45.7%-MNAR cSVA cohorts (seed 1401; 20 null + 20 mixed cohorts,
                    4,000 proteins x 80 runs, r=0.45 latent confounding; verifies selective
                    Theorem 4 variance floor recovery of low-abundance MNAR true positives).
  3. anchored    -- Control-anchored dense-module cSVA (seeds 182000..182049; 1,000 proteins x
                    120 runs, 50 negative controls, 300-protein dense disease module;
                    compares auto vs pa_eb vs anchor_factors).
  4. aft_sep     -- Scale-anchored expected-Fisher Firth AFT under complete separation
                    (128 direct cases across d in 15..30 events, both Normal and Weibull
                    families, both signs, and both exposure spreads; compiled directly against
                    local native/iceman_aft_v4.h plus public event-guard verification).

Use --quick for a fast (~15 s) smoke replay or --full for the full tables.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
sys.modules["scipy"] = None

import argparse
import csv
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

import iceman

REPO = Path(__file__).resolve().parents[1]


def _bh(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    q = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def run_scale_suite(sizes: list[int]) -> dict:
    rows = []
    for n in sizes:
        seed = 514 + n
        rng = np.random.default_rng(seed)
        g = 5000
        x = np.arange(n) % 2
        ids = np.repeat(np.arange(g), 5)
        p = np.array([f"P{i:05d}" for i in ids])
        y = rng.normal(0.0, 0.22, (len(ids), n))
        y += rng.normal(18.0, 1.4, g)[ids, None] + rng.normal(0.0, 0.45, (len(ids), 1))
        y += rng.normal(0.0, 0.38, (g, n))[ids] + 0.24 * (ids[:, None] % 10 == 0) * x
        z = y + rng.logistic(scale=0.75, size=y.shape)
        k = z.size * 2 // 5
        z0 = np.partition(z.ravel(), k)[k]
        y[z < z0] = np.nan
        truth = set(p[ids % 10 == 0])

        t0 = time.perf_counter()
        df, _ = iceman.de(y, p, grp=x)
        elapsed = time.perf_counter() - t0
        is_pos = df["protein_id"].isin(truth).to_numpy()
        rec = {"scenario": f"Scale{n}", "n_runs": n, "seed": seed, "seconds": round(elapsed, 3)}
        for col in ("q_bh", "q_dcov"):
            called = (df[col].to_numpy() <= 0.05) & np.isfinite(df[col].to_numpy())
            tp = int((called & is_pos).sum())
            fp = int((called & ~is_pos).sum())
            rec[col] = {
                "TP": tp,
                "FP": fp,
                "FDP": round(fp / max(1, tp + fp), 6),
                "F1": round(2.0 * tp / (tp + fp + 500), 6),
            }
        rows.append(rec)
    return {"suite": "scale", "results": rows}


def run_csva_mnar_suite(n_each: int) -> dict:
    # Exact generator from the 40-cohort confounded 45.7%-MNAR cSVA benchmark (seed 1401).
    # Preserves exact RNG stream across i = 0..119 (nulls: 0..n_each-1, mixed: 100..100+n_each-1).
    rng = np.random.default_rng(1401)
    G, n = 4000, 80
    x = np.arange(n) % 2
    xc = 2 * x - 1
    X = np.column_stack((np.ones(n), x))
    null_calls = []
    mix_tp, mix_fp, mix_low, mix_f1 = [], [], [], []
    miss_rates = []
    t0 = time.perf_counter()
    for i in range(100 + n_each):
        z = rng.normal(size=(n, 3))
        z -= z.mean(0)
        z -= np.outer(xc, xc @ z / n)
        z = np.linalg.qr(z)[0] * np.sqrt(n)
        z[:, 0] = 0.45 * xc + np.sqrt(1.0 - 0.45**2) * z[:, 0]
        L = rng.normal(size=(G, 3))
        L *= np.sqrt(0.4 / np.mean(np.sum(L**2, 1)))
        mu = rng.normal(0.35, 1.35, G)
        mu[:120] = -1.3
        mu[120:200] = 1.3
        effect = np.zeros(G)
        if i >= 100:
            effect[:200] = rng.choice([-1.6, 1.6], 200)
        mean = mu[:, None] + np.outer(effect, xc / 2.0) + L @ z.T

        def draw(a: np.ndarray) -> np.ndarray:
            yy = a + rng.normal(scale=np.sqrt(0.6), size=a.shape)
            yy[rng.random(a.shape) > 0.97 / (1.0 + np.exp(-1.4 * yy))] = np.nan
            return yy

        y = draw(mean)
        while True:
            bad = np.where(np.isfinite(y[:120]).sum(1) > 40)[0]
            if not len(bad):
                break
            y[bad] = draw(mean[bad])
        # Advance RNG for the legacy MinProb baseline draw so the exact stream matches 1401
        sig = np.nanmedian(np.nanstd(y[np.isfinite(y).sum(1) > 40], axis=1, ddof=1))
        _ = rng.normal(np.nanquantile(y, 0.01, axis=0), sig, y.shape)

        if i < n_each or i >= 100:
            fit, _ = iceman.csva(y, X, [0, 1], mode="auto", k_max=15)
            calls = np.isfinite(fit["q_bh"].to_numpy()) & (fit["q_bh"].to_numpy() <= 0.05)
            miss_rates.append(float(np.isnan(y).mean()))
            if i < n_each:
                null_calls.append(int(calls.sum()))
            else:
                tp_i = int((calls & (effect != 0)).sum())
                fp_i = int((calls & (effect == 0)).sum())
                mix_tp.append(tp_i)
                mix_fp.append(fp_i)
                mix_low.append(int(calls[:120].sum()))
                mix_f1.append(2.0 * tp_i / (tp_i + fp_i + 200))
    elapsed = time.perf_counter() - t0
    tot_tp = int(sum(mix_tp))
    tot_fp = int(sum(mix_fp))
    tot_low = int(sum(mix_low))
    n_true_total = 200 * n_each
    return {
        "suite": "csva_mnar",
        "n_null_cohorts": n_each,
        "n_mixed_cohorts": n_each,
        "mean_missing_rate": round(float(np.mean(miss_rates)), 4),
        "null_cohorts_with_any_call": int(sum(c > 0 for c in null_calls)),
        "mixed_total_TP": tot_tp,
        "mixed_total_FP": tot_fp,
        "mixed_low_abundance_TP": tot_low,
        "mixed_low_abundance_possible": 120 * n_each,
        "mixed_mean_TP": round(float(np.mean(mix_tp)), 3),
        "mixed_mean_FP": round(float(np.mean(mix_fp)), 3),
        "mixed_pooled_FDP": round(tot_fp / max(1, tot_tp + tot_fp), 6),
        "mixed_mean_F1": round(float(np.mean(mix_f1)), 6),
        "mixed_pooled_F1": round(2.0 * tot_tp / (tot_tp + tot_fp + n_true_total), 6),
        "seconds": round(elapsed, 2),
    }


def run_anchored_csva_suite(n_seeds: int) -> dict:
    t0 = time.perf_counter()
    summary = {}
    for mode in ("auto", "pa_eb", "anchor_factors"):
        clean_any = 0
        conf_any = 0
        dense_tp = 0
        dense_fp = 0
        dense_fdps = []
        for seed in range(n_seeds):
            for case in ("clean", "confounded", "dense"):
                rng = np.random.default_rng(182000 + seed)
                n, g = 120, 1000
                x = np.tile([-1.0, 1.0], 60)
                X = np.column_stack((np.ones(n), x))
                q = np.linalg.qr(np.column_stack((X, rng.normal(size=(n, 3)))))[0][:, 2:] * np.sqrt(n)
                z = x[:, None] * np.array([0.45, -0.45]) + np.sqrt(1.0 - 0.45**2) * q[:, :2]
                load = rng.normal(size=(g, 2)) * 0.45
                load[:50] *= 4.0
                y = rng.normal(size=(g, n))
                if case != "clean":
                    y += load @ z.T
                truth = (np.arange(g) >= 50) & (np.arange(g) < 350) & (case == "dense")
                y[truth] += 0.85 * x + 0.60 * q[:, 2]
                ctl = np.arange(g) < 50

                fit, _ = iceman.csva(
                    y, X, [0, 1], mode=mode, controls=ctl, k_max=8, sigma2=1.0, dpc=(40, 0, 1), premoderated=True
                )
                p = fit["p_bh"].to_numpy().copy()
                p[ctl] = 1.0
                hit = _bh(p) <= 0.05
                tp = int((hit & truth).sum())
                fp = int((hit & ~truth).sum())
                if case == "clean":
                    clean_any += int(fp > 0)
                elif case == "confounded":
                    conf_any += int(fp > 0)
                else:
                    dense_tp += tp
                    dense_fp += fp
                    dense_fdps.append(fp / max(1, tp + fp))
        summary[mode] = {
            "clean_null_any": f"{clean_any}/{n_seeds}",
            "confounded_null_any": f"{conf_any}/{n_seeds}",
            "dense_TP": dense_tp,
            "dense_possible": 300 * n_seeds,
            "dense_FP": dense_fp,
            "dense_recall": round(dense_tp / (300 * n_seeds), 6),
            "dense_mean_FDP": round(float(np.mean(dense_fdps)), 6),
        }
    return {"suite": "anchored", "n_seeds": n_seeds, "seconds": round(time.perf_counter() - t0, 2), "modes": summary}


def run_aft_separation_suite() -> dict:
    # Exact 128-case separated AFT grid (d = 15..30 events, 2 families, 2 signs, 2 spreads).
    src = r"""
#include "iceman_aft_v4.h"
#include <stdio.h>
#include <assert.h>
#include <math.h>
int main(void) {
  puts("family,events,sign,spread,Iobs,direct_status,direct_beta,public_status,public_rc");
  for (int f = 1; f <= 2; f++)
    for (int d = 15; d <= 30; d++)
      for (int sign = -1; sign <= 1; sign += 2)
        for (int s = 0; s <= 1; s++) {
          int n = d + 30;
          af_row row[80];
          double y[80], x[160], t[80], X[80], e[80];
          for (int i = 0; i < n; i++) {
            double l = i < d ? 0.25 * sin(i * 1.7) : 2.0 + 0.2 * cos(i);
            row[i] = (af_row){.i = i, .e = i < d, .t = l};
            t[i] = exp(l);
            e[i] = i < d;
            X[i] = x[2 * i] = x[2 * i + 1] = 1.0;
            y[i] = sign * ((i < d ? -1.0 : 1.0) + s * 0.10 * sin(i));
          }
          af_data a = {.n = n, .p = 1, .family = f, .x = x, .row = row, .y = y};
          af_eval l;
          double b[3] = {0}, v[2], w[2] = {0, 1};
          assert(af_start(&a, b, 1) && af_newton(&a, b, AF_TIME, &l) && af_solve(2, l.h, w, v, 0));
          a.centre = b[1];
          a.anchor = 1.0 / v[1];
          af_result z = af_fit(a, b, 0);
          af_result u = {0};
          af_info info;
          int rc = ice_aft_v4(1, n, 1, f, y, t, e, X, NULL, &u, &info);
          a.anchor *= 10.0 / d;
          af_objective(&a, b, AF_COMPLETE, &l);
          double H[] = {l.h[0], 0.0, l.h[3], l.h[4]};
          assert(af_solve(2, H, l.h + 6, v, 0));
          double I = l.h[8] - af_dot(2, l.h + 6, v);
          af_result r = {0};
          int direct_status = af_direct(&a, AF_COMPLETE, b, &r, NULL);
          printf("%d,%d,%d,%d,%.14g,%d,%.14g,%.0f,%d\n", f, d, sign, s, I, direct_status, r.beta, z.status, rc);
        }
  return 0;
}
"""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="iceman_aft_sep_") as tmp:
        c_path = Path(tmp) / "aft_sep.c"
        exe = Path(tmp) / "aft_sep"
        c_path.write_text(src)
        subprocess.run(
            ["cc", "-std=c99", "-O2", f"-I{REPO / 'native'}", str(c_path), "-lm", "-o", str(exe)],
            check=True,
        )
        out = subprocess.check_output([str(exe)], text=True)
    rows = list(csv.DictReader(out.splitlines()))
    direct_ok = sum(
        r["direct_status"] == "0"
        and math.isfinite(float(r["direct_beta"]))
        and float(r["direct_beta"]) * int(r["sign"]) > 0
        for r in rows
    )
    pub_ok = sum(r["public_status"] == "0" for r in rows)
    pub_sparse = sum(r["public_status"] == "5" for r in rows)
    pub_other = sum(r["public_status"] not in ("0", "5") for r in rows)
    return {
        "suite": "aft_sep",
        "total_cases": len(rows),
        "finite_direct_expected_sign": direct_ok,
        "protein_fits_passing_event_filter": pub_ok,
        "excluded_sparse_rows": pub_sparse,
        "other_nonzero_status": pub_other,
        "all_public_cohort_guard_rejected": all(r["public_rc"] == "-3" for r in rows),
        "seconds": round(time.perf_counter() - t0, 2),
    }


def _check_gates(results: dict, quick: bool) -> list[str]:
    failures = []
    suites = results["suites"]
    if "scale" in suites:
        seen_scenarios = {row["scenario"] for row in suites["scale"]["results"]}
        expected_scenarios = {"Scale200"} if quick else {"Scale200", "Scale2000"}
        if seen_scenarios != expected_scenarios:
            failures.append(f"scale scenario coverage mismatch: got {sorted(seen_scenarios)}, expected {sorted(expected_scenarios)}")
        for row in suites["scale"]["results"]:
            if row["scenario"] == "Scale2000":
                if row["q_dcov"]["TP"] < 495 or row["q_dcov"]["FDP"] >= 0.05:
                    failures.append(f"Scale2000 gate failed: {row['q_dcov']}")
            elif row["scenario"] == "Scale200":
                if row["q_dcov"]["TP"] < 380 or row["q_dcov"]["FDP"] >= 0.06:
                    failures.append(f"Scale200 gate failed: {row['q_dcov']}")
    if "csva_mnar" in suites:
        c = suites["csva_mnar"]
        if c["null_cohorts_with_any_call"] != 0:
            failures.append(f"csva_mnar null FWER != 0: {c['null_cohorts_with_any_call']}")
        if quick:
            if c["mixed_total_TP"] < 150 or c["mixed_low_abundance_TP"] < 20 or c["mixed_pooled_FDP"] >= 0.05:
                failures.append(f"csva_mnar quick gate failed: TP={c['mixed_total_TP']} low={c['mixed_low_abundance_TP']} FDP={c['mixed_pooled_FDP']}")
        elif c["mixed_low_abundance_TP"] != 446 or c["mixed_total_TP"] != 2028 or c["mixed_total_FP"] != 17:
            failures.append(f"csva_mnar full mismatch: TP={c['mixed_total_TP']} FP={c['mixed_total_FP']} low={c['mixed_low_abundance_TP']}")
    if "anchored" in suites:
        a = suites["anchored"]["modes"]["anchor_factors"]
        clean_any = int(a["clean_null_any"].split("/")[0])
        conf_any = int(a["confounded_null_any"].split("/")[0])
        max_conf = 1 if quick else 3
        if clean_any != 0 or conf_any > max_conf or a["dense_TP"] != a["dense_possible"] or a["dense_mean_FDP"] >= 0.05:
            failures.append(f"anchored gate failed: {a}")
    if "aft_sep" in suites:
        s = suites["aft_sep"]
        if (
            s["total_cases"] != 128
            or s["finite_direct_expected_sign"] != 128
            or s["protein_fits_passing_event_filter"] != 100
            or s["excluded_sparse_rows"] != 28
            or s["other_nonzero_status"] != 0
            or not s["all_public_cohort_guard_rejected"]
        ):
            failures.append(f"aft_sep gate failed: {s}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-download deterministic replay of ICEMAN synthetic benchmarks.")
    parser.add_argument(
        "--suites",
        nargs="+",
        choices=["scale", "csva_mnar", "anchored", "aft_sep"],
        default=["scale", "csva_mnar", "anchored", "aft_sep"],
        help="Which deterministic benchmark suites to run.",
    )
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--quick", action="store_true", help="Fast smoke subset (~15-25 s total).")
    mode_grp.add_argument("--full", action="store_true", help="Full benchmark tables (default when --quick is omitted).")
    parser.add_argument("--out-json", type=Path, help="Optional JSON output path.")
    args = parser.parse_args()

    results = {"iceman_version": iceman.__version__, "scipy_blocked": sys.modules.get("scipy") is None, "quick": args.quick, "suites": {}}
    if "scale" in args.suites:
        sizes = [200] if args.quick else [200, 2000]
        results["suites"]["scale"] = run_scale_suite(sizes)
    if "csva_mnar" in args.suites:
        results["suites"]["csva_mnar"] = run_csva_mnar_suite(2 if args.quick else 20)
    if "anchored" in args.suites:
        results["suites"]["anchored"] = run_anchored_csva_suite(5 if args.quick else 50)
    if "aft_sep" in args.suites:
        results["suites"]["aft_sep"] = run_aft_separation_suite()

    failures = _check_gates(results, args.quick)
    results["passed"] = len(failures) == 0
    results["gate_failures"] = failures

    text = json.dumps(results, indent=2) + "\n"
    print(text, end="")
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text)
    return 0 if results["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
