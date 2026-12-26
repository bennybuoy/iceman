#!/usr/bin/env python3
"""Standalone zero-SciPy verification gate for vanilla Base-R receipts across all 11 ICEMAN engines.

Generates independent standalone .R replay scripts from BOTH Python (`iceman.export_r_receipt`)
and Native R (`iceman_export_r_receipt`) across all 11 engines:
  Core fit-state engines (4):  de, csva, fit_unified, survival
  Companion engines (7):       lmm, glmm, glmm_precursor, omnibus, ptm, tmt, bridge_tmt

Every emitted .R receipt is executed in a fresh working directory under vanilla stock R
with R_LIBS="", R_LIBS_USER="", R_LIBS_SITE="", and R_DEFAULT_PACKAGES="stats" (zero
add-on packages, zero ICEMAN dependency). Every engine is also tamper-tested to confirm
that corrupted inputs or claimed values exit non-zero.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# Enforce zero-SciPy guarantee before importing iceman.
sys.modules["scipy"] = None

import numpy as np  # noqa: E402
import iceman  # noqa: E402

ALL_ENGINES = (
    "de",
    "csva",
    "fit_unified",
    "survival",
    "lmm",
    "glmm",
    "glmm_precursor",
    "omnibus",
    "ptm",
    "tmt",
    "bridge_tmt",
)


def _tamper_script(engine: str, script: str) -> str:
    if engine in ("de", "csva", "fit_unified", "survival"):
        changed, count = re.subn(
            r"(?m)^(exp_p <- c\((?:NA_real_,\s*)*)[-.0-9e+]+",
            r"\g<1>0.7312345",
            script,
            count=1,
        )
        if count != 1:
            raise RuntimeError(f"Could not tamper core receipt for {engine}")
        return changed
    changed = script.replace("ledger <-", "claim[1] <- claim[1] + 0.25\nledger <-", 1)
    if changed == script:
        raise RuntimeError(f"Could not tamper companion receipt for {engine}")
    return changed


def _build_python_receipts(out_dir: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {}

    # 1. de (multi-precursor K=3, missingness, HC2 + BH + dCov)
    rng = np.random.default_rng(1901)
    grp = np.repeat([0, 1], 12)
    ids = np.repeat([f"P{i:03d}" for i in range(96)], 3)
    prot = rng.normal(20.0, 0.8, (96, 1)) + rng.normal(0.0, 0.3, (96, 24))
    prot[:12] += 1.1 * grp
    Y_de = np.repeat(prot, 3, axis=0) + rng.normal(0.0, 0.4, (288, 1)) + rng.normal(0.0, 0.2, (288, 24))
    Y_de[Y_de + rng.logistic(0.0, 0.45, Y_de.shape) < 19.0] = np.nan
    Y_de[:3, 2] = np.nan
    fit_de = iceman.de(Y_de, ids, grp=grp, csva="off", return_receipt_state=True)
    p = out_dir / "python_de.R"
    iceman.export_r_receipt("de", fit_de, "P000", path=p)
    paths["de"] = p

    # 2. csva (control-anchored factors)
    rng_f = np.random.default_rng(42)
    g_f, n_f = 160, 72
    X_f = np.column_stack([np.ones(n_f), np.arange(n_f) % 2])
    Y_f = rng_f.normal(0.0, 0.5, (g_f, n_f)) + rng_f.normal(size=(g_f, 1)) * (rng_f.normal(size=n_f) + 0.6 * X_f[:, 1])
    Y_f[:12] += 1.2 * X_f[:, 1]
    Y_f[rng_f.random(Y_f.shape) < 0.12] = np.nan
    ctrl_mask = np.arange(g_f) > 45
    fit_csva = iceman.csva(
        Y_f, X_f, [0, 1], mode="anchor_factors", controls=ctrl_mask,
        dpc=[1.0, 1.0, 0.97], sigma2=0.25, k_max=2, return_receipt_state=True,
    )
    p = out_dir / "python_csva.R"
    iceman.export_r_receipt("csva", fit_csva, 0, path=p)
    paths["csva"] = p

    # 3. fit_unified (crossed patients x plates, control-anchored)
    patient_f = np.arange(n_f) // 3
    plate_f = rng_f.permutation(n_f) % 8
    fit_uni = iceman.fit_unified(
        Y_f, X_f, patient_f, plate_f, contrast=np.eye(2),
        control_mask=ctrl_mask, anchor_factors=True,
        limit=-1.0, noise=0.3, k_max=2, return_receipt_state=True,
    )
    p = out_dir / "python_fit_unified.R"
    iceman.export_r_receipt("fit_unified", fit_uni, 0, path=p)
    paths["fit_unified"] = p

    # 4. survival (expected-Fisher Firth-AFT Weibull with incomplete biomarker)
    rng_s = np.random.default_rng(909)
    n_s = 100
    X_s = np.column_stack([np.ones(n_s), rng_s.normal(size=n_s)])
    Y_s = rng_s.normal(size=(6, n_s))
    log_t = 1.5 + 0.35 * X_s[:, 1] + 0.6 * Y_s[0] + 0.5 * rng_s.gumbel(size=n_s)
    c_time = np.exp(2.2 + rng_s.normal(0.0, 0.6, size=n_s))
    obs_t = np.minimum(np.exp(log_t), c_time)
    ev = (np.exp(log_t) <= c_time).astype(int)
    Y_s[0, rng_s.random(n_s) < 1.0 / (1.0 + np.exp(1.8 + 1.2 * Y_s[0]))] = np.nan
    fit_surv = iceman.survival(
        Y_s, obs_t, ev, X_s, family="weibull",
        beta0=1.8, beta1=1.2, ceiling=1.0, return_receipt_state=True,
    )
    p = out_dir / "python_survival.R"
    iceman.export_r_receipt("survival", fit_surv, 0, path=p)
    paths["survival"] = p

    # 5-11. Companion engines (matching deterministic synthetic designs)
    rng_c = np.random.default_rng(371)
    n_c = 24
    cid = np.repeat(np.arange(6), 4)
    X_c = np.column_stack([np.ones(n_c), np.tile([-0.75, -0.25, 0.25, 0.75], 6)])
    con = [0, 1]
    Y_c = 1.0 + rng_c.normal(0.0, 0.55, (40, 6))[:, cid] + 0.4 * X_c[:, 1] + rng_c.normal(0.0, 0.45, (40, n_c))
    Y_c[rng_c.random(Y_c.shape) < 0.11] = np.nan
    Y_c[Y_c <= 0.0] = np.nan
    ions = np.repeat(Y_c, 3, axis=0) + rng_c.normal(0.0, 0.23, (120, n_c)) + rng_c.normal(0.0, 0.3, (120, 1))
    ions[1, 1] = np.nan
    site = rng_c.normal(14.0, 0.5, (60, n_c))
    host = rng_c.normal(14.0, 0.6, (60, n_c))
    site += 0.4 * host
    site[0, 2] = host[0, 4] = np.nan
    reporters = np.exp2(
        rng_c.normal(9.0, 0.1, (100, 6))
        + rng_c.normal(0.0, 0.25, (100, 1)) * [1, -1, 1, -1, 1, -1]
    )
    reporters[0, 2] = np.nan
    bridge = rng_c.normal(10.0, 0.6, (30, n_c)) + rng_c.normal(size=(30, 4)).repeat(6, axis=1)
    bridge[0, :6] = bridge[0, 8] = np.nan

    comp_specs = {
        "lmm": ([Y_c[:5], np.column_stack([X_c[:, 0], cid % 2, X_c[:, 1]]), cid], {}),
        "glmm": ([Y_c, X_c, con, cid], dict(dpc=[-0.2, 1.0, 0.94])),
        "glmm_precursor": ([ions, np.arange(120) // 3, X_c, con, cid], {}),
        "omnibus": ([Y_c, np.arange(n_c)], dict(spline_df=3, dpc=[-0.2, 1.0, 0.04])),
        "ptm": (
            [site, np.arange(60), np.arange(n_c) % 2],
            dict(Y_global=host, global_protein_ids=np.arange(60), host_protein_ids=np.arange(60)),
        ),
        "tmt": (
            [reporters, np.arange(100) // 5, np.arange(100) // 2, np.tile([0.1, 0.25, 0.6, 0.99, 0.1], 20)],
            dict(kappa=0.95),
        ),
        "bridge_tmt": (
            [bridge, np.column_stack([np.ones(n_c), np.arange(n_c) % 2]), con, np.arange(n_c) // 6, np.arange(n_c) % 6 == 5],
            {},
        ),
    }
    for name, (args, kw) in comp_specs.items():
        p = out_dir / f"python_{name}.R"
        iceman.export_r_receipt(name, *args, path=p, **kw)
        paths[name] = p

    return paths


def _build_native_r_receipts(rscript_bin: str, out_dir: Path) -> dict[str, Path] | None:
    check = subprocess.run(
        [rscript_bin, "--vanilla", "-e", "suppressPackageStartupMessages(library(iceman)); cat(iceman_version())"],
        capture_output=True,
        text=True,
    )
    if check.returncode != 0:
        return None

    r_emit_code = f'''
suppressPackageStartupMessages(library(iceman))
out_dir <- "{out_dir.as_posix()}"

# 1. de
set.seed(1901)
grp <- rep(0:1, each = 12)
ids <- rep(sprintf("P%03d", 0:95), each = 3)
prot <- rnorm(96, 20, 0.8) + matrix(rnorm(96 * 24, sd = 0.3), 96)
prot[1:12, ] <- prot[1:12, ] + outer(rep(1.1, 12), grp)
Y_de <- prot[rep(1:96, each = 3), ] + rnorm(288, sd = 0.4) + matrix(rnorm(288 * 24, sd = 0.2), 288)
Y_de[Y_de + rlogis(length(Y_de), scale = 0.45) < 19] <- NA_real_
Y_de[1:3, 3] <- NA_real_
fit_de <- iceman_de(Y_de, ids, group = grp, csva = "off", return_receipt_state = TRUE)
iceman_export_r_receipt("de", fit_de, "P000", file = file.path(out_dir, "r_de.R"))

# 2. csva + 3. fit_unified
set.seed(42)
g_f <- 160; n_f <- 72
X_f <- cbind(1, (0:(n_f - 1)) %% 2)
Y_f <- matrix(rnorm(g_f * n_f, sd = 0.5), g_f) + outer(rnorm(g_f), rnorm(n_f) + 0.6 * X_f[, 2])
Y_f[1:12, ] <- Y_f[1:12, ] + outer(rep(1.2, 12), X_f[, 2])
Y_f[runif(length(Y_f)) < 0.12] <- NA_real_
ctrl_mask <- seq_len(g_f) > 46
fit_csva <- iceman_csva(Y_f, X_f, c(0, 1), mode = "anchor_factors", controls = ctrl_mask,
                        dpc = c(1, 1, 0.97), sigma2 = 0.25, k_max = 2L, return_receipt_state = TRUE)
iceman_export_r_receipt("csva", fit_csva, 0, file = file.path(out_dir, "r_csva.R"))

patient_f <- (0:(n_f - 1)) %/% 3
plate_f <- sample((0:(n_f - 1)) %% 8)
fit_uni <- iceman_fit_unified(Y_f, X_f, patient_f, plate_f, contrast = diag(2),
                              control_mask = ctrl_mask, anchor_factors = TRUE,
                              limit = -1.0, noise = 0.3, k_max = 2L, return_receipt_state = TRUE)
iceman_export_r_receipt("fit_unified", fit_uni, 0, file = file.path(out_dir, "r_fit_unified.R"))

# 4. survival
set.seed(909)
n_s <- 100
X_s <- cbind(1, rnorm(n_s))
Y_s <- matrix(rnorm(6 * n_s), 6)
u_s <- runif(n_s)
gumbel <- -log(-log(u_s))
log_t <- 1.5 + 0.35 * X_s[, 2] + 0.6 * Y_s[1, ] + 0.5 * gumbel
c_time <- exp(2.2 + rnorm(n_s, sd = 0.6))
obs_t <- pmin(exp(log_t), c_time)
ev <- as.integer(exp(log_t) <= c_time)
Y_s[1, runif(n_s) < 1 / (1 + exp(1.8 + 1.2 * Y_s[1, ]))] <- NA_real_
fit_surv <- iceman_survival(Y_s, obs_t, ev, X_s, family = "weibull",
                            beta0 = 1.8, beta1 = 1.2, ceiling = 1.0, return_receipt_state = TRUE)
iceman_export_r_receipt("survival", fit_surv, 0, file = file.path(out_dir, "r_survival.R"))

# 5-11. Companion engines
set.seed(371)
n_c <- 24
cid <- rep(1:6, each = 4)
X_c <- cbind(1, rep(c(-0.75, -0.25, 0.25, 0.75), 6))
con <- c(0, 1)
u_c <- matrix(rnorm(40 * 6, sd = 0.55), 40, 6)
Y_c <- 1 + u_c[, cid] + outer(rep(0.4, 40), X_c[, 2]) + matrix(rnorm(40 * n_c, sd = 0.45), 40, n_c)
Y_c[runif(length(Y_c)) < 0.11] <- NA_real_
Y_c[Y_c <= 0] <- NA_real_
ions <- Y_c[rep(1:40, each = 3), ] + matrix(rnorm(120 * n_c, sd = 0.23), 120, n_c) + rnorm(120, sd = 0.3)
ions[2, 2] <- NA_real_
site <- matrix(rnorm(60 * n_c, 14, 0.5), 60, n_c)
host <- matrix(rnorm(60 * n_c, 14, 0.6), 60, n_c)
site <- site + 0.4 * host
site[1, 3] <- NA_real_; host[1, 5] <- NA_real_
reporters <- 2^(matrix(rnorm(100 * 6, 9, 0.1), 100, 6) + outer(rnorm(100, sd = 0.25), c(1, -1, 1, -1, 1, -1)))
reporters[1, 3] <- NA_real_
bridge <- matrix(rnorm(30 * n_c, 10, 0.6), 30, n_c) + matrix(rnorm(30 * 4), 30, 4)[, rep(1:4, each = 6)]
bridge[1, 1:6] <- NA_real_; bridge[1, 9] <- NA_real_

iceman_export_r_receipt("lmm", Y_c[1:5, ], cbind(X_c[, 1], cid %% 2, X_c[, 2]), cid,
                        idx = 1L, file = file.path(out_dir, "r_lmm.R"))
iceman_export_r_receipt("glmm", Y_c, X_c, con, cid, idx = 1L, dpc = c(-0.2, 1, 0.94),
                        file = file.path(out_dir, "r_glmm.R"))
iceman_export_r_receipt("glmm_precursor", ions, rep(1:40, each = 3), X_c, con, cid,
                        idx = 1L, file = file.path(out_dir, "r_glmm_precursor.R"))
iceman_export_r_receipt("omnibus", Y_c, seq_len(n_c) - 1, idx = 1L, spline_df = 3L, dpc = c(-0.2, 1, 0.04),
                        file = file.path(out_dir, "r_omnibus.R"))
iceman_export_r_receipt("ptm", site, seq_len(60), (0:(n_c - 1)) %% 2,
                        Y_global = host, global_protein_ids = seq_len(60), host_protein_ids = seq_len(60),
                        idx = 1L, file = file.path(out_dir, "r_ptm.R"))
iceman_export_r_receipt("tmt", reporters, rep(1:20, each = 5), rep(1:50, each = 2),
                        rep(c(0.1, 0.25, 0.6, 0.99, 0.1), 20), kappa = 0.95,
                        idx = 1L, file = file.path(out_dir, "r_tmt.R"))
iceman_export_r_receipt("bridge_tmt", bridge, cbind(1, (0:(n_c - 1)) %% 2), con,
                        rep(1:4, each = 6), (seq_len(n_c) %% 6) == 0,
                        idx = 1L, file = file.path(out_dir, "r_bridge_tmt.R"))
'''
    emit_script = out_dir / "_emit_native_r.R"
    emit_script.write_text(r_emit_code, encoding="utf-8")
    proc = subprocess.run([rscript_bin, "--vanilla", str(emit_script)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Native R receipt emission failed:\n{proc.stdout}\n{proc.stderr}")
    return {eng: out_dir / f"r_{eng}.R" for eng in ALL_ENGINES}


def _is_integrity_rejection(res: dict) -> bool:
    if res.get("passed") or res.get("status", 0) == 0:
        return False
    log = (res.get("log") or "").lower()
    if any(bad in log for bad in ("could not find function", "unexpected symbol", "cannot open", "no such file", "syntax error")):
        return False
    explicit_phrases = (
        "sha256 mismatch",
        "sha-256 mismatch",
        "sha256 checksum mismatch",
        "sha-256 checksum mismatch",
        "fail: sha256",
        "fail: sha-256",
        "output absolute error",
        "output relative error",
        "check(answer, claim",
        "checksum mismatch",
        "digest mismatch",
        "seal mismatch",
        "receipt tampered",
        "integrity check failed",
    )
    return any(p in log for p in explicit_phrases)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify standalone vanilla Base-R receipts across all 11 ICEMAN engines.")
    parser.add_argument("--rscript", default=os.environ.get("ICEMAN_RSCRIPT") or shutil.which("Rscript"),
                        help="Path to Rscript executable (defaults to ICEMAN_RSCRIPT or PATH).")
    parser.add_argument("--require-native-r", action="store_true",
                        help="Fail if native R package `iceman` is not installed for Rscript.")
    parser.add_argument("--json-out", default=None, help="Optional path to save machine-readable verification report.")
    args = parser.parse_args()

    if not args.rscript:
        print("ERROR: Rscript executable not found on PATH or ICEMAN_RSCRIPT.", file=sys.stderr)
        return 2

    t0 = time.perf_counter()
    results: dict[str, dict] = {}
    all_ok = True

    with tempfile.TemporaryDirectory(prefix="iceman_verify_receipts_") as tmp:
        out_dir = Path(tmp)
        py_paths = _build_python_receipts(out_dir)
        r_paths = _build_native_r_receipts(args.rscript, out_dir)
        if r_paths is None and args.require_native_r:
            print("ERROR: Native R package `iceman` is not installed for Rscript.", file=sys.stderr)
            return 2

        print(f"ICEMAN {iceman.__version__} | Zero-SciPy Base-R Receipt Verification Gate (11 engines)")
        print(f"Rscript: {args.rscript} | Native R package: {'present' if r_paths is not None else 'not installed (Python-only)'}")
        print(f"{'Engine':<16} {'Python max_abs':>15} {'Native R max_abs':>17} {'Tamper(Py/R)':>14} {'Status':>8}")
        print("-" * 74)

        for eng in ALL_ENGINES:
            py_text = py_paths[eng].read_text(encoding="utf-8")
            assert ".Call(" not in py_text and "library(" not in py_text, f"Disallowed package call in {eng}"
            py_res = iceman.verify_r_receipt(py_paths[eng], rscript_bin=args.rscript)
            py_tamper_res = iceman.verify_r_receipt(_tamper_script(eng, py_text), rscript_bin=args.rscript)
            py_tamper_rejected = _is_integrity_rejection(py_tamper_res)

            r_res = None
            r_tamper_rejected = None
            r_str = "SKIP"
            r_ok = True
            if r_paths is not None:
                r_text = r_paths[eng].read_text(encoding="utf-8")
                assert ".Call(" not in r_text and "library(" not in r_text, f"Disallowed package call in native R {eng}"
                r_res = iceman.verify_r_receipt(r_paths[eng], rscript_bin=args.rscript)
                r_tamper_res = iceman.verify_r_receipt(_tamper_script(eng, r_text), rscript_bin=args.rscript)
                r_tamper_rejected = _is_integrity_rejection(r_tamper_res)
                r_ok = bool(r_res["passed"]) and r_tamper_rejected
                r_str = f"{r_res['max_abs']:.2e}" if r_res["max_abs"] is not None else "ERR"

            tamper_rejected = py_tamper_rejected and (True if r_tamper_rejected is None else r_tamper_rejected)
            eng_ok = bool(py_res["passed"]) and r_ok and py_tamper_rejected
            if not eng_ok:
                all_ok = False
            py_str = f"{py_res['max_abs']:.2e}" if py_res["max_abs"] is not None else "ERR"
            t_label = f"{'OK' if py_tamper_rejected else 'MISS'}/{'SKIP' if r_tamper_rejected is None else ('OK' if r_tamper_rejected else 'MISS')}"
            print(f"{eng:<16} {py_str:>15} {r_str:>17} {t_label:>14} {'PASS' if eng_ok else 'FAIL':>8}")
            if not py_res["passed"]:
                print(f"  [PYTHON FAIL {eng}]\n{py_res['log']}", file=sys.stderr)
            if not py_tamper_rejected:
                print(f"  [PYTHON TAMPER FAIL {eng}]\n{py_tamper_res['log']}", file=sys.stderr)
            if r_res is not None and not r_res["passed"]:
                print(f"  [NATIVE R FAIL {eng}]\n{r_res['log']}", file=sys.stderr)
            if r_tamper_rejected is False:
                print(f"  [NATIVE R TAMPER FAIL {eng}]\n{r_tamper_res['log']}", file=sys.stderr)

            results[eng] = {
                "passed": eng_ok,
                "python_passed": bool(py_res["passed"]),
                "python_max_abs": py_res["max_abs"],
                "python_tamper_rejected": py_tamper_rejected,
                "native_r_passed": None if r_res is None else bool(r_res["passed"]),
                "native_r_max_abs": None if r_res is None else r_res["max_abs"],
                "native_r_tamper_rejected": r_tamper_rejected,
                "tamper_rejected": tamper_rejected,
            }

    elapsed = time.perf_counter() - t0
    assert sys.modules["scipy"] is None, "SciPy was imported unexpectedly!"
    n_pass = sum(1 for v in results.values() if v["passed"])
    print("-" * 70)
    print(f"Summary: {n_pass}/{len(ALL_ENGINES)} engines passed in {elapsed:.2f}s (SciPy blocked, R_LIBS cleared)")

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(
                {
                    "version": iceman.__version__,
                    "elapsed_seconds": round(elapsed, 3),
                    "all_passed": all_ok,
                    "engines": results,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
