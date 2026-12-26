#!/usr/bin/env python3
"""ICEMAN v0.1.0 Adversarial Fuzzer (282 isolated subprocess runs: 141 cases x Python & Native R).

Tests all 11 ICEMAN statistical engines plus natural cubic splines (`ns_basis`) across:
- Interleaved / unsorted protein ID permutation invariance
- Tiny / degenerate sample sizes and minimal feature counts
- Missingness extremes (all-NaN columns, all-NaN entire contrast arm, 95% missing, all-NaN matrix)
- Invalid numerics (Inf, -Inf, negative TMT reporters, raw linear intensities > 500, constant rows)
- Rank-deficient / collinear designs and mismatched contrast or control_mask lengths
- Unicode, leading-zero, whitespace, quote, semicolon, and backslash identifiers
- Boundary parameter combinations across LMM, GLMM, GLMM-precursor, cSVA, Unified, Survival, PTM, TMT, Bridge-TMT

Every test runs in an isolated child subprocess with SciPy blocked (`sys.modules["scipy"] = None`)
and a strict wall-clock timeout so any native crash (SIGSEGV/SIGABRT/SIGFPE) or hang is caught cleanly.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time

PY_PREAMBLE = """
import sys, json, math, pathlib, traceback
sys.modules["scipy"] = None
import numpy as np
import pandas as pd
import iceman

def iceman_assert(cond, msg="assertion failed"):
    if not bool(cond):
        raise AssertionError(str(msg))

def check_df(df, tag=""):
    if isinstance(df, tuple):
        df = df[0]
    if hasattr(df, "to_frame"):
        df = df.to_frame()
    if hasattr(df, "table"):
        df = df.table
    if isinstance(df, pd.DataFrame):
        return {"rows": int(len(df)), "cols": list(df.columns)}
    if isinstance(df, dict):
        return {"keys": sorted(df.keys())}
    return {"type": type(df).__name__}

def make_base_de(seed=1, G=30, k=3, N=12):
    rng = np.random.default_rng(seed)
    M = G * k
    pids = np.repeat([f"P{i:03d}" for i in range(G)], k)
    grp = np.array([0]*(N//2) + [1]*(N - N//2), dtype=float)
    Y = rng.normal(20.0, 1.5, (M, N)) + 0.5 * grp[None, :]
    Y[rng.uniform(size=Y.shape) < 0.1] = np.nan
    return Y, pids, grp

def make_base_unified(seed=2, G=40, n_pat=12, n_vis=3):
    rng = np.random.default_rng(seed)
    N = n_pat * n_vis
    pat = np.repeat([f"PT{i:02d}" for i in range(n_pat)], n_vis)
    pl = np.array([f"PL{(i*n_vis+v)%3}" for i in range(n_pat) for v in range(n_vis)])
    tr = np.repeat(np.array([0.0]*(n_pat//2) + [1.0]*(n_pat - n_pat//2)), n_vis)
    X = np.column_stack([np.ones(N), tr])
    Y = rng.normal(3.0, 1.0, (G, N)) + 0.5 * tr[None, :]
    return Y, X, pat, pl

def make_base_surv(seed=3, G=30, N=100, n_events=60):
    rng = np.random.default_rng(seed)
    Y = rng.normal(20.0, 1.0, (G, N))
    t = rng.exponential(5.0, N) + 0.1
    st = np.zeros(N, dtype=float)
    st[:n_events] = 1.0
    X = np.column_stack([np.ones(N), rng.normal(0, 1, N)])
    return Y, t, st, X

def make_base_lmm(seed=4, n_cl=10, n_rep=4):
    rng = np.random.default_rng(seed)
    N = n_cl * n_rep
    cl = np.repeat(np.arange(n_cl), n_rep)
    tr = np.repeat([0.0]*(n_cl//2) + [1.0]*(n_cl - n_cl//2), n_rep)
    tm = np.tile(np.arange(n_rep, dtype=float), n_cl)
    X = np.column_stack([np.ones(N), tr, tm])
    y = 20.0 + 0.8 * tr - 0.2 * tm + rng.normal(0, 0.5, N)
    return y, X, cl

def make_base_glmm(seed=5, G=20, n_cl=8, n_rep=4):
    rng = np.random.default_rng(seed)
    N = n_cl * n_rep
    cl = np.repeat([f"C{i}" for i in range(n_cl)], n_rep)
    tr = np.repeat([0.0]*(n_cl//2) + [1.0]*(n_cl - n_cl//2), n_rep)
    X = np.column_stack([np.ones(N), tr])
    c = np.array([0.0, 1.0])
    Y = rng.normal(20.0, 1.2, (G, N)) + 0.5 * tr[None, :]
    Y[rng.uniform(size=Y.shape) < 0.1] = np.nan
    return Y, X, c, cl

def make_base_bridge(seed=6, G=30, B=4, W=6):
    rng = np.random.default_rng(seed)
    N = B * W
    plex = np.repeat([f"P{b}" for b in range(B)], W)
    br = np.tile([1] + [0]*(W-1), B)
    arm = np.tile([0.0, 0.0, 0.0, 1.0, 1.0, 1.0][:W], B)
    X = np.column_stack([np.ones(N), arm])
    c = np.array([0.0, 1.0])
    Y = rng.normal(20.0, 1.2, (G, N))
    Y[rng.uniform(size=Y.shape) < 0.1] = np.nan
    return Y, X, c, plex, br

NASTY = ["00123", "0123", "123", "P 1 space", 'P"2"quote', "P'3'apos",
         "P4;semi;colon", "P5\\\\backslash", "β-Actin_α1", "蛋白_01"]

def check_invariance_arrays(a, b, label="arr"):
    aa = np.asarray(a, dtype=float)
    bb = np.asarray(b, dtype=float)
    iceman_assert(aa.shape == bb.shape, f"{label}: shape mismatch {aa.shape} vs {bb.shape}")
    iceman_assert(aa.size > 0, f"{label}: empty array")
    nan_a, nan_b = np.isnan(aa), np.isnan(bb)
    iceman_assert(np.array_equal(nan_a, nan_b), f"{label}: NaN mask mismatch ({int(np.sum(nan_a != nan_b))} diffs)")
    iceman_assert(np.array_equal(np.isposinf(aa), np.isposinf(bb)), f"{label}: +Inf mask mismatch")
    iceman_assert(np.array_equal(np.isneginf(aa), np.isneginf(bb)), f"{label}: -Inf mask mismatch")
    fin = np.isfinite(aa) & np.isfinite(bb)
    iceman_assert(np.any(fin), f"{label}: zero finite comparable entries")
    return float(np.max(np.abs(aa[fin] - bb[fin])))

def check_invariance_frames(df_s, df_u, id_col, cols, extra_id_cols=()):
    iceman_assert(len(df_s) == len(df_u) and len(df_s) > 0, f"row count mismatch: {len(df_s)} vs {len(df_u)}")
    ds = df_s.sort_values(id_col).reset_index(drop=True)
    du = df_u.sort_values(id_col).reset_index(drop=True)
    iceman_assert(ds[id_col].astype(str).tolist() == du[id_col].astype(str).tolist(), f"ID mismatch on {id_col}")
    for ec in extra_id_cols:
        iceman_assert(ec in ds.columns and ec in du.columns, f"missing id column {ec}")
        iceman_assert(ds[ec].astype(str).tolist() == du[ec].astype(str).tolist(), f"ID mismatch on {ec}")
    iceman_assert(len(cols) > 0, "empty comparison columns")
    diffs = {}
    for col in cols:
        iceman_assert(col in ds.columns and col in du.columns, f"missing column {col}")
        diffs[col] = check_invariance_arrays(ds[col].to_numpy(float), du[col].to_numpy(float), col)
    return max(diffs.values()), diffs

print("ICEMAN_PREAMBLE_OK", flush=True)
"""

R_PREAMBLE = """
suppressPackageStartupMessages(library(iceman))
set.seed(123)

make_base_de <- function(G=30L, k=3L, N=12L) {
  M <- G * k
  pids <- rep(sprintf("P%03d", seq_len(G) - 1L), each=k)
  grp <- c(rep(0, N %/% 2L), rep(1, N - N %/% 2L))
  Y <- matrix(rnorm(M * N, 20, 1.5), M, N) + rep(0.5 * grp, each=M)
  Y[runif(length(Y)) < 0.1] <- NaN
  list(Y=Y, pids=pids, grp=grp)
}

make_base_unified <- function(G=40L, n_pat=12L, n_vis=3L) {
  N <- n_pat * n_vis
  pat <- rep(sprintf("PT%02d", seq_len(n_pat) - 1L), each=n_vis)
  pl <- sprintf("PL%d", (seq_len(N) - 1L) %% 3L)
  tr <- rep(c(rep(0, n_pat %/% 2L), rep(1, n_pat - n_pat %/% 2L)), each=n_vis)
  X <- cbind(1, tr)
  Y <- matrix(rnorm(G * N, 3, 1), G, N) + rep(0.5 * tr, each=G)
  list(Y=Y, X=X, pat=pat, pl=pl)
}

make_base_surv <- function(G=30L, N=100L, n_events=60L) {
  Y <- matrix(rnorm(G * N, 20, 1), G, N)
  t <- rexp(N, 0.2) + 0.1
  st <- rep(0, N)
  if (n_events > 0L) st[seq_len(n_events)] <- 1
  X <- cbind(1, rnorm(N))
  list(Y=Y, t=t, st=st, X=X)
}

make_base_lmm <- function(n_cl=10L, n_rep=4L) {
  N <- n_cl * n_rep
  cl <- rep(seq_len(n_cl) - 1L, each=n_rep)
  tr <- rep(c(rep(0, n_cl %/% 2L), rep(1, n_cl - n_cl %/% 2L)), each=n_rep)
  tm <- rep(seq_len(n_rep) - 1, times=n_cl)
  X <- cbind(1, tr, tm)
  y <- 20 + 0.8 * tr - 0.2 * tm + rnorm(N, 0, 0.5)
  list(y=y, X=X, cl=cl)
}

make_base_glmm <- function(G=20L, n_cl=8L, n_rep=4L) {
  N <- n_cl * n_rep
  cl <- rep(paste0("C", seq_len(n_cl) - 1L), each=n_rep)
  tr <- rep(c(rep(0, n_cl %/% 2L), rep(1, n_cl - n_cl %/% 2L)), each=n_rep)
  X <- cbind(1, tr)
  c <- c(0, 1)
  Y <- matrix(rnorm(G * N, 20, 1.2), G, N) + rep(0.5 * tr, each=G)
  Y[runif(length(Y)) < 0.1] <- NaN
  list(Y=Y, X=X, c=c, cl=cl)
}

make_base_bridge <- function(G=30L, B=4L, W=6L) {
  N <- B * W
  plex <- rep(paste0("P", seq_len(B) - 1L), each=W)
  br <- rep(c(1L, rep(0L, W - 1L)), times=B)
  arm <- rep(c(0, 0, 0, 1, 1, 1)[seq_len(W)], times=B)
  X <- cbind(1, arm)
  c <- c(0, 1)
  Y <- matrix(rnorm(G * N, 20, 1.2), G, N)
  Y[runif(length(Y)) < 0.1] <- NaN
  list(Y=Y, X=X, c=c, plex=plex, br=br)
}

NASTY <- c("00123", "0123", "123", "P 1 space", 'P"2"quote', "P'3'apos",
           "P4;semi;colon", "P5\\\\backslash", "\u03b2-Actin_\u03b11", "\u86cb\u767d_01")

iceman_assert <- function(cond, msg = "assertion failed") {
  if (!isTRUE(cond)) {
    stop(structure(list(message = as.character(msg)[1], call = NULL),
                   class = c("iceman_assert_error", "error", "condition")))
  }
}

check_invariance_arrays <- function(a, b, label = "arr") {
  iceman_assert(identical(dim(a), dim(b)), sprintf("%s: dim mismatch", label))
  aa <- as.numeric(a); bb <- as.numeric(b)
  iceman_assert(length(aa) == length(bb) && length(aa) > 0L, sprintf("%s: length mismatch or empty", label))
  iceman_assert(identical(is.na(aa), is.na(bb)), sprintf("%s: NA/NaN mask mismatch", label))
  iceman_assert(identical(is.infinite(aa) & aa > 0, is.infinite(bb) & bb > 0), sprintf("%s: +Inf mask mismatch", label))
  iceman_assert(identical(is.infinite(aa) & aa < 0, is.infinite(bb) & bb < 0), sprintf("%s: -Inf mask mismatch", label))
  fin <- is.finite(aa) & is.finite(bb)
  iceman_assert(any(fin), sprintf("%s: zero finite comparable entries", label))
  max(abs(aa[fin] - bb[fin]))
}

check_invariance_dfs <- function(df_s, df_u, id_col, cols, extra_id_cols = character(0)) {
  iceman_assert(nrow(df_s) == nrow(df_u) && nrow(df_s) > 0L, "row count mismatch")
  ds <- df_s[order(df_s[[id_col]]), , drop = FALSE]
  du <- df_u[order(df_u[[id_col]]), , drop = FALSE]
  iceman_assert(identical(as.character(ds[[id_col]]), as.character(du[[id_col]])), "ID mismatch")
  for (ec in extra_id_cols) {
    iceman_assert(ec %in% names(ds) && ec %in% names(du), sprintf("missing id column %s", ec))
    iceman_assert(identical(as.character(ds[[ec]]), as.character(du[[ec]])), sprintf("ID mismatch on %s", ec))
  }
  iceman_assert(length(cols) > 0L, "empty comparison columns")
  mx <- 0
  for (col in cols) {
    iceman_assert(col %in% names(ds) && col %in% names(du), sprintf("missing column %s", col))
    mx <- max(mx, check_invariance_arrays(ds[[col]], du[[col]], col))
  }
  mx
}

cat("ICEMAN_PREAMBLE_OK\n")
"""

REPLACED_IDS = {
    "A1_unsorted_de_off",
    "A2_unsorted_de_multicov",
    "G1_nasty_ids_de",
    "G2_nasty_ids_glmm_prec",
    "G3_nasty_ids_ptm",
    "G4_nasty_ids_tmt",
}


def _build_core_cases():
    """Return list of (case_id, category, engine, expect, py_code, r_code).
    expect:
      - 'invariance': must succeed AND report max_abs_diff == 0 (<= 1e-11)
      - 'succeed_or_clean_err': degenerate/boundary input; must NOT crash/segfault/produce silent garbage
      - 'must_error': invalid input (Inf, rank-deficient, bad mask, negative time, etc.); should raise clean ValueError/stop
      - 'succeed': valid edge case (G=1, M==G, nasty IDs, etc.) that should succeed cleanly (or report exact error if unsupported)
    """
    cases = []

    def add(cid, cat, eng, expect, py_code, r_code):
        cases.append((cid, cat, eng, expect, textwrap.dedent(py_code), textwrap.dedent(r_code)))

    # =========================================================================
    # CATEGORY A: Interleaved / unsorted protein_ids invariance (CRITICAL!)
    # =========================================================================
    add(
        "A1_unsorted_de_off", "unsorted_protein_ids", "de", "invariance",
        """
        Y, pids, grp = make_base_de(seed=10, G=60, k=4, N=14)
        # Sorted baseline
        df_s, _ = iceman.de(Y, pids, grp=grp, csva="off")
        # Interleaved permutation
        rng = np.random.default_rng(999)
        perm = rng.permutation(len(pids))
        df_u, _ = iceman.de(Y[perm], pids[perm], grp=grp, csva="off")
        df_s = df_s.sort_values("protein_id").reset_index(drop=True)
        df_u = df_u.sort_values("protein_id").reset_index(drop=True)
        assert list(df_s["protein_id"]) == list(df_u["protein_id"])
        diffs = {}
        for col in ["delta", "se", "df_use", "t", "p_bh", "q_bh", "q_dcov"]:
            a, b = df_s[col].to_numpy(float), df_u[col].to_numpy(float)
            ok = np.isfinite(a) & np.isfinite(b)
            nan_m = int(np.sum(np.isnan(a) != np.isnan(b)))
            diffs[col] = {"max_abs": float(np.max(np.abs(a[ok] - b[ok]))) if ok.any() else 0.0, "nan_mism": nan_m}
        print("JSON_RESULT:" + json.dumps({"diffs": diffs, "max_abs": max(v["max_abs"] for v in diffs.values())}))
        """,
        """
        b <- make_base_de(G=60L, k=4L, N=14L)
        df_s <- iceman_de(b$Y, b$pids, grp=b$grp, csva="off")
        perm <- sample(length(b$pids))
        df_u <- iceman_de(b$Y[perm,,drop=FALSE], b$pids[perm], grp=b$grp, csva="off")
        df_s <- df_s[order(df_s$protein_id),]
        df_u <- df_u[order(df_u$protein_id),]
        stopifnot(identical(df_s$protein_id, df_u$protein_id))
        cols <- c("delta", "se", "df_use", "t", "p_bh", "q_bh", "q_dcov")
        mx <- 0
        for (col in cols) {
          a <- df_s[[col]]; c2 <- df_u[[col]]
          ok <- is.finite(a) & is.finite(c2)
          if (any(ok)) mx <- max(mx, max(abs(a[ok] - c2[ok])))
        }
        cat(sprintf("JSON_RESULT:{\\"max_abs\\": %.17g}\\n", mx))
        """
    )

    add(
        "A2_unsorted_de_multicov", "unsorted_protein_ids", "de", "invariance",
        """
        rng = np.random.default_rng(11)
        Y, pids, grp = make_base_de(seed=11, G=60, k=4, N=16)
        X = np.column_stack([np.ones(16), grp, rng.normal(0, 1, 16)])
        c = np.array([0.0, 1.0, 0.0])
        df_s, _ = iceman.de(Y, pids, design_matrix=X, contrast=c)
        perm = rng.permutation(len(pids))
        df_u, _ = iceman.de(Y[perm], pids[perm], design_matrix=X, contrast=c)
        df_s = df_s.sort_values("protein_id").reset_index(drop=True)
        df_u = df_u.sort_values("protein_id").reset_index(drop=True)
        mx = 0.0
        for col in ["delta", "se", "df_use", "t", "p_bh", "q_bh", "q_dcov"]:
            a, b = df_s[col].to_numpy(float), df_u[col].to_numpy(float)
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.any(): mx = max(mx, float(np.max(np.abs(a[ok] - b[ok]))))
        print("JSON_RESULT:" + json.dumps({"max_abs": mx}))
        """,
        """
        b <- make_base_de(G=60L, k=4L, N=16L)
        X <- cbind(1, b$grp, rnorm(16))
        c <- c(0, 1, 0)
        df_s <- iceman_de(b$Y, b$pids, design_matrix=X, contrast=c)
        perm <- sample(length(b$pids))
        df_u <- iceman_de(b$Y[perm,,drop=FALSE], b$pids[perm], design_matrix=X, contrast=c)
        df_s <- df_s[order(df_s$protein_id),]
        df_u <- df_u[order(df_u$protein_id),]
        mx <- 0
        for (col in c("delta", "se", "df_use", "t", "p_bh", "q_bh", "q_dcov")) {
          a <- df_s[[col]]; c2 <- df_u[[col]]
          ok <- is.finite(a) & is.finite(c2)
          if (any(ok)) mx <- max(mx, max(abs(a[ok] - c2[ok])))
        }
        cat(sprintf("JSON_RESULT:{\\"max_abs\\": %.17g}\\n", mx))
        """
    )

    add(
        "A3_unsorted_de_loadshock", "unsorted_protein_ids", "de", "invariance",
        """
        rng = np.random.default_rng(12)
        Y, pids, grp = make_base_de(seed=12, G=50, k=4, N=14)
        rt = rng.uniform(10, 80, len(pids))
        im = rng.uniform(0.7, 1.3, len(pids))
        ch = rng.choice([2.0, 3.0], len(pids))
        df_s, _ = iceman.de(Y, pids, grp=grp, load_shock_guard="auto", rt=rt, im=im, charge=ch)
        perm = rng.permutation(len(pids))
        df_u, _ = iceman.de(Y[perm], pids[perm], grp=grp, load_shock_guard="auto", rt=rt[perm], im=im[perm], charge=ch[perm])
        mx, _ = check_invariance_frames(df_s, df_u, "protein_id", ["delta", "se", "p_bh", "q_dcov"])
        print("JSON_RESULT:" + json.dumps({"max_abs": mx}))
        """,
        """
        b <- make_base_de(G=50L, k=4L, N=14L)
        rt <- runif(length(b$pids), 10, 80); im <- runif(length(b$pids), 0.7, 1.3); ch <- sample(c(2,3), length(b$pids), TRUE)
        df_s <- iceman_de(b$Y, b$pids, grp=b$grp, load_shock_guard="auto", rt=rt, im=im, charge=ch)
        perm <- sample(length(b$pids))
        df_u <- iceman_de(b$Y[perm,,drop=FALSE], b$pids[perm], grp=b$grp, load_shock_guard="auto", rt=rt[perm], im=im[perm], charge=ch[perm])
        mx <- check_invariance_dfs(df_s, df_u, "protein_id", c("delta","se","p_bh","q_dcov"))
        cat(sprintf("JSON_RESULT:{\\"max_abs\\": %.17g}\\n", mx))
        """
    )

    add(
        "A4_unsorted_glmm_precursor", "unsorted_protein_ids", "glmm_precursor", "invariance",
        """
        rng = np.random.default_rng(13)
        Y, X, c, cl = make_base_glmm(seed=13, G=20, n_cl=8, n_rep=4)
        # Expand to 3 precursors per protein
        Y_p = np.repeat(Y, 3, axis=0) + rng.normal(0, 0.3, (60, Y.shape[1]))
        pids = np.repeat([f"P{i:02d}" for i in range(20)], 3)
        r_s = iceman.glmm_precursor(Y_p, pids, X, c, cl).table
        perm = rng.permutation(len(pids))
        r_u = iceman.glmm_precursor(Y_p[perm], pids[perm], X, c, cl).table
        mx, _ = check_invariance_frames(r_s, r_u, "protein_id", ["beta", "se", "stat", "p_value", "q_value", "sigma2_u"])
        print("JSON_RESULT:" + json.dumps({"max_abs": mx}))
        """,
        """
        b <- make_base_glmm(G=20L, n_cl=8L, n_rep=4L)
        Y_p <- b$Y[rep(seq_len(20L), each=3L),] + matrix(rnorm(60 * ncol(b$Y), 0, 0.3), 60, ncol(b$Y))
        pids <- rep(sprintf("P%02d", seq_len(20L) - 1L), each=3L)
        r_s <- iceman_glmm_precursor(Y_p, pids, b$X, b$c, b$cl)$table
        perm <- sample(length(pids))
        r_u <- iceman_glmm_precursor(Y_p[perm,,drop=FALSE], pids[perm], b$X, b$c, b$cl)$table
        mx <- check_invariance_dfs(r_s, r_u, "protein_id", c("beta","se","stat","p_value","q_value","sigma2_u"))
        cat(sprintf("JSON_RESULT:{\\"max_abs\\": %.17g}\\n", mx))
        """
    )

    add(
        "A5_unsorted_omnibus_precursor", "unsorted_protein_ids", "omnibus", "invariance",
        """
        rng = np.random.default_rng(14)
        Y, pids, _ = make_base_de(seed=14, G=40, k=3, N=18)
        arm = np.repeat([0, 1, 2], 6)
        X = np.column_stack([np.ones(18), (arm == 1).astype(float), (arm == 2).astype(float)])
        L = np.array([[0., 1., 0.], [0., 0., 1.]])
        r_s = iceman.omnibus(Y, X, L, protein_ids=pids).to_frame()
        perm = rng.permutation(len(pids))
        r_u = iceman.omnibus(Y[perm], X, L, protein_ids=pids[perm]).to_frame()
        mx, _ = check_invariance_frames(r_s, r_u, "protein_id", ["F_stat", "df2", "p_value", "q_bh", "q_dcov"])
        print("JSON_RESULT:" + json.dumps({"max_abs": mx}))
        """,
        """
        b <- make_base_de(G=40L, k=3L, N=18L)
        arm <- rep(0:2, each=6L)
        X <- cbind(1, as.numeric(arm == 1L), as.numeric(arm == 2L))
        L <- rbind(c(0,1,0), c(0,0,1))
        r_s <- iceman_omnibus(b$Y, X, L, protein_ids=b$pids)
        perm <- sample(length(b$pids))
        r_u <- iceman_omnibus(b$Y[perm,,drop=FALSE], X, L, protein_ids=b$pids[perm])
        mx <- check_invariance_dfs(r_s, r_u, "protein_id", c("F_stat","df2","p_value","q_bh","q_dcov"))
        cat(sprintf("JSON_RESULT:{\\"max_abs\\": %.17g}\\n", mx))
        """
    )

    add(
        "A6_unsorted_ptm_joint_true", "unsorted_protein_ids", "ptm", "invariance",
        """
        rng = np.random.default_rng(15)
        Yg, gids, grp = make_base_de(seed=15, G=50, k=3, N=12)
        Ys, sids, _ = make_base_de(seed=16, G=40, k=2, N=12)
        sids = np.array([s.replace("P", "S") for s in sids])
        hp = np.array([f"P{int(s[1:]):03d}" for s in sids])
        df_s, _ = iceman.ptm(Ys, sids, grp=grp, Y_global=Yg, global_protein_ids=gids, host_protein_ids=hp, joint=True)
        ps = rng.permutation(len(sids))
        pg = rng.permutation(len(gids))
        df_u, _ = iceman.ptm(Ys[ps], sids[ps], grp=grp, Y_global=Yg[pg], global_protein_ids=gids[pg], host_protein_ids=hp[ps], joint=True)
        mx, _ = check_invariance_frames(df_s, df_u, "protein_id", ["delta", "se", "p_bh", "q_bh", "q_dcov"], extra_id_cols=("host_protein_id",))
        print("JSON_RESULT:" + json.dumps({"max_abs": mx}))
        """,
        """
        bg <- make_base_de(G=50L, k=3L, N=12L)
        bs <- make_base_de(G=40L, k=2L, N=12L)
        sids <- sub("^P", "S", bs$pids)
        hp <- sub("^S", "P", sids)
        df_s <- iceman_ptm(bs$Y, sids, grp=bg$grp, Y_global=bg$Y, global_protein_ids=bg$pids, host_protein_ids=hp, joint=TRUE)
        ps <- sample(length(sids)); pg <- sample(length(bg$pids))
        df_u <- iceman_ptm(bs$Y[ps,,drop=FALSE], sids[ps], grp=bg$grp, Y_global=bg$Y[pg,,drop=FALSE], global_protein_ids=bg$pids[pg], host_protein_ids=hp[ps], joint=TRUE)
        mx <- check_invariance_dfs(df_s, df_u, "protein_id", c("delta","se","p_bh","q_bh","q_dcov"), extra_id_cols=c("host_protein_id"))
        cat(sprintf("JSON_RESULT:{\\"max_abs\\": %.17g}\\n", mx))
        """
    )

    add(
        "A7_unsorted_ptm_joint_false", "unsorted_protein_ids", "ptm", "invariance",
        """
        rng = np.random.default_rng(17)
        Yg, gids, grp = make_base_de(seed=17, G=50, k=3, N=12)
        Ys, sids, _ = make_base_de(seed=18, G=40, k=2, N=12)
        sids = np.array([s.replace("P", "S") for s in sids])
        hp = np.array([f"P{int(s[1:]):03d}" for s in sids])
        df_s, _ = iceman.ptm(Ys, sids, grp=grp, Y_global=Yg, global_protein_ids=gids, host_protein_ids=hp, joint=False)
        ps = rng.permutation(len(sids))
        pg = rng.permutation(len(gids))
        df_u, _ = iceman.ptm(Ys[ps], sids[ps], grp=grp, Y_global=Yg[pg], global_protein_ids=gids[pg], host_protein_ids=hp[ps], joint=False)
        mx, _ = check_invariance_frames(df_s, df_u, "protein_id", ["delta", "se", "p_bh", "q_bh", "q_dcov"], extra_id_cols=("host_protein_id",))
        print("JSON_RESULT:" + json.dumps({"max_abs": mx}))
        """,
        """
        bg <- make_base_de(G=50L, k=3L, N=12L)
        bs <- make_base_de(G=40L, k=2L, N=12L)
        sids <- sub("^P", "S", bs$pids)
        hp <- sub("^S", "P", sids)
        df_s <- iceman_ptm(bs$Y, sids, grp=bg$grp, Y_global=bg$Y, global_protein_ids=bg$pids, host_protein_ids=hp, joint=FALSE)
        ps <- sample(length(sids)); pg <- sample(length(bg$pids))
        df_u <- iceman_ptm(bs$Y[ps,,drop=FALSE], sids[ps], grp=bg$grp, Y_global=bg$Y[pg,,drop=FALSE], global_protein_ids=bg$pids[pg], host_protein_ids=hp[ps], joint=FALSE)
        mx <- check_invariance_dfs(df_s, df_u, "protein_id", c("delta","se","p_bh","q_bh","q_dcov"), extra_id_cols=c("host_protein_id"))
        cat(sprintf("JSON_RESULT:{\\"max_abs\\": %.17g}\\n", mx))
        """
    )

    add(
        "A8_unsorted_tmt_rollup_de", "unsorted_protein_ids", "tmt", "invariance",
        """
        rng = np.random.default_rng(19)
        G, N = 40, 12
        plex = np.repeat(["PL0", "PL1"], 6)
        grp = np.tile([0., 0., 0., 1., 1., 1.], 2)
        pids = np.repeat([f"P{g:03d}" for g in range(G)], 6)
        fids = np.array([f"P{g:03d}_F{i//2}" for g in range(G) for i in range(6)])
        rep = 2.0 ** rng.normal(12.0, 1.0, (len(pids), N))
        io = rng.uniform(0.0, 0.5, len(pids))
        rt = rng.uniform(5.0, 60.0, len(pids))
        y1, p1, pr1 = iceman.rollup_tmt_psms(rep, pids, fids, io, plex_codes=plex, rt=rt)
        df1, _ = iceman.de(y1, p1, grp=grp, isolation_interference=pr1, plex_codes=plex)
        perm = rng.permutation(len(pids))
        y2, p2, pr2 = iceman.rollup_tmt_psms(rep[perm], pids[perm], fids[perm], io[perm], plex_codes=plex, rt=rt[perm])
        df2, _ = iceman.de(y2, p2, grp=grp, isolation_interference=pr2, plex_codes=plex)
        iceman_assert(list(map(str, p1)) == list(map(str, p2)), "TMT rollup protein_id order mismatch")
        mx_y = check_invariance_arrays(y1, y2, "rollup_Y")
        iceman_assert(sorted(pr1.keys()) == sorted(pr2.keys()), "TMT rollup profile keys mismatch")
        mx_pr = max(check_invariance_arrays(pr1[k], pr2[k], f"rollup_{k}") for k in ("iota", "background", "omega", "scale", "mode"))
        mx_d, _ = check_invariance_frames(df1, df2, "protein_id", ["delta", "se", "p_bh", "q_dcov"])
        print("JSON_RESULT:" + json.dumps({"max_abs": max(mx_y, mx_pr, mx_d), "roll_diff": mx_y, "de_diff": mx_d}))
        """,
        """
        G <- 40L; N <- 12L
        plex <- rep(c("PL0", "PL1"), each=6L)
        grp <- rep(c(0,0,0,1,1,1), times=2L)
        pids <- rep(sprintf("P%03d", 0:(G-1)), each=6L)
        fids <- unlist(lapply(0:(G-1), function(g) sprintf("P%03d_F%d", g, rep(0:2, each=2L))))
        rep_m <- matrix(2^rnorm(length(pids)*N, 12, 1), length(pids), N)
        io <- runif(length(pids), 0, 0.5)
        rt <- runif(length(pids), 5, 60)
        r1 <- iceman_rollup_tmt_psms(rep_m, pids, fids, io, plex_codes=plex, rt=rt)
        d1 <- iceman_de(r1$Y, r1$protein_id, grp=grp, isolation_interference=r1$isolation_interference, plex_codes=plex)
        perm <- sample(length(pids))
        r2 <- iceman_rollup_tmt_psms(rep_m[perm,,drop=FALSE], pids[perm], fids[perm], io[perm], plex_codes=plex, rt=rt[perm])
        d2 <- iceman_de(r2$Y, r2$protein_id, grp=grp, isolation_interference=r2$isolation_interference, plex_codes=plex)
        iceman_assert(identical(as.character(r1$protein_id), as.character(r2$protein_id)), "TMT rollup protein_id mismatch")
        mx_pr <- max(sapply(c("iota","background","omega","scale","mode"), function(k) check_invariance_arrays(r1$isolation_interference[[k]], r2$isolation_interference[[k]], paste0("rollup_", k))))
        mx <- max(check_invariance_arrays(r1$Y, r2$Y, "rollup_Y"),
                  mx_pr,
                  check_invariance_dfs(d1, d2, "protein_id", c("delta","se","p_bh","q_dcov")))
        cat(sprintf("JSON_RESULT:{\\"max_abs\\": %.17g}\\n", mx))
        """
    )

    # =========================================================================
    # CATEGORY B: Tiny matrices (G=1, G=2, G=5)
    # =========================================================================
    for G in (1, 2, 5):
        add(
            f"B_de_G{G}", "tiny_matrix", "de", "succeed_or_clean_err",
            f"Y, pids, grp = make_base_de(seed=20+{G}, G={G}, k=3, N=10); print('JSON_RESULT:' + json.dumps(check_df(iceman.de(Y, pids, grp=grp))))",
            f"b <- make_base_de(G={G}L, k=3L, N=10L); ans <- iceman_de(b$Y, b$pids, grp=b$grp); cat('JSON_RESULT:{{\"rows\":', nrow(ans), '}}\\n')"
        )
        add(
            f"B_csva_G{G}", "tiny_matrix", "csva", "succeed_or_clean_err",
            f"rng=np.random.default_rng(20+{G}); Y=rng.normal(20,1,({G},24)); X=np.column_stack([np.ones(24), np.repeat([0.,1.],12)]); print('JSON_RESULT:' + json.dumps(check_df(iceman.csva(Y, X, [0.,1.], k_max=2))))",
            f"Y<-matrix(rnorm({G}*24,20,1),{G}L,24L); X<-cbind(1,rep(0:1,each=12L)); ans<-iceman_csva(Y,X,c(0,1),k_max=2L); cat('JSON_RESULT:{{\"rows\":', nrow(ans$df), '}}\\n')"
        )
        add(
            f"B_unified_G{G}", "tiny_matrix", "fit_unified", "succeed_or_clean_err",
            f"Y,X,pat,pl = make_base_unified(seed=30+{G}, G={G}); res = iceman.fit_unified(Y,X,pat,pl,k_max=min(2,{G})); print('JSON_RESULT:' + json.dumps({{'G': len(res.beta)}}))",
            f"b<-make_base_unified(G={G}L); res<-iceman_fit_unified(b$Y,b$X,b$pat,b$pl,k_max=min(2L,{G}L)); cat('JSON_RESULT:{{\"G\":', length(res$beta), '}}\\n')"
        )
        add(
            f"B_surv_G{G}", "tiny_matrix", "survival", "succeed_or_clean_err",
            f"Y,t,st,X = make_base_surv(seed=40+{G}, G={G}); res = iceman.survival(Y,t,st,X); print('JSON_RESULT:' + json.dumps({{'G': len(res.beta)}}))",
            f"b<-make_base_surv(G={G}L); res<-iceman_survival(b$Y,b$t,b$st,b$X); cat('JSON_RESULT:{{\"G\":', length(res$beta), '}}\\n')"
        )
        add(
            f"B_glmm_G{G}", "tiny_matrix", "glmm", "succeed_or_clean_err",
            f"Y,X,c,cl = make_base_glmm(seed=50+{G}, G={G}); print('JSON_RESULT:' + json.dumps(check_df(iceman.glmm(Y,X,c,cl))))",
            f"b<-make_base_glmm(G={G}L); res<-iceman_glmm(b$Y,b$X,b$c,b$cl); cat('JSON_RESULT:{{\"rows\":', nrow(res$df), '}}\\n')"
        )
        add(
            f"B_glmm_prec_G{G}", "tiny_matrix", "glmm_precursor", "succeed_or_clean_err",
            f"Y,X,c,cl = make_base_glmm(seed=60+{G}, G={G}); Yp=np.repeat(Y,2,axis=0); p=np.repeat([f'P{{i}}' for i in range({G})],2); print('JSON_RESULT:' + json.dumps(check_df(iceman.glmm_precursor(Yp,p,X,c,cl))))",
            f"b<-make_base_glmm(G={G}L); Yp<-b$Y[rep(seq_len({G}L),each=2L),,drop=FALSE]; p<-rep(paste0('P',seq_len({G}L)),each=2L); res<-iceman_glmm_precursor(Yp,p,b$X,b$c,b$cl); cat('JSON_RESULT:{{\"rows\":', nrow(res$table), '}}\\n')"
        )
        add(
            f"B_omnibus_G{G}", "tiny_matrix", "omnibus", "succeed_or_clean_err",
            f"rng=np.random.default_rng(70+{G}); Y=rng.normal(20,1,({G},12)); X=np.column_stack([np.ones(12), np.repeat([0.,1.],6)]); print('JSON_RESULT:' + json.dumps(check_df(iceman.omnibus(Y,X,[[0.,1.]]))))",
            f"Y<-matrix(rnorm({G}*12,20,1),{G}L,12L); X<-cbind(1,rep(0:1,each=6L)); res<-iceman_omnibus(Y,X,matrix(c(0,1),1)); cat('JSON_RESULT:{{\"rows\":', nrow(res), '}}\\n')"
        )
        add(
            f"B_bridge_G{G}", "tiny_matrix", "bridge_tmt", "succeed_or_clean_err",
            f"Y,X,c,pl,br = make_base_bridge(seed=80+{G}, G={G}); print('JSON_RESULT:' + json.dumps(check_df(iceman.bridge_tmt(Y,X,c,pl,br))))",
            f"b<-make_base_bridge(G={G}L); res<-iceman_bridge_tmt(b$Y,b$X,b$c,b$plex,b$br); cat('JSON_RESULT:{{\"rows\":', nrow(res), '}}\\n')"
        )

    # =========================================================================
    # CATEGORY C: Single-peptide-per-protein (M == G)
    # =========================================================================
    add(
        "C1_M_eq_G_de", "single_peptide", "de", "succeed",
        "Y,pids,grp = make_base_de(seed=91, G=40, k=1, N=12); print('JSON_RESULT:' + json.dumps(check_df(iceman.de(Y,pids,grp=grp))))",
        "b <- make_base_de(G=40L, k=1L, N=12L); ans <- iceman_de(b$Y, b$pids, grp=b$grp); cat('JSON_RESULT:{\"rows\":', nrow(ans), '}\\n')"
    )
    add(
        "C2_M_eq_G_de_loadshock", "single_peptide", "de", "succeed",
        "Y,pids,grp = make_base_de(seed=92, G=40, k=1, N=12); print('JSON_RESULT:' + json.dumps(check_df(iceman.de(Y,pids,grp=grp,load_shock_guard='auto'))))",
        "b <- make_base_de(G=40L, k=1L, N=12L); ans <- iceman_de(b$Y, b$pids, grp=b$grp, load_shock_guard='auto'); cat('JSON_RESULT:{\"rows\":', nrow(ans), '}\\n')"
    )
    add(
        "C3_M_eq_G_glmm_prec", "single_peptide", "glmm_precursor", "succeed",
        "Y,X,c,cl = make_base_glmm(seed=93, G=30); p=[f'P{i}' for i in range(30)]; print('JSON_RESULT:' + json.dumps(check_df(iceman.glmm_precursor(Y,p,X,c,cl))))",
        "b <- make_base_glmm(G=30L); p <- paste0('P', 1:30); res <- iceman_glmm_precursor(b$Y,p,b$X,b$c,b$cl); cat('JSON_RESULT:{\"rows\":', nrow(res$table), '}\\n')"
    )
    add(
        "C4_M_eq_G_omnibus_prec", "single_peptide", "omnibus", "succeed",
        "Y,pids,grp = make_base_de(seed=94, G=40, k=1, N=12); X=np.column_stack([np.ones(12), grp]); print('JSON_RESULT:' + json.dumps(check_df(iceman.omnibus(Y,X,[[0.,1.]],protein_ids=pids))))",
        "b <- make_base_de(G=40L, k=1L, N=12L); X <- cbind(1, b$grp); res <- iceman_omnibus(b$Y,X,matrix(c(0,1),1),protein_ids=b$pids); cat('JSON_RESULT:{\"rows\":', nrow(res), '}\\n')"
    )
    add(
        "C5_M_eq_G_ptm_joint", "single_peptide", "ptm", "succeed",
        "Yg,gids,grp = make_base_de(seed=95, G=40, k=1, N=12); Ys,sids,_ = make_base_de(seed=96, G=40, k=1, N=12); print('JSON_RESULT:' + json.dumps(check_df(iceman.ptm(Ys,sids,grp=grp,Y_global=Yg,global_protein_ids=gids,host_protein_ids=gids,joint=True))))",
        "bg <- make_base_de(G=40L, k=1L, N=12L); bs <- make_base_de(G=40L, k=1L, N=12L); ans <- iceman_ptm(bs$Y,bs$pids,grp=bg$grp,Y_global=bg$Y,global_protein_ids=bg$pids,host_protein_ids=bg$pids,joint=TRUE); cat('JSON_RESULT:{\"rows\":', nrow(ans), '}\\n')"
    )
    add(
        "C6_M_eq_G_tmt", "single_peptide", "tmt", "succeed",
        """
        rng = np.random.default_rng(97)
        rep = 2.0 ** rng.normal(12, 1, (40, 8))
        p = [f"P{i:02d}" for i in range(40)]
        f = [f"F{i:02d}" for i in range(40)]
        y, pids, prof = iceman.rollup_tmt_psms(rep, p, f, rng.uniform(0, 0.4, 40))
        grp = np.array([0.,0.,0.,0.,1.,1.,1.,1.])
        print('JSON_RESULT:' + json.dumps(check_df(iceman.de(y, pids, grp=grp, isolation_interference=prof))))
        """,
        """
        rep <- matrix(2^rnorm(40*8, 12, 1), 40L, 8L)
        p <- sprintf("P%02d", 1:40); f <- sprintf("F%02d", 1:40)
        r <- iceman_rollup_tmt_psms(rep, p, f, runif(40, 0, 0.4))
        ans <- iceman_de(r$Y, r$protein_id, grp=c(0,0,0,0,1,1,1,1), isolation_interference=r$isolation_interference)
        cat('JSON_RESULT:{"rows":', nrow(ans), '}\\n')
        """
    )

    # =========================================================================
    # CATEGORY D: Extreme missingness (all-NaN col, all-NaN arm, 95% missing, 100% missing)
    # =========================================================================
    add(
        "D1_allnan_col_de", "missingness", "de", "succeed_or_clean_err",
        "Y,pids,grp = make_base_de(seed=101, G=30, k=3, N=12); Y[:, 0] = np.nan; print('JSON_RESULT:' + json.dumps(check_df(iceman.de(Y,pids,grp=grp))))",
        "b <- make_base_de(G=30L, k=3L, N=12L); b$Y[,1] <- NaN; ans <- iceman_de(b$Y,b$pids,grp=b$grp); cat('JSON_RESULT:{\"rows\":', nrow(ans), '}\\n')"
    )
    add(
        "D2_allnan_col_csva", "missingness", "csva", "succeed_or_clean_err",
        "rng=np.random.default_rng(102); Y=rng.normal(20,1,(40,26)); Y[:,0]=np.nan; X=np.column_stack([np.ones(26), np.repeat([0.,1.],13)]); print('JSON_RESULT:' + json.dumps(check_df(iceman.csva(Y,X,[0.,1.]))))",
        "Y<-matrix(rnorm(40*26,20,1),40L,26L); Y[,1]<-NaN; X<-cbind(1,rep(0:1,each=13L)); ans<-iceman_csva(Y,X,c(0,1)); cat('JSON_RESULT:{\"rows\":', nrow(ans$df), '}\\n')"
    )
    add(
        "D3_allnan_col_unified", "missingness", "fit_unified", "succeed_or_clean_err",
        "Y,X,pat,pl = make_base_unified(seed=103, G=40); Y[:,0]=np.nan; res=iceman.fit_unified(Y,X,pat,pl,limit=0.0,k_max=0); print('JSON_RESULT:' + json.dumps({'G': len(res.beta)}))",
        "b<-make_base_unified(G=40L); b$Y[,1]<-NaN; res<-iceman_fit_unified(b$Y,b$X,b$pat,b$pl,limit=0,k_max=0L); cat('JSON_RESULT:{\"G\":', length(res$beta), '}\\n')"
    )
    add(
        "D4_allnan_col_surv", "missingness", "survival", "succeed_or_clean_err",
        "Y,t,st,X = make_base_surv(seed=104, G=20); Y[:,0]=np.nan; res=iceman.survival(Y,t,st,X,beta0=-20.0,beta1=1.2); print('JSON_RESULT:' + json.dumps({'G': len(res.beta)}))",
        "b<-make_base_surv(G=20L); b$Y[,1]<-NaN; res<-iceman_survival(b$Y,b$t,b$st,b$X,beta0=-20,beta1=1.2); cat('JSON_RESULT:{\"G\":', length(res$beta), '}\\n')"
    )
    add(
        "D5_allnan_col_glmm", "missingness", "glmm", "succeed_or_clean_err",
        "Y,X,c,cl = make_base_glmm(seed=105, G=20); Y[:,0]=np.nan; print('JSON_RESULT:' + json.dumps(check_df(iceman.glmm(Y,X,c,cl))))",
        "b<-make_base_glmm(G=20L); b$Y[,1]<-NaN; res<-iceman_glmm(b$Y,b$X,b$c,b$cl); cat('JSON_RESULT:{\"rows\":', nrow(res$df), '}\\n')"
    )
    add(
        "D6_allnan_col_glmm_prec", "missingness", "glmm_precursor", "succeed_or_clean_err",
        "Y,X,c,cl = make_base_glmm(seed=106, G=20); Yp=np.repeat(Y,2,axis=0); Yp[:,0]=np.nan; p=np.repeat([f'P{i}' for i in range(20)],2); print('JSON_RESULT:' + json.dumps(check_df(iceman.glmm_precursor(Yp,p,X,c,cl))))",
        "b<-make_base_glmm(G=20L); Yp<-b$Y[rep(1:20,each=2),]; Yp[,1]<-NaN; p<-rep(paste0('P',1:20),each=2); res<-iceman_glmm_precursor(Yp,p,b$X,b$c,b$cl); cat('JSON_RESULT:{\"rows\":', nrow(res$table), '}\\n')"
    )
    add(
        "D7_allnan_col_omnibus", "missingness", "omnibus", "succeed_or_clean_err",
        "rng=np.random.default_rng(107); Y=rng.normal(20,1,(30,12)); Y[:,0]=np.nan; X=np.column_stack([np.ones(12), np.repeat([0.,1.],6)]); print('JSON_RESULT:' + json.dumps(check_df(iceman.omnibus(Y,X,[[0.,1.]]))))",
        "Y<-matrix(rnorm(30*12,20,1),30L,12L); Y[,1]<-NaN; X<-cbind(1,rep(0:1,each=6L)); res<-iceman_omnibus(Y,X,matrix(c(0,1),1)); cat('JSON_RESULT:{\"rows\":', nrow(res), '}\\n')"
    )
    add(
        "D8_allnan_col_bridge", "missingness", "bridge_tmt", "succeed_or_clean_err",
        "Y,X,c,pl,br = make_base_bridge(seed=108, G=30); Y[:,0]=np.nan; Y[:,1]=np.nan; print('JSON_RESULT:' + json.dumps(check_df(iceman.bridge_tmt(Y,X,c,pl,br))))",
        "b<-make_base_bridge(G=30L); b$Y[,1:2]<-NaN; res<-iceman_bridge_tmt(b$Y,b$X,b$c,b$plex,b$br); cat('JSON_RESULT:{\"rows\":', nrow(res), '}\\n')"
    )
    add(
        "D9_allnan_arm_some_de", "missingness", "de", "succeed",
        "Y,pids,grp = make_base_de(seed=109, G=40, k=3, N=12); Y[:30, grp==1] = np.nan; df,_ = iceman.de(Y,pids,grp=grp); print('JSON_RESULT:' + json.dumps({'rows': len(df), 'n_finite_p': int(np.isfinite(df['p_bh']).sum())}))",
        "b <- make_base_de(G=40L, k=3L, N=12L); b$Y[1:30, b$grp==1] <- NaN; ans <- iceman_de(b$Y,b$pids,grp=b$grp); cat('JSON_RESULT:{\"rows\":', nrow(ans), '}\\n')"
    )
    add(
        "D10_allnan_arm_all_de", "missingness", "de", "must_error",
        "Y,pids,grp = make_base_de(seed=110, G=30, k=3, N=12); Y[:, grp==1] = np.nan; df,_ = iceman.de(Y,pids,grp=grp); print('JSON_RESULT:' + json.dumps({'rows': len(df), 'n_obs_B_sum': int(df['n_obs_B'].sum())}))",
        "b <- make_base_de(G=30L, k=3L, N=12L); b$Y[, b$grp==1] <- NaN; ans <- iceman_de(b$Y,b$pids,grp=b$grp); cat('JSON_RESULT:{\"rows\":', nrow(ans), '}\\n')"
    )
    add(
        "D11_95pct_missing_de", "missingness", "de", "succeed_or_clean_err",
        "rng=np.random.default_rng(111); Y,pids,grp = make_base_de(seed=111, G=50, k=3, N=12); Y[rng.uniform(size=Y.shape)<0.95]=np.nan; print('JSON_RESULT:' + json.dumps(check_df(iceman.de(Y,pids,grp=grp))))",
        "b <- make_base_de(G=50L, k=3L, N=12L); b$Y[runif(length(b$Y))<0.95] <- NaN; ans <- iceman_de(b$Y,b$pids,grp=b$grp); cat('JSON_RESULT:{\"rows\":', nrow(ans), '}\\n')"
    )
    add(
        "D12_95pct_missing_csva", "missingness", "csva", "succeed_or_clean_err",
        "rng=np.random.default_rng(112); Y=rng.normal(20,1,(60,26)); Y[rng.uniform(size=Y.shape)<0.95]=np.nan; X=np.column_stack([np.ones(26), np.repeat([0.,1.],13)]); print('JSON_RESULT:' + json.dumps(check_df(iceman.csva(Y,X,[0.,1.]))))",
        "Y<-matrix(rnorm(60*26,20,1),60L,26L); Y[runif(length(Y))<0.95]<-NaN; X<-cbind(1,rep(0:1,each=13L)); ans<-iceman_csva(Y,X,c(0,1)); cat('JSON_RESULT:{\"rows\":', nrow(ans$df), '}\\n')"
    )
    add(
        "D13_95pct_missing_glmm", "missingness", "glmm", "succeed_or_clean_err",
        "rng=np.random.default_rng(113); Y,X,c,cl = make_base_glmm(seed=113, G=30); Y[rng.uniform(size=Y.shape)<0.95]=np.nan; print('JSON_RESULT:' + json.dumps(check_df(iceman.glmm(Y,X,c,cl))))",
        "b<-make_base_glmm(G=30L); b$Y[runif(length(b$Y))<0.95]<-NaN; ans<-iceman_glmm(b$Y,b$X,b$c,b$cl); cat('JSON_RESULT:{\"rows\":', nrow(ans$df), '}\\n')"
    )
    add(
        "D14_allnan_matrix_de", "missingness", "de", "must_error",
        "Y,pids,grp = make_base_de(seed=114, G=10, k=2, N=8); Y[:] = np.nan; iceman.de(Y,pids,grp=grp)",
        "b <- make_base_de(G=10L, k=2L, N=8L); b$Y[] <- NaN; iceman_de(b$Y,b$pids,grp=b$grp)"
    )
    add(
        "D15_allnan_matrix_csva", "missingness", "csva", "succeed_or_clean_err",
        "Y = np.full((10, 24), np.nan); X = np.column_stack([np.ones(24), np.repeat([0.,1.],12)]); print('JSON_RESULT:' + json.dumps(check_df(iceman.csva(Y,X,[0.,1.]))))",
        "Y <- matrix(NaN, 10L, 24L); X <- cbind(1, rep(0:1, each=12L)); ans <- iceman_csva(Y,X,c(0,1)); cat('JSON_RESULT:{\"rows\":', nrow(ans$df), '}\\n')"
    )

    # =========================================================================
    # CATEGORY E: Bad numeric values (Inf, -Inf, negative, 1e10, constant rows)
    # =========================================================================
    for eng, py_s, r_s in [
        ("de", "Y,p,g=make_base_de(); Y[0,0]=np.inf; iceman.de(Y,p,grp=g)", "b<-make_base_de(); b$Y[1,1]<-Inf; iceman_de(b$Y,b$pids,grp=b$grp)"),
        ("de_ninf", "Y,p,g=make_base_de(); Y[0,0]=-np.inf; iceman.de(Y,p,grp=g)", "b<-make_base_de(); b$Y[1,1]<--Inf; iceman_de(b$Y,b$pids,grp=b$grp)"),
        ("csva", "rng=np.random.default_rng(1); Y=rng.normal(20,1,(30,24)); Y[0,0]=np.inf; X=np.column_stack([np.ones(24),np.repeat([0.,1.],12)]); iceman.csva(Y,X,[0.,1.])",
                 "Y<-matrix(rnorm(30*24,20,1),30L,24L); Y[1,1]<-Inf; X<-cbind(1,rep(0:1,each=12L)); iceman_csva(Y,X,c(0,1))"),
        ("fit_unified", "Y,X,pat,pl=make_base_unified(); Y[0,0]=np.inf; iceman.fit_unified(Y,X,pat,pl,k_max=0)",
                        "b<-make_base_unified(); b$Y[1,1]<-Inf; iceman_fit_unified(b$Y,b$X,b$pat,b$pl,k_max=0L)"),
        ("survival", "Y,t,st,X=make_base_surv(); Y[0,0]=np.inf; iceman.survival(Y,t,st,X)",
                     "b<-make_base_surv(); b$Y[1,1]<-Inf; iceman_survival(b$Y,b$t,b$st,b$X)"),
        ("lmm", "y,X,cl=make_base_lmm(); y[0]=np.inf; iceman.lmm(y,X,cl)",
                "b<-make_base_lmm(); b$y[1]<-Inf; iceman_lmm(b$y,b$X,b$cl)"),
        ("glmm", "Y,X,c,cl=make_base_glmm(); Y[0,0]=np.inf; iceman.glmm(Y,X,c,cl)",
                 "b<-make_base_glmm(); b$Y[1,1]<-Inf; iceman_glmm(b$Y,b$X,b$c,b$cl)"),
        ("glmm_precursor", "Y,X,c,cl=make_base_glmm(); Y[0,0]=np.inf; iceman.glmm_precursor(Y,[f'P{i}' for i in range(len(Y))],X,c,cl)",
                           "b<-make_base_glmm(); b$Y[1,1]<-Inf; iceman_glmm_precursor(b$Y,paste0('P',1:nrow(b$Y)),b$X,b$c,b$cl)"),
        ("omnibus", "rng=np.random.default_rng(1); Y=rng.normal(20,1,(20,12)); Y[0,0]=np.inf; X=np.column_stack([np.ones(12),np.repeat([0.,1.],6)]); iceman.omnibus(Y,X,[[0.,1.]])",
                    "Y<-matrix(rnorm(20*12,20,1),20L,12L); Y[1,1]<-Inf; X<-cbind(1,rep(0:1,each=6L)); iceman_omnibus(Y,X,matrix(c(0,1),1))"),
        ("ptm", "Yg,g,grp=make_base_de(); Ys,s,_=make_base_de(seed=9); Ys[0,0]=np.inf; iceman.ptm(Ys,s,grp=grp,Y_global=Yg,global_protein_ids=g,host_protein_ids=g,joint=True)",
                "bg<-make_base_de(); bs<-make_base_de(); bs$Y[1,1]<-Inf; iceman_ptm(bs$Y,bs$pids,grp=bg$grp,Y_global=bg$Y,global_protein_ids=bg$pids,host_protein_ids=bg$pids,joint=TRUE)"),
        ("tmt", "rep=np.full((20,8),100.0); rep[0,0]=np.inf; iceman.rollup_tmt_psms(rep,[f'P{i}' for i in range(20)],[f'F{i}' for i in range(20)])",
                "rep<-matrix(100,20L,8L); rep[1,1]<-Inf; iceman_rollup_tmt_psms(rep,paste0('P',1:20),paste0('F',1:20))"),
        ("bridge_tmt", "Y,X,c,pl,br=make_base_bridge(); Y[0,0]=np.inf; iceman.bridge_tmt(Y,X,c,pl,br)",
                       "b<-make_base_bridge(); b$Y[1,1]<-Inf; iceman_bridge_tmt(b$Y,b$X,b$c,b$plex,b$br)"),
    ]:
        add(f"E_inf_{eng}", "bad_numerics", eng.split("_")[0], "must_error", py_s, r_s)

    # Negative intensities, 1e10 intensities, constant zero-variance rows
    add(
        "E_neg_de", "bad_numerics", "de", "succeed_or_clean_err",
        "Y,p,g=make_base_de(); Y = Y - 25.0; print('JSON_RESULT:' + json.dumps(check_df(iceman.de(Y,p,grp=g))))",
        "b<-make_base_de(); b$Y <- b$Y - 25; ans <- iceman_de(b$Y,b$pids,grp=b$grp); cat('JSON_RESULT:{\"rows\":', nrow(ans), '}\\n')"
    )
    add(
        "E_neg_tmt", "bad_numerics", "tmt", "must_error",
        "rep=np.full((20,8),100.0); rep[0,0]=-5.0; iceman.rollup_tmt_psms(rep,[f'P{i}' for i in range(20)],[f'F{i}' for i in range(20)])",
        "rep<-matrix(100,20L,8L); rep[1,1]<--5; iceman_rollup_tmt_psms(rep,paste0('P',1:20),paste0('F',1:20))"
    )
    add(
        "E_1e10_de", "bad_numerics", "de", "must_error",
        "Y,p,g=make_base_de(); Y = 1e10 * (1.0 + 0.01 * (Y - 20.0)); print('JSON_RESULT:' + json.dumps(check_df(iceman.de(Y,p,grp=g))))",
        "b<-make_base_de(); b$Y <- 1e10 * (1 + 0.01*(b$Y - 20)); ans <- iceman_de(b$Y,b$pids,grp=b$grp); cat('JSON_RESULT:{\"rows\":', nrow(ans), '}\\n')"
    )
    add(
        "E_1e10_isopure_de", "bad_numerics", "tmt", "must_error",
        "Y,p,g=make_base_de(); Y = 1e10 * (1.0 + 0.01 * (Y - 20.0)); iceman.de(Y,p,grp=g,isolation_interference=np.full(len(p), 0.2))",
        "b<-make_base_de(); b$Y <- 1e10 * (1 + 0.01*(b$Y - 20)); iceman_de(b$Y,b$pids,grp=b$grp,isolation_interference=rep(0.2, length(b$pids)))"
    )
    add(
        "E_1e10_csva", "bad_numerics", "csva", "succeed_or_clean_err",
        "rng=np.random.default_rng(1); Y=1e10 + rng.normal(0, 1e8, (40,24)); X=np.column_stack([np.ones(24),np.repeat([0.,1.],12)]); print('JSON_RESULT:' + json.dumps(check_df(iceman.csva(Y,X,[0.,1.]))))",
        "Y<-matrix(1e10 + rnorm(40*24, 0, 1e8),40L,24L); X<-cbind(1,rep(0:1,each=12L)); ans<-iceman_csva(Y,X,c(0,1)); cat('JSON_RESULT:{\"rows\":', nrow(ans$df), '}\\n')"
    )
    add(
        "E_1e10_surv", "bad_numerics", "survival", "succeed_or_clean_err",
        "Y,t,st,X=make_base_surv(); Y = 1e10 + (Y - 20.0)*1e8; res=iceman.survival(Y,t,st,X); print('JSON_RESULT:' + json.dumps({'G': len(res.beta), 'n_fin': int(np.isfinite(res.p).sum())}))",
        "b<-make_base_surv(); b$Y <- 1e10 + (b$Y - 20)*1e8; res<-iceman_survival(b$Y,b$t,b$st,b$X); cat('JSON_RESULT:{\"G\":', length(res$beta), '}\\n')"
    )
    add(
        "E_const_some_de", "bad_numerics", "de", "succeed",
        "Y,p,g=make_base_de(G=30,k=3,N=12); Y[:15,:]=20.0; df,_=iceman.de(Y,p,grp=g); print('JSON_RESULT:' + json.dumps({'rows': len(df), 'const_p_min': float(np.nanmin(df['p_bh'].iloc[:5]))}))",
        "b<-make_base_de(G=30L,k=3L,N=12L); b$Y[1:15,]<-20; ans<-iceman_de(b$Y,b$pids,grp=b$grp); cat('JSON_RESULT:{\"rows\":', nrow(ans), '}\\n')"
    )
    add(
        "E_const_all_de", "bad_numerics", "de", "succeed_or_clean_err",
        "Y,p,g=make_base_de(G=20,k=3,N=12); Y[:]=20.0; df,_=iceman.de(Y,p,grp=g); q=df['q_bh'].to_numpy(float); iceman_assert(len(df)==20 and np.all(np.isfinite(q)) and np.all((q >= 0.0) & (q <= 1.0)), 'constant matrix produced invalid q_bh'); any_sig=bool((q < 0.05).any()); iceman_assert(not any_sig, 'constant matrix yielded significant hit'); print('JSON_RESULT:' + json.dumps({'rows': len(df), 'any_sig': any_sig}))",
        "b<-make_base_de(G=20L,k=3L,N=12L); b$Y[]<-20; ans<-iceman_de(b$Y,b$pids,grp=b$grp); iceman_assert(nrow(ans)==20L && all(is.finite(ans$q_bh)) && all(ans$q_bh >= 0 & ans$q_bh <= 1) && !any(ans$q_bh < 0.05), 'constant matrix yielded invalid or significant hit'); cat('JSON_RESULT:{\"rows\":', nrow(ans), ',\"any_sig\":false}\\n')"
    )
    add(
        "E_const_all_csva", "bad_numerics", "csva", "succeed_or_clean_err",
        "Y=np.full((30,24), 20.0); X=np.column_stack([np.ones(24),np.repeat([0.,1.],12)]); print('JSON_RESULT:' + json.dumps(check_df(iceman.csva(Y,X,[0.,1.]))))",
        "Y<-matrix(20,30L,24L); X<-cbind(1,rep(0:1,each=12L)); ans<-iceman_csva(Y,X,c(0,1)); cat('JSON_RESULT:{\"rows\":', nrow(ans$df), '}\\n')"
    )
    add(
        "E_const_all_glmm", "bad_numerics", "glmm", "succeed_or_clean_err",
        "Y,X,c,cl=make_base_glmm(G=20); Y[:]=20.0; print('JSON_RESULT:' + json.dumps(check_df(iceman.glmm(Y,X,c,cl))))",
        "b<-make_base_glmm(G=20L); b$Y[]<-20; ans<-iceman_glmm(b$Y,b$X,b$c,b$cl); cat('JSON_RESULT:{\"rows\":', nrow(ans$df), '}\\n')"
    )
    add(
        "E_const_all_omnibus", "bad_numerics", "omnibus", "succeed_or_clean_err",
        "Y=np.full((20,12), 20.0); X=np.column_stack([np.ones(12),np.repeat([0.,1.],6)]); print('JSON_RESULT:' + json.dumps(check_df(iceman.omnibus(Y,X,[[0.,1.]]))))",
        "Y<-matrix(20,20L,12L); X<-cbind(1,rep(0:1,each=6L)); ans<-iceman_omnibus(Y,X,matrix(c(0,1),1)); cat('JSON_RESULT:{\"rows\":', nrow(ans), '}\\n')"
    )
    add(
        "E_const_all_surv", "bad_numerics", "survival", "succeed_or_clean_err",
        "Y,t,st,X=make_base_surv(G=20); Y[:]=20.0; res=iceman.survival(Y,t,st,X); print('JSON_RESULT:' + json.dumps({'statuses': sorted(set(int(s) for s in res.status)), 'min_p': float(np.nanmin(res.p))}))",
        "b<-make_base_surv(G=20L); b$Y[]<-20; res<-iceman_survival(b$Y,b$t,b$st,b$X); cat('JSON_RESULT:{\"min_p\":', min(res$p, na.rm=TRUE), '}\\n')"
    )
    add(
        "E_const_all_unified", "bad_numerics", "fit_unified", "succeed_or_clean_err",
        "Y,X,pat,pl=make_base_unified(G=30); Y[:]=5.0; res=iceman.fit_unified(Y,X,pat,pl,k_max=0); print('JSON_RESULT:' + json.dumps({'statuses': sorted(set(int(s) for s in res.status))}))",
        "b<-make_base_unified(G=30L); b$Y[]<-5; res<-iceman_fit_unified(b$Y,b$X,b$pat,b$pl,k_max=0L); cat('JSON_RESULT:{\"G\":', length(res$beta), '}\\n')"
    )

    # =========================================================================
    # CATEGORY F: Tiny unbalanced designs (2v2, 1v3, 1v1) & collinear/rank-deficient X
    # =========================================================================
    add(
        "F1_2v2_de", "tiny_design", "de", "succeed",
        "Y,p,_=make_base_de(G=30,k=3,N=4); g=np.array([0.,0.,1.,1.]); print('JSON_RESULT:' + json.dumps(check_df(iceman.de(Y,p,grp=g))))",
        "b<-make_base_de(G=30L,k=3L,N=4L); ans<-iceman_de(b$Y,b$pids,grp=c(0,0,1,1)); cat('JSON_RESULT:{\"rows\":', nrow(ans), '}\\n')"
    )
    add(
        "F2_1v3_de", "tiny_design", "de", "succeed_or_clean_err",
        "Y,p,_=make_base_de(G=30,k=3,N=4); g=np.array([0.,1.,1.,1.]); print('JSON_RESULT:' + json.dumps(check_df(iceman.de(Y,p,grp=g))))",
        "b<-make_base_de(G=30L,k=3L,N=4L); ans<-iceman_de(b$Y,b$pids,grp=c(0,1,1,1)); cat('JSON_RESULT:{\"rows\":', nrow(ans), '}\\n')"
    )
    add(
        "F3_1v1_de", "tiny_design", "de", "must_error",
        "Y,p,_=make_base_de(G=20,k=2,N=2); g=np.array([0.,1.]); iceman.de(Y,p,grp=g)",
        "b<-make_base_de(G=20L,k=2L,N=2L); iceman_de(b$Y,b$pids,grp=c(0,1))"
    )
    for eng, py_s, r_s in [
        ("de", "Y,p,g=make_base_de(N=12); X=np.column_stack([np.ones(12), g, 1.0+2.0*g]); iceman.de(Y,p,design_matrix=X,contrast=[0.,1.,0.])",
               "b<-make_base_de(N=12L); X<-cbind(1, b$grp, 1+2*b$grp); iceman_de(b$Y,b$pids,design_matrix=X,contrast=c(0,1,0))"),
        ("csva", "rng=np.random.default_rng(1); Y=rng.normal(20,1,(30,24)); g=np.repeat([0.,1.],12); X=np.column_stack([np.ones(24), g, 1.0+g]); iceman.csva(Y,X,[0.,1.,0.])",
                 "Y<-matrix(rnorm(30*24,20,1),30L,24L); g<-rep(0:1,each=12L); X<-cbind(1,g,1+g); iceman_csva(Y,X,c(0,1,0))"),
        ("fit_unified", "Y,X,pat,pl=make_base_unified(); X2=np.column_stack([X, X[:,0]+X[:,1]]); iceman.fit_unified(Y,X2,pat,pl,contrast=[0.,1.,0.],k_max=0)",
                        "b<-make_base_unified(); X2<-cbind(b$X, b$X[,1]+b$X[,2]); iceman_fit_unified(b$Y,X2,b$pat,b$pl,contrast=c(0,1,0),k_max=0L)"),
        ("survival", "Y,t,st,X=make_base_surv(); X2=np.column_stack([X, 2*X[:,1]]); iceman.survival(Y,t,st,X2)",
                     "b<-make_base_surv(); X2<-cbind(b$X, 2*b$X[,2]); iceman_survival(b$Y,b$t,b$st,X2)"),
        ("lmm", "y,X,cl=make_base_lmm(); X[:,2]=X[:,1]; iceman.lmm(y,X,cl)",
                "b<-make_base_lmm(); b$X[,3]<-b$X[,2]; iceman_lmm(b$y,b$X,b$cl)"),
        ("glmm", "Y,X,c,cl=make_base_glmm(); X2=np.column_stack([X, X[:,0]-X[:,1]]); iceman.glmm(Y,X2,[0.,1.,0.],cl)",
                 "b<-make_base_glmm(); X2<-cbind(b$X, b$X[,1]-b$X[,2]); iceman_glmm(b$Y,X2,c(0,1,0),b$cl)"),
        ("glmm_precursor", "Y,X,c,cl=make_base_glmm(); X2=np.column_stack([X, X[:,0]+X[:,1]]); iceman.glmm_precursor(Y,[f'P{i}' for i in range(len(Y))],X2,[0.,1.,0.],cl)",
                           "b<-make_base_glmm(); X2<-cbind(b$X, b$X[,1]+b$X[,2]); iceman_glmm_precursor(b$Y,paste0('P',1:nrow(b$Y)),X2,c(0,1,0),b$cl)"),
        ("omnibus", "rng=np.random.default_rng(1); Y=rng.normal(20,1,(30,12)); g=np.repeat([0.,1.],6); X=np.column_stack([np.ones(12),g,2*g]); iceman.omnibus(Y,X,[[0.,1.,0.]])",
                    "Y<-matrix(rnorm(30*12,20,1),30L,12L); g<-rep(0:1,each=6L); X<-cbind(1,g,2*g); iceman_omnibus(Y,X,matrix(c(0,1,0),1))"),
    ]:
        add(f"F_collinear_{eng}", "rank_deficient", eng, "must_error", py_s, r_s)

    # =========================================================================
    # CATEGORY G: Nasty protein IDs (spaces, quotes, semicolons, backslashes, Unicode, leading zeros)
    # =========================================================================
    nasty_py = """
    nasty_base = ["00123", "0123", "123", "P 1 space", 'P"2"quote', "P'3'apos",
                  "P4;semi;colon", "P5\\\\backslash", "β-Actin_α1", "蛋白_01"]
    """
    nasty_r = """
    nasty_base <- c("00123", "0123", "123", "P 1 space", 'P"2"quote', "P'3'apos",
                    "P4;semi;colon", "P5\\\\backslash", "\u03b2-Actin_\u03b11", "\u86cb\u767d_01")
    """
    add(
        "G1_nasty_ids_de", "nasty_ids", "de", "succeed",
        nasty_py + """
        Y, _, grp = make_base_de(seed=120, G=10, k=3, N=12)
        pids = np.repeat(nasty_base, 3)
        df, _ = iceman.de(Y, pids, grp=grp)
        got = sorted(df["protein_id"].astype(str).tolist())
        exp = sorted(nasty_base)
        assert got == exp, f"ID mismatch: {got} vs {exp}"
        print("JSON_RESULT:" + json.dumps({"n_unique": len(got), "exact_match": True}))
        """,
        nasty_r + """
        b <- make_base_de(G=10L, k=3L, N=12L)
        pids <- rep(nasty_base, each=3L)
        ans <- iceman_de(b$Y, pids, grp=b$grp)
        stopifnot(identical(sort(ans$protein_id), sort(nasty_base)))
        cat('JSON_RESULT:{"n_unique":', nrow(ans), ',"exact_match":true}\\n')
        """
    )
    add(
        "G2_nasty_ids_glmm_prec", "nasty_ids", "glmm_precursor", "succeed",
        nasty_py + """
        Y, X, c, cl = make_base_glmm(seed=121, G=10)
        Yp = np.repeat(Y, 2, axis=0)
        pids = np.repeat(nasty_base, 2)
        res = iceman.glmm_precursor(Yp, pids, X, c, cl).table
        assert sorted(res["protein_id"].astype(str).tolist()) == sorted(nasty_base)
        print("JSON_RESULT:" + json.dumps({"n_unique": len(res), "exact_match": True}))
        """,
        nasty_r + """
        b <- make_base_glmm(G=10L)
        Yp <- b$Y[rep(1:10, each=2L),]
        pids <- rep(nasty_base, each=2L)
        res <- iceman_glmm_precursor(Yp, pids, b$X, b$c, b$cl)$table
        stopifnot(identical(sort(res$protein_id), sort(nasty_base)))
        cat('JSON_RESULT:{"n_unique":', nrow(res), ',"exact_match":true}\\n')
        """
    )
    add(
        "G3_nasty_ids_ptm", "nasty_ids", "ptm", "succeed",
        nasty_py + """
        Yg, _, grp = make_base_de(seed=122, G=10, k=3, N=12)
        Ys, _, _ = make_base_de(seed=123, G=10, k=2, N=12)
        gids = np.repeat(nasty_base, 3)
        sids = np.repeat([s + "_S10" for s in nasty_base], 2)
        hp = np.repeat(nasty_base, 2)
        df, _ = iceman.ptm(Ys, sids, grp=grp, Y_global=Yg, global_protein_ids=gids, host_protein_ids=hp, joint=True)
        assert sorted(df["host_protein_id"].astype(str).tolist()) == sorted(nasty_base)
        print("JSON_RESULT:" + json.dumps({"n_unique": len(df), "exact_match": True}))
        """,
        nasty_r + """
        bg <- make_base_de(G=10L, k=3L, N=12L)
        bs <- make_base_de(G=10L, k=2L, N=12L)
        gids <- rep(nasty_base, each=3L)
        sids <- rep(paste0(nasty_base, "_S10"), each=2L)
        hp <- rep(nasty_base, each=2L)
        ans <- iceman_ptm(bs$Y, sids, grp=bg$grp, Y_global=bg$Y, global_protein_ids=gids, host_protein_ids=hp, joint=TRUE)
        stopifnot(identical(sort(ans$host_protein_id), sort(nasty_base)))
        cat('JSON_RESULT:{"n_unique":', nrow(ans), ',"exact_match":true}\\n')
        """
    )
    add(
        "G4_nasty_ids_tmt", "nasty_ids", "tmt", "succeed",
        nasty_py + """
        rng = np.random.default_rng(124)
        rep = 2.0 ** rng.normal(12, 1, (30, 8))
        pids = np.repeat(nasty_base, 3)
        fids = [f"{p}_f{i%3}" for i, p in enumerate(pids)]
        y, po, prof = iceman.rollup_tmt_psms(rep, pids, fids, rng.uniform(0, 0.4, 30))
        df, _ = iceman.de(y, po, grp=[0,0,0,0,1,1,1,1], isolation_interference=prof)
        assert sorted(df["protein_id"].astype(str).tolist()) == sorted(nasty_base)
        print("JSON_RESULT:" + json.dumps({"n_unique": len(df), "exact_match": True}))
        """,
        nasty_r + """
        rep <- matrix(2^rnorm(30*8, 12, 1), 30L, 8L)
        pids <- rep(nasty_base, each=3L)
        fids <- paste0(pids, "_f", rep(0:2, times=10L))
        r <- iceman_rollup_tmt_psms(rep, pids, fids, runif(30, 0, 0.4))
        ans <- iceman_de(r$Y, r$protein_id, grp=c(0,0,0,0,1,1,1,1), isolation_interference=r$isolation_interference)
        stopifnot(identical(sort(ans$protein_id), sort(nasty_base)))
        cat('JSON_RESULT:{"n_unique":', nrow(ans), ',"exact_match":true}\\n')
        """
    )

    # =========================================================================
    # CATEGORY H: Survival edge cases
    # =========================================================================
    add("H1_surv_0_events", "survival_edge", "survival", "must_error",
        "Y,t,st,X=make_base_surv(n_events=0); iceman.survival(Y,t,st,X)",
        "b<-make_base_surv(n_events=0L); iceman_survival(b$Y,b$t,b$st,b$X)")
    add("H2_surv_10_events", "survival_edge", "survival", "must_error",
        "Y,t,st,X=make_base_surv(n_events=10); iceman.survival(Y,t,st,X)",
        "b<-make_base_surv(n_events=10L); iceman_survival(b$Y,b$t,b$st,b$X)")
    add("H3_surv_39_events", "survival_edge", "survival", "must_error",
        "Y,t,st,X=make_base_surv(n_events=39); iceman.survival(Y,t,st,X)",
        "b<-make_base_surv(n_events=39L); iceman_survival(b$Y,b$t,b$st,b$X)")
    add("H4_surv_tied_times", "survival_edge", "survival", "succeed_or_clean_err",
        "Y,t,st,X=make_base_surv(n_events=60); t[:] = np.where(st==1, 5.0, 6.0); res=iceman.survival(Y,t,st,X); print('JSON_RESULT:' + json.dumps({'family': res.family, 'statuses': sorted(set(int(s) for s in res.status))}))",
        "b<-make_base_surv(n_events=60L); b$t <- ifelse(b$st==1, 5, 6); res<-iceman_survival(b$Y,b$t,b$st,b$X); cat('JSON_RESULT:{\"family\":\"', res$family, '\"}\\n', sep='')")
    add("H5_surv_zero_time", "survival_edge", "survival", "must_error",
        "Y,t,st,X=make_base_surv(n_events=60); t[0]=0.0; iceman.survival(Y,t,st,X)",
        "b<-make_base_surv(n_events=60L); b$t[1]<-0; iceman_survival(b$Y,b$t,b$st,b$X)")
    add("H6_surv_neg_time", "survival_edge", "survival", "must_error",
        "Y,t,st,X=make_base_surv(n_events=60); t[0]=-2.0; iceman.survival(Y,t,st,X)",
        "b<-make_base_surv(n_events=60L); b$t[1]<--2; iceman_survival(b$Y,b$t,b$st,b$X)")
    add("H7_surv_separated_pred", "survival_edge", "survival", "succeed",
        "Y,t,st,X=make_base_surv(n_events=60); Y[0] = np.where(st==1, 10.0, 30.0); t[st==1] = 1.0 + np.linspace(0, 1, 60); t[st==0] = 50.0; res=iceman.survival(Y,t,st,X); iceman_assert(int(res.status[0]) == 0 and np.isfinite(res.beta[0]) and np.isfinite(res.se[0]) and res.se[0] > 0 and np.isfinite(res.p[0]) and 0.0 <= res.p[0] < 1e-3, f'invalid separated fit: st={res.status[0]} beta={res.beta[0]} se={res.se[0]} p={res.p[0]}'); print('JSON_RESULT:' + json.dumps({'beta0': float(res.beta[0]), 'se0': float(res.se[0]), 'p0': float(res.p[0]), 'st0': int(res.status[0])}))",
        "b<-make_base_surv(n_events=60L); b$Y[1,] <- ifelse(b$st==1, 10, 30); b$t[b$st==1] <- seq(1, 2, length.out=60); b$t[b$st==0] <- 50; res<-iceman_survival(b$Y,b$t,b$st,b$X); iceman_assert(res$status[1] == 0L && is.finite(res$beta[1]) && is.finite(res$se[1]) && res$se[1] > 0 && is.finite(res$p[1]) && res$p[1] >= 0 && res$p[1] < 1e-3, 'invalid separated survival fit'); cat(sprintf('JSON_RESULT:{\"beta0\":%.6g,\"se0\":%.6g,\"st0\":%d}\\n', res$beta[1], res$se[1], res$status[1]))")
    add("H8_surv_bad_status", "survival_edge", "survival", "must_error",
        "Y,t,st,X=make_base_surv(n_events=60); st[0]=2.0; iceman.survival(Y,t,st,X)",
        "b<-make_base_surv(n_events=60L); b$st[1]<-2; iceman_survival(b$Y,b$t,b$st,b$X)")

    # =========================================================================
    # CATEGORY I: Control-mask edge cases
    # =========================================================================
    for eng, tag, py_s, r_s, exp in [
        ("csva", "lt50_anchor",
         "rng=np.random.default_rng(1); Y=rng.normal(20,1,(80,30)); X=np.column_stack([np.ones(30),np.repeat([0.,1.],15)]); m=np.zeros(80,bool); m[:20]=True; iceman.csva(Y,X,[0.,1.],control_mask=m,anchor_factors=True)",
         "Y<-matrix(rnorm(80*30,20,1),80L,30L); X<-cbind(1,rep(0:1,each=15L)); m<-c(rep(TRUE,20L),rep(FALSE,60L)); iceman_csva(Y,X,c(0,1),control_mask=m,anchor_factors=TRUE)",
         "must_error"),
        ("csva", "all_false",
         "rng=np.random.default_rng(1); Y=rng.normal(20,1,(80,30)); X=np.column_stack([np.ones(30),np.repeat([0.,1.],15)]); iceman.csva(Y,X,[0.,1.],control_mask=np.zeros(80,bool))",
         "Y<-matrix(rnorm(80*30,20,1),80L,30L); X<-cbind(1,rep(0:1,each=15L)); iceman_csva(Y,X,c(0,1),control_mask=rep(FALSE,80L))",
         "must_error"),
        ("csva", "all_true",
         "rng=np.random.default_rng(1); Y=rng.normal(20,1,(80,30)); X=np.column_stack([np.ones(30),np.repeat([0.,1.],15)]); df,d=iceman.csva(Y,X,[0.,1.],control_mask=np.ones(80,bool),anchor_factors=True); all_p1=bool(len(df)==80 and np.all(df['p_bh']==1.0)); iceman_assert(all_p1, 'expected 80 rows with p_bh==1 for all-control csva'); print('JSON_RESULT:' + json.dumps({'rows': len(df), 'all_p1': all_p1, 'k_hat': int(d['k_hat'])}))",
         "Y<-matrix(rnorm(80*30,20,1),80L,30L); X<-cbind(1,rep(0:1,each=15L)); res<-iceman_csva(Y,X,c(0,1),control_mask=rep(TRUE,80L),anchor_factors=TRUE); iceman_assert(nrow(res$df)==80L && all(res$df$p_bh==1), 'expected 80 rows with p_bh==1 for all-control csva'); cat('JSON_RESULT:{\"rows\":80,\"all_p1\":true}\\n')",
         "succeed_or_clean_err"),
        ("csva", "wrong_len",
         "rng=np.random.default_rng(1); Y=rng.normal(20,1,(80,30)); X=np.column_stack([np.ones(30),np.repeat([0.,1.],15)]); iceman.csva(Y,X,[0.,1.],control_mask=np.ones(10,bool))",
         "Y<-matrix(rnorm(80*30,20,1),80L,30L); X<-cbind(1,rep(0:1,each=15L)); iceman_csva(Y,X,c(0,1),control_mask=rep(TRUE,10L))",
         "must_error"),
        ("de", "lt50_anchor",
         "Y,p,g=make_base_de(G=80,k=2,N=30); m=np.zeros(80,bool); m[:20]=True; iceman.de(Y,p,grp=g,control_mask=m,anchor_factors=True)",
         "b<-make_base_de(G=80L,k=2L,N=30L); m<-c(rep(TRUE,20L),rep(FALSE,60L)); iceman_de(b$Y,b$pids,grp=b$grp,control_mask=m,anchor_factors=TRUE)",
         "must_error"),
        ("de", "all_false",
         "Y,p,g=make_base_de(G=80,k=2,N=30); iceman.de(Y,p,grp=g,control_mask=np.zeros(80,bool))",
         "b<-make_base_de(G=80L,k=2L,N=30L); iceman_de(b$Y,b$pids,grp=b$grp,control_mask=rep(FALSE,80L))",
         "must_error"),
        ("de", "all_true",
         "Y,p,g=make_base_de(G=80,k=2,N=30); df,d=iceman.de(Y,p,grp=g,control_mask=np.ones(80,bool),anchor_factors=True); all_p1=bool(len(df)==80 and np.all(df['p_bh']==1.0)); iceman_assert(all_p1, 'expected 80 rows with p_bh==1 for all-control de'); print('JSON_RESULT:' + json.dumps({'rows': len(df), 'all_p1': all_p1}))",
         "b<-make_base_de(G=80L,k=2L,N=30L); ans<-iceman_de(b$Y,b$pids,grp=b$grp,control_mask=rep(TRUE,80L),anchor_factors=TRUE); iceman_assert(nrow(ans)==80L && all(ans$p_bh==1), 'expected 80 rows with p_bh==1 for all-control de'); cat('JSON_RESULT:{\"rows\":80,\"all_p1\":true}\\n')",
         "succeed_or_clean_err"),
        ("de", "wrong_len",
         "Y,p,g=make_base_de(G=80,k=2,N=30); iceman.de(Y,p,grp=g,control_mask=np.ones(10,bool))",
         "b<-make_base_de(G=80L,k=2L,N=30L); iceman_de(b$Y,b$pids,grp=b$grp,control_mask=rep(TRUE,10L))",
         "must_error"),
        ("fit_unified", "lt50_anchor",
         "Y,X,pat,pl=make_base_unified(G=80); m=np.zeros(80,bool); m[:20]=True; res=iceman.fit_unified(Y,X,pat,pl,k_max=2,control_mask=m,anchor_factors=True); print('JSON_RESULT:' + json.dumps({'k_used': int(res.k_used)}))",
         "b<-make_base_unified(G=80L); m<-c(rep(TRUE,20L),rep(FALSE,60L)); res<-iceman_fit_unified(b$Y,b$X,b$pat,b$pl,k_max=2L,control_mask=m,anchor_factors=TRUE); cat('JSON_RESULT:{\"k_used\":', res$k_used, '}\\n')",
         "succeed_or_clean_err"),
        ("fit_unified", "all_false",
         "Y,X,pat,pl=make_base_unified(G=60); iceman.fit_unified(Y,X,pat,pl,k_max=2,control_mask=np.zeros(60,bool))",
         "b<-make_base_unified(G=60L); iceman_fit_unified(b$Y,b$X,b$pat,b$pl,k_max=2L,control_mask=rep(FALSE,60L))",
         "must_error"),
        ("fit_unified", "all_true",
         "Y,X,pat,pl=make_base_unified(G=80); res=iceman.fit_unified(Y,X,pat,pl,k_max=2,control_mask=np.ones(80,bool),anchor_factors=True); all_p1=bool(len(res.p)==80 and np.all(res.p==1.0)); iceman_assert(all_p1, 'expected 80 proteins with p==1 for all-control fit_unified'); print('JSON_RESULT:' + json.dumps({'G': len(res.p), 'all_p1': all_p1, 'k_used': int(res.k_used)}))",
         "b<-make_base_unified(G=80L); res<-iceman_fit_unified(b$Y,b$X,b$pat,b$pl,k_max=2L,control_mask=rep(TRUE,80L),anchor_factors=TRUE); iceman_assert(length(res$p)==80L && all(res$p==1), 'expected 80 proteins with p==1 for all-control fit_unified'); cat('JSON_RESULT:{\"G\":80,\"all_p1\":true}\\n')",
         "succeed_or_clean_err"),
        ("fit_unified", "wrong_len",
         "Y,X,pat,pl=make_base_unified(G=60); iceman.fit_unified(Y,X,pat,pl,k_max=2,control_mask=np.ones(10,bool))",
         "b<-make_base_unified(G=60L); iceman_fit_unified(b$Y,b$X,b$pat,b$pl,k_max=2L,control_mask=rep(TRUE,10L))",
         "must_error"),
    ]:
        add(f"I_{eng}_{tag}", "control_mask", eng, exp, py_s, r_s)

    return [c for c in cases if c[0] not in REPLACED_IDS]


def _build_extended_cases():
    cases = []
    def add(cid, cat, eng, exp, py_s, r_s):
        cases.append((cid, cat, eng, exp, textwrap.dedent(py_s), textwrap.dedent(r_s)))

    # Fixed A1, A2 + extra invariance stress tests!
    add(
        "A1_fixed_unsorted_de_off", "unsorted_protein_ids", "de", "invariance",
        """
        Y, pids, grp = make_base_de(seed=10, G=60, k=4, N=14)
        df_s, _ = iceman.de(Y, pids, grp=grp, csva="off")
        perm = np.random.default_rng(999).permutation(len(pids))
        df_u, _ = iceman.de(Y[perm], pids[perm], grp=grp, csva="off")
        mx, _ = check_invariance_frames(df_s, df_u, "protein_id", ["delta", "se", "lrt", "df_use", "p_bh", "q_bh", "q_dcov"])
        print("JSON_RESULT:" + json.dumps({"max_abs": mx}))
        """,
        """
        b <- make_base_de(G=60L, k=4L, N=14L)
        df_s <- iceman_de(b$Y, b$pids, grp=b$grp, csva="off")
        perm <- sample(length(b$pids))
        df_u <- iceman_de(b$Y[perm,,drop=FALSE], b$pids[perm], grp=b$grp, csva="off")
        mx <- check_invariance_dfs(df_s, df_u, "protein_id", c("delta","se","lrt","df_use","p_bh","q_bh","q_dcov"))
        cat(sprintf("JSON_RESULT:{\\"max_abs\\": %.17g}\\n", mx))
        """
    )
    add(
        "A2_fixed_unsorted_de_multicov", "unsorted_protein_ids", "de", "invariance",
        """
        rng = np.random.default_rng(11)
        Y, pids, grp = make_base_de(seed=11, G=60, k=4, N=16)
        X = np.column_stack([np.ones(16), grp, rng.normal(0, 1, 16)])
        c = np.array([0.0, 1.0, 0.0])
        df_s, _ = iceman.de(Y, pids, design_matrix=X, contrast=c)
        perm = rng.permutation(len(pids))
        df_u, _ = iceman.de(Y[perm], pids[perm], design_matrix=X, contrast=c)
        mx, _ = check_invariance_frames(df_s, df_u, "protein_id", ["delta", "se", "lrt", "df_use", "p_bh", "q_bh", "q_dcov"])
        print("JSON_RESULT:" + json.dumps({"max_abs": mx}))
        """,
        """
        b <- make_base_de(G=60L, k=4L, N=16L)
        X <- cbind(1, b$grp, rnorm(16)); c <- c(0, 1, 0)
        df_s <- iceman_de(b$Y, b$pids, design_matrix=X, contrast=c)
        perm <- sample(length(b$pids))
        df_u <- iceman_de(b$Y[perm,,drop=FALSE], b$pids[perm], design_matrix=X, contrast=c)
        mx <- check_invariance_dfs(df_s, df_u, "protein_id", c("delta","se","lrt","df_use","p_bh","q_bh","q_dcov"))
        cat(sprintf("JSON_RESULT:{\\"max_abs\\": %.17g}\\n", mx))
        """
    )
    add(
        "A9_unsorted_de_csva_auto", "unsorted_protein_ids", "de", "invariance",
        """
        rng = np.random.default_rng(201)
        G, k, N = 120, 3, 30
        pids = np.repeat([f"P{i:03d}" for i in range(G)], k)
        grp = np.repeat([0., 1.], 15)
        Z = rng.normal(0, 1.2, (N, 2))
        Y = rng.normal(22, 2, (G, 1)) + rng.normal(0, 1.0, (G, 2)) @ Z.T + 0.5*grp[None,:]
        Y = np.repeat(Y, k, axis=0) + rng.normal(0, 0.3, (G*k, N))
        Y[rng.uniform(size=Y.shape) < 0.08] = np.nan
        df_s, d_s = iceman.de(Y, pids, grp=grp, csva="auto")
        perm = rng.permutation(len(pids))
        df_u, d_u = iceman.de(Y[perm], pids[perm], grp=grp, csva="auto")
        k_s, k_u = int(d_s.get("csva_k_hat", -1)), int(d_u.get("csva_k_hat", -1))
        iceman_assert(k_s == k_u and k_s > 0, f"csva_k_hat mismatch or inactive: {k_s} vs {k_u}")
        mx, _ = check_invariance_frames(df_s, df_u, "protein_id", ["delta", "se", "df", "t_stat", "p_bh", "q_bh"])
        print("JSON_RESULT:" + json.dumps({"max_abs": mx, "k_s": k_s, "k_u": k_u}))
        """,
        """
        G <- 120L; k <- 3L; N <- 30L
        pids <- rep(sprintf("P%03d", 0:(G-1)), each=k)
        grp <- rep(0:1, each=15L)
        Z <- matrix(rnorm(N*2, 0, 1.2), N, 2)
        Yp <- matrix(rnorm(G, 22, 2), G, N) + matrix(rnorm(G*2), G, 2) %*% t(Z) + rep(0.5*grp, each=G)
        Y <- Yp[rep(1:G, each=k),] + matrix(rnorm(G*k*N, 0, 0.3), G*k, N)
        Y[runif(length(Y)) < 0.08] <- NaN
        df_s <- iceman_de(Y, pids, grp=grp, csva="auto")
        perm <- sample(length(pids))
        df_u <- iceman_de(Y[perm,,drop=FALSE], pids[perm], grp=grp, csva="auto")
        k_s <- as.integer(attr(df_s,"diag")$csva_k_hat); k_u <- as.integer(attr(df_u,"diag")$csva_k_hat)
        iceman_assert(identical(k_s, k_u) && k_s > 0L, sprintf("csva_k_hat mismatch or inactive: %s vs %s", k_s, k_u))
        mx <- check_invariance_dfs(df_s, df_u, "protein_id", c("delta","se","df","t_stat","p_bh","q_bh"))
        cat(sprintf("JSON_RESULT:{\\"max_abs\\": %.17g, \\"k_s\\": %d, \\"k_u\\": %d}\\n", mx, k_s, k_u))
        """
    )
    add(
        "A10_unsorted_de_streaming_N140", "unsorted_protein_ids", "de", "invariance",
        """
        rng = np.random.default_rng(202)
        Y, pids, grp = make_base_de(seed=202, G=80, k=3, N=140)
        df_s, _ = iceman.de(Y, pids, grp=grp, csva="off")
        perm = rng.permutation(len(pids))
        df_u, _ = iceman.de(Y[perm], pids[perm], grp=grp, csva="off")
        mx, diffs = check_invariance_frames(df_s, df_u, "protein_id", ["delta", "se", "lrt", "df_use", "p_bh", "q_bh", "q_dcov"])
        print("JSON_RESULT:" + json.dumps({"max_abs": mx, "diffs": diffs}))
        """,
        """
        b <- make_base_de(G=80L, k=3L, N=140L)
        df_s <- iceman_de(b$Y, b$pids, grp=b$grp, csva="off")
        perm <- sample(length(b$pids))
        df_u <- iceman_de(b$Y[perm,,drop=FALSE], b$pids[perm], grp=b$grp, csva="off")
        mx <- check_invariance_dfs(df_s, df_u, "protein_id", c("delta","se","lrt","df_use","p_bh","q_bh","q_dcov"))
        cat(sprintf("JSON_RESULT:{\\"max_abs\\": %.17g}\\n", mx))
        """
    )
    add(
        "A11_unsorted_de_loadshock_on", "unsorted_protein_ids", "de", "invariance",
        """
        rng = np.random.default_rng(203)
        G, k, N = 100, 4, 16
        M = G * k
        pids = np.repeat([f"P{i:03d}" for i in range(G)], k)
        pidx = np.repeat(np.arange(G), k)
        grp = np.repeat([0., 1.], 8)
        load = np.array([-3.0, -2.2, -1.5, -0.8, 0.5, 1.2, 2.0, 2.8,
                         -2.8, -2.0, -1.2, -0.4, 0.7, 1.5, 2.2, 3.0], dtype=float)
        base = rng.normal(22.0, 2.2, G)
        rt = rng.uniform(10.0, 90.0, M)
        ion_a = rng.normal(0.0, 1.5, M)
        Y = (base[pidx, None] + 0.5 * grp[None, :] + ion_a[:, None] + load[None, :]
             - 0.25 * (ion_a[:, None] / 2.0) * load[None, :] + 0.4 * ((rt - 50.0) / 40.0)[:, None] * load[None, :]
             + rng.normal(0, 0.15, (M, N)))
        Y[rng.uniform(size=Y.shape) < 0.08] = np.nan
        df_s, d_s = iceman.de(Y, pids, grp=grp, load_shock_guard="on", rt=rt)
        perm = rng.permutation(M)
        df_u, d_u = iceman.de(Y[perm], pids[perm], grp=grp, load_shock_guard="on", rt=rt[perm])
        iceman_assert(bool(d_s.get("load_shock_active", False)) and bool(d_u.get("load_shock_active", False)), f"load_shock_guard='on' did not activate: s={d_s.get('load_shock_active')} u={d_u.get('load_shock_active')}")
        mx, _ = check_invariance_frames(df_s, df_u, "protein_id", ["delta", "se", "lrt", "df_use", "p_bh", "q_bh", "q_dcov"])
        print("JSON_RESULT:" + json.dumps({"max_abs": mx, "active": True}))
        """,
        """
        G <- 100L; k <- 4L; N <- 16L; M <- G * k
        pids <- rep(sprintf("P%03d", 0:(G-1)), each=k)
        pidx <- rep(seq_len(G), each=k)
        grp <- rep(0:1, each=8L)
        load <- c(-3.0, -2.2, -1.5, -0.8, 0.5, 1.2, 2.0, 2.8, -2.8, -2.0, -1.2, -0.4, 0.7, 1.5, 2.2, 3.0)
        base <- rnorm(G, 22, 2.2); rt <- runif(M, 10, 90); ion_a <- rnorm(M, 0, 1.5)
        Y <- matrix(base[pidx], M, N) + rep(0.5*grp, each=M) + matrix(ion_a, M, N) + rep(load, each=M) -
             0.25 * outer(ion_a/2, load) + 0.4 * outer((rt-50)/40, load) + matrix(rnorm(M*N, 0, 0.15), M, N)
        Y[runif(length(Y)) < 0.08] <- NaN
        df_s <- iceman_de(Y, pids, grp=grp, load_shock_guard="on", rt=rt)
        perm <- sample(M)
        df_u <- iceman_de(Y[perm,,drop=FALSE], pids[perm], grp=grp, load_shock_guard="on", rt=rt[perm])
        iceman_assert(isTRUE(attr(df_s,"diag")$load_shock_active) && isTRUE(attr(df_u,"diag")$load_shock_active), "load_shock_guard='on' did not activate in R")
        mx <- check_invariance_dfs(df_s, df_u, "protein_id", c("delta","se","lrt","df_use","p_bh","q_bh","q_dcov"))
        cat(sprintf("JSON_RESULT:{\\"max_abs\\": %.17g, \\"active\\": true}\\n", mx))
        """
    )

    # Fixed G1-G4 Nasty IDs
    add(
        "G1_fixed_nasty_de", "nasty_ids", "de", "succeed",
        """
        Y, _, grp = make_base_de(seed=120, G=10, k=3, N=12)
        pids = np.repeat(NASTY, 3)
        df, _ = iceman.de(Y, pids, grp=grp)
        iceman_assert(sorted(df["protein_id"].astype(str).tolist()) == sorted(NASTY), "nasty ID mismatch in de")
        print("JSON_RESULT:" + json.dumps({"n_unique": len(df), "exact_match": True}))
        """,
        """
        b <- make_base_de(G=10L, k=3L, N=12L)
        pids <- rep(NASTY, each=3L)
        ans <- iceman_de(b$Y, pids, grp=b$grp)
        iceman_assert(identical(sort(ans$protein_id), sort(NASTY)), "nasty ID mismatch in de")
        cat('JSON_RESULT:{"n_unique":', nrow(ans), ',"exact_match":true}\\n')
        """
    )
    add(
        "G2_fixed_nasty_glmm_prec", "nasty_ids", "glmm_precursor", "succeed",
        """
        Y, X, c, cl = make_base_glmm(seed=121, G=10)
        Yp = np.repeat(Y, 2, axis=0)
        pids = np.repeat(NASTY, 2)
        res = iceman.glmm_precursor(Yp, pids, X, c, cl).table
        iceman_assert(sorted(res["protein_id"].astype(str).tolist()) == sorted(NASTY), "nasty ID mismatch in glmm_precursor")
        print("JSON_RESULT:" + json.dumps({"n_unique": len(res), "exact_match": True}))
        """,
        """
        b <- make_base_glmm(G=10L)
        Yp <- b$Y[rep(1:10, each=2L),]
        pids <- rep(NASTY, each=2L)
        res <- iceman_glmm_precursor(Yp, pids, b$X, b$c, b$cl)$table
        iceman_assert(identical(sort(res$protein_id), sort(NASTY)), "nasty ID mismatch in glmm_precursor")
        cat('JSON_RESULT:{"n_unique":', nrow(res), ',"exact_match":true}\\n')
        """
    )
    add(
        "G3_fixed_nasty_ptm", "nasty_ids", "ptm", "succeed",
        """
        Yg, _, grp = make_base_de(seed=122, G=10, k=3, N=12)
        Ys, _, _ = make_base_de(seed=123, G=10, k=2, N=12)
        gids = np.repeat(NASTY, 3)
        sids = np.repeat([s + "_S10" for s in NASTY], 2)
        hp = np.repeat(NASTY, 2)
        df, _ = iceman.ptm(Ys, sids, grp=grp, Y_global=Yg, global_protein_ids=gids, host_protein_ids=hp, joint=True)
        iceman_assert(sorted(df["host_protein_id"].astype(str).tolist()) == sorted(NASTY), "nasty ID mismatch in ptm")
        print("JSON_RESULT:" + json.dumps({"n_unique": len(df), "exact_match": True}))
        """,
        """
        bg <- make_base_de(G=10L, k=3L, N=12L)
        bs <- make_base_de(G=10L, k=2L, N=12L)
        gids <- rep(NASTY, each=3L)
        sids <- rep(paste0(NASTY, "_S10"), each=2L)
        hp <- rep(NASTY, each=2L)
        ans <- iceman_ptm(bs$Y, sids, grp=bg$grp, Y_global=bg$Y, global_protein_ids=gids, host_protein_ids=hp, joint=TRUE)
        iceman_assert(identical(sort(ans$host_protein_id), sort(NASTY)), "nasty ID mismatch in ptm")
        cat('JSON_RESULT:{"n_unique":', nrow(ans), ',"exact_match":true}\\n')
        """
    )
    add(
        "G4_fixed_nasty_tmt", "nasty_ids", "tmt", "succeed",
        """
        rng = np.random.default_rng(124)
        rep = 2.0 ** rng.normal(12, 1, (30, 8))
        pids = np.repeat(NASTY, 3)
        fids = [f"{p}_f{i%3}" for i, p in enumerate(pids)]
        y, po, prof = iceman.rollup_tmt_psms(rep, pids, fids, rng.uniform(0, 0.4, 30))
        df, _ = iceman.de(y, po, grp=[0,0,0,0,1,1,1,1], isolation_interference=prof)
        iceman_assert(sorted(df["protein_id"].astype(str).tolist()) == sorted(NASTY), "nasty ID mismatch in tmt")
        print("JSON_RESULT:" + json.dumps({"n_unique": len(df), "exact_match": True}))
        """,
        """
        rep <- matrix(2^rnorm(30*8, 12, 1), 30L, 8L)
        pids <- rep(NASTY, each=3L)
        fids <- paste0(pids, "_f", rep(0:2, times=10L))
        r <- iceman_rollup_tmt_psms(rep, pids, fids, runif(30, 0, 0.4))
        ans <- iceman_de(r$Y, r$protein_id, grp=c(0,0,0,0,1,1,1,1), isolation_interference=r$isolation_interference)
        iceman_assert(identical(sort(ans$protein_id), sort(NASTY)), "nasty ID mismatch in tmt")
        cat('JSON_RESULT:{"n_unique":', nrow(ans), ',"exact_match":true}\\n')
        """
    )

    # Extra wrapper / C-level validation probes!
    add("J1_lmm_design_inf", "wrapper_validation", "lmm", "must_error",
        "y,X,cl = make_base_lmm(); X[0,1] = np.inf; iceman.lmm(y, X, cl)",
        "b <- make_base_lmm(); b$X[1,2] <- Inf; iceman_lmm(b$y, b$X, b$cl)")
    add("J2_lmm_penalty_inf", "wrapper_validation", "lmm", "must_error",
        "y,X,cl = make_base_lmm(); iceman.lmm(y, X, cl, penalty=np.inf)",
        "b <- make_base_lmm(); iceman_lmm(b$y, b$X, b$cl, penalty=Inf)")
    add("J3_lmm_prior_nan", "wrapper_validation", "lmm", "must_error",
        "y,X,cl = make_base_lmm(); iceman.lmm(y, X, cl, prior=(np.nan, 0.0))",
        "b <- make_base_lmm(); iceman_lmm(b$y, b$X, b$cl, prior=c(NaN, 0))")
    add("J4_lmm_y_below_limit", "wrapper_validation", "lmm", "must_error",
        "y,X,cl = make_base_lmm(); y[0] = 10.0; iceman.lmm(y, X, cl, limit=15.0)",
        "b <- make_base_lmm(); b$y[1] <- 10; iceman_lmm(b$y, b$X, b$cl, limit=15)")
    add("J5_lmm_one_cluster", "wrapper_validation", "lmm", "must_error",
        "y,X,_ = make_base_lmm(); iceman.lmm(y, X, np.zeros(len(y), int))",
        "b <- make_base_lmm(); iceman_lmm(b$y, b$X, rep(1L, length(b$y)))")
    add("J6_glmm_X_inf", "wrapper_validation", "glmm", "must_error",
        "Y,X,c,cl = make_base_glmm(); X[0,1] = np.inf; iceman.glmm(Y, X, c, cl)",
        "b <- make_base_glmm(); b$X[1,2] <- Inf; iceman_glmm(b$Y, b$X, b$c, b$cl)")
    add("J7_glmm_Z_inf", "wrapper_validation", "glmm", "must_error",
        "Y,X,c,cl = make_base_glmm(); Z = np.ones((len(cl),1)); Z[0,0]=np.inf; iceman.glmm(Y, X, c, cl, Z=Z)",
        "b <- make_base_glmm(); Z <- matrix(1, length(b$cl), 1); Z[1,1] <- Inf; iceman_glmm(b$Y, b$X, b$c, b$cl, Z=Z)")
    add("J8_glmm_dpc_inf", "wrapper_validation", "glmm", "must_error",
        "Y,X,c,cl = make_base_glmm(); iceman.glmm(Y, X, c, cl, dpc=[np.inf, 1.0, 0.9])",
        "b <- make_base_glmm(); iceman_glmm(b$Y, b$X, b$c, b$cl, dpc=c(Inf, 1, 0.9))")
    add("J9_csva_X_nan", "wrapper_validation", "csva", "must_error",
        "rng=np.random.default_rng(1); Y=rng.normal(20,1,(30,24)); X=np.column_stack([np.ones(24),np.repeat([0.,1.],12)]); X[0,1]=np.nan; iceman.csva(Y,X,[0.,1.])",
        "Y<-matrix(rnorm(30*24,20,1),30L,24L); X<-cbind(1,rep(0:1,each=12L)); X[1,2]<-NaN; iceman_csva(Y,X,c(0,1))")
    add("J10_unified_limit_none_with_nan", "wrapper_validation", "fit_unified", "must_error",
        "Y,X,pat,pl = make_base_unified(); Y[0,0]=np.nan; iceman.fit_unified(Y,X,pat,pl,k_max=0)",
        "b <- make_base_unified(); b$Y[1,1] <- NaN; iceman_fit_unified(b$Y,b$X,b$pat,b$pl,k_max=0L)")
    add("J11_unified_neg_noise", "wrapper_validation", "fit_unified", "must_error",
        "Y,X,pat,pl = make_base_unified(); iceman.fit_unified(Y,X,pat,pl,limit=0.0,noise=-0.5,k_max=0)",
        "b <- make_base_unified(); iceman_fit_unified(b$Y,b$X,b$pat,b$pl,limit=0,noise=-0.5,k_max=0L)")
    add("J12_unified_1_plate", "wrapper_validation", "fit_unified", "must_error",
        "Y,X,pat,_ = make_base_unified(); iceman.fit_unified(Y,X,pat,['PL0']*len(pat),k_max=0)",
        "b <- make_base_unified(); iceman_fit_unified(b$Y,b$X,b$pat,rep('PL0',length(b$pat)),k_max=0L)")
    add("J13_tmt_pct_interference", "wrapper_validation", "tmt", "must_error",
        "Y,p,g=make_base_de(); iceman.de(Y,p,grp=g,isolation_interference=np.full(len(p), 45.0))",
        "b<-make_base_de(); iceman_de(b$Y,b$pids,grp=b$grp,isolation_interference=rep(45, length(b$pids)))")
    add("J14_tmt_all_zero_rep", "wrapper_validation", "tmt", "succeed_or_clean_err",
        "rep=np.zeros((20,8)); y,p,pr = iceman.rollup_tmt_psms(rep,[f'P{i}' for i in range(20)],[f'F{i}' for i in range(20)]); all_nan=bool(y.shape==(20,8) and np.isnan(y).all()); iceman_assert(all_nan, f'expected (20,8) all-NaN rollup, got shape={y.shape}'); print('JSON_RESULT:' + json.dumps({'rows': int(y.shape[0]), 'all_nan': all_nan}))",
        "rep<-matrix(0,20L,8L); r<-iceman_rollup_tmt_psms(rep,paste0('P',1:20),paste0('F',1:20)); iceman_assert(identical(dim(r$Y), c(20L, 8L)) && all(is.na(r$Y)), 'expected 20x8 all-NA rollup for all-zero TMT reporters'); cat('JSON_RESULT:{\"rows\":20,\"all_nan\":true}\\n')")
    add("J15_bridge_no_bridges", "wrapper_validation", "bridge_tmt", "succeed_or_clean_err",
        "Y,X,c,pl,br = make_base_bridge(); br[:]=0; print('JSON_RESULT:' + json.dumps({'rows': len(iceman.bridge_tmt(Y,X,c,pl,br)[0])}))",
        "b <- make_base_bridge(); b$br[] <- 0L; ans <- iceman_bridge_tmt(b$Y,b$X,b$c,b$plex,b$br); cat('JSON_RESULT:{\"rows\":', nrow(ans), '}\\n')")
    add("J16_bridge_3_arms", "wrapper_validation", "bridge_tmt", "must_error",
        "Y,X,c,pl,br = make_base_bridge(); X[1,1]=2.0; iceman.bridge_tmt(Y,X,c,pl,br)",
        "b <- make_base_bridge(); b$X[2,2] <- 2; iceman_bridge_tmt(b$Y,b$X,b$c,b$plex,b$br)")
    add("J17_ptm_unadjusted_guard", "wrapper_validation", "ptm", "must_error",
        "Ys,s,grp = make_base_de(); iceman.ptm(Ys, s, grp=grp)",
        "bs <- make_base_de(); iceman_ptm(bs$Y, bs$pids, grp=bs$grp)")
    add("J18_ptm_all_unmapped_joint", "wrapper_validation", "ptm", "succeed_or_clean_err",
        "Yg,g,grp=make_base_de(G=30,k=2); Ys,s,_=make_base_de(seed=9,G=20,k=2); df,d=iceman.ptm(Ys,s,grp=grp,Y_global=Yg,global_protein_ids=g,host_protein_ids=['NOPE']*len(s),joint=True); print('JSON_RESULT:' + json.dumps({'rows': len(df), 'n_matched': d['n_matched'], 'n_tested': d['n_tested']}))",
        "bg<-make_base_de(G=30L,k=2L); bs<-make_base_de(G=20L,k=2L); ans<-iceman_ptm(bs$Y,bs$pids,grp=bg$grp,Y_global=bg$Y,global_protein_ids=bg$pids,host_protein_ids=rep('NOPE',length(bs$pids)),joint=TRUE); cat('JSON_RESULT:{\"rows\":', nrow(ans), ',\"mapped\":', attr(ans,'n_mapped_sites'), '}\\n')")
    add("J19_ns_basis_const_x", "wrapper_validation", "ns_basis", "must_error",
        "iceman.ns_basis(np.ones(20), df=3)",
        "iceman_ns_basis(rep(1, 20), df=3L)")
    add("J20_ns_basis_nan_x", "wrapper_validation", "ns_basis", "must_error",
        "x=np.linspace(0,1,20); x[3]=np.nan; iceman.ns_basis(x, df=3)",
        "x<-seq(0,1,length.out=20); x[4]<-NaN; iceman_ns_basis(x, df=3L)")
    add("J21_ns_basis_dup_knots", "wrapper_validation", "ns_basis", "must_error",
        "iceman.ns_basis(np.linspace(0,1,20), knots=[0.5, 0.5])",
        "iceman_ns_basis(seq(0,1,length.out=20), knots=c(0.5, 0.5))")
    add("J22_unified_G1_exact_same", "tiny_matrix", "fit_unified", "succeed_or_clean_err",
        """
        Y = np.array([[3.1, 2.8, 3.4, 3.0, 2.9, 3.2, 3.5, 3.1, 2.7, 3.3, 3.0, 2.8,
                       3.6, 3.8, 3.2, 3.9, 3.5, 3.7, 3.4, 4.0, 3.6, 3.8, 3.3, 3.7,
                       3.9, 3.5, 4.1, 3.7, 3.6, 3.8, 4.2, 3.9, 3.5, 4.0, 3.8, 3.6]])
        pat = [f"PT{i:02d}" for i in range(12) for _ in range(3)]
        pl = [f"PL{i%3}" for i in range(36)]
        X = np.column_stack([np.ones(36), np.repeat([0., 1.], 18)])
        r0 = iceman.fit_unified(Y, X, pat, pl, k_max=0)
        try:
            r1 = iceman.fit_unified(Y, X, pat, pl, k_max=1)
            k1_status = f"OK(k={r1.k_used})"
        except Exception as e:
            k1_status = f"ERR({e})"
        print("JSON_RESULT:" + json.dumps({"k0_beta": float(r0.beta[0]), "k1": k1_status}))
        """,
        """
        Y <- matrix(c(3.1, 2.8, 3.4, 3.0, 2.9, 3.2, 3.5, 3.1, 2.7, 3.3, 3.0, 2.8,
                      3.6, 3.8, 3.2, 3.9, 3.5, 3.7, 3.4, 4.0, 3.6, 3.8, 3.3, 3.7,
                      3.9, 3.5, 4.1, 3.7, 3.6, 3.8, 4.2, 3.9, 3.5, 4.0, 3.8, 3.6), 1L, 36L)
        pat <- rep(sprintf("PT%02d", 0:11), each=3L)
        pl <- sprintf("PL%d", (0:35) %% 3L)
        X <- cbind(1, rep(0:1, each=18L))
        r0 <- iceman_fit_unified(Y, X, pat, pl, k_max=0L)
        k1_st <- tryCatch({ r1 <- iceman_fit_unified(Y, X, pat, pl, k_max=1L); sprintf("OK(k=%d)", r1$k_used) },
                          error=function(e) paste0("ERR(", conditionMessage(e), ")"))
        cat(sprintf('JSON_RESULT:{"k0_beta": %.12g, "k1": "%s"}\\n', r0$beta[1], gsub('"', "'", k1_st)))
        """
    )
    # Add 3 v0.1.0 hardening regression cases (bringing total to 141 unique cases = 282 runs)
    add(
        "D16_allnan_arm_all_glmm", "missingness", "glmm", "must_error",
        """
        Y, X, c, cl = make_base_glmm(seed=116, G=20)
        Y[:, X[:, 1] == 1.0] = np.nan
        iceman.glmm(Y, X, c, cl)
        """,
        """
        b <- make_base_glmm(G=20L)
        b$Y[, b$X[, 2] == 1] <- NaN
        iceman_glmm(b$Y, b$X, b$c, b$cl)
        """
    )
    add(
        "E_linear_1000_de", "bad_numerics", "de", "must_error",
        """
        Y, p, g = make_base_de(seed=117, G=20, k=3, N=12)
        Y = 1000.0 + np.abs(Y)
        iceman.de(Y, p, grp=g)
        """,
        """
        b <- make_base_de(G=20L, k=3L, N=12L)
        b$Y <- 1000 + abs(b$Y)
        iceman_de(b$Y, b$pids, grp=b$grp)
        """
    )
    add(
        "A12_unsorted_ptm_joint_exact", "unsorted_protein_ids", "ptm", "invariance",
        """
        rng = np.random.default_rng(203)
        Yg, gids, grp = make_base_de(seed=203, G=30, k=3, N=12)
        Ys, sids_base, _ = make_base_de(seed=204, G=30, k=2, N=12)
        sids = np.array([f"{p}_S10" for p in sids_base])
        hids = sids_base.copy()
        df_s, _ = iceman.ptm(Ys, sids, grp=grp, Y_global=Yg, global_protein_ids=gids, host_protein_ids=hids, joint=True)
        perm_s = rng.permutation(len(sids))
        perm_g = rng.permutation(len(gids))
        df_u, _ = iceman.ptm(Ys[perm_s], sids[perm_s], grp=grp, Y_global=Yg[perm_g], global_protein_ids=gids[perm_g], host_protein_ids=hids[perm_s], joint=True)
        mx, _ = check_invariance_frames(df_s, df_u, "protein_id", ["delta", "se", "p_bh", "q_bh"], extra_id_cols=("host_protein_id",))
        print("JSON_RESULT:" + json.dumps({"max_abs": mx}))
        """,
        """
        bg <- make_base_de(G=30L, k=3L, N=12L)
        bs <- make_base_de(G=30L, k=2L, N=12L)
        sids <- paste0(bs$pids, "_S10")
        hids <- bs$pids
        df_s <- iceman_ptm(bs$Y, sids, grp=bg$grp, Y_global=bg$Y, global_protein_ids=bg$pids, host_protein_ids=hids, joint=TRUE)
        ps <- sample(length(sids))
        pg <- sample(length(bg$pids))
        df_u <- iceman_ptm(bs$Y[ps,,drop=FALSE], sids[ps], grp=bg$grp, Y_global=bg$Y[pg,,drop=FALSE], global_protein_ids=bg$pids[pg], host_protein_ids=hids[ps], joint=TRUE)
        mx <- check_invariance_dfs(df_s, df_u, "protein_id", c("delta","se","p_bh","q_bh"), extra_id_cols=c("host_protein_id"))
        cat(sprintf('JSON_RESULT:{"max_abs": %.17g}\n', mx))
        """
    )
    return cases


def build_cases():
    return _build_core_cases() + _build_extended_cases()


def _r_has_iceman(rscript: str, r_libs: str | None) -> bool:
    env = os.environ.copy()
    if r_libs:
        env["R_LIBS"] = r_libs
    try:
        proc = subprocess.run(
            [rscript, "--vanilla", "-e", "quit(status = if (requireNamespace('iceman', quietly=TRUE)) 0 else 1)"],
            env=env, capture_output=True, text=True, timeout=15,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _wrap_py_case(code: str) -> str:
    body = textwrap.indent(textwrap.dedent(code).strip("\n"), "    ")
    return (
        PY_PREAMBLE
        + "\n_iceman_pkg_root = pathlib.Path(iceman.__file__).resolve().parent\n"
        + "_iceman_rc = 0\ntry:\n"
        + body
        + "\nexcept AssertionError as _e:\n"
        + "    print('ICEMAN_ASSERT_FAIL:' + str(_e), flush=True)\n"
        + "    _iceman_rc = 43\n"
        + "except (ValueError, RuntimeError) as _e:\n"
        + "    _tb = traceback.extract_tb(_e.__traceback__)\n"
        + "    _in_pkg = False\n"
        + "    for _fr in _tb:\n"
        + "        if _fr.filename and not _fr.filename.startswith('<'):\n"
        + "            try:\n"
        + "                pathlib.Path(_fr.filename).resolve().relative_to(_iceman_pkg_root)\n"
        + "                _in_pkg = True\n"
        + "                break\n"
        + "            except ValueError:\n"
        + "                pass\n"
        + "    _msg = str(_e)\n"
        + "    _is_oom = any(k in _msg.lower() for k in ('af_memory', 'out of memory', 'memory alloc', 'malloc'))\n"
        + "    if _in_pkg and not _is_oom:\n"
        + "        print('ICEMAN_EXPECTED_ERR:' + json.dumps({'exc': type(_e).__name__, 'msg': _msg}), flush=True)\n"
        + "        _iceman_rc = 42\n"
        + "    else:\n"
        + "        print('ICEMAN_UNEXPECTED_EXC:' + type(_e).__name__ + ':' + _msg, flush=True)\n"
        + "        _iceman_rc = 44\n"
        + "except BaseException as _e:\n"
        + "    print('ICEMAN_UNEXPECTED_EXC:' + type(_e).__name__ + ':' + str(_e), flush=True)\n"
        + "    _iceman_rc = 44\n"
        + "if _iceman_rc:\n"
        + "    raise SystemExit(_iceman_rc)\n"
    )


def _wrap_r_case(code: str) -> str:
    body = textwrap.indent(textwrap.dedent(code).strip("\n"), "    ")
    return (
        R_PREAMBLE
        + "\n.iceman_in_pkg <- FALSE\n"
        + ".iceman_is_assert <- FALSE\n"
        + ".iceman_err_msg <- ''\n"
        + "tryCatch(\n"
        + "  withCallingHandlers({\n"
        + body
        + "\n  }, iceman_assert_error = function(e) {\n"
        + "    .iceman_is_assert <<- TRUE\n"
        + "    .iceman_err_msg <<- conditionMessage(e)\n"
        + "  }, error = function(e) {\n"
        + "    .iceman_err_msg <<- conditionMessage(e)\n"
        + "    nfr <- sys.nframe()\n"
        + "    in_ns <- FALSE\n"
        + "    for (i in seq_len(nfr)) {\n"
        + "      fn <- tryCatch(sys.function(i), error = function(z) NULL)\n"
        + "      if (!is.null(fn) && identical(environmentName(topenv(environment(fn))), 'iceman')) {\n"
        + "        in_ns <- TRUE\n"
        + "        break\n"
        + "      }\n"
        + "    }\n"
        + "    .iceman_in_pkg <<- in_ns\n"
        + "  }),\n"
        + "  error = function(e) {\n"
        + "    msg <- gsub('[\\r\\n]+', ' ', .iceman_err_msg)\n"
        + "    if (.iceman_is_assert) {\n"
        + "      cat('ICEMAN_ASSERT_FAIL:', msg, '\\n', sep = '')\n"
        + "      quit(save = 'no', status = 43L)\n"
        + "    }\n"
        + "    bad_call <- grepl('unused argument|missing, with no default|could not find function|object .* not found|af_memory|out of memory|memory alloc|malloc', msg, ignore.case = TRUE)\n"
        + "    if (.iceman_in_pkg && !bad_call) {\n"
        + "      cat('ICEMAN_EXPECTED_ERR:', msg, '\\n', sep = '')\n"
        + "      quit(save = 'no', status = 42L)\n"
        + "    }\n"
        + "    cat('ICEMAN_UNEXPECTED_EXC:', msg, '\\n', sep = '')\n"
        + "    quit(save = 'no', status = 44L)\n"
        + "  }\n"
        + ")\n"
    )


def _extract_err_msg(detail: str) -> str:
    raw = detail[len("ICEMAN_EXPECTED_ERR:"):].strip() if detail.startswith("ICEMAN_EXPECTED_ERR:") else detail
    if raw.startswith("{"):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and isinstance(obj.get("msg"), str):
                return obj["msg"]
        except Exception:
            pass
    return raw


def _expected_error_matches(cid: str, detail: str) -> bool:
    low = _extract_err_msg(detail).lower()
    if any(bad in low for bad in ("af_memory", "out of memory", "memory alloc", "malloc", "failed (-2)", "status -2", "status=-2")):
        return False
    rules = (
        (("H1_surv_", "H2_surv_", "H3_surv_"), r"af_events|40 events"),
        (("H5_surv_", "H6_surv_", "H8_surv_"), r"af_bad_input|\btime\b|\bstatus\b"),
        (("E_inf_de",), r"\+/-inf|\binf\b"),
        (("E_1e10_de", "E_1e10_isopure_de", "E_linear_1000_de"), r"500|log2"),
        (("I_csva_lt50", "I_de_lt50"), r"insufficient controls|50"),
        (("I_csva_all_false", "I_de_all_false", "I_fit_unified_all_false"), r"control|nonempty"),
        (("I_csva_wrong_len", "I_de_wrong_len", "I_fit_unified_wrong_len"), r"control|length"),
        (("D10_", "D14_", "D16_"), r"identifiable|finite|group|column|missing"),
    )
    for prefixes, pat in rules:
        if cid.startswith(prefixes):
            return bool(re.search(pat, low))
    return True


def _validate_parsed_payload(expect: str, parsed: dict) -> str | None:
    if not isinstance(parsed, dict) or not parsed:
        return "MALFORMED_OUTPUT"
    for key in ("rows", "G", "n_unique"):
        if key in parsed:
            v = parsed[key]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                return "MALFORMED_OUTPUT"
    for flag in ("all_p1", "all_nan", "exact_match", "active"):
        if flag in parsed and parsed[flag] is not True:
            return "ASSERT_FAIL"
    if "any_sig" in parsed and parsed["any_sig"] is not False:
        return "ASSERT_FAIL"
    if expect == "invariance":
        if "max_abs" not in parsed:
            return "MALFORMED_OUTPUT"
        mx = parsed["max_abs"]
        if isinstance(mx, bool) or not isinstance(mx, (int, float)) or not math.isfinite(mx) or mx < 0.0:
            return "MALFORMED_OUTPUT"
        if mx > 1e-11:
            return "INVARIANCE_FAIL"
    return None


def run_one(lang: str, cid: str, cat: str, eng: str, expect: str, code: str,
            py_bin: str, r_bin: str | None, r_libs: str | None, timeout: int) -> dict:
    env = os.environ.copy()
    env.pop("ICEMAN_ICE_LIB", None)
    env.pop("ICEMAN_XIC_LIB", None)
    env.pop("PYTHONOPTIMIZE", None)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    if lang == "py":
        script = _wrap_py_case(code)
        cmd = [py_bin, "-c", script]
    else:
        if r_libs:
            env["R_LIBS"] = r_libs
        script = _wrap_r_case(code)
        cmd = [r_bin, "--vanilla", "-e", script]

    t0 = time.monotonic()
    try:
        proc = subprocess.run(cmd, env=env, cwd=tempfile.gettempdir(), capture_output=True, text=True, timeout=timeout)
        dt = time.monotonic() - t0
        rc = proc.returncode
        stdout = proc.stdout.strip()
        stderr = proc.stderr.strip()
    except subprocess.TimeoutExpired:
        return {
            "id": cid, "lang": lang, "category": cat, "engine": eng, "expect": expect,
            "outcome": "TIMEOUT", "rc": None, "elapsed": timeout, "detail": "TimeoutExpired",
        }

    if rc < 0:
        return {
            "id": cid, "lang": lang, "category": cat, "engine": eng, "expect": expect,
            "outcome": "CRASH_SIGNAL", "rc": rc, "elapsed": round(dt, 3),
            "detail": f"Killed by signal {-rc}. stderr={stderr[-300:]}",
        }

    lines = stdout.splitlines()
    preamble_ok = any(ln.strip() == "ICEMAN_PREAMBLE_OK" for ln in lines)

    if rc == 0:
        if not preamble_ok:
            return {
                "id": cid, "lang": lang, "category": cat, "engine": eng, "expect": expect,
                "outcome": "HARNESS_ERR", "rc": 0, "elapsed": round(dt, 3),
                "detail": f"Missing ICEMAN_PREAMBLE_OK sentinel. stdout={stdout[-200:]}",
            }
        json_lines = [ln for ln in lines if ln.startswith("JSON_RESULT:")]
        parsed = None
        malformed = (len(json_lines) != 1)
        if len(json_lines) == 1:
            try:
                parsed = json.loads(json_lines[0][len("JSON_RESULT:"):])
            except Exception:
                malformed = True
                parsed = {"raw": json_lines[0]}
        outcome = "OK"
        if expect == "must_error":
            outcome = "UNEXPECTED_OK"
        elif malformed or not isinstance(parsed, dict):
            outcome = "MALFORMED_OUTPUT"
        else:
            bad = _validate_parsed_payload(expect, parsed)
            if bad is not None:
                outcome = bad
        return {
            "id": cid, "lang": lang, "category": cat, "engine": eng, "expect": expect,
            "outcome": outcome, "rc": 0, "elapsed": round(dt, 3),
            "parsed": parsed, "detail": stdout[-300:] if outcome != "OK" else "",
        }

    assert_lines = [ln for ln in lines if ln.startswith("ICEMAN_ASSERT_FAIL:")]
    exp_lines = [ln for ln in lines if ln.startswith("ICEMAN_EXPECTED_ERR:")]
    unexp_lines = [ln for ln in lines if ln.startswith("ICEMAN_UNEXPECTED_EXC:")]

    if preamble_ok and (rc == 43 or assert_lines):
        detail = assert_lines[-1] if assert_lines else (stderr[-200:] or stdout[-200:])
        outcome = "INVARIANCE_FAIL" if expect == "invariance" else "ASSERT_FAIL"
        return {
            "id": cid, "lang": lang, "category": cat, "engine": eng, "expect": expect,
            "outcome": outcome, "rc": rc, "elapsed": round(dt, 3), "detail": detail[-300:],
        }

    if preamble_ok and rc == 42 and exp_lines:
        detail = exp_lines[-1]
        if not _expected_error_matches(cid, detail):
            return {
                "id": cid, "lang": lang, "category": cat, "engine": eng, "expect": expect,
                "outcome": "HARNESS_ERR", "rc": rc, "elapsed": round(dt, 3),
                "detail": f"Unexpected rejection reason for {cid}: {detail[-240:]}",
            }
        if expect == "succeed":
            outcome = "UNEXPECTED_ERR"
        elif expect == "invariance":
            outcome = "INVARIANCE_ERR"
        else:
            outcome = "CLEAN_ERR"
        return {
            "id": cid, "lang": lang, "category": cat, "engine": eng, "expect": expect,
            "outcome": outcome, "rc": rc, "elapsed": round(dt, 3), "detail": detail[-300:],
        }

    last_err = (unexp_lines[-1] if unexp_lines else (stderr.splitlines()[-1] if stderr else stdout[-200:]))
    return {
        "id": cid, "lang": lang, "category": cat, "engine": eng, "expect": expect,
        "outcome": "HARNESS_ERR", "rc": rc, "elapsed": round(dt, 3),
        "detail": last_err[-300:],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the 282-case ICEMAN adversarial fuzzer (Python + Native R).")
    ap.add_argument("--python", default=sys.executable, help="Python executable (default: current interpreter).")
    ap.add_argument("--rscript", default=shutil.which("Rscript"), help="Path to Rscript binary.")
    ap.add_argument("--r-libs", default=os.environ.get("R_LIBS"), help="Optional R_LIBS path for native R iceman.")
    ap.add_argument("--skip-r", action="store_true", help="Run Python leg only.")
    ap.add_argument("--require-native-r", action="store_true", help="Fail if native R iceman is unavailable.")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4), help="Parallel worker count.")
    ap.add_argument("--timeout", type=int, default=30, help="Per-test subprocess timeout in seconds.")
    ap.add_argument("--out-json", type=pathlib.Path, default=None, help="Optional path to save full JSON results.")
    args = ap.parse_args(argv)

    run_r = (not args.skip_r) and bool(args.rscript) and _r_has_iceman(args.rscript, args.r_libs)
    if args.require_native_r and not run_r:
        print("ERROR: --require-native-r set, but Rscript with installed iceman package was not found.", file=sys.stderr)
        return 2

    cases = build_cases()
    if len(cases) != 141:
        print(f"ERROR: Expected 141 unique fuzzer cases, found {len(cases)}.", file=sys.stderr)
        return 2
    jobs = []
    for cid, cat, eng, expect, py_code, r_code in cases:
        jobs.append(("py", cid, cat, eng, expect, py_code))
        if run_r:
            jobs.append(("r", cid, cat, eng, expect, r_code))

    langs_label = "Python + Native R" if run_r else "Python only (native R iceman not detected)"
    print(f"Launching {len(jobs)} isolated adversarial fuzzer runs ({len(cases)} cases, {langs_label})...", flush=True)
    t_start = time.monotonic()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(run_one, *j, args.python, args.rscript, args.r_libs, args.timeout) for j in jobs]
        for f in concurrent.futures.as_completed(futs):
            results.append(f.result())

    results.sort(key=lambda r: (r["id"], r["lang"]))
    elapsed = time.monotonic() - t_start

    crashes = [r for r in results if r["outcome"] in ("CRASH_SIGNAL", "TIMEOUT")]
    inv_fails = [r for r in results if r["outcome"] in ("INVARIANCE_FAIL", "INVARIANCE_ERR")]
    unexp_ok = [r for r in results if r["outcome"] == "UNEXPECTED_OK"]
    unexp_err = [r for r in results if r["outcome"] == "UNEXPECTED_ERR"]
    assert_fails = [r for r in results if r["outcome"] == "ASSERT_FAIL"]
    harness_errs = [r for r in results if r["outcome"] in ("HARNESS_ERR", "MALFORMED_OUTPUT")]
    ok_cnt = sum(1 for r in results if r["outcome"] == "OK")
    clean_err_cnt = sum(1 for r in results if r["outcome"] == "CLEAN_ERR")

    print(f"\n=== ICEMAN ADVERSARIAL FUZZER SUMMARY ({len(results)} runs in {elapsed:.1f}s) ===")
    print(f"OK               : {ok_cnt}")
    print(f"CLEAN_ERR        : {clean_err_cnt}")
    print(f"CRASHES/TIMEOUTS : {len(crashes)}")
    print(f"INVARIANCE FAILS : {len(inv_fails)}")
    print(f"ASSERT FAILS     : {len(assert_fails)}")
    print(f"HARNESS/MALFORMED: {len(harness_errs)}")
    print(f"UNEXPECTED_OK    : {len(unexp_ok)}")
    print(f"UNEXPECTED_ERR   : {len(unexp_err)}")

    for label, lst in [("CRASH/TIMEOUT", crashes), ("INVARIANCE_FAIL", inv_fails),
                       ("ASSERT_FAIL", assert_fails), ("HARNESS/MALFORMED", harness_errs),
                       ("UNEXPECTED_OK", unexp_ok), ("UNEXPECTED_ERR", unexp_err)]:
        if lst:
            print(f"\n--- {label} ---")
            for r in lst:
                print(f"  [{r['lang']}] {r['id']} ({r['engine']}): {r['outcome']} parsed={r.get('parsed')} detail={r.get('detail')}")

    expected_runs = 282 if run_r else 141
    passed = (
        len(results) == expected_runs
        and (not crashes) and (not inv_fails) and (not assert_fails)
        and (not harness_errs) and (not unexp_ok) and (not unexp_err)
    )
    payload = {
        "passed": passed,
        "n_cases": len(cases),
        "n_runs": len(results),
        "native_r_tested": run_r,
        "elapsed_s": round(elapsed, 2),
        "counts": {
            "OK": ok_cnt,
            "CLEAN_ERR": clean_err_cnt,
            "CRASH_OR_TIMEOUT": len(crashes),
            "INVARIANCE_FAIL": len(inv_fails),
            "ASSERT_FAIL": len(assert_fails),
            "HARNESS_OR_MALFORMED": len(harness_errs),
            "UNEXPECTED_OK": len(unexp_ok),
            "UNEXPECTED_ERR": len(unexp_err),
        },
        "results": results,
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2))
        print(f"Wrote {args.out_json}")

    print(f"\nOVERALL: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
