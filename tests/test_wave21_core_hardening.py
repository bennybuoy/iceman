"""Permanent Wave 21 core C99, engine, receipt, and portability regression tests."""
from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

import iceman


REPO_ROOT = Path(__file__).resolve().parent.parent
RSCRIPT = os.environ.get("ICEMAN_RSCRIPT") or shutil.which("Rscript")


def _r_env():
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    return env


def _has_native_r_pkg() -> bool:
    if not RSCRIPT:
        return False
    proc = subprocess.run(
        [RSCRIPT, "--vanilla", "-e", "library(iceman); cat(iceman_version())"],
        capture_output=True, text=True, env=_r_env(),
    )
    return proc.returncode == 0


def test_survival_high_offset_schur_receipt_precision(tmp_path):
    """Defect 1: High-offset survival proteins avoid Schur cancellation in se receipts."""
    rng = np.random.default_rng(2101)
    n = 120
    age_z = rng.normal(size=n)
    x = np.column_stack([np.ones(n), age_z])
    y = rng.normal(20.0, 1.1, size=(12, n))
    # Strong survival effect on row 0 with raw intensities around 20 and MNAR dropout
    u = 1.05 * (y[0] - 20.0) + 0.2 * age_z + rng.normal(0.0, 0.45, size=n)
    censor = np.quantile(u, 0.72)
    event = (u < censor).astype(float)
    time = np.exp(np.minimum(u, censor))
    miss_prob = 1.0 / (1.0 + np.exp(-(-17.8 + 0.95 * y)))
    y[rng.random(y.shape) > miss_prob] = np.nan

    for fam in ("lognormal", "weibull"):
        fit = iceman.survival(
            y, time, event, x,
            beta0=-17.8, beta1=0.95, ceiling=1.0,
            family=fam, return_receipt_state=True,
        )
        assert fit.status[0] == 0
        assert np.isfinite(fit.se[0]) and fit.se[0] > 0
        script = iceman.export_r_receipt("survival", fit, 0, tmp_path / f"surv_{fam}.R")
        if RSCRIPT:
            ver = iceman.verify_r_receipt(script, rscript_bin=RSCRIPT)
            assert ver["passed"], ver["log"]
            assert ver["max_abs"] <= 1e-9, f"{fam} max_abs={ver['max_abs']}"
            se_match = re.search(r"(?m)^se\s+\S+\s+\S+\s+(\S+)\s+PASS$", ver["log"])
            assert se_match is not None, ver["log"]
            # Pre-fix Schur cancellation was 3.13e-09; R 4.5 gives ~2e-11 and R 4.6 ~1.3e-10.
            se_lim = 5e-10 if fam == "lognormal" else 1e-9
            assert float(se_match.group(1)) <= se_lim, f"{fam} se_err={se_match.group(1)}"


def test_verify_r_receipt_preserves_metrics_on_fail():
    """Defect 2: FAIL status preserves parsed max_abs & checks while FAIL: tamper clears them."""
    if not RSCRIPT:
        pytest.skip("Rscript required")

    fail_script = 'cat("ICEMAN_REPLAY status=FAIL max_abs=3.25e-08 checks=7\\n")\nquit(status=1)\n'
    res = iceman.verify_r_receipt(fail_script, rscript_bin=RSCRIPT)
    assert res["passed"] is False
    assert res["max_abs"] == pytest.approx(3.25e-8)
    assert res["checks"] == 7
    assert res["status"] != 0

    tamper_script = 'message("FAIL: SHA256 mismatch")\nquit(status=1)\n'
    res_t = iceman.verify_r_receipt(tamper_script, rscript_bin=RSCRIPT)
    assert res_t["passed"] is False
    assert res_t["max_abs"] is None
    assert res_t["checks"] == 0

    forged = 'cat("ICEMAN_REPLAY status=FAIL max_abs=1.5 checks=3\\nICEMAN_REPLAY status=PASS max_abs=0 checks=3\\n")\n'
    res_f = iceman.verify_r_receipt(forged, rscript_bin=RSCRIPT)
    assert res_f["passed"] is False
    assert res_f["max_abs"] == pytest.approx(1.5)
    assert res_f["checks"] == 3
    assert res_f["status"] == 1

    if _has_native_r_pkg():
        r_code = """
library(iceman)
r1 <- iceman_verify_r_receipt('cat("ICEMAN_REPLAY status=FAIL max_abs=3.25e-08 checks=7\\n")\\nquit(status=1)\\n')
stopifnot(!r1$passed, abs(r1$max_abs - 3.25e-8) < 1e-15, r1$checks == 7L, r1$status != 0L)
r2 <- iceman_verify_r_receipt('message("FAIL: byte sum mismatch")\\nquit(status=1)\\n')
stopifnot(!r2$passed, is.na(r2$max_abs), r2$checks == 0L, r2$status != 0L)
r3 <- iceman_verify_r_receipt('cat("ICEMAN_REPLAY status=FAIL max_abs=1.5 checks=3\\nICEMAN_REPLAY status=PASS max_abs=0 checks=3\\n")\\n')
stopifnot(!r3$passed, abs(r3$max_abs - 1.5) < 1e-15, r3$checks == 3L, r3$status == 1L)
"""
        subprocess.run([RSCRIPT, "--vanilla", "-e", r_code], check=True, env=_r_env())


def test_ptm_receipt_accepts_joint_true_and_rejects_joint_false():
    """Defect 3: export_r_receipt('ptm', ..., joint=True) works cleanly; joint=False errors."""
    rng = np.random.default_rng(2103)
    n = 16
    grp = np.arange(n) % 2
    host = rng.normal(15.0, 0.5, size=(40, n))
    site = rng.normal(14.0, 0.4, size=(40, n)) + 0.35 * host
    ids = np.arange(40)

    script = iceman.export_r_receipt(
        "ptm", site, ids, grp,
        Y_global=host, global_protein_ids=ids, host_protein_ids=ids, joint=True,
    )
    if RSCRIPT:
        ver = iceman.verify_r_receipt(script, rscript_bin=RSCRIPT)
        assert ver["passed"], ver["log"]

    with pytest.raises(ValueError, match="joint=True"):
        iceman.export_r_receipt(
            "ptm", site, ids, grp,
            Y_global=host, global_protein_ids=ids, host_protein_ids=ids, joint=False,
        )

    if _has_native_r_pkg():
        r_code = """
library(iceman)
set.seed(2103)
n <- 16L; grp <- rep(0:1, 8L); ids <- seq_len(40L)
host <- matrix(rnorm(40L * n, 15, 0.5), 40L, n)
site <- matrix(rnorm(40L * n, 14, 0.4), 40L, n) + 0.35 * host
s <- iceman_export_r_receipt("ptm", site, ids, grp,
    Y_global = host, global_protein_ids = ids, host_protein_ids = ids, joint = TRUE)
v <- iceman_verify_r_receipt(s)
stopifnot(v$passed)
err <- tryCatch({
    iceman_export_r_receipt("ptm", site, ids, grp,
        Y_global = host, global_protein_ids = ids, host_protein_ids = ids, joint = FALSE)
    ""
}, error = conditionMessage)
stopifnot(grepl("joint=TRUE", err, fixed = TRUE))
"""
        subprocess.run([RSCRIPT, "--vanilla", "-e", r_code], check=True, env=_r_env())


def test_all_nan_entire_arm_rejected_in_de_and_glmm_while_mnar_preserved():
    """Defect 4: Reject all-NaN entire contrast arm in de() and glmm(); keep normal MNAR untouched."""
    rng = np.random.default_rng(2104)
    g, k, n = 60, 3, 16
    ids = np.repeat(np.arange(g), k)
    grp = np.array([0] * 8 + [1] * 8)
    y = rng.normal(18.0, 0.6, size=(g * k, n))

    # 1. All-NaN entire arm in 2-group de()
    y_dead_arm = y.copy()
    y_dead_arm[:, grp == 1] = np.nan
    with pytest.raises(ValueError, match="Contrast is not identifiable"):
        iceman.de(y_dead_arm, ids, grp=grp)

    # 2. All-NaN entire arm in general (design_matrix, contrast) de()
    x_3arm = np.zeros((18, 3))
    x_3arm[:6, 0] = 1.0
    x_3arm[6:12, 1] = 1.0
    x_3arm[12:, 2] = 1.0
    y3 = rng.normal(18.0, 0.6, size=(g * k, 18))
    y3_dead_b = y3.copy()
    y3_dead_b[:, 6:12] = np.nan
    with pytest.raises(ValueError, match="Contrast is not identifiable"):
        iceman.de(y3_dead_b, ids, design_matrix=x_3arm, contrast=[-1.0, 1.0, 0.0])

    # Nuisance arm C all-NaN while target arms A and B are observed -> identifiable!
    y3_dead_c = y3.copy()
    y3_dead_c[:, 12:] = np.nan
    res3, _ = iceman.de(y3_dead_c, ids, design_matrix=x_3arm, contrast=[-1.0, 1.0, 0.0])
    assert len(res3) == g and np.isfinite(res3["delta"]).any()

    # 3. All-NaN entire arm in plain=True (N > 256) de()
    n_big = 260
    grp_big = np.arange(n_big) % 2
    y_big = rng.normal(18.0, 0.5, size=(40, n_big))
    y_big[:, grp_big == 1] = np.nan
    with pytest.raises(ValueError, match="Contrast is not identifiable"):
        iceman.de(y_big, np.arange(40), grp=grp_big)

    # 4. Normal per-protein MNAR (some proteins all-NaN in arm 1) MUST remain untouched
    y_mnar = y.copy()
    y_mnar[: 15 * k, grp == 1] = np.nan
    res_mnar, _ = iceman.de(y_mnar, ids, grp=grp)
    assert len(res_mnar) == g
    assert (~res_mnar["obs_estimable"].iloc[:15]).all()
    assert (res_mnar["status"] == 0).all()

    # 5. Single all-NaN sample column when arm still has observed samples -> identifiable!
    y_one_col = y.copy()
    y_one_col[:, 0] = np.nan
    res_one, _ = iceman.de(y_one_col, ids, grp=grp)
    assert len(res_one) == g and np.isfinite(res_one["delta"]).all()

    # 6. All-NaN entire arm in glmm()
    cl = np.repeat(np.arange(8), 4)
    xg = np.column_stack([np.ones(32), (cl >= 4).astype(float)])
    yg = rng.normal(18.0, 0.5, size=(30, 32))
    yg_dead = yg.copy()
    yg_dead[:, xg[:, 1] == 1.0] = np.nan
    with pytest.raises(ValueError, match="Contrast is not identifiable"):
        iceman.glmm(yg_dead, xg, [0.0, 1.0], cl)
    # Rescaled nonzero contrast (including extreme subnormal) must remain scale-invariant
    for tiny in (1e-12, 1e-323):
        with pytest.raises(ValueError, match="Contrast is not identifiable"):
            iceman.glmm(yg_dead, xg, [0.0, tiny], cl)

    # Normal per-protein MNAR in glmm() remains untouched
    yg_mnar = yg.copy()
    yg_mnar[:5, xg[:, 1] == 1.0] = np.nan
    res_g, _ = iceman.glmm(yg_mnar, xg, [0.0, 1.0], cl)
    assert len(res_g) == 30 and np.isfinite(res_g["delta"]).any()

    if _has_native_r_pkg():
        r_code = """
library(iceman)
set.seed(2104)
g <- 40L; k <- 3L; n <- 16L
ids <- rep(seq_len(g), each = k)
grp <- c(rep(0, 8), rep(1, 8))
y <- matrix(rnorm(g * k * n, 18, 0.6), g * k, n)
y_dead <- y; y_dead[, grp == 1] <- NA_real_
e1 <- tryCatch({ iceman_de(y_dead, ids, group = grp); "" }, error = conditionMessage)
stopifnot(grepl("Contrast is not identifiable", e1, fixed = TRUE))

# Normal per-protein MNAR untouched
y_mnar <- y; y_mnar[seq_len(10L * k), grp == 1] <- NA_real_
r_mnar <- iceman_de(y_mnar, ids, group = grp)
stopifnot(nrow(r_mnar) == g, all(!r_mnar$obs_estimable[1:10]), all(r_mnar$status == 0L))

# GLMM all-NaN entire arm rejected
cl <- rep(seq_len(8L), each = 4L)
xg <- cbind(1, as.double(cl > 4L))
yg <- matrix(rnorm(30L * 32L, 18, 0.5), 30L, 32L)
yg_dead <- yg; yg_dead[, xg[, 2] == 1] <- NA_real_
e2 <- tryCatch({ iceman_glmm(yg_dead, xg, c(0, 1), cl); "" }, error = conditionMessage)
stopifnot(grepl("Contrast is not identifiable", e2, fixed = TRUE))
e3 <- tryCatch({ iceman_glmm(yg_dead, xg, c(0, 1e-12), cl); "" }, error = conditionMessage)
stopifnot(grepl("Contrast is not identifiable", e3, fixed = TRUE))
e4 <- tryCatch({ iceman_glmm(yg_dead, xg, c(0, 1e-323), cl); "" }, error = conditionMessage)
stopifnot(grepl("Contrast is not identifiable", e4, fixed = TRUE))
"""
        subprocess.run([RSCRIPT, "--vanilla", "-e", r_code], check=True, env=_r_env())


def test_linear_intensity_guard_in_de():
    """Defect 5: Regular de() rejects finite Y > 500 symmetrically in Python and R."""
    rng = np.random.default_rng(2105)
    y = rng.normal(20.0, 0.5, size=(60, 10))
    ids = np.repeat(np.arange(20), 3)
    grp = np.arange(10) % 2

    with pytest.raises(ValueError, match="Input intensities exceed 500"):
        iceman.de(np.exp2(y), ids, grp=grp)

    y_edge = y.copy()
    y_edge[0, 0] = 500.1
    with pytest.raises(ValueError, match="Input intensities exceed 500"):
        iceman.de(y_edge, ids, grp=grp)

    y_inf = y.copy()
    y_inf[0, 0] = np.inf
    with pytest.raises(ValueError, match=r"\+/-inf"):
        iceman.de(y_inf, ids, grp=grp)

    if _has_native_r_pkg():
        r_code = """
library(iceman)
set.seed(2105)
y <- matrix(rnorm(60L * 10L, 20, 0.5), 60L, 10L)
ids <- rep(seq_len(20L), each = 3L)
grp <- rep(0:1, 5L)
err <- tryCatch({ iceman_de(2^y, ids, group = grp); "" }, error = conditionMessage)
stopifnot(grepl("Input intensities exceed 500", err, fixed = TRUE))
"""
        subprocess.run([RSCRIPT, "--vanilla", "-e", r_code], check=True, env=_r_env())


def test_row_order_invariance_engine_version_and_large_n_load_shock():
    """Defect 6: Bit-exact row-order invariance in de/ptm, updated engine string, N>256 guard."""
    rng = np.random.default_rng(2106)
    cols_check = ["delta", "se", "lrt", "df_use", "p_bh", "q_bh", "p_dcov", "q_dcov"]

    # 1. de() row-order invariance across small N=14, streaming N=140, and plain N=260
    for n, g, k in [(14, 60, 3), (140, 80, 2), (260, 60, 2)]:
        ids = np.array([f"P{i:04d}" for i in np.repeat(np.arange(g), k)])
        grp = np.arange(n) % 2
        y = rng.normal(18.0, 0.7, size=(g * k, n))
        y[rng.random(y.shape) < 0.08] = np.nan

        res_sorted, diag = iceman.de(y, ids, grp=grp)
        assert diag["engine"] == f"ICEMAN-v{iceman.__version__}-pure-C99"

        perm_r = rng.permutation(len(ids))
        res_shuf, _ = iceman.de(y[perm_r], ids[perm_r], grp=grp)
        for col in cols_check:
            np.testing.assert_array_equal(res_sorted[col].to_numpy(), res_shuf[col].to_numpy())

        perm_c = rng.permutation(n)
        res_cperm, _ = iceman.de(y[perm_r][:, perm_c], ids[perm_r], grp=grp[perm_c])
        for col in cols_check:
            np.testing.assert_array_equal(res_sorted[col].to_numpy(), res_cperm[col].to_numpy())

        if n > 256:
            res_auto, diag_auto = iceman.de(y, ids, grp=grp, load_shock_guard="auto")
            assert not diag_auto["load_shock_active"]
            for col in cols_check:
                np.testing.assert_array_equal(res_sorted[col].to_numpy(), res_auto[col].to_numpy())

    # 2. ptm(joint=True) and ptm(joint=False) row-order invariance
    n_p, g_p, k_p = 14, 50, 2
    grp_p = np.arange(n_p) % 2
    sids = np.array([f"S{i:03d}" for i in np.repeat(np.arange(g_p), k_p)])
    hids = np.array([f"H{i:03d}" for i in np.repeat(np.arange(g_p), k_p)])
    hmap = {f"S{i:03d}": f"H{i:03d}" for i in range(g_p)}
    y_host = rng.normal(18.0, 0.6, size=(g_p * k_p, n_p))
    y_site = rng.normal(16.0, 0.5, size=(g_p * k_p, n_p)) + 0.4 * y_host
    y_site[rng.random(y_site.shape) < 0.06] = np.nan
    y_host[rng.random(y_host.shape) < 0.06] = np.nan

    pr_s = rng.permutation(len(sids))
    pr_h = rng.permutation(len(hids))
    for joint in (True, False):
        r1, _ = iceman.ptm(
            y_site, sids, grp_p, joint=joint,
            Y_global=y_host, global_protein_ids=hids, host_protein_ids=hmap,
        )
        r2, _ = iceman.ptm(
            y_site[pr_s], sids[pr_s], grp_p, joint=joint,
            Y_global=y_host[pr_h], global_protein_ids=hids[pr_h], host_protein_ids=hmap,
        )
        for col in ("delta", "se", "lrt", "p_bh", "q_bh", "q_dcov"):
            np.testing.assert_array_equal(r1[col].to_numpy(), r2[col].to_numpy())

    if _has_native_r_pkg():
        r_code = """
library(iceman)
set.seed(2106)
for (cfg in list(c(14L, 50L, 3L), c(140L, 60L, 2L), c(260L, 50L, 2L))) {
    n <- cfg[1]; g <- cfg[2]; k <- cfg[3]
    ids <- sprintf("P%04d", rep(seq_len(g), each = k))
    grp <- rep(0:1, length.out = n)
    y <- matrix(rnorm(g * k * n, 18, 0.7), g * k, n)
    y[runif(length(y)) < 0.08] <- NA_real_
    r1 <- iceman_de(y, ids, group = grp)
    pr <- sample(length(ids))
    r2 <- iceman_de(y[pr, , drop = FALSE], ids[pr], group = grp)
    stopifnot(identical(r1$delta, r2$delta), identical(r1$p_bh, r2$p_bh), identical(r1$q_dcov, r2$q_dcov))
    if (n > 256L) {
        r3 <- iceman_de(y, ids, group = grp, load_shock_guard = "auto")
        stopifnot(identical(r1$delta, r3$delta), identical(r1$p_bh, r3$p_bh), identical(r1$q_dcov, r3$q_dcov))
    }
}
n <- 14L; g <- 45L; k <- 2L
grp <- rep(0:1, length.out = n)
sids <- sprintf("S%03d", rep(seq_len(g), each = k))
hids <- sprintf("H%03d", rep(seq_len(g), each = k))
hmap <- setNames(sprintf("H%03d", seq_len(g)), sprintf("S%03d", seq_len(g)))
yh <- matrix(rnorm(g * k * n, 18, 0.6), g * k, n)
ys <- matrix(rnorm(g * k * n, 16, 0.5), g * k, n) + 0.4 * yh
pr_s <- sample(length(sids)); pr_h <- sample(length(hids))
for (jt in c(TRUE, FALSE)) {
    p1 <- iceman_ptm(ys, sids, grp, joint = jt, Y_global = yh, global_protein_ids = hids, host_protein_ids = hmap)
    p2 <- iceman_ptm(ys[pr_s, , drop = FALSE], sids[pr_s], grp, joint = jt,
                     Y_global = yh[pr_h, , drop = FALSE], global_protein_ids = hids[pr_h], host_protein_ids = hmap)
    stopifnot(identical(p1$delta, p2$delta), identical(p1$p_bh, p2$p_bh), identical(p1$q_dcov, p2$q_dcov))
}
"""
        subprocess.run([RSCRIPT, "--vanilla", "-e", r_code], check=True, env=_r_env())


def test_c99_hardening_glmm_precursor_stream_and_high_p_glmm():
    """Defect 7: Streaming DPC dispatch (M>2000, N>=80) and heap-backed high-P GLMM work cleanly."""
    rng = np.random.default_rng(2107)
    # 1. glmm_precursor with M=2400, N=84 triggers streaming DPC path
    g, k, n = 400, 6, 84
    ids = np.repeat(np.arange(g), k)
    cl = np.repeat(np.arange(21), 4)
    grp = (cl >= 10).astype(float)
    x = np.column_stack([np.ones(n), grp])
    y = rng.normal(18.0, 0.5, size=(g * k, n))
    y[rng.random(y.shape) < 0.12] = np.nan

    res = iceman.glmm_precursor(y, ids, x, [0.0, 1.0], cl)
    assert len(res.table) == g
    assert np.isfinite(res.beta).sum() > g * 0.9
    if RSCRIPT:
        ok_i = int(np.flatnonzero(res.table["status"].to_numpy() == 0)[0])
        script = iceman.export_r_receipt("glmm_precursor", y, ids, x, [0.0, 1.0], cl, idx=ok_i)
        ver = iceman.verify_r_receipt(script, rscript_bin=RSCRIPT)
        assert ver["passed"], ver["log"]

    # 2. High-P (P=20 > 16 heap path) q=2 GLMM
    n2, p2 = 60, 20
    cl2 = np.repeat(np.arange(15), 4)
    x2 = np.column_stack([np.ones(n2), rng.normal(0.0, 0.3, size=(n2, p2 - 1))])
    z2 = np.column_stack([np.ones(n2), np.tile([-1.5, -0.5, 0.5, 1.5], 15)])
    c2 = np.zeros(p2)
    c2[1] = 1.0
    y2 = rng.normal(15.0, 0.5, size=(12, n2))
    y2[rng.random(y2.shape) < 0.05] = np.nan
    df2, _ = iceman.glmm(y2, x2, c2, cl2, Z=z2)
    assert len(df2) == 12
    assert np.isfinite(df2["delta"]).any()


def test_cross_platform_portability_and_manifest(monkeypatch, tmp_path):
    """Defect 8: CI workflow, setup.py, xic.py, _engine_v8.py, pyproject.toml, Makevars*."""
    # 1. 20/20 native/ vs r/src/ SHA-256 identity
    def manifest(folder: Path, skip: str) -> dict[str, str]:
        return {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.glob("*.[ch]")
            if p.name != skip
        }

    nat = manifest(REPO_ROOT / "native", "iceman_xic.c")
    rsrc = manifest(REPO_ROOT / "r" / "src", "iceman_r_bridge.c")
    assert len(nat) == 20 and nat == rsrc

    # 2. ci.yml avoids unescaped ${{ github.workspace }} in Python strings and cd /tmp
    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert '"${{ github.workspace }}' not in ci_text
    assert 'os.environ["GITHUB_WORKSPACE"]' in ci_text
    assert 'cd "$RUNNER_TEMP"' in ci_text
    assert "cd /tmp" not in ci_text
    assert "msys2/setup-msys2" in ci_text

    # 3. pyproject.toml has Windows classifier
    pyproj = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "Operating System :: Microsoft :: Windows" in pyproj

    # 4. Makevars & Makevars.win list all direct + transitive local headers
    def scan_headers(c_file: Path, src_dir: Path) -> set[str]:
        found: set[str] = set()
        queue = [c_file]
        while queue:
            cur = queue.pop()
            for hdr in re.findall(r'#include\s+"(iceman_[^"]+\.h)"', cur.read_text(encoding="utf-8")):
                if hdr not in found:
                    found.add(hdr)
                    hdr_path = src_dir / hdr
                    if hdr_path.is_file():
                        queue.append(hdr_path)
        return found

    r_src = REPO_ROOT / "r" / "src"
    expected_deps = {
        "iceman_ice.o": scan_headers(r_src / "iceman_ice.c", r_src),
        "iceman_v4.o": scan_headers(r_src / "iceman_v4.c", r_src),
        "iceman_r_bridge.o": scan_headers(r_src / "iceman_r_bridge.c", r_src),
    }
    for mv_name in ("Makevars", "Makevars.win"):
        mv_text = (r_src / mv_name).read_text(encoding="utf-8")
        for obj, hdrs in expected_deps.items():
            m = re.search(rf"^{re.escape(obj)}:\s*(.+)$", mv_text, re.MULTILINE)
            assert m is not None, f"{mv_name} missing {obj}"
            listed = set(m.group(1).split())
            assert hdrs <= listed, f"{mv_name} {obj} missing {sorted(hdrs - listed)}"

    # 5. xic.py candidate list includes iceman_xic.dll and calls add_dll_directory on win32
    from iceman import xic as xic_mod
    cands = [p.name for p in xic_mod._default_lib_candidates()]
    assert "iceman_xic.dll" in cands

    # 6. _engine_v8._load_cdll calls os.add_dll_directory on win32
    from iceman import _engine_v8 as eng_mod
    added_dirs: list[str] = []
    fake_dll = tmp_path / "iceman_ice.dll"
    fake_dll.write_bytes(b"")
    monkeypatch.setattr(eng_mod.sys, "platform", "win32")
    monkeypatch.setattr(eng_mod.os, "add_dll_directory", lambda d: (added_dirs.append(d), d)[1], raising=False)
    monkeypatch.setattr(eng_mod.ctypes, "CDLL", lambda p: f"LOADED:{p}")
    assert eng_mod._load_cdll(str(fake_dll)) == f"LOADED:{fake_dll}"
    assert added_dirs == [str(tmp_path)]

    # 7. setup.py win32/darwin compile flags and get_outputs includes *_v41.h
    import types
    if importlib.util.find_spec("setuptools") is None:
        st_mod = types.ModuleType("setuptools")
        st_mod.Distribution = object
        st_mod.setup = lambda **kw: None
        st_cmd = types.ModuleType("setuptools.command")
        st_bpy = types.ModuleType("setuptools.command.build_py")
        st_bpy.build_py = object
        monkeypatch.setitem(sys.modules, "setuptools", st_mod)
        monkeypatch.setitem(sys.modules, "setuptools.command", st_cmd)
        monkeypatch.setitem(sys.modules, "setuptools.command.build_py", st_bpy)

    spec = importlib.util.spec_from_file_location("iceman_setup_mod", REPO_ROOT / "setup.py")
    assert spec is not None and spec.loader is not None
    setup_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(setup_mod)

    monkeypatch.setattr(setup_mod.sys, "platform", "win32")
    monkeypatch.setenv("CC", "ccache gcc")
    monkeypatch.delenv("ICEMAN_NO_OPENMP", raising=False)
    cmd_win = setup_mod._build_compile_command(
        REPO_ROOT / "native" / "iceman_ice.c", tmp_path / "iceman_ice.dll", REPO_ROOT / "native"
    )
    assert cmd_win[:2] == ["ccache", "gcc"]
    assert "-static-libgcc" in cmd_win and "-lgomp" in cmd_win and "-lpthread" in cmd_win
    setup_src = (REPO_ROOT / "setup.py").read_text(encoding="utf-8")
    assert 'iceman_*_v41.h' in setup_src and setup_src.count('iceman_*_v41.h') >= 2
