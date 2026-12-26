"""Orthogonal ICE regression checks with binary64 transfers to native R."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

import iceman
from iceman import _engine_v8 as engine


def assay(n, g, k=5):
    # Scout generator. Detection is decided before the paired loading perturbation.
    rng = np.random.default_rng(514 + n)
    ids = np.repeat(np.arange(g), k)
    group = np.arange(n) % 2
    y = rng.normal(0, .22, (k*g, n))
    y += rng.normal(18, 1.4, g)[ids, None] + rng.normal(0, .45, (k*g, 1))
    y += rng.normal(0, .38, (g, n))[ids] + .24*(ids[:, None] % 10 == 0)*group
    detect = y + rng.logistic(scale=.75, size=y.shape)
    cut = detect.size * 2 // 5
    y[detect < np.partition(detect.ravel(), cut)[cut]] = np.nan
    assert np.isnan(y).sum() == cut
    return y, ids, group, rng.normal(0, .7, n)


def _resolve_rscript():
    rscript = os.environ.get("ICEMAN_RSCRIPT") or shutil.which("Rscript")
    if not rscript:
        return None
    if os.environ.get("ICEMAN_RSCRIPT"):
        return rscript
    # Distinguish genuinely absent installation (skip) from installed-but-broken package (fail loudly).
    chk = subprocess.run(
        [rscript, "--vanilla", "-e", "cat(if (nzchar(system.file(package='iceman'))) 'INSTALLED' else 'ABSENT')"],
        capture_output=True, text=True,
    )
    if chk.returncode != 0:
        raise RuntimeError(f"Rscript probe failed (rc={chk.returncode}): {chk.stderr.strip()}")
    out = chk.stdout.strip()
    if out == "ABSENT":
        return None
    if out == "INSTALLED":
        return rscript
    raise RuntimeError(f"Unexpected Rscript probe output: {out!r} (stderr={chk.stderr.strip()!r})")


def r_fit(path, y, ids, group, columns, threads=2):
    rscript = _resolve_rscript()
    if not rscript:
        pytest.skip("Native R iceman package not available (set ICEMAN_RSCRIPT and R_LIBS)")
    y.tofile(path/"y")
    ids.astype(float).tofile(path/"ids")
    group.astype(float).tofile(path/"group")
    m, n = y.shape
    code = f"""
    library(iceman)
    y <- matrix(readBin("y", "double", {m*n}), {m}, byrow=TRUE)
    id <- readBin("ids", "double", {m})
    group <- readBin("group", "double", {n})
    a <- iceman_de(y, id, group=group)
    keys <- strsplit("{' '.join(columns)}", " ")[[1]]
    writeBin(as.double(t(as.matrix(a[keys]))), "fit")
    """
    subprocess.run([rscript, "--vanilla", "-e", code], cwd=path,
                   env=dict(os.environ, OMP_NUM_THREADS=str(threads)), check=True)
    return np.fromfile(path/"fit").reshape(-1, len(columns))


def paired(path, y, ids, group, label):
    frame, diag = iceman.de(y, ids, group)
    n = len(group)
    a = frame.to_numpy(dtype=float)
    b = r_fit(path, y, ids, group, frame.columns)
    assert a.shape == b.shape
    for j, name in enumerate(frame.columns):
        np.testing.assert_allclose(a[:, j], b[:, j], rtol=0, atol=1e-12, err_msg=name)
        if name in ("q_bh", "q_dcov"):
            np.testing.assert_array_equal(a[:, j] <= .05, b[:, j] <= .05)
    print(f"{label} N={n} retained={len(frame)} columns={a.shape[1]} "
          f"Python/R max_abs={np.nanmax(abs(a-b))} call_flips=0")
    return frame, diag


def metrics(frame):
    null = frame.protein_id.to_numpy() % 10 != 0
    t = np.sign(frame.delta) * np.sqrt(frame.lrt)
    mean = t[null].mean()
    print(f"null_t_mean={mean:.12g} finite_null={t[null].count()}", end=" ")
    for key in ("q_bh", "q_dcov"):
        called = frame[key] <= .05
        fp = (called & null).sum()
        print(f"{key} FP/calls={fp}/{called.sum()} FDP={fp/max(1,called.sum()):.6f}", end=" ")
    print()
    return mean


@pytest.mark.parametrize("n", [16, 28, 29, 64, 99, 100, 128, 129, 200, 400])
def test_two_arm_parity_and_thresholds(n, tmp_path, monkeypatch):
    # Keep enough complete proteins for the df > 25 boundary at 29 runs.
    if n in (99, 100):
        # Use complete rows so filtering cannot move G below 500.
        ids, group = np.arange(500), np.arange(n) % 2
        y = np.random.default_rng(514 + n).normal(18, .5, (500, n))
    else:
        y, ids, group, _ = assay(n, 100)
    seen = set()
    original = engine._v2_call

    def observe(fn, *args):
        seen.add(fn.__name__)
        if fn is engine.LIB.ice_ortho_lrt:
            assert (args[-1] is not None) == (n > 28)
        return original(fn, *args)

    monkeypatch.setattr(engine, "_v2_call", observe)
    paired(tmp_path, y, ids, group, "two-arm")
    assert {"ortho_disp", "ice_ortho_lrt"} <= seen
    assert ("ice_ortho_norm" in seen) == (n > 128)
    assert ("ortho_sparse" in seen) == (n == 100)


def test_singleton_consensus_uses_all_profiles():
    y, ids, _, _ = assay(400, 100, 1)
    counts = np.ones_like(ids)
    shifts = engine.pairwise_mode_sync_sym(y, counts, min_k=3, shorth_frac=.35)
    assert np.ptp(shifts) > 0
    np.testing.assert_array_equal(
        shifts, engine.pairwise_mode_sync_sym(y, counts, min_k=1, shorth_frac=.35))


def test_tied_prefixes_and_singletons(tmp_path):
    y, ids, group, _ = assay(400, 80, 1)
    y[:, 2] = y[:, 0]
    y[:6, :15] = np.nan
    np.testing.assert_array_equal(engine._run_order(y), np.lexsort(y[::-1]))
    _, diag = paired(tmp_path, y, ids, group, "singleton")
    assert diag["stored_factor_slots"] == 0


@pytest.mark.parametrize("n", [16, 200])
def test_threads(n, tmp_path):
    y, ids, group, _ = assay(n, 80)
    cols = iceman.de(y, ids, group)[0].columns
    code = """
import sys
sys.modules['scipy'] = None
from test_ortho_ice_v4 import assay, iceman
y, ids, group, _ = assay(int(sys.argv[1]), 80)
iceman.de(y, ids, group)[0].to_numpy(float).tofile(sys.argv[2])
"""
    for threads in (1, 2):
        env = dict(os.environ, OMP_NUM_THREADS=str(threads), PYTHONPATH=os.pathsep.join(sys.path))
        subprocess.run([sys.executable, "-c", code, str(n), str(tmp_path/"python")],
                       env=env, check=True)
        py = np.fromfile(tmp_path/"python").reshape(-1, len(cols))
        r = r_fit(tmp_path, y, ids, group, cols, threads)
        if threads == 1:
            first = py, r
        else:
            np.testing.assert_array_equal(first[0], py)
            np.testing.assert_array_equal(first[1], r)
    print(f"N={n} Python and R threads=1,2 max_abs=0.0")


def test_shared_source_manifest():
    root = Path(__file__).resolve().parents[1]

    def hashes(directory, exclude):
        return {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                for f in directory.glob("*.[ch]") if f.name != exclude}

    native = hashes(root/"native", "iceman_xic.c")
    assert len(native) == 20
    assert {"iceman_ortho_norm_v4.h", "iceman_ortho_score_v4.h",
            "iceman_moments_v41.h", "iceman_profile_v41.h"} <= native.keys()
    assert native == hashes(root/"r/src", "iceman_r_bridge.c")


@pytest.mark.parametrize("n,g,k", [(200, 1000, 5), (400, 1000, 5), (400, 5000, 1)])
def test_biobank_loading(n, g, k, tmp_path, monkeypatch):
    seen = set()
    original = engine._v2_call

    def observe(fn, *args):
        if fn is engine.LIB.ice_ortho_lrt:
            assert args[-1] is not None and np.any(args[-1] > 25)
        seen.add(fn.__name__)
        return original(fn, *args)

    monkeypatch.setattr(engine, "_v2_call", observe)
    y, ids, group, offsets = assay(n, g, k)
    shifted = y + offsets
    assert .55 < offsets.std() < .85
    print(f"seed={514+n} proteins={g} K={k} ions={g*k} MNAR={np.isnan(y).mean()} "
          f"loading_sd={offsets.std()} range=[{offsets.min()}, {offsets.max()}]")
    np.testing.assert_array_equal(engine._run_order(y, True), engine._run_order(shifted, True))
    fits = []
    for label, data in (("base", y), ("shifted", shifted)):
        seen.clear()
        frame, _ = paired(tmp_path, data, ids, group, label)
        assert {"ice_ortho_norm", "ortho_disp", "ice_ortho_lrt",
                "ortho_sparse", "ice_ortho_np"} <= seen
        mean = metrics(frame)
        assert abs(mean) < .1
        truth = frame.protein_id % 10 == 0
        for key in ("q_bh", "q_dcov"):
            calls = frame[key] <= .05
            assert (calls & truth).sum() >= .7 * (g // 10)
            assert (calls & ~truth).sum() / calls.sum() < .05
        fits.append((frame, mean))
    (a, ma), (b, mb) = fits
    np.testing.assert_array_equal(a.protein_id, b.protein_id)
    np.testing.assert_allclose(a.delta, b.delta, rtol=0, atol=1e-12)
    assert abs(ma-mb) <= 1e-12
    for key in ("q_bh", "q_dcov"):
        np.testing.assert_array_equal(a[key] <= .05, b[key] <= .05)
    print(f"N={n} offset max_delta={abs(a.delta-b.delta).max()} "
          f"abs_null_t_change={abs(ma-mb)} call_flips=0")
