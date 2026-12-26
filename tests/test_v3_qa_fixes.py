"""Regression fixtures for the v3 numerical and binding audit."""
from pathlib import Path
import re

import numpy as np
import pytest

import iceman
from iceman._engine_v8 import LIB, _v2_call


def test_glmm_coordinates():
    rng = np.random.default_rng(4)
    ids = np.arange(40) // 2
    x = np.c_[np.ones(40), np.arange(40) % 2]
    c = np.array([0., 1.])
    y = rng.normal(size=(20, 40)) + x[:, 1] + 5
    a, meta = iceman.glmm(y, x, c, ids, dpc=[0, 1, 1])
    assert meta["masked"] == 0 and (a.q_bh <= .05).sum() == 17
    cols = ["delta", "se", "df", "t_stat", "p_bh", "q_bh"]
    for transform in [np.diag([1, k]) for k in (1, .1, .01, .001)] + [
            np.array([[2., -.3], [1., 1.]]), np.array([[-3., 2.], [.4, -.5]])]:
        b, diag = iceman.glmm(y, x @ transform, c @ transform, ids, dpc=[0, 1, 1])
        assert diag["masked"] == 0
        assert (a.q_bh <= .05).equals(b.q_bh <= .05)
        assert np.max(np.abs((a[cols] - b[cols]).values)) < 1e-11
    y[rng.random(y.shape) < .25] = np.nan
    ix = rng.permutation(40)
    for dpc in (None, [0, 1, 1]):
        a, m = iceman.glmm(y, x, c, ids, dpc=dpc)
        b, h = iceman.glmm(y[:, ix], x[ix], c, ids[ix], dpc=dpc)
        assert a.equals(b)
        np.testing.assert_array_equal(m["dpc"][ix], h["dpc"])

    # A continuous nuisance term tests rotations within the null space.
    design = np.c_[x, rng.normal(size=40)]
    transform = rng.normal(size=(3, 3))
    c = np.r_[c, 0]
    a, _ = iceman.glmm(y, design, c, ids, dpc=[0, 1, 1])
    b, _ = iceman.glmm(y, design @ transform, c @ transform, ids, dpc=[0, 1, 1])
    assert np.max(np.abs((a[cols] - b[cols]).values)) < 1e-11


def test_csva_auto_link():
    rng = np.random.default_rng(81)
    y = rng.normal(size=(140, 40)) + rng.normal(size=(140, 1))
    y[rng.random(y.shape) > 1 / (1 + np.exp(-y))] = np.nan
    x = np.c_[np.ones(40), np.arange(40) % 2]
    a, meta = iceman.csva(y, x, [0, 1])
    # The common curve solves the three leave-one-out balancing equations.
    dpc = meta["dpc"]
    np.testing.assert_array_equal(dpc, np.tile(dpc[0], (len(x), 1)))
    alpha, slope, ceiling = dpc[0]
    seen = np.isfinite(y)
    freq = (seen.sum(axis=1, keepdims=True) - seen) / (len(x)-1)
    residual = np.where(seen, 1 + np.exp(-alpha-slope*y), 0) - ceiling
    for power in (1, 2, 3):
        assert abs(np.mean(residual * freq**power)) < 1e-13
    b, other = iceman.csva(y, x, [0, 1], dpc=dpc)
    np.testing.assert_array_equal(meta["factors"], other["factors"])
    assert a.equals(b)


@pytest.mark.parametrize("curve", [[0, 0, 1], [0, 0, .8], [0, 1, 1]])
def test_retained_wls(curve):
    x = np.repeat(np.eye(3), 20, axis=0)
    z = np.tile(np.arange(20) % 2, 3)
    y = np.linspace(-1, 1, 100)[:, None]*z + x @ np.arange(3)
    v = np.tile([.2, 1., 1., .2, .2, 1.], (100, 10))
    a, m = iceman.csva(y, x, [-1, 1, 0], mode="strict_orthogonal",
                        dpc=curve, sigma2=v)
    assert m["k_hat"] == 1
    design = np.c_[x, m["factors"]]
    sd = np.sqrt(v[0, :, None])
    ref = np.linalg.lstsq(design/sd, y.T/sd, rcond=None)[0]
    assert np.max(abs(a.delta.values - (ref[1]-ref[0]))) < 1e-12


def test_om_units():
    x = np.c_[np.ones(9)/3, np.repeat([1, 1, -2], 3)/np.sqrt(18)]
    v = np.repeat([-1., 1., 0.], 3)
    y = np.repeat([.5, 1., -.8], 3) + np.tile([0., .2, .1], 3)
    results = []
    for s in (.5, 1., 2.):
        out, meta = np.zeros(3), np.zeros(2)
        _v2_call(LIB.ice_om_project_c, 0, 1, 9, 2, 0, x, v, s*y,
                 np.ones(9, "i"), np.eye(9)*.05*s*s, np.ones(1), np.ones(1),
                 np.array([.2*s*s]), np.full(9, .7), np.full(9, .6/s), None, out, meta)
        assert out[2] == 1 and out[0] > 0 and meta.tolist() == [1, 1]
        results.append(out)
    assert np.max(np.ptp(results, axis=0)) < 1e-12


@pytest.mark.parametrize("n", [12, 132])
def test_singleton_covariance(n):
    y = np.random.default_rng(14).normal(size=(60, n))
    def run(scale=1., mode=0., cov=None):
        profile = dict(iota=np.full_like(y, .2), background=np.ones_like(y),
                       omega=np.eye(n) if cov is None else cov,
                       scale=np.full_like(y, scale), mode=np.full(n, mode), kappa=.5)
        return iceman.de(y, np.arange(60), np.arange(n) % 2,
                         plex_codes=np.arange(n)//6, isolation_interference=profile)
    a, m = run()
    b, _ = run(10)
    assert m["gamma_scale"] == 1 and (b.se > a.se).all()
    assert run(mode=.1)[0].se.notna().all()
    for cov in (-np.eye(n), np.eye(n) + np.eye(n, k=1)):
        with pytest.raises(ValueError, match="covariance"):
            run(cov=cov)
    with pytest.raises(ValueError, match="covariance"):
        run(mode=10.)


def test_bridge_single_arm():
    y = np.array([[2., np.nan, np.nan, np.nan], [2., 1., np.nan, np.nan]])
    a, d = iceman.bridge_tmt(y, [0, 1, 0, 1], [1], [0, 0, 1, 1], [0]*4)
    assert a.n_obs_clinical.tolist() == [1, 2]
    assert d["ms1_missing"].tolist() == [1, 1]
    assert d["reporter_missing"].tolist() == [1, 0]


def test_rollup_bypass():
    y = np.arange(1., 121.).reshape(40, 3)
    ids = np.arange(40)//2
    for kw in (dict(kappa=0), dict()):
        with pytest.raises(ValueError):
            iceman.rollup_tmt_psms(y, ids, ids, rt=[1], **kw)
    with pytest.raises(ValueError):
        iceman.rollup_tmt_psms(y[:, :1], ids, ids)
    a, _, p = iceman.rollup_tmt_psms(y, ids, ids, np.full(40, .5), kappa=0)
    np.testing.assert_allclose(a, np.log2(y[::2]+y[1::2]))
    assert not p["omega"].any() and not p["iota"].any()


def test_de_boundary():
    rng = np.random.default_rng(14)
    y = np.outer(rng.normal(size=150), rng.normal(size=22)) + rng.normal(size=(150, 22))*.1
    for n in (21, 22):
        args = y[:, :n], np.arange(150), np.arange(n) % 2
        a, d = iceman.de(*args, csva="auto", dpc=[2, 0, 1], sigma2=.01)
        assert d["csva_df_perp"] == n-2 and d["csva_guard_triggered"] == (n < 22)
        if n == 21:
            assert a.equals(iceman.de(*args)[0])
        else:
            assert d["csva_k_hat"] > 0


def test_native_index_width_and_failed_worker():
    # Avoid allocating a >16 GiB dense matrix in CI. The standalone
    # sanitizer harness additionally injects a failed worker allocation.
    native = Path(__file__).resolve().parents[1]/"native"
    for header in ("iceman_isopure_v2.h", "iceman_wposs_v2.h"):
        assert not re.search(r"\b[AV]\[\w+\s*\*\s*[cn]\b", (native/header).read_text())
    src = (native/"iceman_ice.c").read_text().split("static int consensus_shorth(")[1]
    assert re.search(r"if\s*\(!x\)\s*\{\s*ref\[i\]\s*=\s*NAN", src.split("ref[i]=m")[0])
