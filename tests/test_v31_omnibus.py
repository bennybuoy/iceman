"""Joint contrast calibration and independent base R references."""
import os
import subprocess
import sys

sys.modules["scipy"] = None

import numpy as np
import pytest

import iceman


L = np.array([[-1., 1., 0.], [-1., 0., 1.]])


def _panel():
    rng = np.random.default_rng(71)
    x = np.tile(np.eye(3), (10, 1))
    ids = np.repeat(np.arange(90), 3)
    y = rng.normal(15, 1, (90, 1))[ids] + rng.normal(0, .4, (270, 30))
    y[:60] += x[:, 1]
    y[rng.random(y.shape) < .08] = np.nan
    return y, x, ids


@pytest.mark.skipif("ICEMAN_RSCRIPT" not in os.environ, reason="requires base R")
def test_ols_and_squared_t(tmp_path):
    rng = np.random.default_rng(315)
    x = np.c_[np.ones(45), rng.normal(size=(45, 4))]
    y = rng.normal(size=(100, 45))
    np.column_stack((x, y.T)).tofile(tmp_path/"data")
    code = """
    z <- matrix(readBin("data","double",45*105),45,byrow=TRUE)
    x <- z[,1:5]
    ref <- apply(z[,-(1:5)],2,function(y) {
        full <- lm(y ~ x - 1)
        null <- lm(y ~ x[,1:2] - 1)
        a <- anova(null,full)
        c(a[2,5],a[2,6],coef(summary(full))[5,3]^2,coef(summary(full))[5,4])
    })
    writeBin(as.double(t(rbind(ref,p.adjust(ref[2,],"BH"),p.adjust(ref[4,],"BH")))), "ref")
    """
    subprocess.run([os.environ["ICEMAN_RSCRIPT"], "--vanilla", "-e", code],
                   cwd=tmp_path, check=True)
    a = iceman.omnibus(y, x, np.eye(5)[2:], moderate=False)
    b = iceman.omnibus(y, x, np.eye(5)[-1], moderate=False)
    ref = np.fromfile(tmp_path/"ref").reshape(6, -1)
    values = np.array([a.F_stat, a.p_value, b.F_stat, b.p_value, a.q_bh, b.q_bh])
    print("OLS errors", np.max(abs(values-ref), axis=1))
    np.testing.assert_allclose(values, ref, rtol=0, atol=1e-13)
    assert a.valid.all() and (a.df2 == 40).all() and a.rank == 3


@pytest.mark.parametrize("precursor", [False, True])
def test_invariance(precursor):
    y, x, ids = _panel()
    ids = ids if precursor else None
    rng = np.random.default_rng(151)
    a = iceman.omnibus(y, x, L, ids)
    assert isinstance(a, iceman.OmnibusResult) and sys.modules["scipy"] is None
    assert a.valid.all() and (a.df1 == 2).all()
    if precursor:
        assert (a.q_bh[:20] <= .05).sum() >= 18
        assert np.all(a.diagnostics["d0"] > 0)
    P = np.eye(3) + rng.normal(0, .2, (3, 3))
    A = np.array([[1., -.8], [1.2, .6]])
    j = rng.permutation(len(x))
    for key, args in [("design", (y, x@P, L@P)), ("rows", (y, x, A@L)),
                      ("samples", (y[:, j], x[j], L))]:
        b = iceman.omnibus(*args, ids)
        u, v = [fit.to_frame().to_numpy(float) for fit in (a, b)]
        print("invariance", precursor, key, np.max(abs(u-v)))
        np.testing.assert_allclose(u, v, atol=1e-12, rtol=0)


def test_precursor_native_lr_and_anchor():
    y, x, ids = _panel()
    one = iceman.omnibus(y, x, L[0]*3, ids)
    ref, _ = iceman.de(y, ids, design_matrix=x, contrast=L[0])
    np.testing.assert_array_equal(one.F_stat, ref.lrt)
    np.testing.assert_array_equal(one.p_value, ref.p_bh)
    a, b = [iceman.omnibus(y, x, L, ids, calibration_contrast=k*L[0])
            for k in (1, 7)]
    np.testing.assert_array_equal(a.F_stat, b.F_stat)


def test_middle_peak():
    rng = np.random.default_rng(412)
    x = np.repeat(np.eye(3), 18, axis=0)
    y = rng.normal(.8, .7, (600, 1)) + rng.normal(0, .5, (600, 54))
    y[:100] += 1.2*x[:, 1]
    y[rng.random(y.shape) > 1/(1+np.exp(-.7-y))] = np.nan
    a = iceman.omnibus(y, x, L)
    d = a.diagnostics
    assert d["curve_code"] == 1 and d["s0_sq"] > 0 and d["d0"] > 0
    assert abs(d["slope"]-1) < .25
    power = np.mean(a.q_bh[:100] <= .05)
    null = np.mean(a.p_value[100:] <= .05)
    print("peak", power, null, d)
    assert power > .85 and .015 < null < .09
    b = iceman.omnibus(y, x, L, dpc=[.7, 1, 0], adjust="bh")
    assert np.isnan(b.q_dcov).all() and b.diagnostics["curve_code"] == -1
    assert np.mean(b.q_bh[:100] <= .05) > .85


def test_guards():
    y, x, ids = _panel()
    for prot in (None, ids):
        for yy, xx, ll in [(y, x, L*0), (y, x, L[[1, 1]]), (y, x*[0, 1, 1], L),
                           (y*np.nan, x, L), (y, x, L*np.nan), (np.full_like(y, np.inf), x, L)]:
            with pytest.raises(ValueError):
                iceman.omnibus(yy, xx, ll, prot)
    with pytest.raises(ValueError):
        iceman.omnibus(y, x, L, moderate=False)
    with pytest.raises(ValueError):
        iceman.omnibus(y, x, L, dpc=[0, -1, 0])
    with pytest.raises(ValueError):
        iceman.omnibus(np.broadcast_to(1., (65536, 32768)), x, L)
    y[0], y[1], y[2, ::3] = 3, np.nan, np.nan
    a = iceman.omnibus(y, x, L)
    assert not a.valid[:3].any() and np.isnan(a.F_stat[:3]).all()
    assert (a.p_value[:3] == 1).all() and (a.q_bh[:3] == 1).all() and (a.q_dcov[:3] == 1).all()


def test_continuous_design():
    rng = np.random.default_rng(151)
    x = np.column_stack([np.ones(36), rng.normal(size=(36, 3))])
    rows = np.eye(4)[2:]
    ids = np.repeat(np.arange(40), 3)
    y = rng.normal(15, 1, (40, 1))[ids] + rng.normal(0, .4, (120, 36))
    y[rng.random(y.shape) < .09] = np.nan
    P = np.eye(4) + rng.normal(0, .2, (4, 4))
    A = rng.normal(size=(2, 2))
    j = rng.permutation(len(x))
    for prot in (None, ids):
        a = iceman.omnibus(y, x, rows, prot)
        b = iceman.omnibus(y[:, j], x[j]@P, A@rows@P, prot)
        u, v = [fit.to_frame().to_numpy(float) for fit in (a, b)]
        print("continuous", prot is not None, np.nanmax(abs(u-v)))
        np.testing.assert_allclose(u, v, atol=1e-12, rtol=0)


@pytest.mark.skipif("ICEMAN_RSCRIPT" not in os.environ, reason="requires installed R package")
def test_censored_parity(tmp_path):
    y, x, ids = _panel()
    y[:3] = 10
    y.tofile(tmp_path/"data")
    curves = np.column_stack((np.linspace(-8., -7., 30), np.full(30, .6), np.full(30, .03)))
    curves.tofile(tmp_path/"curves")
    code = """
    library(iceman)
    y <- matrix(readBin("data","double",270*30),270,byrow=TRUE)
    curves <- matrix(readBin("curves","double",30*3),30,byrow=TRUE)
    x <- diag(3)[rep(1:3,10),]
    L <- rbind(c(-1,1,0),c(-1,0,1))
    ids <- rep(0:89,each=3)
    fits <- list(iceman_omnibus(y,x,L),iceman_omnibus(y,x,L,dpc=curves),
                 iceman_omnibus(y,x,L,ids,calibration_contrast=L[1,]),
                 iceman_omnibus(y,x,L[1,],ids))
    for (i in seq_along(fits))
        writeBin(as.double(as.matrix(fits[[i]])),paste0("ref",i))
    """
    subprocess.run([os.environ["ICEMAN_RSCRIPT"], "--vanilla", "-e", code],
                   cwd=tmp_path, check=True)
    fits = [iceman.omnibus(y, x, L), iceman.omnibus(y, x, L, dpc=curves),
            iceman.omnibus(y, x, L, ids, calibration_contrast=L[0]),
            iceman.omnibus(y, x, L[0], ids)]
    for i, fit in enumerate(fits, 1):
        assert not fit.valid[0] and np.isnan(fit.F_stat[0]) and fit.valid[-1]
        frame = fit.to_frame()
        a = frame.to_numpy(float)
        b = np.fromfile(tmp_path/f"ref{i}").reshape(a.shape, order="F")
        flips = np.sum((a[:, 5:7] <= .05) != (b[:, 5:7] <= .05))
        print("censored", i, len(a), np.nanmax(abs(a-b)), flips)
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)
        assert flips == 0
