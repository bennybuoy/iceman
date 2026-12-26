"""Censored mixed model API, deterministic reductions and installed-R parity."""
import json
import os
import subprocess

import numpy as np
import pytest

import iceman


def assay():
    rng = np.random.default_rng(571)
    ids = np.repeat(np.arange(12), 4)
    x = np.column_stack((np.ones(48), np.tile([-1.5, -.5, .5, 1.5], 12)))
    intercept, slope = rng.normal(size=(2, 48, 12))
    y = .6*intercept[:, ids] + .2*(intercept + slope)[:, ids]*x[:, 1]
    y += .45*rng.normal(size=y.shape)
    y[:10] += 1.5*x[:, 1]
    y[rng.random(y.shape) > 1/(1+np.exp(-2-y))] = np.nan
    y[-1] = np.nan
    return y, x, ids


def model(case, y, x, ids):
    kw = dict(dpc=[2, 1, 1])
    if case == "auto":
        kw = {}
    if case == "slope":
        kw["Z"] = x
    if case == "nested":
        kw.update(batch_id=ids//3, topology=case)
    if case == "crossed":
        kw.update(batch_id=np.arange(len(x)) % 3, topology=case)
    if case == "tobit":
        y[y <= -1] = np.nan
        kw = dict(limit=-1.)
    return iceman.glmm(y, x, [0, 1], ids, **kw)


@pytest.mark.parametrize("case", ["single", "slope", "nested", "crossed", "tobit", "auto"])
def test_models(case):
    y, x, ids = assay()
    a, d = model(case, y, x, ids)
    assert d["masked"] == a.status.sum() and d["masked"] < 8
    assert a.status.iloc[-1] == 1 and a.p_bh.iloc[-1] == 1
    assert (a.delta[:10] > 0).sum() >= 8
    assert a.q_bh.between(0, 1).all()
    assert (a.loc[a.status == 0].filter(like="var_") > 0).all().all()
    if case == "auto":
        assert d["dpc"].shape == (len(x), 3)
        b, _ = iceman.glmm(y, x, [0, 1], ids, dpc=d["dpc"])
        assert a.equals(b)


@pytest.mark.parametrize("q", [1, 2, 3])
def test_permutation(q):
    y, x, ids = assay()
    z = np.column_stack((x, x[:, 1]**2))[:, :q]
    dpc = np.column_stack((np.linspace(.1, 2, 48), np.ones((48, 2))))
    def fit(ix):
        return iceman.glmm(y[:12, ix], x[ix], [0, 1], ids[ix], z[ix],
                           dpc=dpc[ix], protein_ids=list("abcdefghijkl"))[0]
    a = fit(np.arange(48))
    assert not a.status.all()
    assert a.equals(fit(np.random.default_rng(36).permutation(48)))


def test_invalid_and_masking():
    y, x, ids = assay()
    for kw in (dict(limit=0), dict(limit=-10, dpc=[1, 1, 1]),
               dict(limit=[-10, -9]), dict(dpc=[1, 1, np.inf]),
               dict(dpc=[1, -1, 1]), dict(topology="crossed"),
               dict(topology="nested", batch_id=np.arange(48)),
               dict(Z=np.ones((48, 4))), dict(gh_order=12), dict(protein_ids=[])):
        with pytest.raises(ValueError):
            iceman.glmm(y, x, [0, 1], ids, **kw)
    y[0, x[:, 1] != .5] = np.nan
    a, _ = iceman.glmm(y, x, [0, 1], ids, dpc=[2, 1, 1], require_obs_estimable=True)
    assert a.status.iloc[0] == 1


@pytest.mark.skipif("ICEMAN_RSCRIPT" not in os.environ, reason="requires installed R package")
def test_r_parity(tmp_path):
    y, x, ids = assay()
    y.tofile(tmp_path/"y")
    subprocess.run([os.environ["ICEMAN_RSCRIPT"], "--vanilla", "-e", """
        library(iceman)
        y <- matrix(readBin("y","double",48*48),48,byrow=TRUE)
        x <- cbind(1,rep(c(-1.5,-.5,.5,1.5),12))
        id <- rep(0:11,each=4)
        savefit <- function(case, dpc=c(2,1,1), ...) {
            fit <- iceman_glmm(y,x,c(0,1),id,dpc=dpc,...)
            writeBin(c(t(as.matrix(fit$df)),fit$diag$prior_cov,
                       fit$diag$iterations,fit$diag$dpc),case)
        }
        savefit("single")
        savefit("slope",Z=x)
        savefit("nested",batch_id=id%/%3,topology="nested")
        savefit("crossed",batch_id=(0:47)%%3,topology="crossed")
        savefit("auto",dpc=NULL)
        y[which(y <= -1)] <- NA_real_
        savefit("tobit",dpc=NULL,limit=-1)
    """], cwd=tmp_path, check=True)
    for case in ("single", "slope", "nested", "crossed", "auto", "tobit"):
        a, d = model(case, y, x, ids)
        py = np.r_[a.values.ravel(), d["prior_cov"].T.ravel(), d["iterations"]]
        if d["dpc"] is not None:
            py = np.r_[py, d["dpc"].T.ravel()]
        r = np.fromfile(tmp_path/case)
        flips = int(np.sum((r[:a.size].reshape(a.shape)[:, 6] <= .05) != (a.q_bh <= .05)))
        print("GLMM", json.dumps(dict(case=case, max_abs=float(np.nanmax(abs(py-r))), flips=flips)))
        np.testing.assert_allclose(py, r, atol=1e-12, rtol=0)
        assert flips == 0
