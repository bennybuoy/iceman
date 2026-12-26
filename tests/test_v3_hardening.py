"""Regression cases for invalid reporter profiles and censored fits."""
import numpy as np
import pytest

import iceman


@pytest.mark.parametrize("groups", [2, 3, 4])
def test_cell_means(groups):
    x = np.repeat(np.eye(groups), 4, axis=0)
    c = np.eye(groups)[1] - np.eye(groups)[0]
    y = np.tile(x @ np.arange(groups), (60, 1))
    for v in (1e-4, .01, .3, 1, 100):
        a, _ = iceman.csva(y, x, c, dpc=[0, 0, 1], sigma2=v, k_max=0)
        error = np.max(abs(a.delta.to_numpy()-1))
        print("cell_means", groups, v, error)
        assert error < 1e-12


def factor_data():
    rng = np.random.default_rng(350)
    x = np.repeat(np.eye(3), 20, axis=0)
    c = np.array([-1., 1., 0.])
    z = rng.normal(size=60) + .8*(x @ c)
    y = rng.normal(size=(200, 1))*z + rng.normal(size=(200, 60))*.55
    y[:20] += 1.8*(x @ c)
    y[rng.random(y.shape) < .02] = np.nan
    return y, x, c


def test_design_and_run_invariance():
    y, x, c = factor_data()
    kw = dict(dpc=[3, .2, .99], sigma2=.3)
    a, d = iceman.csva(y, x, c, **kw)
    assert d["k_hat"] > 0
    perm = np.random.default_rng(45).permutation(60)
    for transform in (np.diag([1, 1e-200, 1e6]), np.eye(3)+.1):
        for ids in (None, perm):
            b, m = iceman.csva(y[:, perm], x[perm] @ transform, transform.T @ c,
                               sample_ids=ids, **kw)
            assert np.max(abs(a.values-b.values)) < 1e-10
            assert np.max(abs(d["factors"][perm]-m["factors"])) < 1e-10
            assert (a.q_bh <= .05).equals(b.q_bh <= .05)


@pytest.mark.parametrize("controls", [1, 2, 10])
def test_ruv_rejects_unusable_controls(controls):
    y, x, c = factor_data()
    ctl = np.arange(len(y)) >= len(y)-controls
    if controls == 10:
        y[ctl] = np.nan
    with pytest.raises(ValueError, match="RUV"):
        iceman.csva(y, x, c, mode="ruv", controls=ctl, sigma2=.3, dpc=[3, .2, .99])


@pytest.mark.parametrize("field", ["iota", "omega", "scale", "mode", "background", "overflow"])
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_isopure_validation(field, value):
    y = np.random.default_rng(14).normal(size=(90, 12))
    io = dict(iota=np.full_like(y, .2), omega=np.eye(12), background=np.ones_like(y),
              mode=np.zeros(12), scale=np.ones_like(y), kappa=.5)
    if field == "overflow":
        y[0, 0] = 501 if np.isnan(value) else 1025
    else:
        io[field].flat[0] = value
    with pytest.raises(ValueError, match="IsoPure"):
        iceman.de(y, np.repeat(np.arange(30), 3), np.arange(12) % 2,
                  isolation_interference=io)


def test_rollup_validation():
    r = np.ones((8, 3))
    ids = np.arange(8)
    for value in (np.inf, np.nan):
        with pytest.raises(ValueError, match="sn"):
            iceman.rollup_tmt_psms(r, ids, ids, sn=np.full(8, value))
    r[1, 2] = -1
    with pytest.raises(ValueError, match="nonnegative"):
        iceman.rollup_tmt_psms(r, ids, ids)
