"""Powered synthetic MNAR survival screens and cohort/row rejection."""
import os

import numpy as np
import pytest

import iceman
from _v4_parity import paired_r, thread_check


def panel(n):
    rng = np.random.default_rng(170300 + n)
    x = np.column_stack([np.ones(n), rng.integers(-8, 9, n)/8, rng.integers(2, size=n)])
    y = rng.normal(size=(18, n))
    log_time = .3*x[:, 1] - .2*x[:, 2] + .85*y[0] + rng.normal(0, .65, n)
    censor = rng.normal(.8, .4, n)
    event = log_time <= censor
    t = np.exp(np.minimum(log_time, censor))
    a = rng.uniform(.7, 1.1, n)
    detect = .98/(1 + np.exp(-a - 1.2*y))
    y[rng.random(y.shape) > detect] = np.nan
    y[-1] = np.nan
    return dict(Y=y, time=t, status=event, X=x, beta0=a, beta1=1.2, ceiling=.98)


@pytest.mark.parametrize("n", [100, 250])
def test_mnar_and_invariance(n):
    data = panel(n)
    fit = iceman.survival(**data)
    assert fit.family == "lognormal" and fit.status[0] == 0
    assert fit.beta[0] > 0 and fit.q_bh[0] < .05 and fit.refined[0]
    assert fit.status[-1] == 5 and np.isnan(fit.q_bh[-1])
    assert fit.refined[fit.q_bh <= .05].all()
    ok = fit.status == 0
    np.testing.assert_array_equal(fit.d_obs, np.isfinite(data["Y"][:, data["status"]]).sum(1))
    np.testing.assert_array_equal(fit.df[ok], fit.d_eff[ok] - 3)
    np.testing.assert_allclose(fit.r_firth[ok]**2, fit.lrt[ok], rtol=1e-15)
    p = np.sort(fit.p[np.isfinite(fit.p)])
    q = np.minimum.accumulate((p*len(p)/np.arange(1, len(p)+1))[::-1])[::-1]
    np.testing.assert_allclose(np.sort(fit.q_bh)[:len(q)], q, atol=1e-15, rtol=0)
    idx = np.random.default_rng(17).permutation(n)
    permuted = dict(data, Y=data["Y"][:, idx])
    for key in ("time", "status", "X", "beta0"):
        permuted[key] = data[key][idx]
    M = np.array([[2., 1., -1.], [-1., .5, 2.], [1., -2., .5]])
    for alt in (permuted, dict(data, X=data["X"] @ M)):
        other = iceman.survival(**alt)
        for key, value in vars(fit).items():
            np.testing.assert_array_equal(value, getattr(other, key), err_msg=key)
    print(f"N={n} events={data['status'].sum()} calls={sum(fit.q_bh <= .05)} "
          f"signal_q={fit.q_bh[0]:.17g} GL(P) and permutation max_abs=0.0")


def test_cohort_and_protein_guards():
    d = panel(100)
    for p, events in ((3, 39), (6, 47)):
        X = np.column_stack([np.ones(100), np.random.default_rng(5).normal(size=(100, p-1))])
        with pytest.raises(ValueError, match="AF_EVENTS"):
            iceman.survival(**dict(d, X=X, status=np.arange(100) < events))
    y = np.random.default_rng(52).normal(size=(4, 100))
    y[0, 14:] = np.nan
    y[1, 19:] = np.nan
    r = iceman.survival(y, d["time"], np.arange(100) < 40, beta0=0, beta1=1)
    np.testing.assert_array_equal(r.status[:2], [5, 5])
    np.testing.assert_array_equal(r.d_obs[:2], [14, 19])
    assert r.d_eff[1] == 19 and np.isnan(r.p[:2]).all() and np.isnan(r.q_bh[:2]).all()
    for changes in (dict(beta1=-1), dict(beta0=None), dict(time=np.zeros(100)),
                    dict(status=np.full(100, 2)), dict(X=np.ones((100, 2)))):
        with pytest.raises(ValueError):
            iceman.survival(**{**d, **changes})


@pytest.mark.parametrize("family", ["weibull", "lognormal"])
def test_explicit_complete(family):
    d = panel(100)
    y = np.random.default_rng(4).normal(size=(3, 100))
    a = iceman.survival(y, d["time"], d["status"], family=family)
    assert a.family == family and not a.refined.any() and not a.status.any()


def survival_thread_fit():
    return iceman.survival(**panel(100))


def test_survival_threads(tmp_path):
    thread_check(tmp_path, survival_thread_fit)


@pytest.mark.skipif("ICEMAN_RSCRIPT" not in os.environ, reason="requires installed R package")
@pytest.mark.parametrize("n,family", [(100, "auto"), (250, "auto"), (100, "weibull")])
def test_survival_r(tmp_path, n, family):
    d = panel(n)
    paired_r(tmp_path, iceman.survival(**d, family=family),
             f'iceman_survival(Y, time, status, X, beta0, beta1, ceiling, "{family}")', **d)
