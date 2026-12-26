"""Adversarial checks of the v3.1 calibration, masking and input contracts."""
import numpy as np
import pytest

import iceman


X = np.tile(np.eye(3), (6, 1))
L = np.array([[-1, 1, 0], [-1, 0, 1]])
IDS = np.arange(90) // 3


def test_omnibus_precursor_permutations_and_ids():
    rng = np.random.default_rng(11)
    y = rng.normal(15, 1, (30, 1))[IDS] + rng.normal(0, .4, (90, 18))
    y[:30] += .45 * X[:, 1]
    y[rng.random(y.shape) < .1] = np.nan
    a = iceman.omnibus(y, X, L, IDS)
    for order in (np.arange(90)[::-1], rng.permutation(90)):
        b = iceman.omnibus(y[order], X, L, IDS[order])
        np.testing.assert_array_equal(a.diagnostics["calibration_contrast"],
                                      b.diagnostics["calibration_contrast"])
        np.testing.assert_allclose(a.F_stat, b.F_stat, atol=1e-12, rtol=0)
        np.testing.assert_allclose(a.q_bh, b.q_bh, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(a.q_bh <= .05, b.q_bh <= .05)
    labels = ["β", "nan", "A"] * 30
    assert list(iceman.omnibus(y, X, L, labels).protein_ids) == ["A", "nan", "β"]
    for missing in (None, np.nan):
        labels[0] = missing
        with pytest.raises(ValueError):
            iceman.omnibus(y, X, L, labels)


def test_omnibus_calibration_units():
    y = np.random.default_rng(6).normal(15, .4, (90, 18))
    y[:30] += X[:, 1]
    a = iceman.omnibus(y, X, L, IDS)
    assert a.valid.all() and (a.q_bh <= .05).sum() == 12
    for j in range(3):
        s = np.ones(3)
        s[j] = 1e-11
        b = iceman.omnibus(y, X*s, L*s, IDS)
        np.testing.assert_allclose([a.F_stat, a.df2], [b.F_stat, b.df2], atol=1e-11, rtol=0)
        np.testing.assert_array_equal(a.q_bh <= .05, b.q_bh <= .05)


def test_glmm_missing_siblings_and_shift():
    x = np.c_[np.ones(24), np.arange(24) % 2]
    cl = np.arange(24) // 4
    rng = np.random.default_rng(0)
    y = 15 + rng.normal(0, .4, (100, 24))
    y[0] += x[:, 1] * .49
    y[rng.random(y.shape) < .15] = np.nan
    a = iceman.glmm_precursor(y, np.arange(100), x, [0, 1], cl)
    assert np.isfinite(a.beta[0])
    for k in (1, 5):
        b = iceman.glmm_precursor(np.r_[y, np.full((k, 24), np.nan)],
                                  np.r_[np.arange(100), np.zeros(k)], x, [0, 1], cl)
        assert b.n_precursors[0] == k + 1
        np.testing.assert_allclose([a.beta, a.q_value], [b.beta, b.q_value], atol=1e-14, rtol=0)
    shifted = iceman.glmm_precursor(y + 1e6, np.arange(100), x, [0, 1], cl)
    np.testing.assert_allclose(a.table, shifted.table, atol=1e-11, rtol=0)


def test_glmm_small_offset_and_blank_labels():
    y = np.array([[1., 4., 2., 6.]])
    x = np.tile(np.eye(2), (2, 1))
    cl = ["a", "a", "b", "b"]
    a, b = [iceman.glmm_precursor(y + t, ["a"], x, [-1, 1], cl) for t in (0, 1e6)]
    assert 3.49 < a.beta[0] < 3.51
    np.testing.assert_allclose(a.table.iloc[:, 1:], b.table.iloc[:, 1:], atol=1e-11, rtol=0)
    for ids, clusters in [(["\xa0"], cl), (["a"], ["\xa0"]*2 + cl[2:])]:
        with pytest.raises(ValueError):
            iceman.glmm_precursor(y, ids, x, [-1, 1], clusters)


def test_csva_convergence_and_separation():
    x = np.c_[np.ones(64), np.arange(64) % 2]
    y = np.full((2, 64), 15.)
    y[0, 1] = np.nan
    y[1, 1::2] = np.nan
    for curve in ([-17, 1, 1], np.c_[np.linspace(-17, -16, 64), np.ones((64, 2))]):
        a, _ = iceman.csva(y, x, [0, 1], dpc=curve, sigma2=.25, k_max=0)
        assert a.status.tolist() == [0, 1] and a.p_bh[1] == 1 and np.isnan(a.delta[1])
        b, _ = iceman.csva(y, x, [1, 0], dpc=curve, sigma2=.25, k_max=0)
        assert b.status[1] == 0 and abs(b.delta[1]-15) < 1e-10
        d = curve if np.ndim(curve) == 1 else curve[1]
        np.testing.assert_allclose(a.delta[0], _cell_root(y[0, 1::2], .5, d)-15,
                                   atol=1e-8, rtol=0)


NODES, WEIGHTS = np.polynomial.hermite.hermgauss(64)


def _cell_root(y, sd, dpc):
    # Independent Gauss-Hermite integration of the derivative of log P(missing).
    obs = y[np.isfinite(y)]
    a, b, pi = dpc
    lo, hi = obs.mean() - len(y)*sd**2*b, obs.mean()
    for _ in range(55):
        mu = (lo + hi)/2
        h = 1/(1 + np.exp(-a - b*(mu + sd*np.sqrt(2)*NODES)))
        missing = -b*pi*(WEIGHTS @ (h*(1-h))) / (WEIGHTS @ (1-pi*h))
        score = (obs-mu).sum()/sd**2 + (len(y)-len(obs))*missing
        if score > 0:
            lo = mu
        else:
            hi = mu
    return mu


def test_csva_auto_score_roots():
    from test_v31_csva_glmm_precursor import _csva_assay
    y, x, _, _ = _csva_assay()
    a, diag = iceman.csva(y, x, [0, 1], sigma2=.45**2, k_max=0)
    keep = np.isfinite(y.reshape(len(y), -1, 2)).any(axis=1).all(axis=1)
    keep &= np.isfinite(y).sum(axis=1) > 2
    assert keep.sum() == 563 and not a.status[keep].any()
    d = diag["dpc"][0]
    roots = [_cell_root(r[1::2], .45, d)-_cell_root(r[::2], .45, d) for r in y[keep]]
    np.testing.assert_allclose(a.delta[keep], roots, atol=1e-8, rtol=0)


def test_csva_input_contract():
    args = ([[1., 2.]], [[1], [1]], [1])
    for curve in (.5, [.5], [[.5], [.4]], [[.5], [.4], [.9]]):
        with pytest.raises(ValueError):
            iceman.csva(*args, dpc=curve)
    for flag in (2, 1, np.nan, [True]):
        with pytest.raises(ValueError):
            iceman.csva(*args, premoderated=flag, sigma2=1.)


def test_csva_continuous_design_score():
    x = np.c_[np.ones(25), np.linspace(-1, 1, 25)]
    y = x @ [15., .5]
    y[-1] = np.nan
    d = [-17., 1., 1.]
    fit, _ = iceman.csva(y[None, :], x, [0, 1], dpc=d, sigma2=.25, k_max=0)
    # One missing row contributes a scalar score in its design direction.
    direction = .25 * np.linalg.solve(x[:-1].T @ x[:-1], x[-1])
    lo, hi = -1., 0.
    for _ in range(55):
        u = (lo + hi)/2
        mu = 15.5 + x[-1] @ direction * u
        h = 1/(1 + np.exp(17-mu-.5*np.sqrt(2)*NODES))
        score = -(WEIGHTS @ (h*(1-h))) / (WEIGHTS @ (1-h))
        if score > u:
            lo = u
        else:
            hi = u
    assert fit.status[0] == 0 and abs(fit.delta[0] - (.5 + direction[1]*u)) < 1e-8


def test_omnibus_quantile_normalised_permutations():
    rng = np.random.default_rng(35)
    y = rng.normal(15, 1, (30, 1))[IDS] + rng.normal(0, .4, (90, 18))
    y[:30] += .45 * X[:, 1]
    y = np.sort(y, axis=0).mean(axis=1)[y.argsort(axis=0).argsort(axis=0)]
    a = iceman.omnibus(y, X, L, IDS)
    assert a.valid.all()
    for rows, runs in ((1, -1), (-1, 1), (-1, -1)):
        b = iceman.omnibus(y[::rows, ::runs], X[::runs], L, IDS[::rows])
        np.testing.assert_array_equal(a.diagnostics["calibration_contrast"],
                                      b.diagnostics["calibration_contrast"])
        np.testing.assert_allclose([a.F_stat, a.q_bh], [b.F_stat, b.q_bh],
                                   atol=1e-12, rtol=0)
        np.testing.assert_array_equal(a.q_bh <= .05, b.q_bh <= .05)


def test_csva_bimodal_ceiling():
    x = np.c_[np.ones(64), np.arange(64) % 2]
    y = np.tile([15., np.nan], (3, 32))
    y[:, 1] = [18., 20.8, 22.]
    curves = np.c_[-59 - x[:, 1], np.full((64, 2), [4, .95])]
    for dpc in (curves, [-60, 4, .95]):
        a, _ = iceman.csva(y, x, [0, 1], dpc=dpc, sigma2=.25, k_max=0)
        # The lower peak wins twice, then the observed-mean peak wins.
        assert not a.status.any()
        np.testing.assert_allclose(a.delta, [-.589112, -.267463, 7.], atol=1e-6, rtol=0)
        # Independent 64-node check of the treatment arm likelihood.
        mu = 15 + a.delta[0]
        miss = 1 - .95 / (1 + np.exp(60 - 4*(mu + .5*np.sqrt(2)*NODES)))
        ll = -2*(18-mu)**2 + 31*np.log(WEIGHTS @ miss / np.sqrt(np.pi))
        assert abs(ll + 31.822688) < 1e-6


def test_csva_screen_excludes_failed_fits():
    rng = np.random.default_rng(50)
    x = np.c_[np.ones(24), np.arange(24) % 2]
    y = rng.normal(size=(100, 4)) @ rng.normal(size=(4, 24)) + rng.normal(0, .1, (100, 24))
    y[50:, 1::2] = np.nan

    def fit(k):
        return iceman.csva(y, x, [0, 1], mode="strict_orthogonal", dpc=[1, 0, 1],
                           sigma2=.01, peptides=np.repeat([2, k], 50))

    a, da = fit(1)
    b, db = fit(2)
    assert da["k_hat"] == db["k_hat"] == 3
    assert da["screen"] == db["screen"] == 50
    assert a.status.sum() == b.status.sum() == 50 and a.q_bh[6] > .05
    np.testing.assert_array_equal(da["factors"], db["factors"])
    np.testing.assert_array_equal(a.df, b.df)
    np.testing.assert_array_equal(a.q_bh, b.q_bh)


def test_csva_signed_zero_empty_arm():
    x = np.c_[np.ones(64), np.arange(64) % 2]
    y = np.tile([15., np.nan], (1, 32))
    for zero in (0., -0.):
        x[0, 1] = zero
        fit, _ = iceman.csva(y, x, [1, 0], dpc=[-17, 1, 1], sigma2=.25, k_max=0)
        assert fit.status[0] == 0 and abs(fit.delta[0] - 15) < 1e-10
