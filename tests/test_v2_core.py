"""Cross-check the v2 model invariants on small, deterministic inputs."""
import numpy as np
import pytest

import iceman


def test_canonical_design_and_blind_scale():
    rng = np.random.default_rng(202612)
    y = rng.normal(10., 1.2, size=(480, 8))
    y[rng.random(y.shape) < .25] = np.nan
    ids = np.repeat([f"P{i:03d}" for i in range(120)], 4)
    x = np.column_stack((np.ones(8), np.repeat([1, 0], 4),
                         [0, 0, 1, 1, 0, 0, 1, 1],
                         [-1.2, .5, -.3, 1., -.8, .4, .1, .3]))
    c = np.eye(4)[1]
    a = np.array([[1., .5, -.3, .2], [0., 1.7, .4, -.1],
                  [.2, -.2, 1.3, .5], [-.1, .3, -.4, .9]])

    def fit(values, proteins, design, contrast=c):
        return iceman.de(values, proteins, design_matrix=design, contrast=contrast,
                         normalize_mode="none", cov_mode="struct_qc")[0]

    base = fit(y, ids, x)
    assert base.q_dcov.count() > 50
    cols = ["delta", "se", "q_bh", "q_dcov"]
    cases = [fit(y, ids, x @ a, a.T @ c),
             fit(np.repeat(y, 2, axis=0), np.repeat(ids, 2), x)]
    for _ in range(20):
        pm = rng.permutation(8)
        cases.append(fit(y[:, pm], ids, x[pm]))
    for alt in cases:
        np.testing.assert_allclose(base[cols], alt[cols], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(base.s_tilde, alt.s_tilde)
        np.testing.assert_array_equal(base.q_dcov <= .05, alt.q_dcov <= .05)
    np.testing.assert_array_equal(base.s_tilde, fit(y, ids, x[pm]).s_tilde)


@pytest.mark.parametrize("n,p", [(24, 18), (1025, 2)])
def test_dynamic_workspaces(n, p):
    rng = np.random.default_rng(2323)
    x = np.column_stack((np.ones(n), np.arange(n) % 2, rng.normal(size=(n, p-2))))
    y = rng.normal(15., .1, size=(6, n)) + .1*x[:, 1]
    y[rng.random(y.shape) < .04] = np.nan
    out, diag = iceman.de(y, np.repeat(np.arange(3), 2), design_matrix=x,
                          contrast=np.eye(p)[1], normalize_mode="none")
    assert (diag["covariance_factor_slots"] > 0) == (n > 128)
    assert (out.status == 0).all() and np.isfinite(out.delta).all()


def test_censored_longitudinal():
    rng = np.random.default_rng(123)
    ids = np.repeat(np.arange(34), 4)
    x = np.column_stack([np.ones(len(ids)), ids % 2, np.tile(np.arange(4), 34)])
    y = (1 + .3*x[:, 1] + .12*x[:, 2] + rng.normal(size=34)[ids]*.6
         + rng.normal(size=len(ids))*.5)
    y[y < 0] = np.nan
    pm = rng.permutation(len(ids))
    fit = iceman.lmm(y, x, ids)
    rev = iceman.lmm(y[pm], x[pm], 91-ids[pm])
    assert fit["order"] == rev["order"] in (32, 64)
    np.testing.assert_array_equal(fit["theta"], rev["theta"])
    assert fit["contrasts"].equals(rev["contrasts"])
    assert (fit["contrasts"]["df"] > 0).all()
    with pytest.raises(ValueError):
        iceman.lmm(np.full(len(y), np.nan), x, ids)
