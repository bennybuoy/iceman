"""Independent checks of the measured design and cluster counts."""
import numpy as np
import pytest

import iceman


def test_sparse_factor_contrast():
    rng = np.random.default_rng(17055)
    n = 80
    x = np.c_[np.ones(n), np.arange(n) % 2]
    y = rng.normal(size=(300, 2)) @ rng.normal(size=(2, n)) * .6 + rng.normal(size=(300, n))
    y += rng.uniform(10, 17, (300, 1))
    y[-1] += 18 - y[-1].mean()
    keep = .99 / (1 + np.exp(-.5 * (y - 11)))
    keep[:40] *= .15
    y[rng.random(y.shape) > keep] = np.nan
    y[-1, 24:] = np.nan
    var = rng.uniform(.7, 1.3, y.shape)
    fit, d = iceman.csva(y, x, [0, 1], mode="strict_orthogonal",
                         sigma2=var, premoderated=True)
    assert d["k_hat"] > 0 and fit.status.iloc[-1] == 0
    use = np.isfinite(y[-1])
    design = np.column_stack((x, d["factors"]))[use]
    expected = np.linalg.inv(design.T @ (design / var[-1, use, None]))
    assert fit.se.iloc[-1] == pytest.approx(np.sqrt(expected[1, 1]), rel=1e-11)
    assert 0 < fit.df.iloc[-1] <= use.sum() - design.shape[1]


@pytest.mark.parametrize("joint", [True, False])
def test_sparse_clusters(joint):
    rng = np.random.default_rng(17058)
    patient = np.repeat(np.arange(40), 2)
    plate = (patient + np.arange(80) % 2 * 7) % 16
    x = np.c_[np.ones(80), patient % 2]
    y = rng.normal(size=(40, 80))
    y[0, 20:] = np.nan
    y[1, 4:] = np.nan
    y[2, plate > 5] = np.nan
    result = iceman.fit_unified(y, x, patient, plate, np.eye(2) if joint else [0, 1],
                                k_max=0, limit=0, noise=.45)
    assert result.df == 15
    assert result.df_test[:4].tolist() == [8, 0, 5, 15]
    assert result.status[1] < 0 and result.p[1] == 1
    assert np.isnan(result.beta[1]).all()
    if joint:
        # Exact survival function for F(2, nu).
        df = result.df_test[[0, 2]]
        np.testing.assert_allclose(result.p[[0, 2]],
                                   (1 + 2 * result.stat[[0, 2]] / df)**(-df/2))
