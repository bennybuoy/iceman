"""Known-null cSVA. These fixtures use externally fixed detection and variance."""
import numpy as np
import pytest

import iceman


def assay():
    rng = np.random.default_rng(18203)
    n, g = 64, 240
    x = np.column_stack([np.ones(n), np.arange(n) % 2, rng.normal(size=n)])
    z = rng.normal(size=n) + 1.4*x[:, 1]
    y = rng.normal(size=(g, 1))*z + rng.normal(size=(g, n))*.2
    return y, x, dict(controls=np.arange(g) < 60, dpc=(40, 0, 1), sigma2=.04,
                      premoderated=True, k_max=3, mode="anchor_factors")


def test_known_null_and_partial_r2():
    y, x, kw = assay()
    mask = kw["controls"]
    c = np.array([0., 1., 0.])
    a, d = iceman.csva(y, x, c, **kw)
    assert d["k_hat"] == 1 and d["core"] == d["screen"] == 60
    assert (a.p_bh[mask] == 1).all() and (a.status[mask] == 1).all()
    assert d["V_alpha"][0, 0] > 0
    v = x @ np.linalg.solve(x.T@x, c)
    aligned = d["factors"][:, 0] + v*d["alpha"][0]/(v@v)
    r2 = (v@aligned)**2/((v@v)*(aligned@aligned))
    assert d["absorption_risk"] and d["max_r2_x"] == pytest.approx(r2, abs=1e-12)
    y[~mask] += 20*x[:, 1] + np.cos(np.arange(len(x)))
    _, b = iceman.csva(y, x, c, **kw)
    for key in ("alpha", "V_alpha", "factors"):
        np.testing.assert_allclose(d[key], b[key], rtol=0, atol=1e-12)
    with pytest.raises(ValueError):
        iceman.csva(y, x, c, **dict(kw, controls=np.arange(len(y)) < 49))


def test_alignment_only():
    y, x, kw = assay()
    a, d = iceman.csva(y, x, [0, 1, 0], **dict(kw, mode="anchor_align"))
    assert d["core"] == 60 and d["screen"] == len(y)
    assert a.p_bh[kw["controls"]].eq(1).all()
    with pytest.raises(ValueError):
        iceman.csva(y, x, [0, 1, 0], **dict(kw, controls=None))


def test_control_options_and_energy():
    y, x, kw = assay()
    c = [0, 1, 0]
    mask = kw.pop("controls")
    kw.pop("mode")
    f, d = iceman.csva(y, x, c, control_mask=mask, anchor_factors=True, **kw)
    assert d["joint_r2"] == d["joint_r2_x"]
    assert d["warning"] == "absorption_risk"
    assert 0 < d["signal_attenuation_ratio"] <= 1
    assert f.p_bh[mask].eq(1).all()
    with pytest.raises(ValueError):
        iceman.csva(y, x, c, control_mask=mask, controls=mask)
    with pytest.raises(ValueError):
        iceman.csva(y, x, c, anchor_factors=True)
    off, d = iceman.csva(y, x, c, control_mask=mask, k_max=0)
    assert off.p_bh[mask].eq(1).all() and d["signal_attenuation_ratio"] == 0
    assert not d["absorption_risk"] and d["warning"] == ""


def test_anchor_factors_heterogeneous_variance_isolation():
    """Control-only factor extraction must not depend on non-control intensities or variances."""
    y, x, kw = assay()
    mask = kw["controls"]
    c = np.array([0.0, 1.0, 0.0])
    sig2 = np.full(len(y), 0.04, dtype=float)
    sig2[-1] = 0.16
    kw_het = dict(kw, dpc=(2.0, 2.1, 0.99), sigma2=sig2)
    f0, d0 = iceman.csva(y, x, c, **kw_het)
    y_pert = y.copy()
    y_pert[-1] -= 12.0
    f1, d1 = iceman.csva(y_pert, x, c, **kw_het)
    assert d0["k_hat"] == 1 and d1["k_hat"] == 1
    for key in ("factors", "alpha", "V_alpha"):
        np.testing.assert_allclose(d0[key], d1[key], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(f0.delta[:-1], f1.delta[:-1], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(f0.p_bh[:-1], f1.p_bh[:-1], rtol=0.0, atol=1e-12)

