"""Production CSVA regression and installed-R parity tests."""
import os
import subprocess

import numpy as np
import pytest

import iceman


def assay(n=60):
    rng = np.random.default_rng(350)
    x = np.column_stack((np.ones(n), np.arange(n) % 2))
    z = rng.normal(size=n) + 1.2*x[:, 1]
    y = rng.normal(size=(300, 1))*z + rng.normal(size=(300, n))*.55
    y[:30] += 2*x[:, 1]
    y[rng.random(y.shape) < .08] = np.nan
    return y, x


@pytest.mark.parametrize("n", [6, 8, 20, 21, 22])
def test_guard(n):
    y, x = assay(n)
    kw = dict(dpc=[3, .2, .99], sigma2=.3)
    a, d = iceman.csva(y, x, [0, 1], **kw)
    assert d["guard_triggered"] == (n < 22)
    if n < 22:
        b, _ = iceman.csva(y, x, [0, 1], k_max=0, min_df_perp=0, **kw)
        assert a.equals(b) and a.values.tobytes() == b.values.tobytes()
        assert d["factors"].shape == (n, 0)
    if n == 20:
        _, m = iceman.csva(y, x, [0, 1], min_df_perp=18, **kw)
        assert not m["guard_triggered"] and m["k_hat"] > 0


def test_modes_order_and_missing():
    y, x = assay()
    y[-1] = np.nan
    perm = np.random.default_rng(801).permutation(len(x))
    for mode in ("auto", "strict_orthogonal", "ruv"):
        kw = dict(mode=mode, controls=np.arange(len(y)) > 200, sigma2=.3,
                  dpc=[3, .2, .99])
        a, d = iceman.csva(y, x, [0, 1], **kw)
        b, m = iceman.csva(y[:, perm], x[perm], [0, 1], sample_ids=perm, **kw)
        assert a.equals(b) and d["k_hat"] > 0
        assert np.array_equal(d["factors"][perm], m["factors"])
        assert np.max(abs(x.T @ d["factors"])) < 1e-12
        assert d["omega_alpha"] == (0 if mode == "strict_orthogonal" else 1)
        assert a.status.iloc[-1] == 1 and a.p_bh.iloc[-1] == 1


def test_de():
    for n in (6, 40):
        y, x = assay(n)
        ids = np.repeat(np.arange(300), 2)
        args = (np.repeat(y, 2, axis=0), ids, x[:, 1])
        a, d = iceman.de(*args, csva="auto")
        if n == 6:
            b, _ = iceman.de(*args, csva="off")
            assert a.equals(b) and d["csva_guard_triggered"]
            assert b.equals(iceman.de(*args)[0])
        else:
            assert d["csva_k_hat"] > 0 and "q_bh" in a
            assert np.max(abs(x.T @ d["csva_factors"])) < 1e-12


def test_invalid():
    y, x = assay()
    for kw in (dict(mode="ruv"), dict(mode="other"), dict(k_max=16),
               dict(min_df_perp=-1), dict(sigma2=0), dict(dpc=[1, 2, 0]),
               dict(sample_ids=np.zeros(60)), dict(controls=np.ones(2))):
        with pytest.raises(ValueError):
            iceman.csva(y, x, [0, 1], **kw)
    with pytest.raises(ValueError):
        iceman.csva(y, np.ones_like(x), [0, 1])


@pytest.mark.skipif("ICEMAN_RSCRIPT" not in os.environ, reason="requires installed R package")
@pytest.mark.parametrize("mode", ["auto", "ruv", "strict_orthogonal"])
def test_parity(mode, tmp_path):
    y, x = assay()
    y.tofile(tmp_path / "data")
    subprocess.run([os.environ["ICEMAN_RSCRIPT"], "--vanilla", "-e", """
        library(iceman)
        y <- matrix(readBin("data", "double", 18000), 300, byrow=TRUE)
        x <- cbind(1, (0:59) %%%% 2)
        for (fixed in 0:1) {
            a <- iceman_csva(y, x, c(0,1), "%s", 0:299 > 200,
                 if(fixed) c(3,.2,.99), if(fixed) .3)
            d <- a$diag
            writeBin(c(as.matrix(a$df), d$factors, d$dpc, d$k_hat,
                       d$omega_alpha,d$T2_alpha,d$modal_frac),paste0("out",fixed))
        }
    """ % mode], cwd=tmp_path, check=True)
    for fixed in range(2):
        kw = dict(dpc=[3, .2, .99], sigma2=.3) if fixed else {}
        a, d = iceman.csva(y, x, [0, 1], mode, np.arange(300) > 200, **kw)
        py = np.r_[a.values.T.ravel(), d["factors"].T.ravel(), d["dpc"].T.ravel(),
                   d["k_hat"], d["omega_alpha"], d["T2_alpha"], d["modal_frac"]]
        r = np.fromfile(tmp_path / f"out{fixed}")
        np.testing.assert_allclose(py, r, atol=1e-13, rtol=0)
        flips = np.sum((py[1800:2100] <= .05) != (r[1800:2100] <= .05))
        assert flips == 0
        print("parity", mode, fixed, np.nanmax(abs(py-r)), flips)


@pytest.mark.parametrize("estimate", [True, False])
def test_per_cell_variance_and_order(estimate):
    y, x = assay()
    v = np.random.default_rng(14).uniform(.2, .4, y.shape)
    d = np.column_stack((np.linspace(2, 3, 60), np.full(60, .25), np.ones(60)))
    perm = np.random.default_rng(15).permutation(60)
    a, m = iceman.csva(y, x, [0, 1], dpc=None if estimate else d, sigma2=v)
    for layout in ("C", "F"):
        b, h = iceman.csva(y[:, perm].copy(order=layout), x[perm], [0, 1],
                           dpc=None if estimate else d[perm], sigma2=v[:, perm],
                           sample_ids=perm)
        assert a.equals(b)
        assert np.array_equal(m["factors"][perm], h["factors"])
        assert np.array_equal(m["dpc"][perm], h["dpc"])


def test_automatic_variance_moderated_once():
    y, x = assay()
    df = np.isfinite(y).sum(axis=1) - 1
    raw = np.nanvar(y, axis=1, ddof=1)
    moderated = (df*raw + 5*np.median(raw))/(df+5)
    a, d = iceman.csva(y, x, [0, 1])
    b, _ = iceman.csva(y, x, [0, 1], dpc=d["dpc"], sigma2=moderated,
                       premoderated=True)
    np.testing.assert_allclose(a.values, b.values, atol=1e-11, rtol=1e-11)


def test_no_screen_still_returns_glm():
    x = np.column_stack((np.ones(40), np.arange(40) % 2))
    y = np.arange(40, dtype=float)[None, :] + x[:, 1]
    a, m = iceman.csva(y, x, [0, 1], dpc=[0, 0, 1], sigma2=1)
    assert not m["guard_triggered"] and m["k_hat"] == 0
    np.testing.assert_allclose(a.delta, 2)
    assert a.status.iloc[0] == 0


@pytest.mark.parametrize("mode", ["ruv", "strict_orthogonal"])
def test_de_general_contrast(mode):
    y, x = assay()
    design = np.column_stack((x, np.linspace(-1, 1, len(x))))
    a, d = iceman.de(y, np.arange(len(y)), design_matrix=design,
                     contrast=[0, 1, 0], csva=mode,
                     controls=np.arange(len(y)) > 200)
    assert d["csva_df_perp"] == 57 and d["csva_k_hat"] > 0
    assert d["csva_mode"] == mode and a.q_bh.between(0, 1).all()
    assert np.max(abs(design.T @ d["csva_factors"])) < 1e-9
