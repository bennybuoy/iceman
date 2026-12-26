"""Block 2 regression and optional installed-R parity checks."""
import json
import os
import subprocess

import numpy as np
import pytest

import iceman


def _assay(k):
    rng = np.random.default_rng(1400+k)
    g = 240
    x = np.repeat(np.eye(k), 4, axis=0)
    ids = np.repeat(np.arange(g), 3)
    mu = rng.normal(18, 1, (g, 1)) + rng.normal(0, .15, (g, len(x)))
    mu[:55] += x[:, 1]
    mu[:80] += x[:, -1] * .5
    y = mu[ids] + rng.normal(0, .08, (len(ids), len(x)))
    return y, ids, x, x[4]-x[0]


@pytest.mark.parametrize("k", [2, 3, 5])
def test_ortho_multi(k):
    y, ids, x, c = _assay(k)
    def fit(mode):
        return iceman.de(y, ids, design_matrix=x, contrast=c, ortho_multi=mode)
    a, d = fit("auto")
    b, _ = fit("off")
    assert d["r_aux"] == {2: 0, 3: 1, 5: 2}[k]
    assert d["ortho_overlap"] == (k == 3)
    assert d["max_beta_norm"] <= 2.5
    assert a.equals(fit("on")[0])
    assert a.p_bh.equals(b.p_bh)
    if k == 2:
        assert a.equals(b)
    else:
        assert d["max_beta_norm"] > 0
    with pytest.raises(ValueError, match="ortho_multi"):
        fit("invalid")


@pytest.mark.parametrize("mode", ["on", "off"])
def test_three_group_storey_and_receipt(mode):
    y, ids, x, c = _assay(3)
    fit, info = iceman.de(y, ids, design_matrix=x, contrast=c, ortho_multi=mode)
    assert info["r_aux"] == int(mode == "on")
    p, w = fit.p_bh, fit.w_dcov
    assert np.isfinite(p).all()
    cap = fit.null_budget_cap.iloc[0]

    def budget(mass):
        return np.clip(len(p) / max(2 * mass, .60 * len(p)), 1, cap)

    unweighted = budget(1 + (p > .5).sum())
    weighted = budget(w.max() + w[p > .5].sum())
    assert abs(unweighted - weighted) > .001
    expected = unweighted if mode == "on" else weighted
    assert info["B_null_budget"] == pytest.approx(expected, abs=1e-13)
    np.testing.assert_allclose(fit.q_dcov, fit.q_dcov_stage1 / expected, atol=1e-13, rtol=0)
    i = 100
    receipt = iceman.generate_ice_protein_receipt(
        protein_id=str(i), dataset="three-group", Y_g=y[ids == i], X_design=x,
        contrast=c, engine_row=fit.iloc[i].to_dict(), all_p_bh=p, protein_row_idx=i,
        w_dcov_all=w, all_p_dcov_w=fit.p_dcov)
    assert iceman.verify_ice_protein_replay(receipt)["verified"]


def test_raw_rollup_and_zero_coupling():
    r = np.array([[10., 10., 10.], [20., 20., 20.], [1., 2., 3.]])
    args = (r, ["a", "a", "b"], [0, 0, 1], [.2, .4, 0.])
    y, p, iso = iceman.rollup_tmt_psms(*args, kappa=.5)
    np.testing.assert_array_equal(p, ["a", "b"])
    w = np.array([.9, .8])**2
    mass = w*[1., 4.]
    np.testing.assert_allclose(2**y[0], w @ [10, 20])
    np.testing.assert_allclose(iso["scale"][0], np.sqrt(2.5*(mass @ mass))/mass.sum())
    y, _, z = iceman.rollup_tmt_psms(*args, kappa=0)
    np.testing.assert_array_equal(y[0], np.log2([30.]*3))
    assert not z["iota"].any()


def test_isopure_fields():
    y, ids, _, _ = _assay(2)
    plex = np.arange(8)//4
    group = np.arange(8)%2
    iso = dict(iota=np.full_like(y,.2), kappa=.5, background=np.ones_like(y),
               omega=np.eye(8)*.05)
    def fit(**kw):
        return iceman.de(y, ids, group, plex_codes=plex,
                         isolation_interference=dict(iso, **kw))[0]
    assert fit().equals(fit(m_eff=2.5))
    assert fit(m_eff=10).equals(fit(scale=.5))
    assert not fit(floor=.01).se.equals(fit().se)


def test_bridge_dropout():
    y, _, x, c = _assay(2)
    pl = np.tile(np.arange(2), 4)
    bridge = np.arange(8) >= 6
    y[:3, pl == 0] = np.nan
    y[4, 2] = np.nan
    y[:, 7] = np.nan
    df, d = iceman.bridge_tmt(y, x, c, pl, bridge)
    assert np.all(d["ms1_missing"][:3] == 1)
    assert d["reporter_missing"].sum() == 1
    assert df.n_obs_clinical[4] == 5
    assert df.equals(iceman.bridge_tmt(y, x, c, pl, bridge, dpc=d["dpc"])[0])
    with pytest.raises(ValueError):
        iceman.bridge_tmt(y, x, c, pl, bridge, dpc=np.zeros((2, 3)))


@pytest.mark.skipif("ICEMAN_RSCRIPT" not in os.environ, reason="requires installed R package")
@pytest.mark.parametrize("case", ["de", "iso", "bridge", "om3", "om5", "joint"])
def test_r_parity(case, tmp_path):
    k = int(case[-1]) if case.startswith("om") else 2
    y, ids, x, c = _assay(k)
    group = x[:, 1]
    pl = np.tile([0, 1], 4)
    io = np.tile([0., .2, .4], len(y)//3)
    host = y[::3] + np.random.default_rng(99).normal(2, .25, y[::3].shape)
    bridge = np.arange(8) >= 6
    if case == "bridge":
        y[:20, pl == 1] = np.nan
        y[50:100, 1] = np.nan
        df, _ = iceman.bridge_tmt(y, x, c, pl, bridge)
    elif case == "joint":
        df, _ = iceman.ptm(y, ids, group, joint=True, Y_global=host,
                           host_protein_ids=ids, global_protein_ids=ids[::3])
    elif case == "iso":
        iso = dict(iota=io, kappa=.6, background=np.ones_like(y),
                   omega=np.eye(8)*.1, m_eff=1.5, floor=.03)
        df, _ = iceman.de(y, ids, group, isolation_interference=iso, plex_codes=pl)
    elif case == "de":
        df, _ = iceman.de(y, ids, group)
    else:
        df, _ = iceman.de(y, ids, design_matrix=x, contrast=c)
    for name, arr in dict(y=y, x=x, host=host, io=io).items():
        arr.astype("<f8").tofile(tmp_path/name)
    code = """
    library(iceman)
    read <- function(file,n) matrix(readBin(file,"double",n=100000,endian="little"),ncol=n,byrow=TRUE)
    y <- read("y",N)
    x <- read("x",K)
    id <- rep(0:239,each=3)
    pl <- rep(0:1,4)
    z <- switch(CASE,
      de=iceman_de(y,id,group=x[,2]),
      bridge=iceman_bridge_tmt(y,x,c(-1,1),pl,seq_len(8)>6),
      joint=iceman_ptm(y,id,group=x[,2],joint=TRUE,Y_global=read("host",N),
                       host_protein_ids=id,global_protein_ids=0:239),
      iso=iceman_de(y,id,group=x[,2],plex_codes=pl,
         isolation_interference=list(iota=as.vector(read("io",1)),kappa=.6,
         background=matrix(1,nrow(y),N),omega=diag(.1,N),m_eff=1.5,floor=.03)),
      iceman_de(y,id,design_matrix=x,contrast=x[5,]-x[1,]))
    writeBin(as.double(as.matrix(z[,COLS])),"out",endian="little")
    """
    cols = ["delta", "se", "p_bh", "q_bh", "q_dcov"]
    if case == "bridge":
        cols += ["t_stat", "n_active_plexes", "n_obs_clinical", "status"]
    else:
        cols += ["lrt", "df_use", "w_dcov"]
    code = (code.replace("CASE", json.dumps(case)).replace("COLS", "c("+json.dumps(cols)[1:-1]+")")
            .replace("N)", f"{len(x)})").replace("K)", f"{k})"))
    subprocess.run([os.environ["ICEMAN_RSCRIPT"], "--vanilla", "-e", code],
                   cwd=tmp_path, check=True)
    a = df[cols].to_numpy()
    b = np.fromfile(tmp_path/"out", dtype="<f8").reshape(a.shape, order="F")
    errors = dict(zip(cols, np.nanmax(abs(a-b), axis=0).tolist()))
    flips = int(np.sum((a[:, 4] <= .05) != (b[:, 4] <= .05)))
    print(json.dumps(dict(case=case, max_abs=errors, flips=flips)))
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-13)
    assert not flips


def test_automatic_raw_psm_path():
    y, ids, x, _ = _assay(2)
    feature = np.arange(len(ids))//2
    io = np.tile([0., .2, .4], len(y)//3)
    pl = np.arange(8)//4
    raw = dict(feature_ids=feature, iota=io, kappa=.5)
    z, p, iso = iceman.rollup_tmt_psms(np.exp2(y), ids, feature, io, plex_codes=pl, kappa=.5)
    implicit = iceman.de(y, ids, x[:, 1], plex_codes=pl, isolation_interference=raw)[0]
    explicit = iceman.de(z, p, x[:, 1], plex_codes=pl, isolation_interference=iso)[0]
    assert implicit.equals(explicit)


def test_orthomulti_streamed_with_coupled_plexes():
    rng = np.random.default_rng(1415)
    g, n = 65, 144
    ids = np.repeat(np.arange(g), 3)
    x = np.tile(np.eye(3), (48, 1))
    pl = np.arange(n)//12
    # The same asymmetric share deviation in each plex fixes orientation.
    axis = np.array([1., -1.] + [0.]*10)
    z = rng.exponential(.3, (len(ids), 1))
    y = 16 + np.tile(z*axis, 12) + rng.normal(0, .1, (len(ids), n))
    omega = np.kron(np.eye(12), .02*np.outer(axis, axis))
    profile = dict(iota=np.full_like(y,.1), kappa=.7, background=np.ones_like(y),
                   omega=omega, m_eff=np.full((len(ids),12),2.))
    df, d = iceman.de(y, ids, design_matrix=x, contrast=[-1.,1.,0.],
                      plex_codes=pl, isolation_interference=profile)
    assert 0 < d["iso_rho"] <= 1
    assert d["r_aux"] == 1
    assert d["covariance_factor_slots"] == g*(66+3*3)
    assert df.p_bh.notna().sum() >= 60


def test_zero_coupling_is_identical():
    y, ids, x, _ = _assay(2)
    profile = dict(iota=np.ones_like(y)*.1, kappa=0., floor=.15, m_eff=1)
    a = iceman.de(y, ids, x[:, 1])[0]
    b = iceman.de(y, ids, x[:, 1], isolation_interference=profile)[0]
    for name in a.select_dtypes(include="number"):
        assert a[name].to_numpy().tobytes() == b[name].to_numpy().tobytes()
