"""Regression checks for the native coupled guards and joint site inference."""
import numpy as np
import pandas as pd
import pytest

import iceman
from iceman._engine_v8 import LIB, _v2_call, bh_adjust


def assay():
    r = np.random.default_rng(136)
    ids = np.repeat(np.arange(120), 4)
    m = len(ids)
    io = np.tile([0., .2, .5, .8], 120)
    base = r.normal(size=(120, 8))[ids]
    y = (14 + r.normal(size=(m, 1)) +
         np.log2((1 - io[:, None]) * np.exp2(base) + io[:, None]) +
         r.normal(scale=.02, size=base.shape))
    return y, ids, np.arange(8) % 2, io


def test_isopure_noop_and_channel_order():
    y, ids, grp, io = assay()
    plex = np.arange(8) // 4
    plain = iceman.de(y, ids, grp)[0]
    for x in (None, -io * 1e-6, io * 0, io * 1e-15):
        out, d = iceman.de(y, ids, grp, isolation_interference=x, plex_codes=plex)
        assert d["kappa_hat"] == 0 and plain.equals(out)
    out, d = iceman.de(y, ids, grp, isolation_interference=io, plex_codes=plex)
    assert 0 < d["kappa_hat"] <= 1
    assert not out.delta.equals(plain.delta)
    j = [2, 1, 0, 3, 7, 4, 6, 5]
    rev = iceman.de(y[:, j], ids, grp[j], isolation_interference=io, plex_codes=plex[j])[0]
    np.testing.assert_allclose(out.p_bh, rev.p_bh, atol=1e-13, rtol=0)


@pytest.mark.parametrize("value", [-.01, 25.])
def test_interference_fraction(value):
    y, ids, grp, io = assay()
    io[:2] = np.nan, value
    with pytest.raises(ValueError, match="divide percentage values by 100"):
        iceman.de(y, ids, grp, isolation_interference=io)


@pytest.mark.parametrize("loader", [iceman.load_fragpipe, iceman.load_maxquant])
def test_missing_protein_column(tmp_path, loader):
    path = tmp_path / "missing.tsv"
    path.write_text("Intensity A\tIntensity B\n1\t2\n")
    with pytest.raises(ValueError, match="Protein"):
        loader(str(path))


def test_lmm_identifiability():
    ids = np.repeat(np.arange(4), 2)
    y = np.arange(8, dtype=float)
    x = np.column_stack((np.ones(8), ids % 2, y % 2))
    for clusters in (np.arange(8), np.zeros(8)):
        with pytest.raises(ValueError, match="clusters"):
            iceman.lmm(y, x, clusters)
    with pytest.raises(ValueError, match="rank 3"):
        iceman.lmm(y, x[:, [0, 1, 1]], ids)
    y[1::2] = np.nan
    with pytest.raises(ValueError, match="rank 3"):
        iceman.lmm(y, x, ids)


@pytest.mark.parametrize("g,missing", [
    (4, "host"), (4, "site"), (60, "host"), (60, "site"), (60, "four_hosts"),
])
def test_joint_missing_arm(g, missing):
    rng = np.random.default_rng(20 if g == 4 else 42)
    grp = np.repeat([0, 1], 4)
    ids = np.arange(g)
    site = rng.normal(18, 1, (2*g, 8))
    host = rng.normal(20, 1, (g, 8))
    dropped = 4 if missing == "four_hosts" else g
    if missing == "site":
        site[:, 4:] = np.nan
    else:
        if missing == "four_hosts":
            host[4:] = np.where(host[4:] < 19, np.nan, host[4:])
        host[:dropped, 4:] = np.nan

    def fit(j):
        return iceman.ptm(site[:, j], ids.repeat(2), grp[j], joint=True,
                          Y_global=host[:, j], global_protein_ids=ids, host_protein_ids=ids)

    out, diag = fit(np.arange(8))
    assert len(out) == g and diag["n_tested"] == g - dropped
    assert out.iloc[:dropped][["p_bh", "q_bh"]].isna().all().all()
    assert not (out[["q_bh", "q_dcov"]] <= .05).any().any()
    permuted, _ = fit(rng.permutation(8))
    np.testing.assert_array_equal(out.p_bh, permuted.p_bh)


def test_load_guard_and_spline():
    y, ids, grp, _ = assay()
    a, d = iceman.de(y, ids, grp, load_shock_guard="off")
    assert not d["load_shock_warning"] and d["load_shock_miss_rng"] == 0
    assert a.equals(iceman.de(y, ids, grp, load_shock_guard="auto")[0])
    with pytest.raises(ValueError):
        iceman.de(y, ids, grp, load_shock_guard="invalid")
    r = np.random.default_rng(151)
    m = len(ids)
    z = (14 + np.outer(1 + r.normal(scale=.45, size=m), np.linspace(-1, 1, 8))
         + r.normal(scale=.05, size=y.shape))
    z[:45, 0] = z[45:75, 1] = z[75:90, 2] = np.nan
    for mode in ("auto", "on"):
        kw = dict(rt=np.arange(m), load_shock_guard=mode)
        out, d = iceman.de(z, ids, grp, **kw)
        assert d["load_shock_active"] and d["load_shock_edf_factor"] > 1
        rev = iceman.de(z[:, ::-1], ids, grp[::-1], **kw)[0]
        np.testing.assert_array_equal(out.p_bh, rev.p_bh)
    assert iceman.de(z, ids, grp)[1]["load_shock_warning"]


@pytest.mark.parametrize("dtype", [int, np.uint32, float, str])
def test_joint_aligned_hosts_and_offsets(dtype):
    y, ids, grp, _ = assay()
    ids = ids.astype(dtype)
    h = y + np.random.default_rng(8).normal(size=y.shape)
    h[:5, 2] = y[3:9, 4] = np.nan
    kw = dict(host_protein_ids=ids, global_protein_ids=ids)
    z, d = iceman.ptm(y, ids, grp, global_matrix=h, **kw)
    assert d["joint"] and d["n_matched"] == 120 and 0 <= d["lambda_sh"] <= 1
    np.testing.assert_array_equal(z.protein_id, np.unique(ids))
    np.testing.assert_array_equal(z.host_protein_id, z.protein_id.astype(str))
    rev = iceman.ptm(y[:, ::-1], ids, grp[::-1], Y_global=h[:, ::-1], joint=True, **kw)[0]
    np.testing.assert_array_equal(z.p_bh, rev.p_bh)
    y[ids == ids[8]] = np.nan
    offsets = h[::4][np.argsort(ids[::4])]
    z = iceman.ptm(y, ids, grp, joint=True, protein_offset=offsets)[0]
    v = iceman.ptm(y, ids, grp, joint=True, protein_offset=offsets[::-1],
                   host_unique_proteins=np.unique(ids)[::-1], host_protein_ids=ids)[0]
    np.testing.assert_allclose(z.delta, v.delta, atol=1e-9, rtol=0)


def test_directional_grw_cap():
    n = 600
    t = np.random.default_rng(9).normal(size=n)
    t[::3] += 7
    df = np.full(n, 12.)
    p = np.empty(n)
    _v2_call(LIB.f_sf_vec_v7_c, t*t, 1., df, n, p)
    k = np.full(n, 3, dtype="i")
    cov = np.sin(np.arange(n))
    folds = (np.arange(n) % 5).astype("i")

    def run(mask):
        result = np.empty((4, n))
        stat = np.zeros(4, "i")
        _v2_call(LIB.dcov_bh_v8_c, t, df, p, cov, k, mask, folds, n, 1,
                 .05, .35, 2.4, 25, 35, 42, 0, 0, 0., *result, stat, stat[1:],
                 stat[2:], np.zeros(1), stat[3:])
        assert stat[0] == 1
        return result

    raw = run(None)
    np.testing.assert_array_equal(raw, run(np.zeros(n, "i")))
    mask = np.arange(n) % 2 == 0
    w, pw, _, q = run(mask.astype("i"))
    assert (raw[1, mask] < p[mask]).any()
    np.testing.assert_array_equal(w[~mask], raw[0, ~mask])
    np.testing.assert_array_equal(pw, np.where(mask, np.maximum(raw[1], p), raw[1]))
    np.testing.assert_allclose(q, bh_adjust(pw), atol=1e-15, rtol=0)


@pytest.mark.parametrize("loader,key,field,values,channel", [
    ("load_proteome_discoverer", "Master Protein Accessions", "Isolation Interference [%]", [20, 50], "Abundance: "),
    ("load_maxquant", "Proteins", "PIF", [.8, .5], "Reporter intensity corrected "),
    ("load_fragpipe", "Protein ID", "Purity", [80, 50], "Reporter intensity "),
])
def test_tmt_metadata(tmp_path, loader, key, field, values, channel):
    path = tmp_path / "test.tsv"
    pd.DataFrame({key: ["P1", "P1"], field: values, "RT": [1, 4], "Plex": ["A", "B"],
                  channel+"126": [4, 2], channel+"127": [2, 8]}).to_csv(path, sep="\t", index=False)
    y, _, _, _, _, _, meta = getattr(iceman, loader)(str(path))
    np.testing.assert_allclose(meta["isolation_interference"], [.2, .5])
    np.testing.assert_array_equal(meta["rt"], [1, 4])
    np.testing.assert_array_equal(meta["plex_codes"], [0, 0, 1, 1])
    assert y.shape == (2, 4) and np.isfinite(y).sum() == 4


def test_prepared_interference_continuity_and_lock():
    y, ids, grp, io = assay()
    base = iceman.de(y, ids, grp)[0]
    profile = dict(iota=io, kappa=0., background=np.ones_like(y), omega=np.eye(len(grp)))
    assert base.equals(iceman.de(y, ids, grp, isolation_interference=profile)[0])
    # Force a positive coupling so this also tests the curved kernel at the limit.
    profile.update(kappa=1., iota=io*1e-16)
    z, diag = iceman.de(y, ids, grp, isolation_interference=profile)
    assert diag["kappa_hat"] == 1
    cols = ["delta", "se", "p_bh", "p_dcov"]
    np.testing.assert_allclose(z[cols], base[cols], atol=1e-11, rtol=0)


def test_joint_ptm_glp_arm_and_profiled_se():
    rng = np.random.default_rng(123)
    g, n = 60, 8
    ids = np.arange(g)
    host = rng.normal(20.0, 0.2, (g, 3 * n))
    site = host - 2.0
    host[:30, :n] = np.nan
    x_treat = np.repeat(np.eye(3), n, axis=0)
    x_treat[:, 0] = 1.0
    x_cell = np.repeat(np.eye(3), n, axis=0)
    for design, contrast in ((x_treat, [0, 1, 0]), (x_cell, [-1, 1, 0])):
        res, _ = iceman.ptm(
            site, ids, design_matrix=design, contrast=contrast,
            Y_global=host, global_protein_ids=ids, host_protein_ids=ids,
            joint=True, normalize_mode="none", global_normalize_mode="none",
        )
        assert res["p_bh"].iloc[:30].isna().all()
        assert int((res["q_bh"].iloc[:30] <= 0.05).sum()) == 0
        assert int((res["q_dcov"].iloc[:30] <= 0.05).sum()) == 0

    # Unbalanced 3-vs-5 must be symmetric under group flip.
    h8 = rng.normal(20.0, 0.2, (g, 8))
    s8 = h8 - 2.0
    g1 = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    r1, _ = iceman.ptm(s8, ids, grp=g1, Y_global=h8, global_protein_ids=ids, host_protein_ids=ids, joint=True)
    r2, _ = iceman.ptm(s8, ids, grp=1 - g1, Y_global=h8, global_protein_ids=ids, host_protein_ids=ids, joint=True)
    assert int(r1["p_bh"].notna().sum()) == g and int(r2["p_bh"].notna().sum()) == g
    assert float(np.nanmax(np.abs(r1["se"] - r2["se"]))) < 1e-4

    # Near-zero LRT profiled SE must be invariant to centring the group column.
    s8[0, :] = h8[0, :] - 2.0 + np.array([0.05, -0.05, 0.05, -0.05, 0.05, -0.05, 0.05, -0.05])
    x_unc = np.column_stack([np.ones(8), np.array([0, 0, 0, 0, 1, 1, 1, 1], float)])
    x_cen = np.column_stack([np.ones(8), np.array([-0.5, -0.5, -0.5, -0.5, 0.5, 0.5, 0.5, 0.5], float)])
    ru, _ = iceman.ptm(s8, ids, design_matrix=x_unc, contrast=[0, 1], Y_global=h8, global_protein_ids=ids, host_protein_ids=ids, joint=True, normalize_mode="none", global_normalize_mode="none")
    rc, _ = iceman.ptm(s8, ids, design_matrix=x_cen, contrast=[0, 1], Y_global=h8, global_protein_ids=ids, host_protein_ids=ids, joint=True, normalize_mode="none", global_normalize_mode="none")
    assert float(np.nanmax(np.abs(ru["se"] - rc["se"]))) < 1e-4

