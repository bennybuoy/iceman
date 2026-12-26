"""Synthetic calibration, invariance, failure and installed-R regression checks."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

import iceman


def _precursors(slope=False):
    rng = np.random.default_rng(142)
    g = 40
    ids = np.repeat(np.arange(12), 4)
    x = np.c_[np.ones(48), np.tile([-1.5, -.5, .5, 1.5], 12)]
    beta = rng.normal(.4, .3, g)
    mu = rng.normal(15, 1.2, (g, 1)) + beta[:, None]*x[:, 1]
    mu += rng.normal(0, .55, (g, 12))[:, ids]
    if slope:
        mu += rng.normal(0, .11, (g, 12))[:, ids]*x[:, 1]
    prot = np.repeat(np.arange(g), 4)
    y = mu[prot] + rng.normal(0, 1.1, (len(prot), 1)) + rng.normal(0, .2, (len(prot), 48))
    y[rng.random(y.shape) > .98/(1+np.exp(14-y))] = np.nan
    return y, prot, x, np.array([0., 1.]), ids, x if slope else None, beta


def _csva_assay():
    rng = np.random.default_rng(112)
    g, n = 600, 64
    x = np.c_[np.ones(n), np.arange(n) % 2]
    mu = rng.uniform(-2, 3, (g, 1))
    beta = np.where(np.arange(g) % 2, 1., -1.)
    y = mu + beta[:, None]*x[:, 1] + rng.normal(0, .45, (g, n))
    y[rng.random(y.shape) > .96/(1+np.exp(-1.6*y))] = np.nan
    return y, x, beta, mu[:, 0]


def test_no_scipy_and_openmp():
    script = """
import sys
sys.modules['scipy'] = None
import iceman, numpy as np
x = np.c_[np.ones(24), np.arange(24)%4]
y = 14 + np.random.default_rng(37).normal(size=(80,24))
y[::3,::4] = np.nan
a, _ = iceman.csva(y, x, [0,1])
b = iceman.glmm_precursor(y, np.arange(80)//2, x, [0,1], np.arange(24)//4)
assert a.status.sum() < 80 and b.table.status.sum() < 40
assert sys.modules['scipy'] is None
sys.stdout.buffer.write(a.values.tobytes() + b.table.values.tobytes())
"""
    def run(n):
        return subprocess.check_output([sys.executable, "-c", script],
                                       env=dict(os.environ, OMP_NUM_THREADS=str(n)))
    assert run(1) == run(4)


def test_csva_wls_and_permutations():
    rng = np.random.default_rng(147)
    x = np.c_[np.ones(60), np.arange(60) % 2, rng.normal(size=60)]
    y = rng.normal(size=(100, 60))
    v = rng.uniform(.2, 1.5, y.shape)
    c = [0, 1, -.3]
    fit, _ = iceman.csva(y, x, c, dpc=[0, 0, 1], sigma2=v, k_max=0)
    ref = [np.dot(c, np.linalg.lstsq(x/s[:, None], a/s, rcond=None)[0])
           for a, s in zip(y, np.sqrt(v))]
    err = float(np.max(abs(fit.delta-ref)))
    assert err < 1e-13
    y += rng.normal(size=(100, 1))*rng.normal(size=60)
    y[rng.random(y.shape) < .1] = np.nan
    rows, cols = rng.permutation(len(y)), rng.permutation(len(x))
    a, d = iceman.csva(y, x, c, sigma2=v)
    b, h = iceman.csva(y[np.ix_(rows, cols)], x[cols], c,
                       sigma2=v[np.ix_(rows, cols)], protein_ids=rows)
    assert d["k_hat"] > 0
    assert a.equals(b.sort_values("protein_id").reset_index(drop=True))
    for name in ("factors", "dpc"):
        np.testing.assert_array_equal(d[name][cols], h[name])
    print("WLS", err, "row_sample", 0.0)


def test_csva_minprob():
    y, x, beta, mu = _csva_assay()
    fit, d = iceman.csva(y, x, [0, 1], sigma2=.45**2, k_max=0)
    np.testing.assert_allclose(d["dpc"][0], [0, 1.6, .96], atol=.05, rtol=0)
    # MinProb with the run's 1% quantile and median protein SD among
    # proteins observed in at least half the visits. Compare the same rows.
    eligible = np.isfinite(y).mean(axis=1) >= .5
    sd = np.median(np.nanstd(y[eligible], axis=1, ddof=1))
    fill = np.random.default_rng(1).normal(np.nanquantile(y, .01, axis=0), sd, y.shape)
    v = np.where(np.isnan(y), fill, y)
    collapsed = v[:, 1::2].mean(axis=1) - v[:, ::2].mean(axis=1)
    low = (mu < -.3) & (fit.status.to_numpy() == 0)
    # Both arm means require observations and positive residual df.
    estimable = (np.isfinite(y[:, ::2]).any(axis=1) & np.isfinite(y[:, 1::2]).any(axis=1)
                 & (np.isfinite(y).sum(axis=1) > 2))
    np.testing.assert_array_equal(low, (mu < -.3) & estimable)
    errors = [float(np.mean(abs(a[low]-beta[low]))) for a in (fit.delta, collapsed)]
    print("low", low.sum(), errors)
    assert errors[0] < errors[1]


def test_csva_dropout():
    from iceman._engine_v8 import _fit_dpc_anchor_additive_with_diag_c
    rng = np.random.default_rng(3)
    x = np.c_[np.ones(80), np.arange(80) % 2]
    mu = rng.uniform(10, 17, (300, 1))
    y = mu + x[:, 1] + rng.normal(0, .45, (300, 80))
    keep = .99/(1+np.exp(-.5*(y-11)))
    keep[:40] *= .15
    y[rng.random(y.shape) > keep] = np.nan
    kw = dict(sigma2=.45**2, k_max=0)
    fit, d = iceman.csva(y, x, [0, 1], **kw)
    # No common root. Check the run-wise probit to logistic conversion
    # independently, then isolate attenuation by fixing those same curves.
    ordered = y[np.argsort(np.nanmin(y, axis=1))]
    ix = np.lexsort(ordered[::-1])
    st = np.arange(len(y))
    raw, _ = _fit_dpc_anchor_additive_with_diag_c(ordered[:, ix], st, st+1, ordered[:, ix])
    ref = np.c_[raw.alpha, raw.beta, 1-raw.pi0]
    ref[:, :2] *= np.sqrt(8/np.pi)
    np.testing.assert_array_equal(d["dpc"][ix], ref)
    fixed, _ = iceman.csva(y, x, [0, 1], dpc=d["dpc"], **kw)
    high = np.flatnonzero(mu[:40, 0] > 13)
    cc = np.nanmean(y[high, 1::2], axis=1) - np.nanmean(y[high, ::2], axis=1)
    assert not fit.status.sum() and not fixed.status.sum()
    dist = [float(np.mean(abs(a.delta.values[high]-cc))) for a in (fit, fixed)]
    print("dropout", len(high), dist)
    assert dist[0] < dist[1]
    np.testing.assert_array_equal(fit.delta[40:], fixed.delta[40:])


@pytest.mark.parametrize("slope", [False, True])
def test_recovery_and_invariance(slope):
    y, prot, x, c, ids, z, truth = _precursors(slope)
    a = iceman.glmm_precursor(y, prot, x, c, ids, z)
    assert a.to_frame().equals(a.table) and not a.diagnostics["masked"]
    assert np.all(a.n_precursors == 4) and np.all(a.sigma2_u > 0)
    cube = y.reshape(-1, 4, len(x))
    count = np.isfinite(cube).sum(axis=1)
    collapsed = np.nansum(cube, axis=1)/np.where(count, count, np.nan)
    b, _ = iceman.glmm(collapsed, x, c, ids, z, require_obs_estimable=True)
    ok = b.status.values == 0
    assert ok.sum() >= 35
    errors = [float(np.mean(abs(v[ok]-truth[ok]))) for v in (a.beta, b.delta.values)]
    print("recovery", slope, ok.sum(), errors)
    assert errors[0] < errors[1]
    order = np.random.default_rng(311).permutation(len(x))
    for p in (2, 3):
        if p == 3:
            x = np.c_[x, np.sin(np.arange(len(x)))]
            c = np.r_[c, 0]
            a = iceman.glmm_precursor(y, prot, x, c, ids, z)
        for seed in ([99] if p == 2 else [99, 0, 1, 2, 3, 4, 5]):
            mat = np.random.default_rng(seed).normal(size=(p, p))
            mixed = iceman.glmm_precursor(y, prot, x@mat, c@mat, ids, z)
            np.testing.assert_allclose(mixed.table, a.table, rtol=0, atol=1e-12)
            print("mix", slope, p, seed, np.nanmax(abs(mixed.table.values-a.table.values)))
        perm = iceman.glmm_precursor(y[:, order], prot, x[order], c, ids[order],
                                      z[order] if slope else None)
        np.testing.assert_allclose(perm.table, a.table, rtol=0, atol=1e-14)
        print("visits", slope, p, np.nanmax(abs(perm.table.values-a.table.values)))
    # Several indistinguishable intensity profiles with different fixed rows.
    y[:, ::5] = np.nan
    a = iceman.glmm_precursor(y, prot, x, c, ids, z)
    h = iceman.glmm_precursor(y[:, order], prot, x[order], c, ids[order],
                              z[order] if slope else None)
    np.testing.assert_allclose(a.table, h.table, rtol=0, atol=1e-14)
    print("ties", slope, np.nanmax(abs(h.table.values-a.table.values)))


def test_validation_and_masks():
    y, _, x, c, ids, _, _ = _precursors()
    y = y[:4].copy()
    y[3] = np.nan
    args = dict(Y=y, protein_ids=["a", "b", "a", "c"], design=x, contrast=c, cluster_ids=ids)
    fit = iceman.glmm_precursor(**args)
    assert list(fit.protein_ids) == ["a", "b", "c"] and list(fit.n_precursors) == [2, 1, 1]
    assert np.isfinite(fit.beta[1]) and np.isnan(fit.beta[2])
    assert fit.p_value[2] == fit.q_value[2] == 1
    with pytest.raises(ValueError, match="INT_MAX"):
        iceman.glmm_precursor(**(args | dict(Y=np.broadcast_to(1., (65536, 32768)))))
    for change in [dict(Y=y[:0]), dict(Y=np.full_like(y, np.inf)), dict(design=x[:1]),
                   dict(design=np.ones_like(x)), dict(design=np.full_like(x, np.nan)),
                   dict(design=np.ones((48, 49)), contrast=np.ones(49)),
                   dict(contrast=[0, 0]), dict(contrast=[0, np.nan]),
                   dict(Z=np.full_like(x, np.inf)), dict(Z=np.ones_like(x)),
                   dict(topology="crossed"), dict(topology="nested"),
                   dict(cluster_ids=np.arange(48)), dict(cluster_ids=[0]*48),
                   dict(cluster_ids=[0]*20+[np.nan]*28), dict(cluster_ids=ids[:-1])]:
        with pytest.raises(ValueError):
            iceman.glmm_precursor(**(args | change))
    for invalid in ([], [0, 1, -1, 2], [1, 2, 3, np.inf], [1, 2, None, 3],
                    [0, 1.1, 2, 3], ["a", "b", " ", "c"]):
        with pytest.raises(ValueError):
            iceman.glmm_precursor(**(args | dict(protein_ids=invalid)))


@pytest.mark.skipif("ICEMAN_RSCRIPT" not in os.environ, reason="requires installed R package")
def test_all_engine_parity(tmp_path):
    """Use binary input and output so text formatting cannot hide discrepancies."""
    rng = np.random.default_rng(151)
    ids = np.repeat(np.arange(120), 3)
    x = np.repeat(np.eye(2), 4, axis=0)
    group, pl = x[:, 1], np.arange(8) % 2
    y = rng.normal(16, 1, (120, 1))[ids] + rng.normal(0, .2, (360, 8))
    y[:90] += group
    host = y[::3] + rng.normal(1, .2, (120, 8))
    iso = dict(iota=np.tile([0., .2, .4], 120), kappa=.6, background=np.ones_like(y),
               omega=np.eye(8)*.1, m_eff=1.5, floor=.03)
    multi = np.tile(np.eye(3), (12, 1))
    latent = rng.normal(size=(120, 1))*rng.normal(size=36)
    panel = 14 + latent[ids] + rng.normal(0, .25, (360, 36))
    panel[:90] += multi[:, 1]
    stream = rng.normal(16, .4, (360, 258))
    stream[:60, 1::2] += .5
    stream[rng.random(stream.shape) < .02] = np.nan
    yp, proteins, design, contrast, clusters, z, _ = _precursors(True)
    yp[-4:] = np.nan
    cs, cx, _, _ = _csva_assay()
    for name, matrix in dict(y=y, host=host, panel=panel, stream=stream,
                             yp=yp, cs=cs).items():
        matrix.tofile(tmp_path/name)
    de_cs, info = iceman.de(panel, ids, multi[:, 1], csva="auto")
    assert info["csva_k_hat"] > 0
    precursor = iceman.glmm_precursor(yp, proteins, design, contrast, clusters, z)
    rows = np.array([[-1., 1, 0], [-1., 0, 1]])
    frames = dict(
        omnibus_summary=iceman.omnibus(panel[::3], multi, rows).to_frame(),
        omnibus_precursor=iceman.omnibus(panel, multi, rows, ids).to_frame(),
        de=iceman.de(y, ids, group)[0],
        iso=iceman.de(y, ids, group, plex_codes=pl, isolation_interference=iso)[0],
        bridge=iceman.bridge_tmt(y, x, [-1, 1], pl, np.arange(8) >= 6)[0],
        joint=iceman.ptm(y, ids, group, joint=True, Y_global=host, host_protein_ids=ids,
                         global_protein_ids=ids[::3])[0],
        csva=iceman.csva(cs, cx, [0, 1])[0],
        de_csva=de_cs,
        glmm=iceman.glmm(yp[::4], design, contrast, clusters, z)[0],
        glmm_precursor=precursor.table,
        glmm_precursor_intercept=iceman.glmm_precursor(yp, proteins, design,
                                                       contrast, clusters).table,
        ortho_multi=iceman.de(panel, ids, design_matrix=multi, contrast=[-1, 1, 0])[0],
        streaming_lrt=iceman.de(stream, ids, np.arange(258) % 2)[0])
    code = """
    library(iceman)
    stopifnot(iceman_version() == "0.1.0")
    read <- function(path, m, n) matrix(readBin(path, "double", m*n), m, byrow=TRUE)
    id <- rep(0:119, each=3)
    y <- read("y",360,8)
    g <- rep(0:1, each=4)
    pl <- rep(0:1,4)
    iso <- list(iota=rep(c(0,.2,.4),120), kappa=.6, background=matrix(1,360,8),
                omega=diag(.1,8), m_eff=1.5, floor=.03)
    panel <- read("panel",360,36)
    multi <- diag(3)[rep(1:3,12),]
    yp <- read("yp",160,48)
    x <- cbind(1, rep(c(-1.5,-.5,.5,1.5),12))
    cl <- rep(0:11, each=4)
    prec <- iceman_glmm_precursor(yp, rep(0:39,each=4), x, c(0,1), cl, Z=x)
    writeLines(names(prec$table), "names")
    rows <- rbind(c(-1,1,0),c(-1,0,1))
    fits <- list(
      omnibus_summary=iceman_omnibus(panel[seq(1,360,3),],multi,rows),
      omnibus_precursor=iceman_omnibus(panel,multi,rows,id),
      de=iceman_de(y,id,group=g),
      iso=iceman_de(y,id,group=g,plex_codes=pl,isolation_interference=iso),
      bridge=iceman_bridge_tmt(y,cbind(1-g,g),c(-1,1),pl,seq_len(8)>6),
      joint=iceman_ptm(y,id,g,joint=TRUE,Y_global=read("host",120,8),
                       host_protein_ids=id,global_protein_ids=0:119),
      csva=iceman_csva(read("cs",600,64),cbind(1,rep(0:1,32)),c(0,1))$df,
      de_csva=iceman_de(panel,id,group=multi[,2],csva="auto"),
      glmm=iceman_glmm(yp[seq(1,160,4),],x,c(0,1),cl,Z=x)$df,
      glmm_precursor=prec$table,
      glmm_precursor_intercept=iceman_glmm_precursor(yp, rep(0:39,each=4), x, c(0,1), cl)$table,
      ortho_multi=iceman_de(panel,id,design_matrix=multi,contrast=c(-1,1,0)),
      streaming_lrt=iceman_de(read("stream",360,258),id,group=rep(0:1,129)))
    """
    for name, frame in frames.items():
        if name.startswith(("glmm", "omnibus")) or name in ("csva", "de_csva"):
            cols = list(frame)
        else:
            cols = ["delta", "se", "p_bh", "q_bh", "q_dcov"]
            cols += ["t_stat", "status"] if name == "bridge" else ["lrt", "df_use"]
        frames[name] = frame[cols]
        code += (f'writeBin(as.double(as.matrix(fits${name}[,c({json.dumps(cols)[1:-1]})])),'
                 f'"{name}.bin")\n')
    subprocess.run([os.environ["ICEMAN_RSCRIPT"], "--vanilla", "-e", code],
                   cwd=tmp_path, check=True)
    assert (tmp_path/"names").read_text().splitlines() == list(precursor.table)
    for name, frame in frames.items():
        a = frame.to_numpy(dtype=float)
        b = np.fromfile(tmp_path/f"{name}.bin").reshape(a.shape, order="F")
        calls = [i for i, key in enumerate(frame) if key in ("q_bh", "q_dcov", "q_value")]
        assert calls and np.isfinite(a[:, calls]).any()
        flips = int(np.sum((a[:, calls] <= .05) != (b[:, calls] <= .05)))
        err = float(np.nanmax(abs(a-b)))
        print("parity_json", json.dumps(dict(case=name, rows=len(a), max_abs=err, flips=flips,
                                             columns=list(frame))))
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12 if name.startswith("glmm") else 1e-13)
        assert flips == 0


def test_csva_selective_floor_preserves_unthinned_mnar_power():
    """Theorem 4 selective floor: unthinned MNAR rows retain censoring Fisher info."""
    rng = np.random.default_rng(2026)
    g, n = 400, 80
    grp = np.repeat([0.0, 1.0], n // 2)
    X = np.column_stack([np.ones(n), grp])
    z_lat = rng.normal(size=n) + 0.45 * grp
    z_lat = (z_lat - z_lat.mean()) / z_lat.std()
    load = rng.normal(0.0, 0.6, size=(g, 1))
    base = np.full((g, 1), 19.5)
    base[:60] = 17.2
    Y = base + load * z_lat + rng.normal(0.0, 0.55, size=(g, n))
    Y[:60, n // 2:] += 1.0
    # Steep logistic MNAR dropout (no extra MCAR thinning -> retention == 1.0)
    p_det = 1.0 / (1.0 + np.exp(-(1.8 * (Y - 17.5))))
    Y[rng.random(Y.shape) > p_det] = np.nan
    tab, diag = iceman.csva(Y, X, [0.0, 1.0], mode="auto", return_receipt_state=True)
    assert diag["k_hat"] >= 1
    # Low-abundance planted MNAR proteins should retain strong recall (not wiped out by a blanket floor)
    low_calls = int((tab["q_bh"].iloc[:60] <= 0.05).sum())
    null_calls = int((tab["q_bh"].iloc[60:] <= 0.05).sum())
    assert low_calls >= 30, f"Expected >=30/60 unthinned sparse MNAR calls, got {low_calls}"
    assert null_calls <= 5, f"Expected <=5 null calls, got {null_calls}"
