"""Export companion fits as self-contained vanilla R scripts.

Use the corresponding engine inputs and a zero-based output row idx.
For TMT idx counts distinct proteins in sorted order. For LMM a matrix
adds a family of responses for the selected treatment or time coefficient.
Only execute scripts from trusted sources.
"""
from pathlib import Path
import os
import re
import subprocess
import tempfile

import numpy as np
import pandas as pd

from ._engine_v8 import LIB, bh_adjust
from .bridge_tmt import bridge_tmt
from .glmm import glmm, glmm_precursor
from .lmm import lmm
from .omnibus import iceman_ns_basis, omnibus
from .ptm import ptm
from .tmt import rollup_tmt_psms


def _index(idx, size):
    if not isinstance(idx, (int, np.integer)) or not 0 <= idx < size:
        raise IndexError("Choose a zero-based output row")
    return int(idx)


_COMPANION_TOLS = {
    "lmm": 1e-10,
    "glmm": 1e-9,
    "glmm_precursor": 1e-9,
    "omnibus": 1e-10,
    "ptm": 1e-10,
    "tmt": 1e-10,
    "bridge_tmt": 1e-10,
}


def _seal(engine, tol, data):
    vals = [np.asarray(v, float).ravel(order="F") for v in data.values()]
    vals.append(np.asarray(list(engine.encode("ascii")), float))
    vals.append(np.asarray([float(tol)], float))
    x = np.concatenate(vals)
    tag = np.select([np.isnan(x), np.isposinf(x), np.isneginf(x)], [1, 2, 3])
    x[~np.isfinite(x) | (x == 0)] = 0
    a = np.r_[x.astype("<f8").view("u1"), tag]
    return [len(x), a.sum(), a @ (np.arange(1, len(a)+1) % 65521)]


def _literal(v):
    def number(x):
        if np.isnan(x):
            return "NA_real_"
        return format(x, ".17g") if np.isfinite(x) else ("Inf" if x > 0 else "-Inf")

    x = np.asarray(v, float)
    vals = [number(a) for a in x.ravel(order="F")]
    if not vals:
        return "numeric()"
    s = "c(" + ",\n  ".join(",".join(vals[i:i+8]) for i in range(0, len(vals), 8)) + ")"
    return f"matrix({s},{x.shape[0]},{x.shape[1]})" if x.ndim == 2 else s


def _render(engine, **data):
    if engine != "tmt" and np.isnan(data["claim"]).any():
        raise ValueError("Choose a testable row with BH adjustment")
    root = Path(__file__).resolve().parent
    parts = root / "_receipts_companion"
    if not parts.is_dir():
        parts = root.parent / "r" / "inst" / "receipts_companion"
    units = {"glmm": ["summary", "glmm"], "glmm_precursor": ["glmm_precursor", "glmm"]}
    tol = "1e-9" if engine.startswith("glmm") else "1e-10"
    from . import __version__
    lines = [f"# ICEMAN v{__version__} companion receipt. Run with Rscript --vanilla.",
             f'engine <- "{engine}"', f"tolerance <- {tol}"]
    lines.extend(f"{key} <- {_literal(value)}" for key, value in data.items())
    lines += ["ledger <- list(" + ",".join(data) + ")", "seal <- " + _literal(_seal(engine, tol, data))]
    for name in ["common", *units.get(engine, [engine]), "finish"]:
        lines.append((parts / (name+".R")).read_text(encoding="utf8"))
    return "\n".join(lines)


def verify_companion_r_receipt(script, rscript="Rscript"):
    """Run trusted receipt text without user or site libraries. Raise on failure."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "receipt.R"
        path.write_text(script, encoding="utf8")
        env = dict(os.environ, R_LIBS_USER="", R_LIBS_SITE="", R_LIBS="",
                   R_DEFAULT_PACKAGES="stats", OMP_NUM_THREADS="2",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        run = subprocess.run([rscript, "--vanilla", str(path)], cwd=folder,
                             env=env, capture_output=True, text=True, check=True)
        lines = [ln for ln in run.stdout.splitlines() if ln.strip()]
        if not lines or "FAIL" in run.stdout or "FAIL" in run.stderr:
            raise ValueError("Receipt did not report success")
        m = re.fullmatch(
            r"PASS (lmm|glmm|glmm_precursor|omnibus|ptm|tmt|bridge_tmt) max_abs_diff=([0-9.e+\-]+)",
            lines[-1].strip(),
        )
        if not m:
            raise ValueError("Receipt did not report a valid companion PASS marker")
        err = float(m.group(2))
        if not (0.0 <= err <= _COMPANION_TOLS[m.group(1)]):
            raise ValueError(f"Receipt max_abs_diff={err} exceeded tolerance for {m.group(1)}")
        return run.stdout


def _codes(x):
    return pd.factorize(np.asarray(x))[0]+1


def render_lmm_r_receipt(y, design, cluster_id, *, idx=0, contrast="treatment",
                         limit=0., prior=(0., 0.), penalty=1., order=0):
    """Replay a penalised censored ML fit and augment it with a BH family."""
    Y = np.atleast_2d(np.asarray(y, float))
    i = _index(idx, len(Y))
    k = ("treatment", "time").index(contrast)
    fits = [lmm(row, design, cluster_id, limit=limit, prior=prior, penalty=penalty,
                order=order) for row in Y]
    rows = [z["contrasts"].iloc[k].to_numpy() for z in fits]
    pv = np.array([LIB.t_sf_two_sided_c(a/b, df) for a, b, df in rows])
    a, b, df = rows[i]
    return _render("lmm", y=Y[i], X=design, cluster=_codes(cluster_id), prior=prior,
                   penalty=penalty, limit=limit, order_used=fits[i]["order"],
                   contrast=np.eye(3)[k+1], idx=i+1, p_all=pv,
                   claim=[a, b, df, a/b, pv[i], bh_adjust(pv)[i]])


def _mixed(engine, tab, i, state, X, contrast, cluster, Z, **data):
    n = len(X)
    if tab.status.iloc[i]:
        raise ValueError("Masked GLMM row")
    r = state.ravel()[:len(tab)*8].reshape(-1, 8)[i]
    fields = ("delta se df t_stat p_bh q_bh var_residual var_cluster_1" if engine == "glmm"
              else "beta se df stat p_value q_value sigma2_e sigma2_u")
    a = tab[fields.split()].to_numpy(float)
    return _render(engine, **data, X=X, contrast=contrast, cluster=_codes(cluster),
                   Z=np.ones(n) if Z is None else np.ravel(Z), prior=r[:2],
                   precision=r[2:6].reshape(2, 2), pilot_retry=r[6], retry=r[7],
                   idx=i+1, p_all=a[:, 4], claim=a[i, [0,1,2,3,4,6,7,5]])


def render_glmm_r_receipt(Y, design_matrix, contrast, cluster_id, Z=None, *, idx=0,
                          dpc=None, limit=None, gh_order=15, require_obs_estimable=False):
    """Single-group GLMM with one random coefficient, logistic or Tobit censoring."""
    if Z is not None and np.shape(Z) != (np.shape(Y)[1], 1):
        raise ValueError("Companion GLMM receipts require one random coefficient")
    n = np.shape(Y)[1]
    state = {}
    tab, diag = glmm(Y, design_matrix, contrast, cluster_id, Z, dpc=dpc, limit=limit,
                     gh_order=gh_order, require_obs_estimable=require_obs_estimable,
                     _receipt=state)
    i = _index(idx, len(tab))
    return _mixed("glmm", tab, i, state["state"], design_matrix, contrast, cluster_id, Z,
                  y=np.asarray(Y)[i], hard=limit is not None,
                  limit=np.broadcast_to(0 if limit is None else limit, n),
                  dpc=diag["dpc"] if limit is None else np.ones((n, 3)))


def render_glmm_precursor_r_receipt(Y, protein_ids, design, contrast, cluster_ids,
                                    Z=None, *, idx=0):
    """Rebuild the ion summaries and fit the single random-coefficient GLMM."""
    if Z is not None and np.shape(Z) != (np.shape(Y)[1], 1):
        raise ValueError("Companion GLMM receipts require one random coefficient")
    capture = {}
    tab = glmm_precursor(Y, protein_ids, design, contrast, cluster_ids, Z,
                         _receipt=capture).table
    g, n = len(tab), np.shape(Y)[1]
    i = _index(idx, g)
    state = capture["state"]
    r = state[g*8:]
    perm = r[2:2+n].astype(int)
    curves = r[2+n:2+4*n].reshape(3, n).T
    tech = r[2+4*n:2+(4+g)*n].reshape(g, n)[i]
    rows = r[2+(4+g)*n:].reshape(-1, 3)
    _, bridged, k_eff = rows[i]
    mask = _codes(protein_ids) == i+1
    keep, sig2, alpha = rows[g:][np.sort(_codes(protein_ids)) == i+1].T
    if not k_eff or (keep > 1).any():
        raise ValueError("Requires retained, unpooled precursor rows")
    return _mixed("glmm_precursor", tab, i, state, np.asarray(design)[perm], contrast,
                  np.asarray(cluster_ids)[perm], None if Z is None else np.asarray(Z)[perm],
                  Y=np.asarray(Y)[mask][:, perm], centre=r[0], origin=r[1], hard=0,
                  tech=tech, dpc=curves, bridged=bridged, k_eff=k_eff,
                  keep=keep, sig2=sig2, alpha_ion=alpha)


def render_omnibus_r_receipt(Y, design, contrast_matrix=None, *, idx=0, dpc=None,
                             moderate=True, spline_df=None, knots=None, boundary_knots=None):
    """Summary F test. For a natural spline pass raw time as design and spline_df."""
    X = np.asarray(design, float)
    data = dict(spline_df=0)
    if spline_df is not None:
        if contrast_matrix is not None:
            raise ValueError("Spline mode tests all spline columns")
        boundary = [min(X), max(X)] if boundary_knots is None else boundary_knots
        data = dict(spline_df=spline_df, time=X, boundary=boundary,
                    knots=[] if knots is None else knots)
        X = iceman_ns_basis(X, spline_df, knots=knots, boundary_knots=boundary)
    elif X.ndim != 2:
        raise ValueError("Supply a matrix or specify spline_df for a time vector")
    elif contrast_matrix is None:
        data.update(X=np.c_[np.ones(len(X)), X], C=np.eye(X.shape[1]+1)[1:])
    else:
        data.update(X=X, C=np.atleast_2d(contrast_matrix))
    fit = omnibus(Y, X, contrast_matrix, moderate=moderate, dpc=dpc, adjust="bh")
    i = _index(idx, len(fit.F_stat))
    diag = fit.diagnostics
    if dpc is None:
        dpc = [diag["intercept"], diag["slope"], 0]
    return _render("omnibus", Y=Y, **data, dpc=np.broadcast_to(dpc, (len(X), 3)),
                   pooled=diag["s0_sq"], d0=diag["d0"], idx=i+1, p_all=fit.p_value,
                   claim=[fit.F_stat[i],fit.df1[i],fit.df2[i],fit.p_value[i],fit.q_bh[i]])


def render_ptm_r_receipt(Y_site, site_ids, grp=None, *, idx=0, joint=True, **kwargs):
    """Joint PTM from matched per-run summaries and shared variance calibration."""
    if joint is None:
        joint = True
    if not joint:
        raise ValueError("Companion PTM receipts cover joint=True fits only")
    state = {}
    tab, diag = ptm(Y_site, site_ids, grp, joint=True, _receipt=state, **kwargs)
    i = _index(idx, len(tab))
    j = state["hosts"][i]
    if j < 0 or tab.status.iloc[i]:
        raise ValueError("Choose a tested site with a matched host")
    th, ts, df, ref = state["state"][i]
    pv = tab.p_bh.to_numpy()
    return _render("ptm", S=state["S"][i], vs=state["vs"][i], H=state["H"][j],
                   vh=state["vh"][j], X=state["X"], contrast=state["contrast"],
                   cs=state["cs"], ch=state["ch"], th=th, ts=ts, lambda_sh=diag["lambda_sh"],
                   residual_df=df, ref=ref, idx=np.isfinite(pv[:i+1]).sum(),
                   p_all=pv[np.isfinite(pv)],
                   claim=tab[["delta","se","df_use","t","lrt","p_bh","q_bh"]].iloc[i])


def render_bridge_tmt_r_receipt(Y, design_matrix, contrast, plex_codes, is_bridge,
                               *, idx=0, dpc=None):
    """Replay the two-arm joint bridge GLS fit and conditional plex shifts."""
    state = {}
    tab, diag = bridge_tmt(Y, design_matrix, contrast, plex_codes, is_bridge,
                           dpc=dpc, _receipt=state)
    i = _index(idx, len(tab))
    if tab.status.iloc[i]:
        raise ValueError("Untestable bridge contrast")
    return _render("bridge_tmt", Y=Y, X=np.asarray(design_matrix).reshape(np.shape(Y)[1], -1),
                   contrast=contrast, plex=state["plex"]+1, bridge=is_bridge, dpc=diag["dpc"],
                   claimed_aligned=state["aligned"][i], idx=i+1, p_all=tab.p_bh,
                   claim=tab.iloc[i,:6])


def render_tmt_r_receipt(reporters, protein_ids, feature_ids, isolation_interference=None,
                         *, idx=0, **kwargs):
    """Check all features for one sorted protein and conditional physical diagnostics."""
    state = {}
    y, ids, profile = rollup_tmt_psms(reporters, protein_ids, feature_ids,
                                      isolation_interference, _receipt=state, **kwargs)
    proteins = np.unique(ids)
    protein = proteins[_index(idx, len(proteins))]
    mask = state["protein"] == protein
    rows = ids == protein
    Y, io, bg = (state[key][mask] for key in ("Y","io","bg"))
    feature = np.unique(state["feature"][mask], return_inverse=True)[1]
    kappa = profile["estimated_kappa"]
    weights = np.zeros_like(y[rows])
    np.add.at(weights, feature, np.isfinite(Y)*(1-kappa*io[:, None])**2)
    q, base, scale = (profile[key][rows] for key in ("iota","background","scale"))
    plex = state["plex"]
    omega = np.zeros((len(plex), len(plex)))
    # These conditional diagnostics supplement the native feature outputs.
    pooled = np.nansum(Y*(1-kappa*io[:, None])**2, axis=0)
    pooled[pooled<=0] = np.nan
    jacobian = np.full_like(q, np.nan)
    soup = np.full_like(q, np.nan)
    for j in np.unique(plex):
        cols = np.flatnonzero(plex == j)
        block = profile["omega"][cols]
        block = block[:, cols] if block.shape[1] == len(plex) else block[:, :len(cols)]
        omega[np.ix_(cols, cols)] = block
        raw = np.exp2(y[rows][:, cols])
        amp = np.nansum(raw, axis=1)/np.maximum(1, np.isfinite(raw).sum(1))
        with np.errstate(invalid="ignore", divide="ignore"):
            sig = raw/amp[:, None]-q[:, cols]*base[:, cols]
            jacobian[:, cols] = np.where(sig > 0, sig*amp[:, None]/raw, np.nan)
            lever = q[:, cols]*scale[:, cols]/(np.log(2)*sig)
            soup[:, cols] = np.where(sig > 0, lever**2*np.diag(block), np.nan)
    return _render("tmt", Y=Y, io=io, bg=bg, Omega=omega, kappa=kappa,
                   plex=plex+1, feature=feature+1, floors=profile["estimated_floor"],
                   claimed_iota=q, claimed_scale=scale, claimed_background=base,
                   claimed_weights=weights, claimed_soup=soup, claimed_J=jacobian,
                   claimed_protein=np.log2(pooled), claim=y[rows])


def render_companion_r_receipt(engine, *args, **kwargs):
    """Dispatch by engine name using the matching renderer's arguments."""
    funcs = (render_lmm_r_receipt, render_glmm_r_receipt, render_glmm_precursor_r_receipt,
             render_omnibus_r_receipt, render_ptm_r_receipt, render_tmt_r_receipt,
             render_bridge_tmt_r_receipt)
    lookup = {f.__name__.removeprefix("render_").removesuffix("_r_receipt"): f for f in funcs}
    if engine not in lookup:
        raise ValueError("Unknown companion engine")
    return lookup[engine](*args, **kwargs)
