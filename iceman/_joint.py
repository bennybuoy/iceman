"""Identifier alignment and native joint PTM bindings."""
from collections.abc import Mapping

import numpy as np
import pandas as pd

from ._engine_v8 import (
    LIB,
    MAX_N_LIMIT,
    _canonical_profile_rows,
    _canonical_row_order,
    _make_v6_oof_folds,
    _refine_run_order_rows,
    _v2_call,
    bh_adjust,
)


def _ids(x):
    x = np.asarray(x)
    if x.ndim != 1 or pd.isna(x).any():
        raise ValueError("Expected a vector of non-missing identifiers")
    return x if x.dtype.kind in "iuf" else x.astype(str)


def _summary(y, ids, mode, perm, weights=None):
    y = np.asarray(y, float)
    ids = _ids(ids)
    if y.shape != (len(ids), len(perm)) or np.isinf(y).any() or len(ids) > MAX_N_LIMIT:
        raise ValueError("Invalid assay dimensions or intensities")
    rows = np.flatnonzero(np.isfinite(y).any(axis=1))
    if not len(rows):
        raise ValueError("No observed assay rows")
    rows = rows[_canonical_row_order(y, ids[rows], perm=perm, row_idx=rows)]
    names, st, counts = np.unique(ids[rows], return_index=True, return_counts=True)
    g, n = len(names), len(perm)
    eta, v = np.empty((2, g, n))
    ke = np.empty(g, np.int32)
    curve = np.empty(3)
    modes = {"none": 0, "auto": 1, "oof_shorth": 1, "global": 2}
    if mode not in modes:
        raise ValueError("Unsupported joint normalisation mode")
    if weights is not None:
        if np.shape(weights) != ids.shape:
            raise ValueError("Expected one weight per site row")
        weights = np.asarray(weights, float)[rows]
    _v2_call(LIB.ice_joint_summary_c, len(rows), g, n, modes[mode],
             st.astype("i"), (st + counts).astype("i"), y[np.ix_(rows, perm)], weights,
             eta, v, ke, curve)
    return names, eta, v, ke, counts.astype("i"), curve


def joint_ptm(Y_site, site_ids, grp, *, Y_global=None, global_protein_ids=None,
              host_protein_ids=None, protein_offset=None, protein_offset_var=None,
              host_unique_proteins=None, design_matrix=None, contrast=None,
              normalize_mode="auto", global_normalize_mode="auto", site_ion_weights=None,
              use_hc2_guard=True, require_obs_estimable=False, cov_mode="struct_qc", _receipt=None):
    y = np.asarray(Y_site, float)
    ids = _ids(site_ids)
    if y.ndim != 2 or not 2 <= y.shape[1] <= MAX_N_LIMIT:
        raise ValueError("Invalid site matrix")
    n = y.shape[1]
    if design_matrix is None:
        if contrast is not None or np.shape(grp) != (n,) or set(grp) != {0, 1}:
            raise ValueError("Supply binary grp or design_matrix and contrast")
        design_matrix, contrast = np.column_stack((np.ones(n), grp)), [0, 1]
    X, c = np.asarray(design_matrix, float), np.asarray(contrast, float)
    if (X.shape != (n, c.size) or c.ndim != 1 or not 1 <= c.size <= n
            or not np.isfinite(X).all() or not np.isfinite(c).all()):
        raise ValueError("Invalid joint design or contrast")
    host = Y_global if Y_global is not None else protein_offset
    if np.ndim(host) != 2 or np.shape(host)[1] != n or (Y_global is not None and protein_offset is not None):
        raise ValueError("Supply either a matching global assay or protein_offset")
    host_arr = np.asarray(host, float)
    if y.shape[0] != len(ids) or np.isinf(y).any() or np.isinf(host_arr).any():
        raise ValueError("Invalid assay dimensions or intensities")
    if Y_global is not None:
        host_perm_ids = _ids(global_protein_ids)
        if len(host_perm_ids) != host_arr.shape[0]:
            raise ValueError("Invalid assay dimensions or intensities")
    elif host_unique_proteins is not None:
        host_perm_ids = _ids(host_unique_proteins)
        if len(host_perm_ids) != host_arr.shape[0]:
            raise ValueError("Expected one unique ID per host")
    else:
        host_perm_ids = np.arange(host_arr.shape[0])

    def _joint_rows():
        yield from _canonical_profile_rows(y, ids)
        yield from _canonical_profile_rows(host_arr, host_perm_ids)
        for row in X.T:
            yield row

    perm = _refine_run_order_rows(_joint_rows(), n, relative=False)
    names, S, vs, ke, counts, cs = _summary(y, ids, normalize_mode, perm, site_ion_weights)
    g = len(names)
    unique = np.unique(ids)
    if Y_global is not None:
        hosts, H, vh, kh, _, ch = _summary(host, global_protein_ids, global_normalize_mode, perm)
    else:
        H = np.asarray(host, float)[:, perm]
        if protein_offset_var is not None and np.shape(protein_offset_var) != H.shape:
            raise ValueError("Offset variance must match the offset")
        vh = np.full_like(H, .01) if protein_offset_var is None else np.asarray(protein_offset_var, float)[:, perm]
        if np.isinf(H).any() or np.any((~np.isfinite(vh) | (vh < 0)) & np.isfinite(H)):
            raise ValueError("Invalid offset or variance")
        vh = np.maximum(vh, 1e-6)
        ch = np.array([-50., 1., 0.])
        if host_unique_proteins is None:
            if len(H) == len(unique):
                ix = np.searchsorted(unique, names)
                H, vh = H[ix], vh[ix]
            elif len(H) != g:
                raise ValueError("Expected one offset per unique site")
            hosts, host_protein_ids, kh = names, dict(zip(names, names)), ke
        else:
            hosts = _ids(host_unique_proteins)
            if len(hosts) != len(H) or len(np.unique(hosts)) != len(hosts):
                raise ValueError("Expected one unique ID per host")
            kh = np.ones(len(hosts), np.int32)
    if isinstance(host_protein_ids, Mapping):
        mapping = {str(k): str(v) for k, v in host_protein_ids.items()}
    else:
        hp = _ids(host_protein_ids)
        keys = ids if len(hp) == len(ids) else unique if len(hp) == len(unique) else names
        if len(keys) != len(hp):
            raise ValueError("Host IDs must align to site rows or unique sites")
        mapping = {}
        for k, v in zip(keys, hp):
            if mapping.setdefault(str(k), str(v)) != str(v):
                raise ValueError("Conflicting hosts for one site")
    labels = [mapping.get(str(k), "") for k in names]
    use = np.isin(hosts.astype(str), labels)
    if use.sum() >= 30:
        hosts, H, vh, kh = hosts[use], H[use], vh[use], kh[use]
    index = {str(k): i for i, k in enumerate(hosts)}
    ix = np.array([index.get(k, -1) for k in labels], np.int32)
    if not len(hosts) or len(H) > MAX_N_LIMIT:
        raise ValueError("Invalid host table size")
    out, cov, flags, diag = np.empty((g, 5)), np.empty((g, 7)), np.empty((g, 9), np.int32), np.empty(9)
    fn = LIB.ice_joint_c
    extra = ()
    if _receipt is not None:
        fn = LIB.ice_joint_c_receipt
        state = np.zeros((g, 4))
        extra = (state,)
        _receipt.update(X=X[perm], contrast=c, S=S, H=H, vs=vs, vh=vh,
                        cs=cs, ch=ch, hosts=ix, state=state)
    _v2_call(fn, g, len(H), n, c.size, use_hc2_guard, require_obs_estimable,
             X[perm], c, S, vs, ke, counts, H, vh, kh, ix, cs, ch, out, cov, flags, diag, *extra)
    delta, se, lrt, df, p = out.T
    t = delta / se
    dfc = np.where(np.isfinite(df), df, 1.)
    folds = _make_v6_oof_folds(t, dfc)
    w, pd_cov, q1, q = np.empty((4, g))
    stat = np.zeros(4, np.int32)
    _v2_call(LIB.dcov_bh_v8_c, t, dfc, p, cov, ke, flags[:, 7], folds,
             g, 7, .05, .35, 2.4, 25, 35, 42, 0, 0, 0., w, pd_cov, q1, q,
             stat, stat[1:], stat[2:], np.zeros(1), stat[3:])
    a, b, pairs, rescued, pos, neg, drop, cap, status = flags.T
    result = pd.DataFrame(dict(protein_id=names, host_protein_id=labels, k_ions=counts, k_eff=ke,
        n_obs_S=a, n_obs_H=b, n_obs_pair=pairs, n_rescued_runs=rescued, n_obs_A=pos, n_obs_B=neg,
        rescued_from_drop=drop.astype(bool), sparse_rescued_capped=cap.astype(bool),
        obs_estimable=~drop.astype(bool), delta=delta, se=se, lrt=lrt, df_use=df, t=t, p_bh=p,
        q_bh=bh_adjust(p), w_dcov=w, p_dcov=pd_cov, q_dcov_stage1=q1, q_dcov=q, status=status))
    return result, dict(joint=True, lambda_sh=float(diag[8]), n_hc2_raised=int(diag[6]),
        n_sparse_rescued_capped=int(np.sum(cap & np.isfinite(p))), n_matched=int(sum(ix >= 0)),
        n_tested=int(np.isfinite(p).sum()), stoich=dict(gamma_scale=float(diag[4]),
        gamma_sub=min(1., float(diag[4])), heter_ratio=float(diag[7])))
