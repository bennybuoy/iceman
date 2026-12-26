"""Protein-level censored surrogate variable analysis."""
from __future__ import annotations

import ctypes as ct

import numpy as np
import pandas as pd

from ._engine_v8 import LIB

_MODES = ("strict_orthogonal", "ruv", "auto", "anchor_align", "anchor_factors", "pa_eb")


def _integer(value, limit, name):
    if not isinstance(value, (int, np.integer)) or not 0 <= value <= limit:
        raise ValueError(f"{name} must be an integer between 0 and {limit}")
    return int(value)


def _anchor_options(mode, controls, control_mask, anchor_factors):
    if not isinstance(anchor_factors, (bool, np.bool_)):
        raise ValueError("anchor_factors must be a scalar boolean")
    if control_mask is not None:
        if controls is not None:
            raise ValueError("Supply only one of controls and control_mask")
        controls = control_mask
        if mode in ("off", "auto"):
            mode = "anchor_align"
    if anchor_factors:
        if mode not in ("off", "auto", "anchor_align", "anchor_factors"):
            raise ValueError("anchor_factors conflicts with the selected mode")
        mode = "anchor_factors"
    return mode, controls


def _warning(risk, attenuation):
    flags = []
    if np.any(risk):
        flags.append("absorption_risk")
    if not np.isfinite(attenuation).all():
        flags.append("insufficient_signal")
    return ",".join(flags)


def csva(Y, design_matrix, contrast, mode="auto", controls=None, dpc=None,
         sigma2=None, k_max=10, min_df_perp=20, sample_ids=None, *,
         protein_ids=None, peptides=None, premoderated=False,
         control_mask=None, anchor_factors=False, return_receipt_state=False):
    """Fit a censored GLM to G by N log2 intensities (NaN for missing).

    Set return_receipt_state=True to retain a snapshot for export_r_receipt.
    Supply a full-rank N by P design (including any intercept) and P-vector
    contrast. Run profiles fix the reduction order across column permutations.
    Optional unique sample IDs break ties. Factors are returned
    in input order. With controls in protein order, anchor_align uses
    controls for slope estimation and anchor_factors also restricts factor
    learning to them (at least 50 screened). Controls receive p=1. Supply
    independent curves and premoderated variances to isolate preprocessing.
    pa_eb uses parallel analysis and extra alignment shrinkage. The risk
    flag means joint aligned partial R-squared >= 0.10. The auto mode uses a half-sample modal search and veto.
    RUV takes a G-vector negative-control mask. Strict orthogonal mode fits
    factors without subtracting a slope.

    dpc is (intercept, slope, detection ceiling) or N such triples. sigma2
    may be scalar, per protein or per cell. Omit both for native curve fitting
    and one variance shrinkage pass. Automatic detection first tries a shared
    curve, then run curves with a protein-specific dropout correction.
    Set premoderated for already moderated variances. peptides defaults to two per protein for factor screening.
    Set k_max=0 for the unadjusted fit. Returns (data frame, diagnostics).
    With factors, the measured design must span the augmented model.
    Incomplete adjusted rows use a measured-only WLS variance floor when automatic
    protein-specific dropout thinning (retention < 1) is active.
    control_mask selects control alignment by default. Set anchor_factors
    to learn factors from controls too. joint_r2 measures contrast overlap.
    signal_attenuation_ratio estimates the fraction of RMS signal removed
    (NaN for insufficient baseline energy). See warning for these flags.
    Untestable rows have status 1 and p=1 in the BH family.
    """
    mode, controls = _anchor_options(mode, controls, control_mask, anchor_factors)
    if mode not in _MODES:
        raise ValueError(f"Unknown csva mode {mode!r}")
    cap = _integer(k_max, 15, "k_max")
    threshold = _integer(min_df_perp, 2**31-1, "min_df_perp")
    y = np.asarray(Y, dtype=float)
    x = np.asarray(design_matrix, dtype=float)
    c = np.asarray(contrast, dtype=float)
    if y.ndim != 2 or not y.size or x.ndim != 2:
        raise ValueError("Y and design_matrix must be nonempty matrices")
    g, n = y.shape
    if not isinstance(premoderated, (bool, np.bool_)):
        raise ValueError("premoderated must be a scalar boolean")
    if dpc is not None and np.shape(dpc) not in ((3,), (n, 3)):
        raise ValueError("Expected a detection triple or an N by 3 matrix")
    p = x.shape[1]
    if x.shape[0] != n or not 1 <= p <= min(n, 16) or c.shape != (p,):
        raise ValueError("Incompatible design or contrast dimensions")
    if protein_ids is None:
        protein_ids = Y.index if isinstance(Y, pd.DataFrame) else np.arange(g)
    if np.shape(protein_ids) != (g,):
        raise ValueError("Expected one protein_id per row")
    # Fix the order of protein reductions before choosing the sample order.
    # A minimum usually distinguishes rows. Resolve ties by sorted profiles.
    lows = np.fmin.reduce(y, axis=1)
    rows = np.argsort(lows, kind="stable")
    tied = np.flatnonzero(np.diff(lows[rows]) == 0)
    if tied.size:
        ix = np.unique(np.r_[tied, tied+1])
        subset = rows[ix]
        rows[ix] = subset[np.lexsort(np.sort(y[subset], axis=1).T[::-1])]
    # Use only the prefix needed to distinguish run profiles. Tie-break
    # identical profiles by their per-run inputs, then by sample ID.
    ctl = np.zeros(g, dtype=np.int32) if controls is None else np.asarray(controls)
    if ctl.shape != (g,) or not np.isin(ctl, [0, 1]).all() or (mode in ("ruv", "anchor_align", "anchor_factors") and not ctl.any()):
        raise ValueError("Expected a protein control mask with positive entries for RUV or anchoring")
    # Non-control profiles must not seed the finite Krylov iteration.
    key_rows = rows[ctl[rows].astype(bool)] if mode == "anchor_factors" else rows
    keys = []
    for i in key_rows:
        row = y[i]
        keys.append(row)
        if np.unique(row).size == n:
            break
    else:
        if dpc is not None:
            keys.extend(np.broadcast_to(np.asarray(dpc, float), (n, 3)).T)
        if np.shape(sigma2) == y.shape:
            keys.extend(np.asarray(sigma2, float)[key_rows])
        keys.extend(x.T)
    if sample_ids is not None:
        ids = np.asarray(sample_ids)
        if ids.shape != (n,) or pd.isna(ids).any() or len(np.unique(ids)) != n:
            raise ValueError("sample_ids must be unique and complete")
        keys.append(ids)
    order = np.lexsort(keys[::-1])
    columns = None
    if dpc is None:
        y = y[np.ix_(rows, order)]
    else:
        y = y[rows]
        columns = np.ascontiguousarray(order, dtype=np.int32)
    x = x[order]
    pep = np.broadcast_to(2 if peptides is None else peptides, (g,))
    if not np.all((pep >= 0) & (pep <= 2**31-1) & (pep == np.floor(pep))):
        raise ValueError("Invalid peptide counts")
    if dpc is not None:
        dpc = np.broadcast_to(np.asarray(dpc, dtype=float), (n, 3))[order]
    width = 1
    if sigma2 is not None:
        v = np.asarray(sigma2, dtype=float)
        if v.shape == (g, n):
            width = n
            sigma2 = v[np.ix_(rows, order)] if columns is None else v[rows]
        else:
            sigma2 = np.broadcast_to(v.reshape(g) if v.shape == (g, 1) else v, (g,))[rows]
    z, out = np.empty((n, 15)), np.empty((8, g))
    meta, fitted = np.empty(9), np.empty((n, 3))
    extra = np.empty(260)
    attenuation = np.empty(1)
    snapshot = np.zeros(6+g*(n+2)) if return_receipt_state else None
    fn = LIB.ice_csva_v41_c_receipt if return_receipt_state else LIB.ice_csva_v41_c
    fn.argtypes = ([ct.c_size_t]*5 + [ct.c_int]*2 + [ct.c_size_t, ct.c_int]
                   + [ct.c_void_p]*(15 if return_receipt_state else 14))
    # The curve fitter consumes canonical row-major profiles. With supplied
    # curves the GLM can index either contiguous layout directly.
    layout = 0
    if dpc is not None and y.flags.f_contiguous:
        layout |= 1
    else:
        y = np.ascontiguousarray(y)
    if sigma2 is not None:
        if width == n and sigma2.flags.f_contiguous:
            layout |= 2
        else:
            sigma2 = np.ascontiguousarray(sigma2)
    arrays = [columns, y, np.ascontiguousarray(x), np.ascontiguousarray(c),
              sigma2, None if dpc is None else np.ascontiguousarray(dpc)]
    arrays.extend([np.ascontiguousarray(a[rows], dtype=np.int32) for a in (pep, ctl)])
    arrays.extend([z, out, meta, fitted, extra, attenuation])
    if return_receipt_state:
        arrays.append(snapshot)
    rc = fn(g, n, p, cap, threshold, _MODES.index(mode), int(premoderated),
          width, layout, *(None if a is None else a.ctypes.data for a in arrays))
    if rc == -3 and mode.startswith("anchor_"):
        raise ValueError("Insufficient controls or non-positive corrected loading Gram")
    if rc == -3:
        raise ValueError("RUV needs observed controls and at least k_hat + 2 usable "
                         "controls with informative loadings when factors are retained")
    if rc:
        raise ValueError("csva fit failed. Check full rank, nonzero contrast, DPC and positive variances")
    out = out[:, np.argsort(rows)]
    k = int(meta[0])
    factors = np.empty((n, k))
    factors[order] = z[:, :k]
    curves = np.empty_like(fitted)
    curves[order] = fitted
    diag = dict(k_hat=k, factors=factors, omega_alpha=meta[1], T2_alpha=meta[2],
                modal_frac=meta[3], guard_triggered=bool(meta[4]), screen=int(meta[5]),
                core=int(meta[6]), lambda1=meta[7], MP1=meta[8], dpc=curves,
                df_perp=n-p, mode=mode, max_r2_x=extra[0], joint_r2_x=extra[1],
                joint_r2=extra[1], signal_attenuation_ratio=attenuation[0],
                warning=_warning(extra[2], attenuation),
                absorption_risk=bool(extra[2]), pa_cutoff=extra[3], contrast_scale=extra[4],
                r2_x=extra[5:5+k].copy(), alpha=extra[20:20+k].copy(),
                V_alpha=extra[35:35+k*k].reshape(k, k).copy())
    df = pd.DataFrame(dict(protein_id=np.asarray(protein_ids), delta=out[0], se=out[1],
                           df=out[2], t_stat=out[3], p_bh=out[4], q_bh=out[5],
                           n_obs=out[6].astype(int), status=out[7].astype(int)))
    if return_receipt_state:
        aux = snapshot[5:-1].reshape(g, n+2)[np.argsort(rows)]
        from .r_receipts import _state
        diag["receipt_state"] = _state("csva", protein_ids, out[7], out[4],
            dict(X=design_matrix, contrast=c, Z=factors, dpc=curves, mode=_MODES.index(mode),
                 screen=meta[5], alpha=diag["alpha"], V_alpha=diag["V_alpha"],
                 omega=meta[1], table_b=snapshot[0], table_pi=snapshot[-1], grid=snapshot[1],
                 energy=snapshot[2:5], exp_joint_r2=extra[1], exp_attenuation=attenuation),
            dict(Y_g=Y, control=ctl, retention=aux[:,0], d0=aux[:,1],
                 sigma2=aux[:,2:][:,np.argsort(order)], exp_delta=out[0], exp_se=out[1],
                 exp_df=out[2], exp_t=out[3], exp_q_bh=out[5]))
    return df, diag
