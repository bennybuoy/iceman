"""Crossed longitudinal models with random-effect-whitened surrogate variables."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._engine_v8 import LIB, _v2_call


@dataclass
class UnifiedResult:
    """Contrast estimates and one joint test per protein."""

    beta: np.ndarray
    se: np.ndarray
    stat: np.ndarray
    df: int
    p: np.ndarray
    q_bh: np.ndarray
    k_used: int
    sigma2_re: np.ndarray
    status: np.ndarray
    alpha_c: np.ndarray
    omega: np.ndarray
    df_test: np.ndarray
    joint_r2: np.ndarray
    signal_attenuation_ratio: np.ndarray
    absorption_risk: np.ndarray
    irls_fallback: np.ndarray
    warning: str


def _levels(ids, n, name):
    # Preserve missing values in lists of strings until after validation.
    ids = np.asarray(ids, dtype=object)
    if ids.shape != (n,) or pd.isna(ids).any():
        raise ValueError(f"Expected one nonmissing {name} label per visit")
    kind = pd.api.types.infer_dtype(ids)
    if kind in ("integer", "floating", "mixed-integer-float"):
        if any(not (-2**53 < v < 2**53) or v != int(v) for v in ids):
            raise ValueError(f"Use exact integer {name} IDs or supply strings")
        ids = ids.astype(np.int64)
    elif kind != "string":
        raise ValueError(f"Expected strings or integer {name} IDs")
    values, codes = np.unique(ids, return_inverse=True)
    return codes.astype(np.int32), len(values)


def fit_unified(Y, X, patient, plate, contrast=None, *, Z=None, k_max=4,
                limit=None, noise=0.0, control_mask=None, anchor_factors=False,
                return_receipt_state=False):
    """Fit protein rows on a full fixed design X, including any intercept.

    Set return_receipt_state=True to retain a snapshot for export_r_receipt.
    Columns of Y are visits, in residual-SD units. For censored values use
    NaN and supply a detection limit. Detection occurs when abundance plus
    Gaussian noise reaches the limit. Both limit and noise (SD) can be
    scalars or vectors per protein. Each row needs two observed values.
    Z has 1-3 patient columns (default intercept). Supply repeated patient
    IDs and crossed plate labels. Each vector must contain only nonmissing
    strings or exact integers with absolute value below 2**53. Use strings
    for larger identifiers. Use ns_basis to build spline columns in X.

    A contrast vector (default last coefficient) gives a signed t. Independent
    rows give a joint F and G by r beta and se. df is the full
    design ceiling. df_test gives the smaller of observed patients minus
    augmented rank and observed plates minus one per protein. A cluster
    counts once if any visit is measured. Masked rows have df_test zero. k_max
    caps automatic selection (0 disables factors). alpha_c and omega give
    corrected Huber alignments and gate weights. sigma2_re contains the
    row-major patient covariance then the plate variance per protein.
    A binary control_mask selects known null proteins for alignment
    and excludes them from testing (status -9). Set anchor_factors=True
    to restrict extraction too. joint_r2 and signal_attenuation_ratio
    are per contrast. warning summarises overlap or insufficient signal.
    Status 0 means converged, 1 looser convergence, negative masked (p=1).
    """
    y = np.asarray(Y, dtype=float)
    x = np.asarray(X, dtype=float)
    if y.ndim != 2 or not y.size or y.size > 2**31 - 1:
        raise ValueError("Expected a nonempty protein by visit matrix")
    g, n = y.shape
    from .csva import _warning
    if not isinstance(anchor_factors, (bool, np.bool_)):
        raise ValueError("anchor_factors must be a scalar boolean")
    if control_mask is not None:
        mask = np.asarray(control_mask)
        if mask.shape != (g,) or not np.isin(mask, [0, 1]).all() or not mask.any():
            raise ValueError("Expected a nonempty binary control_mask in protein order")
        control_mask = mask.astype(np.int32)
    elif anchor_factors:
        raise ValueError("anchor_factors requires control_mask")
    if (n > 1_000_000 or x.ndim != 2 or x.shape[0] != n or
            not 1 <= x.shape[1] <= 32 or not np.isfinite(x).all()):
        raise ValueError("Expected finite N by P design X with P <= 32")
    p = x.shape[1]
    if (not isinstance(k_max, (int, np.integer)) or
            not 0 <= k_max <= min(12, 32 - p, g)):
        raise ValueError("Require 0 <= k_max <= min(12, 32-P, G)")
    z = np.ones((n, 1)) if Z is None else np.asarray(Z, dtype=float)
    if z.ndim != 2 or z.shape[0] != n or not 1 <= z.shape[1] <= 3:
        raise ValueError("Expected N by q patient design Z, 1 <= q <= 3")
    q = z.shape[1]
    L = np.eye(p)[-1:] if contrast is None else np.atleast_2d(np.asarray(contrast, float))
    if L.ndim != 2 or L.shape[1] != p or not 1 <= len(L) <= p:
        raise ValueError("Expected a length P contrast or r by P matrix")
    r = len(L)
    ids, j = _levels(patient, n, "patient")
    plates, b = _levels(plate, n, "plate")
    if j <= p or not 2 <= b <= 256:
        raise ValueError("Require more patients than fixed effects and 2-256 plates")
    order = np.argsort(ids, kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(ids))].astype(np.int32)
    if limit is None:
        if np.isnan(y).any():
            raise ValueError("Supply limit for censored Y")
        limit = 0.
    curves = np.column_stack([np.broadcast_to(np.asarray(v, float), (g,))
                              for v in (limit, noise)])
    dims = np.array([g, n, p, j, b, q, r, k_max], np.int32)
    beta = np.empty((g, r))
    se = np.empty_like(beta)
    stats = np.empty((3, g))
    re = np.empty((g, q*q + 1))
    alignment = np.empty((r, k_max + 1))
    status = np.empty(g, np.int32)
    k = np.empty(1, np.int32)
    df = np.empty(1)
    df_test = np.empty(g)
    risk = np.empty((3, r))
    snapshot = np.zeros(q*q+1+n*k_max+(r*k_max)**2) if return_receipt_state else None
    fn = LIB.ice_unified_v41_c_receipt if return_receipt_state else LIB.ice_unified_v41_c
    try:
        _v2_call(fn, dims, y[:, order], x[order], offsets,
                 plates[order], z[order], L, curves, beta, se, stats, re,
                 alignment, status, k, df, df_test, control_mask, anchor_factors, risk,
                 *((snapshot,) if return_receipt_state else ()))
    except RuntimeError as exc:
        raise ValueError(f"{exc}. Check rank, crossed replication, censoring and k_max") from exc
    if r == 1:
        beta, se = beta[:, 0], se[:, 0]
    result = UnifiedResult(beta, se, stats[0], int(df[0]), stats[1], stats[2],
                         int(k[0]), re, status, alignment[:, 1:1+int(k[0])], alignment[:, 0], df_test,
                         risk[0], risk[1], risk[0] >= .10, risk[2].astype(bool),
                         _warning(risk[0] >= .10, risk[1]))
    if return_receipt_state:
        from .r_receipts import _state
        h = int(k[0])
        pos = q*q+1
        features = Y.index if isinstance(Y, pd.DataFrame) else np.arange(g)
        result.receipt_state = _state("fit_unified", features, status, stats[1],
            dict(X=x[order], patient=ids[order], plate=plates[order], Z_re=z[order],
                 contrast=L, pilot=snapshot[:pos], Z_lat=snapshot[pos:pos+h*n],
                 V_alpha=snapshot[pos+h*n:pos+h*n+(r*h)**2], alpha=result.alpha_c,
                 omega=result.omega, anchored=control_mask is not None,
                 anchor_factors=anchor_factors),
            dict(Y_g=y[:,order], limit=curves[:,0], noise=curves[:,1], re=re,
                 exp_beta=beta, exp_se=se, exp_stat=stats[0], exp_df=df_test,
                 exp_q_bh=stats[2]))
    return result
