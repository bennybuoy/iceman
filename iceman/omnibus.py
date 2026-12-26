"""Calibrated F tests of a full row space of linear contrasts."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._engine_v8 import LIB, _v2_call, run_ice_v8_c


@dataclass
class OmnibusResult:
    """One result per protein. Invalid fits have F=NaN and p=q=1."""

    protein_ids: np.ndarray
    F_stat: np.ndarray
    df1: np.ndarray
    df2: np.ndarray
    p_value: np.ndarray
    q_bh: np.ndarray
    q_dcov: np.ndarray
    valid: np.ndarray
    rank: int
    diagnostics: dict

    def to_frame(self):
        return pd.DataFrame(dict(protein_id=self.protein_ids, F_stat=self.F_stat,
                                 df1=self.df1, df2=self.df2, p_value=self.p_value,
                                 q_bh=self.q_bh, q_dcov=self.q_dcov, valid=self.valid))


def iceman_ns_basis(x, df=None, *, knots=None, boundary_knots=None):
    """Natural cubic columns excluding the intercept, with type-7 quantile knots.

    Specify df (default 3) or ascending interior knots. Pass the result
    directly as design with no contrast_matrix to test the entire trajectory.
    """
    x = np.asarray(x, dtype=float)
    if knots is not None:
        knots = np.asarray(knots, dtype=float)
        if knots.ndim != 1:
            raise ValueError("Expected a knot vector")
    if df is None:
        df = 3 if knots is None else len(knots)+1
    if (not isinstance(df, (int, np.integer)) or not 1 <= df <= 31 or
            x.ndim != 1 or not 1 <= len(x) <= 1000000 or
            (knots is not None and len(knots) != df-1) or
            (boundary_knots is not None and np.shape(boundary_knots) != (2,))):
        raise ValueError("Invalid spline dimensions")
    out = np.empty((len(x), df))
    try:
        _v2_call(LIB.iceman_ns_basis, len(x), int(df), x, knots,
                 None if boundary_knots is None else np.asarray(boundary_knots, float), out)
    except RuntimeError as exc:
        raise ValueError("Expected finite values and distinct internal knots") from exc
    return out


ns_basis = iceman_ns_basis


def omnibus(Y, design, contrast_matrix=None, protein_ids=None, *, dpc=None, adjust="both",
            moderate=True, calibration_contrast=None, normalize_mode="auto"):
    """Test L beta = 0 with one F statistic per protein.

    Y contains log intensities (rows by samples, NaN for missing). Supply
    a full-rank n by p design and q independent contrast rows of length p.
    With protein_ids the rows are precursors and use native DE calibration.
    Otherwise rows are proteins. Set moderate=False for complete summary OLS.
    A supplied summary dpc is (logistic intercept, slope, dropout floor),
    common or n by 3. Precursors use the fitted native probit curve.
    Omit contrast_matrix to add an intercept and test all supplied columns.
    Multi-row precursor calibration uses the full design. A legacy finite
    calibration_contrast is accepted but ignored. One-row tests retain DE.
    adjust selects 'both', 'bh', 'dcov' or 'none'. Omitted q columns are NaN.
    """
    if adjust not in ("both", "bh", "dcov", "none") or not isinstance(moderate, (bool, np.bool_)):
        raise ValueError("Invalid adjust or moderate")
    y = np.asarray(Y)
    if y.ndim != 2 or not y.size or y.size > 2**31-1 or len(y) > (2**31-1)//16:
        raise ValueError("Expected a nonempty matrix within INT_MAX bounds")
    g, n = y.shape
    x = np.asarray(design, dtype=float)
    if contrast_matrix is None and x.ndim == 2 and x.shape[1] <= 31:
        x = np.column_stack((np.ones(len(x)), x))
        contrast_matrix = np.eye(x.shape[1])[1:]
    lmat = np.atleast_2d(np.asarray(contrast_matrix, dtype=float))
    if (x.ndim != 2 or x.shape[0] != n or n > 1_000_000 or
            not 1 <= x.shape[1] <= min(32, n-1) or lmat.ndim != 2 or
            lmat.shape[1] != x.shape[1] or not 1 <= len(lmat) <= x.shape[1] or
            not np.isfinite(x).all() or not np.isfinite(lmat).all()):
        raise ValueError("Invalid design or contrast_matrix dimensions or values")
    p, q = x.shape[1], len(lmat)
    y = np.asarray(y, dtype=float)
    if np.isinf(y).any() or not np.isfinite(y).any():
        raise ValueError("Y contains infinity or has no observations")
    if protein_ids is not None:
        if not moderate or dpc is not None:
            raise ValueError("Precursor calibration requires moderation and fitted probit DPC")
        labels = np.asarray(protein_ids, dtype=object)
        if labels.shape != (g,) or pd.isna(labels).any():
            raise ValueError("Expected one complete protein identifier per precursor")
        anchor = None
        if calibration_contrast is not None:
            anchor = np.asarray(calibration_contrast, dtype=float)
            if q == 1 or anchor.shape != (p,) or not np.isfinite(anchor).all():
                raise ValueError("Expected a finite calibration contrast for a multi-row test")
        ids, out, df, info = run_ice_v8_c(
            y, protein_ids, design_matrix=x, contrast=anchor, normalize_mode=normalize_mode,
            ortho_multi="off", _omnibus=lmat)
    else:
        if calibration_contrast is not None or normalize_mode != "auto":
            raise ValueError("Calibration contrast and normalisation apply to precursors only")
        curves = None
        if dpc is not None:
            curves = np.asarray(dpc, dtype=float)
            if curves.shape == (3,):
                curves = np.tile(curves, (n, 1))
            if curves.shape != (n, 3) or not moderate:
                raise ValueError("Specify a DPC triple or n by 3 matrix for moderated tests")
        ids = np.arange(g)
        out, diag, fitted = np.empty((g, 5)), np.empty(5), np.empty((2, g))
        try:
            _v2_call(LIB.iceman_omnibus_summary, g, n, p, q, x, lmat, y, curves,
                     int(moderate), diag, out, fitted)
        except RuntimeError as exc:
            raise ValueError("Check rank, DPC, missingness and residual variance "
                             "(moderation needs two usable proteins)") from exc
        df = fitted[1]
        info = dict(intercept=diag[0], slope=diag[1], s0_sq=diag[2], d0=diag[3],
                    curve_code=int(diag[4]))
    if adjust not in ("both", "bh"):
        out[:, 2] = np.nan
    if adjust not in ("both", "dcov"):
        out[:, 4] = np.nan
    return OmnibusResult(ids, out[:, 0], np.full(len(ids), q), df, out[:, 1],
                         out[:, 2], out[:, 4], out[:, 3].astype(bool), q, info)
