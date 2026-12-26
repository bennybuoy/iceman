"""Research-only Firth-penalised accelerated failure time screens."""
import ctypes as ct
from dataclasses import dataclass

import numpy as np

from ._engine_v8 import LIB


@dataclass
class SurvivalResult:
    """Protein-specific inference under the cohort's selected family."""

    beta: np.ndarray
    se: np.ndarray
    r_firth: np.ndarray
    lrt: np.ndarray
    df: np.ndarray
    p: np.ndarray
    q_bh: np.ndarray
    family: str
    d_obs: np.ndarray
    d_eff: np.ndarray
    status: np.ndarray
    refined: np.ndarray


def survival(Y, time, status, X=None, *, beta0=None, beta1=None, ceiling=1.,
             family="auto", return_receipt_state=False):
    """Fit protein rows against positive time and binary event status (1=event).

    Set return_receipt_state=True to retain a snapshot for export_r_receipt.
    Supply a full patient design X spanning an intercept (default intercept
    only). At least 40 events and 8 per design column are required. Auto
    selects lognormal or Weibull by the covariate-only likelihood. For
    NaN abundances supply fixed scalar or per-patient detection parameters
    P(detected | y) = ceiling * logistic(beta0 + beta1*y).

    beta is the log-time effect per unit abundance. The signed penalised
    root squared uses an F(1, d_eff-P) tail. Status 5 excludes sparse rows
    (d_obs < 15, d_eff < 20 or d_eff <= P) from BH. Other failures retain
    p=1. Status 0 means success. refined marks 61-node integration with
    121-node checks, including all incomplete BH calls at 5%.
    """
    y = np.asarray(Y, dtype=float, order="C")
    if y.ndim != 2 or not y.size or y.size > 2**31 - 1 or np.isinf(y).any():
        raise ValueError("Expected a nonempty protein by patient matrix without infinities")
    g, n = y.shape
    t, e = (np.asarray(v, dtype=float, order="C") for v in (time, status))
    x = np.ones((n, 1)) if X is None else np.asarray(X, dtype=float, order="C")
    if t.shape != (n,) or e.shape != (n,) or x.ndim != 2 or x.shape[0] != n:
        raise ValueError("Expected one time, status and design row per patient")
    families = ("auto", "lognormal", "weibull")
    if family not in families:
        raise ValueError("Expected auto, lognormal or weibull")
    curves = None
    if beta0 is not None or beta1 is not None:
        if beta0 is None or beta1 is None:
            raise ValueError("Supply both beta0 and beta1")
        curves = np.column_stack([np.broadcast_to(np.asarray(v, float), (n,))
                                  for v in (beta0, beta1, ceiling)])
    elif np.isnan(y).any():
        raise ValueError("Supply beta0 and beta1 for missing abundances")
    out = np.empty((10, g))
    codes = np.empty(g, np.int32)
    selected = np.empty(1, np.int32)
    p = x.shape[1]
    snapshot = np.zeros(p+2+n*(p+1)) if return_receipt_state else None
    args = (y, t, e, x, curves, out, codes, selected)
    fn = LIB.ice_survival_v4_c
    if return_receipt_state:
        args += (snapshot,)
        fn = LIB.ice_survival_v4_c_receipt
    rc = fn(g, n, x.shape[1], families.index(family),
                              *(None if a is None else a.ctypes.data_as(ct.c_void_p)
                                for a in args))
    if rc:
        errors = {-1: "AF_BAD_INPUT: check time, status, X and detection parameters",
                  -2: "AF_MEMORY", -3: "AF_EVENTS: need at least 40 events and 8 per column",
                  -4: "AF_RANK: deficient X", -5: "AF_NULL", -6: "AF_DF"}
        raise ValueError(errors[rc])
    result = SurvivalResult(*out[:7], families[selected[0]], out[7], out[8],
                          codes, out[9].astype(bool))
    if return_receipt_state:
        from .r_receipts import _state
        ids = Y.index if hasattr(Y, "index") and not callable(Y.index) else np.arange(g)
        result.receipt_state = _state("survival", ids, codes, out[5],
            dict(X=x, time=t, event=e, family=selected, curves=[] if curves is None else curves,
                 null=snapshot[:p+1], a0=snapshot[p+1], patient_order=snapshot[p+2:p+2+n],
                 basis=snapshot[p+2+n:], eligible_mask=codes != 5),
            dict(Y_g=y, refined=out[9], exp_beta=out[0], exp_se=out[1], exp_root=out[2],
                 exp_lrt=out[3], exp_df=out[4], exp_d_eff=out[8], exp_q_bh=out[6]))
    return result
