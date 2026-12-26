"""Censored random-intercept regression for a single longitudinal response."""
import ctypes as ct

import numpy as np
import pandas as pd

from ._engine_v8 import LIB, _DBL_P, _INT_P


class _Result(ct.Structure):
    _fields_ = [("theta", ct.c_double * 5), ("contrasts", ct.c_double * 6),
                ("order", ct.c_int)]


LIB.ice_lmm_fit_c.argtypes = [
    ct.c_int, _INT_P, _DBL_P, _DBL_P, ct.c_int, _DBL_P, ct.c_double, _DBL_P,
    ct.c_int, ct.c_int, ct.POINTER(_Result),
]
LIB.ice_lmm_fit_c.restype = ct.c_int


def lmm(y, design, cluster_id, *, limit=0., prior=(0., 0.), penalty=1., order=0):
    """Fit a censored random-intercept model to one protein.

    Use one row per visit and three design columns (intercept, treatment,
    time). Encode values below the fixed detection limit as NaN and omit
    unplanned visits. The prior centres the log residual and subject variance
    penalties. Order zero uses adaptive GH32 with a GH64 retry on failure.
    Returns fitted parameters, the quadrature order and a table of treatment
    and time estimates, standard errors and local Satterthwaite df.
    """
    y = np.ascontiguousarray(y, dtype=float) - float(limit)
    x = np.ascontiguousarray(design, dtype=float)
    prior = np.ascontiguousarray(prior, dtype=float)
    ids = np.asarray(cluster_id)
    n = y.size
    if (n < 3 or y.shape != (n,) or x.shape != (n, 3) or ids.shape != (n,)
            or prior.shape != (2,) or not np.isfinite(limit) or pd.isna(ids).any()
            or not np.all(np.isfinite(x)) or not np.all(x[:, 0] == 1)
            or np.isinf(y).any() or (y < 0).any() or order not in (0, 32, 64)
            or not np.isfinite(penalty) or penalty < 0 or not np.isfinite(prior).all()):
        raise ValueError("Invalid visits, detection limit, three-column design or fit controls")
    if np.isnan(y).all():
        raise ValueError("All visits are censored")
    if np.linalg.matrix_rank(x) != 3 or np.linalg.matrix_rank(x[np.isfinite(y)]) != 3:
        raise ValueError("Design must have rank 3 overall and among uncensored visits")
    codes = np.ascontiguousarray(pd.factorize(ids)[0], dtype=np.int32)
    counts = np.bincount(codes)
    if len(counts) < 2 or counts.max() < 2:
        raise ValueError("Need at least two clusters and repeated visits in at least one cluster")
    result = _Result()
    rc = LIB.ice_lmm_fit_c(n, codes.ctypes.data_as(_INT_P), x.ctypes.data_as(_DBL_P),
                           y.ctypes.data_as(_DBL_P), 1, prior.ctypes.data_as(_DBL_P),
                           penalty, None, int(order), 1, ct.byref(result))
    if rc:
        raise RuntimeError(f"ice_lmm_fit_c failed with status {rc}")
    theta = np.array(result.theta)
    theta[0] += limit
    table = pd.DataFrame(np.array(result.contrasts).reshape(2, 3),
                         index=["treatment", "time"], columns=["estimate", "se", "df"])
    return dict(theta=theta, contrasts=table, order=result.order)
