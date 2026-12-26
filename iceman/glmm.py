"""Censored Gaussian mixed models for repeated protein measurements."""
import ctypes as ct
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._engine_v8 import LIB


def _cols_have_obs(y: np.ndarray) -> np.ndarray:
    m, n = y.shape
    has = np.zeros(n, dtype=bool)
    for start in range(0, m, 256):
        has |= np.isfinite(y[start:start + 256]).any(axis=0)
        if has.all():
            break
    return has


def _check_contrast_obs_identifiable(y: np.ndarray, x: np.ndarray, c: np.ndarray) -> None:
    col_has_obs = _cols_have_obs(y)
    if col_has_obs.all():
        return
    msg = "Contrast is not identifiable: one or more sample groups/columns have no finite observations"
    if not col_has_obs.any():
        raise ValueError(msg)
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(c)) and np.any(c != 0)):
        return
    norms = np.linalg.norm(x, axis=0)
    if np.any((norms == 0) & (c != 0)):
        raise ValueError(msg)
    c_raw_max = float(np.max(np.abs(c)))
    if not (c_raw_max > 0.0):
        return
    scale = np.where(norms > 0, norms, 1.0)
    x_obs = x[col_has_obs] / scale
    c_sc = (c / c_raw_max) / scale
    c_max = float(np.max(np.abs(c_sc)))
    if not (c_max > 0.0):
        return
    c_unit = c_sc / c_max
    c_norm = float(np.linalg.norm(c_unit))
    _, sv, vt = np.linalg.svd(x_obs, full_matrices=False)
    if sv.size == 0 or sv[0] <= 1e-12:
        raise ValueError(msg)
    keep = sv > 1e-10 * sv[0]
    v_r = vt[keep]
    resid = float(np.linalg.norm(c_unit - v_r.T @ (v_r @ c_unit)))
    if resid > 1e-8 * c_norm:
        raise ValueError(msg)


def _codes(labels, n, name):
    labels = np.asarray(labels)
    if labels.shape != (n,) or pd.isna(labels).any():
        raise ValueError(f"Expected one complete {name} per run")
    ids, levels = pd.factorize(labels)
    return ids.astype(np.int32), len(levels)


def glmm(Y, design_matrix, contrast, cluster_id, Z=None, batch_id=None,
         topology="single", dpc=None, limit=None, gh_order=15,
         require_obs_estimable=False, protein_ids=None, *, _receipt=None):
    """Fit each row of a G by N log2 matrix with NaN for censored runs.

    Supply an N by P fixed design and P-vector contrast. Z gives one to
    three correlated cluster effects (default random intercept). Nested
    and crossed models add a batch intercept. Each nested cluster must
    belong to one batch. Supply a logistic (intercept, slope, ceiling)
    triple or N by 3 matrix, or leave dpc unset to estimate it. Instead,
    limit selects Tobit censoring at one or N thresholds. Code values at
    or below the threshold as missing before fitting.

    gh_order=15 selects adaptive quadrature, 32 starts on the denser
    retry grid. For slopes the engine uses multidimensional grids.
    require_obs_estimable masks rows lacking full observed fixed rank.
    Returns (data frame, diagnostics). Status 1 means masked with p=1.
    """
    y = np.asarray(Y, dtype=np.float64, order="C")
    x = np.asarray(design_matrix, dtype=np.float64, order="C")
    c = np.asarray(contrast, dtype=np.float64, order="C")
    if y.ndim != 2 or not y.size or x.ndim != 2:
        raise ValueError("Expected nonempty Y and design matrices")
    g, n = y.shape
    p = x.shape[1]
    z = np.ones((n, 1)) if Z is None else np.asarray(Z, dtype=float, order="C")
    if x.shape[0] != n or c.shape != (p,) or not 1 <= p < n or p > 64:
        raise ValueError("Expected N by P design and length P contrast (P <= 64, P < N)")
    if z.ndim != 2 or z.shape[0] != n or not 1 <= z.shape[1] <= 3:
        raise ValueError("Expected N by q random design with 1 <= q <= 3")
    q = z.shape[1]
    top = ("single", "nested", "crossed").index(topology)
    if bool(top) != (batch_id is not None):
        raise ValueError("Supply batch_id only for nested or crossed models")
    if gh_order not in (15, 32):
        raise ValueError("gh_order must be 15 or 32")
    ids, nc = _codes(cluster_id, n, "cluster_id")
    batch, nb = _codes(batch_id, n, "batch_id") if top else (None, 0)
    if limit is not None:
        limit = np.atleast_1d(np.asarray(limit, dtype=float, order="C"))
        if limit.shape not in ((1,), (n,)) or dpc is not None:
            raise ValueError("Supply one or N limits without dpc")
    if dpc is not None:
        dpc = np.asarray(dpc, float)
        if dpc.shape == (3, n) and n != 3:
            dpc = dpc.T
        if dpc.shape not in ((3,), (n, 3)):
            raise ValueError("Expected a DPC triple or N by 3 matrix")
        dpc = np.ascontiguousarray(np.broadcast_to(dpc, (n, 3)).T)
    if protein_ids is None:
        protein_ids = Y.index if isinstance(Y, pd.DataFrame) else np.arange(g)
    if np.shape(protein_ids) != (g,):
        raise ValueError("Expected one protein_id per row")
    _check_contrast_obs_identifiable(y, x, c)
    v = 1 + q + bool(top)
    out, meta = np.empty((6+v, g)), np.empty(2+v*v)
    fitted, steps = np.empty((3, n)), np.empty(g, np.int32)
    fn = LIB.ice_glmm_c if _receipt is None else LIB.ice_glmm_c_receipt
    fn.argtypes = [ct.c_int]*10 + [ct.c_void_p]*(12 + (_receipt is not None))
    arrays = (ids, batch, y, x, c, z, dpc, limit, out, meta, fitted, steps)
    if _receipt is not None:
        _receipt["state"] = np.zeros((g, 8))
        arrays += (_receipt["state"],)
    rc = fn(g, n, p, q, nc, nb, top, int(gh_order), int(bool(require_obs_estimable)),
            0 if limit is None else len(limit),
            *(None if a is None else a.ctypes.data for a in arrays))
    if rc < 0:
        raise ValueError(f"GLMM failed ({rc}). Check rank, cluster replication, "
                         "batch nesting, DPC and censoring limits")
    df = pd.DataFrame(dict(protein_id=np.asarray(protein_ids), delta=out[0],
                           se=out[1], df=out[2], t_stat=out[3], p_bh=out[4],
                           q_bh=out[5], status=(~np.isfinite(out[0])).astype(int)))
    names = ["var_residual"] + [f"var_cluster_{i+1}" for i in range(q)]
    if top:
        names.append("var_batch")
    df[names] = np.exp(out[6:].reshape(g, v))
    return df, dict(topology=topology, q=q, masked=rc, eligible=int(meta[0]),
                    bins=int(meta[1]), prior_cov=meta[2:].reshape(v, v),
                    iterations=steps, dpc=None if limit is not None else fitted.T)


@dataclass
class GlmmResult:
    """Precursor fit in first-seen protein order. Status 1 marks a masked test."""

    table: pd.DataFrame
    diagnostics: dict

    def to_frame(self):
        return self.table.copy()

    @property
    def protein_ids(self):
        return self.table["protein_id"].to_numpy()

    @property
    def n_precursors(self):
        return self.table["n_precursors"].to_numpy()

    @property
    def beta(self):
        return self.table["beta"].to_numpy()

    @property
    def se(self):
        return self.table["se"].to_numpy()

    @property
    def stat(self):
        return self.table["stat"].to_numpy()

    @property
    def p_value(self):
        return self.table["p_value"].to_numpy()

    @property
    def q_value(self):
        return self.table["q_value"].to_numpy()

    @property
    def sigma2_u(self):
        return self.table["sigma2_u"].to_numpy()


def _precursor_labels(values, length, name):
    labels = np.asarray(values, dtype=object)
    if labels.shape != (length,) or pd.isna(labels).any():
        raise ValueError(f"Expected {length} complete {name}")
    kind = pd.api.types.infer_dtype(labels, skipna=False)
    if kind == "string":
        valid = all(s.strip() for s in labels)
    elif kind in ("integer", "floating", "mixed-integer-float"):
        a = np.asarray(labels, dtype=float)
        valid = np.all(np.isfinite(a) & (a >= 0) & (a == np.floor(a)))
    else:
        valid = False
    if not valid:
        raise ValueError(f"{name} must be nonblank strings or nonnegative integers")
    codes, levels = pd.factorize(labels)
    return codes.astype(np.int32), levels


def glmm_precursor(Y, protein_ids, design, contrast, cluster_ids, Z=None,
                   topology="single", *, _receipt=None):
    """Fit normalised log2 precursor intensities, with NaN denoting missing.

    Y has M precursor rows and N visits. Repeated protein labels group rows,
    including non-adjacent rows. Supply an N by P full-rank fixed design and
    a nonzero length-P contrast. Z is an N by q random design (1 to 3 columns,
    default random intercept). Only a single grouping factor is supported.
    At least two clusters need repeated visits and two must span Z.

    Returns a GlmmResult. beta estimates the contrast, sigma2_u is the first
    random-effect variance. Masked proteins remain in BH with p and q of 1.
    """
    if topology != "single":
        raise ValueError("Precursor GLMM supports only topology='single'")
    if any(np.asarray(a).dtype.kind not in "iuf"
           for a in (Y, design, contrast, Z) if a is not None):
        raise ValueError("Y, design, contrast and Z must be real numeric arrays")
    # Reject oversized broadcast views before attempting a dense copy.
    if np.size(Y) > np.iinfo(np.int32).max:
        raise ValueError("Precursor reduction supports at most INT_MAX cells")
    y, x, c = (np.asarray(a, dtype=float, order="C") for a in (Y, design, contrast))
    if y.ndim != 2 or not y.size or np.isinf(y).any():
        raise ValueError("Expected a nonempty M by N matrix with finite Y or NaN")
    m, n = y.shape
    if (x.ndim != 2 or x.shape[0] != n or not 1 <= x.shape[1] <= min(64, n-1)
            or not np.isfinite(x).all()):
        raise ValueError("Expected finite N by P design with P < N and P <= 64")
    p = x.shape[1]
    if c.shape != (p,) or not np.isfinite(c).all() or not c.any():
        raise ValueError("Expected finite nonzero length-P contrast")
    z = np.ones((n, 1)) if Z is None else np.asarray(Z, dtype=float, order="C")
    if (z.ndim != 2 or z.shape[0] != n or not 1 <= z.shape[1] <= 3
            or not np.isfinite(z).all()):
        raise ValueError("Expected finite N by q random design Z with 1 <= q <= 3")
    ids, proteins = _precursor_labels(protein_ids, m, "protein_ids")
    clusters, levels = _precursor_labels(cluster_ids, n, "cluster_ids")
    if np.count_nonzero(np.bincount(clusters) >= 2) < 2:
        raise ValueError("At least two clusters need repeated visits")
    order = np.argsort(ids, kind="stable")
    g, q = len(proteins), z.shape[1]
    out, audit, theta = np.empty((6, g)), np.empty(2, np.int32), np.empty((g, q+1))
    fn = LIB.ice_glmm_precursor_c if _receipt is None else LIB.ice_glmm_precursor_c_receipt
    fn.argtypes = [ct.c_int]*6 + [ct.c_void_p]*(9 + (_receipt is not None))
    arrays = (ids[order], y[order], clusters, x, z, c, out, audit, theta)
    if _receipt is not None:
        _receipt["state"] = np.zeros(g*(n+11) + 2 + 4*n + 3*m)
        arrays += (_receipt["state"],)
    rc = fn(m, g, n, p, q, len(levels), *(a.ctypes.data for a in arrays))
    if rc == -2:
        raise MemoryError("Precursor GLMM allocation failed")
    if rc < 0:
        raise ValueError(f"Precursor GLMM failed ({rc}). Check design rank and cluster replication")
    var = np.exp(theta)
    df = pd.DataFrame(dict(protein_id=proteins.tolist(), n_precursors=np.bincount(ids),
                           beta=out[0], se=out[1], df=out[2], stat=out[3],
                           p_value=out[4], q_value=out[5], sigma2_e=var[:, 0],
                           sigma2_u=var[:, 1], status=(~np.isfinite(out[0])).astype(int)))
    for j in range(2, q+1):
        df[f"sigma2_u{j}"] = var[:, j]
    return GlmmResult(df, dict(masked=rc, reduction_flags=int(audit[0]),
                               excluded_cells=int(audit[1])))
