"""Two-arm inference with a shared reference and two levels of dropout."""
import numpy as np
import pandas as pd

from ._engine_v8 import LIB, _v2_call


def bridge_tmt(Y, design_matrix, contrast, plex_codes, is_bridge, *, dpc=None, _receipt=None):
    """Fit log2 protein summaries (rows) across reporter channels (columns).

    The clinical design has two distinct rows whose difference is the
    requested contrast. Bridge rows of the design are ignored. Entirely
    missing bridges are treated as masked. Optional dpc has one row for
    the MS1 trigger then one per sorted plex, each (intercept, slope, pi).
    Returns a frame and diagnostics. The normal test has infinite df and
    q_dcov is the unweighted BH fallback. Status 1 means untestable.
    """
    y = np.asarray(Y, float)
    x = np.asarray(design_matrix, float)
    c = np.asarray(contrast, float)
    bridge = np.asarray(is_bridge)
    if y.ndim != 2 or not y.size or np.isinf(y).any():
        raise ValueError("Expected nonempty log2 matrix with NaN for missing values")
    g, n = y.shape
    if (bridge.shape != (n,) or not np.isin(bridge, [0, 1]).all()
            or np.shape(plex_codes) != (n,) or pd.isna(plex_codes).any()):
        raise ValueError("Expected one plex code and bridge flag per channel")
    bridge = bridge.astype(bool)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or x.shape[0] != n or c.shape != (x.shape[1],):
        raise ValueError("Incompatible design or contrast dimensions")
    levels, inv = np.unique(x[~bridge], axis=0, return_inverse=True)
    if len(levels) != 2 or not np.isfinite(levels).all():
        raise ValueError("Bridge-TMT requires two clinical design rows")
    diff = levels[1] - levels[0]
    if np.allclose(diff, -c, rtol=0, atol=1e-12):
        inv = 1 - inv
    elif not np.allclose(diff, c, rtol=0, atol=1e-12):
        raise ValueError("Contrast must equal the difference of the clinical rows")
    codes, plex, counts = np.unique(plex_codes, return_inverse=True, return_counts=True)
    b, width = len(codes), int(counts.max())
    if width > 18 or b > 4096:
        raise ValueError("At most 4096 plexes with up to 18 reporters each")
    arm = np.full(n, -1, np.int32)
    arm[~bridge] = inv.ravel()
    arm[bridge & ~np.isfinite(y).any(0)] = -3
    order = np.argsort(plex, kind="stable")
    slot = np.arange(n) + np.repeat(np.arange(b)*width - (counts.cumsum()-counts), counts)
    labels = np.full(b*width, -2, np.int32)
    labels[slot] = arm[order]
    if width*b != n or not np.array_equal(order, np.arange(n)):
        packed = np.full((g, width*b), np.nan)
        packed[:, slot] = y[:, order]
        y = packed
    curves = np.empty((b+1, 3))
    if dpc is not None:
        dpc = np.asarray(dpc, float)
        if dpc.shape != curves.shape:
            raise ValueError("Expected (plex count + 1) by 3 DPC matrix")
    out = np.empty((12, g))
    if _receipt is None:
        _v2_call(LIB.ice_bridge_tmt_c, g, b, width, y, labels, dpc, curves, out)
    else:
        aligned = np.empty_like(y, order="C")
        _v2_call(LIB.ice_bridge_tmt_c_receipt, g, b, width, y, labels, dpc, curves, out, aligned)
        _receipt.update(aligned=aligned[:, slot][:, np.argsort(order)], plex=plex)
    names = "delta se df t_stat p_bh q_bh q_dcov n_active_plexes n_obs_clinical status"
    frame = pd.DataFrame(out[:10].T, columns=names.split(), index=getattr(Y, "index", None)
                         if isinstance(Y, pd.DataFrame) else None)
    return frame, dict(dpc=curves, plex_codes=codes, ms1_missing=out[10],
                       reporter_missing=out[11], n_clinical=int((arm >= 0).sum()))
