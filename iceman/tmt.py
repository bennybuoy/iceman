"""Label-blind reporter preparation for IsoPure."""
import numpy as np
import pandas as pd

from ._engine_v8 import LIB, _v2_call


def _floor_axis(r, ids, io, bg, omega):
    ok = np.isfinite(r).all(1)
    dev = r[ok] / r[ok].mean(1, keepdims=True) - bg[ok]
    lam, vec = np.linalg.eigh(omega)
    t = vec[:, -1]
    if np.sum((dev @ t)**3) < 0:
        t = -t
    zero = io[ok] == 0
    labels = ids[ok][zero]
    floor = 0.
    if len(t) > 2 and len(labels)-len(np.unique(labels)) >= 30 and lam[-1] > 1e-10:
        diff = np.diff(dev[zero], axis=0)[labels[:-1] == labels[1:]]
        along = (diff @ t)**2
        noise = np.maximum(0, ((diff*diff).sum(1)-along)/(len(t)-2))
        excess = along[along > noise] - noise[along > noise]
        if excess.size:
            floor = min(.88, float(np.median(np.sqrt(excess/(2*len(t))))))
    return floor, t*np.sqrt(max(0., lam[-1]))


def _correlation(scores, ids):
    total = 0.
    for i, x in enumerate(scores):
        for y in scores[:i]:
            ok = np.isfinite(x+y)
            _, group = np.unique(ids[ok], return_inverse=True)
            counts = np.bincount(group)
            if len(group)-len(counts) < 30:
                continue

            def residual(z):
                a = z[ok]
                return a-(np.bincount(group, weights=a)/counts)[group]

            a, b = residual(x), residual(y)
            den = np.linalg.norm(a) * np.linalg.norm(b)
            if den:
                total += (a @ b)/den
    return float(np.clip(total/max(1, len(scores)*(len(scores)-1)/2), 0, 1))


def rollup_tmt_psms(reporters, protein_ids, feature_ids, isolation_interference=None,
                    *, plex_codes=None, rt=None, sn=None, kappa=None, _receipt=None):
    """Pool linear PSM reporters by protein and precursor.

    Use one column per physical reporter per plex, with NaN outside the
    acquired plex. Aligned rows spanning plexes are accepted. Acquisition
    masks are not inferred. Supply one interference fraction, retention time
    and finite signal-to-noise per spectrum. Returns (log2_Y, protein_ids, profile).
    Pass profile as isolation_interference to de along with plex_codes.
    The floor measures excess sibling discordance, including measurement
    noise. The returned iota already incorporates the floor and coupling.
    """
    r = np.asarray(reporters, float)
    if r.ndim != 2 or not r.size or r.shape[1] < 2:
        raise ValueError("Expected a nonempty PSM matrix with at least two reporters")
    m, n = r.shape
    if np.any(r < 0) or np.any(r > 2.**500):
        raise ValueError("Expected nonnegative linear reporter intensities <= 2^500 or NaN")
    if sn is not None and (np.shape(sn) != (m,) or not np.isfinite(np.asarray(sn, float)).all()):
        raise ValueError("Expected one finite sn per PSM")
    keys = pd.DataFrame(dict(protein=protein_ids, feature=feature_ids))
    if len(keys) != m or keys.isna().any().any():
        raise ValueError("Expected complete protein and precursor identifiers")
    order = np.argsort(keys.protein.to_numpy(), kind="stable")
    keys = keys.iloc[order]
    ix, features = pd.factorize(pd.MultiIndex.from_frame(keys), sort=True)
    ids = features.get_level_values(0).to_numpy()
    p = ids[ix]
    r = np.where(r > 0, r, np.nan)[order]
    if plex_codes is None:
        plex_codes = np.zeros(n)
    if np.shape(plex_codes) != (n,) or pd.isna(plex_codes).any():
        raise ValueError("Expected a plex code for each reporter")
    plex = np.unique(plex_codes, return_inverse=True)[1].astype(np.int32)
    compact = n > 128 and np.bincount(plex).max() <= 32

    def coord(x):
        if x is None:
            return None
        if np.shape(x) != (m,):
            raise ValueError("Expected one value per PSM")
        return np.asarray(x, float)[order]

    rt = np.full(m, np.nan) if rt is None else coord(rt)
    if kappa is not None and (np.ndim(kappa) or not 0 <= kappa <= 1):
        raise ValueError("Expected kappa in [0,1]")
    io = np.zeros(m) if isolation_interference is None else coord(isolation_interference)
    if not np.all((io >= 0) & (io <= 1)):
        raise ValueError("Expected interference fractions in [0,1]")
    _, st, count = np.unique(p, return_index=True, return_counts=True)
    bg = np.ones_like(r)
    omega = np.zeros((n, 32 if compact else n))
    coupling = np.zeros(1)
    if io.any() and kappa != 0:
        _v2_call(LIB.ice_iso_prepare_layout_c, compact, m, len(st), n, st.astype('i'),
                 (st+count).astype('i'), plex, np.log2(r), np.broadcast_to(io[:, None], r.shape),
                 rt, coord(sn), bg, omega, coupling)
    k = float(coupling[0] if kappa is None or not io.any() else kappa)
    if not 0 <= k <= 1:
        raise ValueError("Expected kappa in [0,1]")
    y, q, background, scale = np.empty((4, len(ids), n))
    floors, scores, mode = [], [], np.zeros(n)
    for j in range(plex.max()+1):
        cols = np.flatnonzero(plex == j)
        a = r[:, cols]
        b = bg[:, cols]
        cov = omega[cols, :len(cols)] if compact else omega[np.ix_(cols, cols)]
        floor, mode[cols] = _floor_axis(a, p, io, b, cov)
        floors.append(floor)
        mask = np.isfinite(a)
        amp = np.nansum(a, axis=1)/np.maximum(1, mask.sum(1))

        def pool(z):
            out = np.zeros((len(ids), len(cols)))
            np.add.at(out, ix, np.where(mask, z, 0.))
            return out

        raw = pool(a)
        mass = (amp*np.minimum(k*io, 1.))[:, None]
        base = np.where(pool(mass) > 0, pool(mass*b)/np.maximum(pool(mass), 1e-30), 1.)
        with np.errstate(invalid="ignore"):
            shares = np.where(raw > 0, raw, np.nan)
            scores.append((shares/shares.mean(1, keepdims=True)-base) @ mode[cols])
        weights = (1-k*io)**2
        signal = pool(weights[:, None]*a) if k else raw
        y[:, cols] = np.log2(np.where(signal > 0, signal, np.nan))
        mass = weights*amp*np.clip(k*io+floor, 0, .88)
        inter = pool(mass[:, None])
        q[:, cols] = inter/np.maximum(pool((weights*amp)[:, None]), 1e-30)
        background[:, cols] = np.where(inter > 0, pool(mass[:, None]*b)/np.maximum(inter, 1e-30), 1.)
        eff = np.bincount(ix, mass)**2/np.maximum(np.bincount(ix, mass**2), 1e-30)
        scale[:, cols] = np.sqrt(2.5/np.maximum(1, eff))[:, None]
    if _receipt is not None:
        _receipt.update(Y=r, feature=ix, protein=p, io=io, bg=bg, plex=plex)
    rho = _correlation(scores, ids)
    profile = dict(iota=q, kappa=float(k > 0), background=background, omega=omega,
                   scale=scale, mode=np.sqrt(rho)*mode, rho=rho,
                   estimated_floor=floors, estimated_kappa=k)
    return y, ids, profile
