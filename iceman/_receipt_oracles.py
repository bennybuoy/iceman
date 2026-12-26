#!/usr/bin/env python3
"""
Layer 2 Human-Auditable Per-Protein Replay Receipts for ICE v7 (Pure Zero-SciPy).

Provides:
  - Pure textbook Python/NumPy special functions (no SciPy anywhere):
      textbook_norm_cdf, textbook_expit, textbook_digamma, textbook_trigamma,
      textbook_betainc_reg, textbook_f_sf, textbook_f_ppf, textbook_t_isf,
      textbook_chi2_ppf, textbook_brentq, golub_welsch_gh
  - Textbook linear/Farkas/GH-16 replay helpers
  - generate_ice_protein_receipt(...) -> JSON-safe dict
  - verify_ice_protein_replay(receipt, tol=1e-11) -> verification report dict
  - format_ice_receipt_markdown(receipt, replay=None) -> Markdown summary

Strict zero-SciPy: importing this module never imports scipy.
"""
from __future__ import annotations

import json
import math
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Textbook Special Functions (stdlib math + NumPy only; zero SciPy)
# ---------------------------------------------------------------------------

def textbook_norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-float(x) / math.sqrt(2.0))


def textbook_expit(x: float) -> float:
    xf = float(x)
    if xf >= 0.0:
        ez = math.exp(-xf)
        return 1.0 / (1.0 + ez)
    ez = math.exp(xf)
    return ez / (1.0 + ez)


def textbook_digamma(x: float) -> float:
    """Asymptotic + recurrence digamma psi(x) for x > 0 (< 1e-14 accuracy)."""
    xf = float(x)
    if xf <= 0.0 or not math.isfinite(xf):
        return float("nan")
    res = 0.0
    while xf < 8.5:
        res -= 1.0 / xf
        xf += 1.0
    inv = 1.0 / xf
    inv2 = inv * inv
    # Bernoulli expansion B2/2, B4/4, B6/6, B8/8, B10/10, B12/12
    res += math.log(xf) - 0.5 * inv - inv2 * (
        1.0 / 12.0
        - inv2 * (
            1.0 / 120.0
            - inv2 * (
                1.0 / 252.0
                - inv2 * (
                    1.0 / 240.0
                    - inv2 * (
                        1.0 / 132.0
                        - inv2 * (691.0 / 32760.0)
                    )
                )
            )
        )
    )
    return res


def textbook_trigamma(x: float) -> float:
    """Asymptotic + recurrence trigamma psi_1(x) for x > 0 (< 1e-14 accuracy)."""
    xf = float(x)
    if xf <= 0.0 or not math.isfinite(xf):
        return float("nan")
    res = 0.0
    while xf < 8.5:
        res += 1.0 / (xf * xf)
        xf += 1.0
    inv = 1.0 / xf
    inv2 = inv * inv
    # Series: 1/x + 1/(2x^2) + sum B_{2k} / x^{2k+1}
    res += inv + 0.5 * inv2 + inv * inv2 * (
        1.0 / 6.0
        - inv2 * (
            1.0 / 30.0
            - inv2 * (
                1.0 / 42.0
                - inv2 * (
                    1.0 / 30.0
                    - inv2 * (
                        5.0 / 66.0
                        - inv2 * (691.0 / 2730.0)
                    )
                )
            )
        )
    )
    return res


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for regularized incomplete beta."""
    max_it = 300
    eps = 1e-15
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_it + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        del_v = d * c
        h *= del_v
        if abs(del_v - 1.0) <= eps:
            break
    return h


def textbook_betainc_reg(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) via Lentz CF."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if a <= 0.0 or b <= 0.0 or not (math.isfinite(a) and math.isfinite(b) and math.isfinite(x)):
        return float("nan")
    ln_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    bt = math.exp(ln_bt) if ln_bt > -745.0 else 0.0
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _gammainc_p_reg(a: float, x: float) -> float:
    """Regularized lower incomplete gamma P(a, x) via series / continued fraction."""
    if x <= 0.0:
        return 0.0
    if a <= 0.0 or not (math.isfinite(a) and math.isfinite(x)):
        return float("nan")
    if x < a + 1.0:
        ap = a
        s = 1.0 / a
        del_v = s
        for _ in range(400):
            ap += 1.0
            del_v *= x / ap
            s += del_v
            if abs(del_v) <= abs(s) * 1e-15:
                break
        ln_v = -x + a * math.log(x) - math.lgamma(a)
        return min(1.0, max(0.0, s * (math.exp(ln_v) if ln_v > -745.0 else 0.0)))
    # Upper gamma Q(a, x) via Lentz CF
    fpmin = 1e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / (b if abs(b) >= fpmin else fpmin)
    h = d
    for i in range(1, 400):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        del_v = d * c
        h *= del_v
        if abs(del_v - 1.0) <= 1e-15:
            break
    ln_v = -x + a * math.log(x) - math.lgamma(a)
    q = h * (math.exp(ln_v) if ln_v > -745.0 else 0.0)
    return min(1.0, max(0.0, 1.0 - q))


def textbook_brentq(f, a: float, b: float, xtol: float = 1e-14, maxiter: int = 200) -> float:
    """Standard Brent-Dekker root finder on bracketing interval [a, b]."""
    fa = float(f(a))
    fb = float(f(b))
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    if fa * fb > 0.0:
        raise ValueError(f"Root not bracketed: f({a})={fa}, f({b})={fb}")
    if abs(fa) < abs(fb):
        a, b = b, a
        fa, fb = fb, fa
    c, fc = a, fa
    d = b - a
    e = d
    for _ in range(maxiter):
        if fb == 0.0:
            return b
        if fa * fb > 0.0:
            a, fa = c, fc
            d = b - a
            e = d
        if abs(fa) < abs(fb):
            c, fc = b, fb
            b, fb = a, fa
            a, fa = c, fc
        tol = 2.0 * 2.220446049250313e-16 * abs(b) + 0.5 * xtol
        m = 0.5 * (a - b)
        if abs(m) <= tol or fb == 0.0:
            return b
        if abs(e) < tol or abs(fc) <= abs(fb):
            d = m
            e = m
        else:
            s = fb / fc
            if a == c:
                p = 2.0 * m * s
                q = 1.0 - s
            else:
                q = fc / fa
                r = fb / fa
                p = s * (2.0 * m * q * (q - r) - (b - c) * (r - 1.0))
                q = (q - 1.0) * (r - 1.0) * (s - 1.0)
            if p > 0.0:
                q = -q
            p = abs(p)
            min1 = 3.0 * m * q - abs(tol * q)
            min2 = abs(e * q)
            if 2.0 * p < (min1 if min1 < min2 else min2):
                e = d
                d = p / q
            else:
                d = m
                e = m
        c, fc = b, fb
        if abs(d) > tol:
            b += d
        else:
            b += tol if m > 0.0 else -tol
        fb = float(f(b))
    return b


def textbook_f_sf(x: float, df1: float, df2: float) -> float:
    """Survival function P(F_{df1, df2} >= x)."""
    if x <= 0.0:
        return 1.0
    if not math.isfinite(x):
        return 0.0
    if df2 > 1e12:
        # Chi-square limit: df1 * F -> chi2_{df1}
        return 1.0 - _gammainc_p_reg(0.5 * df1, 0.5 * df1 * x)
    u = df2 / (df2 + df1 * x)
    return textbook_betainc_reg(0.5 * df2, 0.5 * df1, u)


def textbook_f_ppf(q: float, df1: float, df2: float) -> float:
    """Quantile F^{-1}_{df1, df2}(q) via Brent root-finding on survival function."""
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return float("inf")
    target_sf = 1.0 - q
    hi = 1.0
    while textbook_f_sf(hi, df1, df2) > target_sf and hi < 1e12:
        hi *= 2.0
    lo = 0.0
    return textbook_brentq(lambda x: textbook_f_sf(x, df1, df2) - target_sf, lo, hi, xtol=1e-14)


def textbook_t_isf(sf: float, df: float) -> float:
    """Upper-tail inverse survival t_{df}: P(T >= t) = sf (for 0 < sf < 0.5)."""
    if sf <= 0.0:
        return float("inf")
    if sf >= 0.5:
        if abs(sf - 0.5) < 1e-15:
            return 0.0
        return -textbook_t_isf(1.0 - sf, df)
    target = 2.0 * sf
    hi = 1.0
    while textbook_f_sf(hi, 1.0, df) > target and hi < 1e12:
        hi *= 2.0
    f_val = textbook_brentq(lambda x: textbook_f_sf(x, 1.0, df) - target, 0.0, hi, xtol=1e-15)
    return math.sqrt(max(f_val, 0.0))


def textbook_chi2_ppf(q: float, df: float) -> float:
    """Quantile chi2^{-1}_{df}(q) via Brent root-finding."""
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return float("inf")
    hi = max(df + 10.0, 20.0)
    while _gammainc_p_reg(0.5 * df, 0.5 * hi) < q and hi < 1e12:
        hi *= 2.0
    return textbook_brentq(lambda x: _gammainc_p_reg(0.5 * df, 0.5 * x) - q, 0.0, hi, xtol=1e-14)


def golub_welsch_gh(n: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Physicists' Gauss-Hermite nodes and weights via symmetric Jacobi eigendecomposition."""
    off = np.sqrt(0.5 * np.arange(1, n, dtype=np.float64))
    J = np.diag(off, 1) + np.diag(off, -1)
    vals, vecs = np.linalg.eigh(J)
    weights = math.sqrt(math.pi) * (vecs[0, :] ** 2)
    return vals, weights


# ---------------------------------------------------------------------------
# Textbook Linear / Farkas / GH-16 Helpers
# ---------------------------------------------------------------------------

def qr_orth_design(X: np.ndarray, c: np.ndarray) -> dict[str, Any]:
    """
    Reparameterise full-rank X (N x P) and contrast c (P,) into orthogonal
    [Z_nuis, x_c] where Z_nuis has orthonormal columns spanning ker(c^T) in col(X)
    and x_c is the orthogonal target contrast direction.
    """
    X = np.asarray(X, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    N, P = X.shape
    assert c.shape == (P,)
    Q, R = np.linalg.qr(X, mode="reduced")
    # Solve R^T u = c so that X (R^{-1} u) = Q u gives inner product c^T beta = u^T (R beta)
    u = np.linalg.solve(R.T, c)
    u_norm = float(np.linalg.norm(u))
    if u_norm <= 1e-12:
        raise ValueError("Contrast vector c is zero in column space of X.")
    u_hat = u / u_norm
    x_c = Q @ u_hat
    # Orthonormal basis for orthogonal complement of u_hat inside R^P
    if P > 1:
        A = np.eye(P, dtype=np.float64)
        # Householder or SVD nullspace of u_hat^T
        _, _, Vt = np.linalg.svd(u_hat[None, :], full_matrices=True)
        Z_nuis = Q @ Vt[1:].T
    else:
        Z_nuis = np.zeros((N, 0), dtype=np.float64)
    return {
        "Z_nuis": Z_nuis,
        "x_c": x_c,
        "u_norm": u_norm,
        "orth_err": float(np.max(np.abs(Z_nuis.T @ x_c))) if P > 1 else 0.0,
        "rank": int(np.linalg.matrix_rank(X)),
    }


def gh16_censored_cell_loglik(
    mu: float,
    sigma: float,
    x50: float,
    beta: float,
    pi0: float,
    nodes: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> float:
    """
    Single missing cell log P(miss | mu, sigma) under logistic DPC:
      P(obs | y) = (1 - pi0) * expit(beta * (y - x50))
      P(miss | y) = 1 - P(obs | y)
    integrated over y ~ N(mu, sigma^2) by 16-point Gauss-Hermite quadrature.
    """
    if nodes is None or weights is None:
        nodes, weights = golub_welsch_gh(16)
    ys = mu + math.sqrt(2.0) * sigma * nodes
    p_obs = np.array([(1.0 - pi0) * textbook_expit(beta * (float(y) - x50)) for y in ys])
    p_miss = float(np.sum(weights * (1.0 - p_obs))) / math.sqrt(math.pi)
    return math.log(max(p_miss, 1e-300))


def farkas_has_recession_ray(X_obs: np.ndarray, z_signs: np.ndarray, tol: float = 1e-10) -> bool:
    """
    Check if there exists beta in R^P such that for all rows i:
      X_obs[i] @ beta >= 0 if z_signs[i] == +1
      X_obs[i] @ beta <= 0 if z_signs[i] == -1
      X_obs[i] @ beta == 0 if z_signs[i] == 0
    with at least one strict inequality (non-trivial recession ray).
    For small 1D/low-D designs, uses exact linear feasibility check via sign/normal-ray scan
    or projected gradient / LP-free Farkas dual test on active constraints.
    """
    X_obs = np.asarray(X_obs, dtype=np.float64)
    z = np.asarray(z_signs, dtype=np.float64)
    if X_obs.shape[0] == 0:
        return False
    # Exact 1D check
    if X_obs.shape[1] == 1:
        a = X_obs[:, 0] * z
        nz = np.abs(a) > tol
        if not np.any(nz):
            return False
        return bool(np.all(a[nz] >= -tol) or np.all(a[nz] <= tol))
    # General P-D check using the exact zero-constraint subspace projection
    eq_mask = np.abs(z) < 0.5
    ineq_mask = ~eq_mask
    if not np.any(ineq_mask):
        return False
    X_eq = X_obs[eq_mask]
    if X_eq.shape[0] > 0:
        _, s, Vt = np.linalg.svd(X_eq, full_matrices=True)
        r = int(np.sum(s > tol))
        N_basis = Vt[r:].T
    else:
        N_basis = np.eye(X_obs.shape[1], dtype=np.float64)
    if N_basis.shape[1] == 0:
        return False
    # Inequalities: (z_i * X_obs[i]) @ N_basis @ gamma >= 0, with at least one strict
    A = (z[ineq_mask, None] * X_obs[ineq_mask]) @ N_basis
    row_norms = np.linalg.norm(A, axis=1)
    A = A[row_norms > tol]
    if A.shape[0] == 0:
        return False
    if A.shape[1] == 1:
        v = A[:, 0]
        return bool(np.all(v >= -tol) or np.all(v <= tol))
    # For general small P: test feasibility of A gamma > 0 via iterative perceptron / relaxation
    # on normalized rows (converges cleanly when strictly feasible or returns False on stall)
    gamma = np.mean(A / np.linalg.norm(A, axis=1, keepdims=True), axis=0)
    if np.linalg.norm(gamma) < tol:
        gamma = A[0].copy()
    for _ in range(500):
        vals = A @ gamma
        mn = float(np.min(vals))
        if mn > tol:
            return True
        idx = int(np.argmin(vals))
        step = A[idx] / max(float(np.dot(A[idx], A[idx])), 1e-18)
        gamma = gamma + (-mn + 1e-3) * step
        nrm = float(np.linalg.norm(gamma))
        if nrm > 1e8 or not math.isfinite(nrm):
            return False
        gamma /= nrm
    return bool(np.min(A @ gamma) >= -tol and np.max(A @ gamma) > tol)


# ---------------------------------------------------------------------------
# Receipt Serialization, Generation, & Independent Replay
# ---------------------------------------------------------------------------

def _json_safe(x: Any) -> Any:
    if x is None:
        return None
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        xf = float(x)
        if math.isnan(xf):
            return "NaN"
        if math.isinf(xf):
            return "Inf" if xf > 0 else "-Inf"
        return xf
    if isinstance(x, np.ndarray):
        return [_json_safe(v) for v in x.tolist()]
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, Mapping):
        return {str(k): _json_safe(v) for k, v in x.items()}
    return x


def _to_float_array(obj: Any) -> np.ndarray:
    if isinstance(obj, np.ndarray):
        return obj.astype(np.float64)
    def _conv(v):
        if v is None or v == "NaN":
            return float("nan")
        if v == "Inf":
            return float("inf")
        if v == "-Inf":
            return float("-inf")
        return float(v)
    if isinstance(obj, list) and obj and isinstance(obj[0], list):
        return np.array([[_conv(x) for x in row] for row in obj], dtype=np.float64)
    return np.array([_conv(x) for x in obj], dtype=np.float64)


def _textbook_bh_adjust(pvals: np.ndarray) -> np.ndarray:
    """Exact Benjamini-Hochberg step-up adjusted q-values (zero SciPy)."""
    p = np.asarray(pvals, dtype=np.float64)
    q = np.full(p.shape, np.nan, dtype=np.float64)
    fin = np.isfinite(p)
    m = int(np.sum(fin))
    if m == 0:
        return q
    pf = np.clip(p[fin], 0.0, 1.0)
    order = np.argsort(pf, kind="mergesort")
    ranked = pf[order]
    raw = ranked * (m / np.arange(1, m + 1, dtype=np.float64))
    mono = np.minimum.accumulate(raw[::-1])[::-1]
    mono = np.clip(mono, 0.0, 1.0)
    qf = np.empty_like(pf)
    qf[order] = mono
    q[fin] = qf
    return q


def _raw_two_way_ols_contrast(Y_g: np.ndarray, X: np.ndarray, c: np.ndarray) -> float:
    """Exact two-way additive OLS contrast y_{kj} = alpha_k + X_j @ beta on observed cells."""
    K, N = Y_g.shape
    P = X.shape[1]
    obs_k, obs_j = np.where(np.isfinite(Y_g))
    if len(obs_k) == 0:
        return float("nan")
    n_obs = len(obs_k)
    n_pep_par = max(K - 1, 0)
    A = np.zeros((n_obs, n_pep_par + P), dtype=np.float64)
    for idx in range(n_obs):
        k = int(obs_k[idx])
        j = int(obs_j[idx])
        if k > 0:
            A[idx, k - 1] = 1.0
        A[idx, n_pep_par:] = X[j]
    b = Y_g[obs_k, obs_j]
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    return float(c @ sol[n_pep_par:])


def generate_ice_protein_receipt(
    *,
    protein_id: str,
    dataset: str,
    Y_g: np.ndarray,
    X_design: np.ndarray,
    contrast: np.ndarray,
    engine_row: Mapping[str, Any],
    pooled_classes: Mapping[str, Any] | None = None,
    farkas_active_mask: Sequence[bool] | np.ndarray | None = None,
    variance_moderation: Mapping[str, Any] | None = None,
    huber_contrast: Mapping[str, Any] | None = None,
    gh16_censored_lrt: Mapping[str, Any] | None = None,
    dpc_params: Mapping[str, float] | None = None,
    all_p_bh: Sequence[float] | np.ndarray | None = None,
    protein_row_idx: int | None = None,
    all_p_dcov: Sequence[float] | np.ndarray | None = None,
    q_dcov_expected: float | None = None,
) -> dict[str, Any]:
    """Build a JSON-safe, tamper-evident per-protein mathematical replay receipt."""
    Yg = np.asarray(Y_g, dtype=np.float64)
    X = np.asarray(X_design, dtype=np.float64)
    c = np.asarray(contrast, dtype=np.float64)
    qr = qr_orth_design(X, c)

    if farkas_active_mask is None:
        active_mask = np.any(np.isfinite(Yg), axis=0)
    else:
        active_mask = np.asarray(farkas_active_mask, dtype=bool)

    lrt_val = float(engine_row.get("lrt", float("nan")))
    df_use = float(engine_row.get("df_use", float("nan")))
    df_add = float(engine_row.get("df_add", 0.0))
    k_eff = float(engine_row.get("k_eff", float("nan")))
    p_bh = float(engine_row.get("p_bh", float("nan")))
    q_bh = float(engine_row.get("q_bh", float("nan")))
    q_dcov = float(engine_row.get("q_dcov", float("nan")))
    lfc = float(engine_row.get("lfc", engine_row.get("delta", float("nan"))))
    se = float(engine_row.get("se", float("nan")))

    # Exact F_{1, df_use} survival value corresponding to LRT statistic
    p_from_f = textbook_f_sf(max(lrt_val, 0.0), 1.0, df_use) if (math.isfinite(lrt_val) and math.isfinite(df_use) and df_use > 0) else float("nan")

    # Compact BH / dCov audit payload for independent q-value replay
    bh_audit: dict[str, Any] = {}
    if all_p_bh is not None and protein_row_idx is not None:
        pa = np.asarray(all_p_bh, dtype=np.float64)
        qa = _textbook_bh_adjust(pa)
        bh_audit["q_bh_replayed"] = float(qa[protein_row_idx])
        bh_audit["m_tests_bh"] = int(np.sum(np.isfinite(pa)))
        bh_audit["protein_row_idx"] = int(protein_row_idx)
        bh_audit["p_bh_self"] = float(pa[protein_row_idx])
    if q_dcov_expected is not None:
        bh_audit["q_dcov_expected"] = float(q_dcov_expected)
    elif all_p_dcov is not None and protein_row_idx is not None:
        pd_arr = np.asarray(all_p_dcov, dtype=np.float64)
        qd = _textbook_bh_adjust(pd_arr)
        bh_audit["q_dcov_expected"] = float(qd[protein_row_idx])
        bh_audit["m_tests_dcov"] = int(np.sum(np.isfinite(pd_arr)))

    receipt = {
        "schema_version": "ice-v7-protein-receipt-1.1",
        "protein_id": str(protein_id),
        "dataset": str(dataset),
        "n_peptides": int(Yg.shape[0]),
        "n_samples": int(Yg.shape[1]),
        "n_design_cols": int(X.shape[1]),
        "Y_raw": _json_safe(Yg),
        "X_design": _json_safe(X),
        "contrast": _json_safe(c),
        "pooled_classes": _json_safe(pooled_classes or {"n_peptides_raw": int(Yg.shape[0]), "n_obs_cells": int(np.sum(np.isfinite(Yg)))}),
        "qr_orthogonalized": _json_safe({
            "Z_nuis": qr["Z_nuis"],
            "x_c": qr["x_c"],
            "u_norm": qr["u_norm"],
            "orth_err": qr["orth_err"],
            "rank": qr["rank"],
        }),
        "farkas_active_mask": _json_safe(active_mask),
        "variance_moderation": _json_safe(variance_moderation or {
            "df_use": df_use,
            "df_add": df_add,
            "k_eff": k_eff,
        }),
        "huber_contrast": _json_safe(huber_contrast or {
            "delta_huber": lfc,
            "se_huber": se,
        }),
        "gh16_censored_lrt": _json_safe(gh16_censored_lrt or {
            "lrt": lrt_val,
            "f_stat": lrt_val,
            "df1": 1.0,
            "df2": df_use,
            "p_f_sf_replay": p_from_f,
        }),
        "dpc_params": _json_safe(dpc_params) if dpc_params is not None else None,
        "bh_audit": _json_safe(bh_audit) if bh_audit else None,
        "engine_reported": _json_safe({
            "lfc": lfc,
            "se": se,
            "lrt": lrt_val,
            "df_use": df_use,
            "df_add": df_add,
            "k_eff": k_eff,
            "p_bh": p_bh,
            "q_bh": q_bh,
            "q_dcov": q_dcov,
        }),
    }
    return receipt


def verify_ice_protein_replay(receipt: Mapping[str, Any], tol: float = 1e-11) -> dict[str, Any]:
    """Independently replay a per-protein ICE v7 receipt using zero-SciPy textbook math.

    Enforces strict tamper checks across raw Y_g, QR/Farkas, Huber contrast,
    Wald-vs-LRT consistency, exact F_{1, df_use} p-value replay, and BH/dCov q-values.
    """
    checks: dict[str, dict[str, Any]] = {}
    max_err = 0.0

    X = _to_float_array(receipt["X_design"])
    c = _to_float_array(receipt["contrast"])
    Y = _to_float_array(receipt["Y_raw"])
    eng = receipt["engine_reported"]
    lfc = eng.get("lfc")
    se = eng.get("se")
    lrt = eng.get("lrt")
    df_use = eng.get("df_use")
    df_add = eng.get("df_add")
    k_eff = eng.get("k_eff")
    p_bh = eng.get("p_bh")
    q_bh = eng.get("q_bh")
    q_dcov = eng.get("q_dcov")

    # 1. Raw intensity integrity (catches zeroed / corrupted / mismatched Y_raw)
    shape_ok = (Y.ndim == 2 and Y.shape == (int(receipt["n_peptides"]), int(receipt["n_samples"])))
    fin_vals = Y[np.isfinite(Y)]
    n_obs = int(len(fin_vals))
    expected_obs = int(receipt["pooled_classes"].get("n_obs_cells", n_obs))
    obs_ok = (n_obs > 0 and n_obs == expected_obs)
    nondeg_ok = True
    if isinstance(lfc, (int, float)) and math.isfinite(lfc) and abs(float(lfc)) > 1e-6:
        nondeg_ok = (n_obs >= 2 and float(np.max(np.abs(fin_vals))) > 0.0 and float(np.std(fin_vals)) > 0.0)
    checks["raw_data_integrity"] = {
        "pass": bool(shape_ok and obs_ok and nondeg_ok),
        "shape_ok": shape_ok,
        "n_obs": n_obs,
        "expected_obs": expected_obs,
        "nondeg_ok": nondeg_ok,
    }

    # 2. Raw-data two-way additive OLS contrast sign/magnitude consistency
    if shape_ok and n_obs >= 2 and isinstance(lfc, (int, float)) and math.isfinite(lfc):
        lfc_ols = _raw_two_way_ols_contrast(Y, X, c)
        sign_ok = True
        if abs(float(lfc)) > 0.1:
            sign_ok = (
                math.isfinite(lfc_ols)
                and abs(lfc_ols) > 1e-6
                and ((lfc_ols > 0) == (float(lfc) > 0))
            )
        checks["raw_contrast_consistency"] = {
            "pass": bool(math.isfinite(lfc_ols) and sign_ok),
            "lfc_raw_ols": lfc_ols,
            "lfc_engine": float(lfc),
        }
    else:
        checks["raw_contrast_consistency"] = {"pass": False, "reason": "invalid raw data or lfc"}

    # 3. QR orthogonality & subspace alignment
    qr_rep = receipt["qr_orthogonalized"]
    qr_ref = qr_orth_design(X, c)
    Z_rep = _to_float_array(qr_rep["Z_nuis"]) if qr_rep["Z_nuis"] else np.zeros((X.shape[0], 0))
    xc_rep = _to_float_array(qr_rep["x_c"])
    xc_norm_err = abs(float(np.linalg.norm(xc_rep)) - 1.0)
    orth_err = float(np.max(np.abs(Z_rep.T @ xc_rep))) if Z_rep.shape[1] > 0 else 0.0
    checks["qr_orthogonality"] = {
        "pass": bool(xc_norm_err < tol and orth_err < tol),
        "xc_norm_err": xc_norm_err,
        "orth_err": orth_err,
    }
    max_err = max(max_err, xc_norm_err, orth_err)

    xc_align_err = abs(abs(float(np.dot(xc_rep, qr_ref["x_c"]))) - 1.0)
    checks["qr_contrast_alignment"] = {
        "pass": bool(xc_align_err < tol),
        "align_err": xc_align_err,
    }
    max_err = max(max_err, xc_align_err)

    # 4. Farkas active mask sanity
    am = [bool(v) for v in receipt["farkas_active_mask"]]
    obs_run_cnt = int(np.sum(np.any(np.isfinite(Y), axis=0))) if shape_ok else 0
    checks["farkas_active_mask"] = {
        "pass": bool(len(am) == X.shape[0] and sum(am) <= obs_run_cnt),
        "n_active": sum(am),
        "n_obs_runs": obs_run_cnt,
    }

    # 5. Huber contrast block vs engine_reported block consistency
    hc = receipt.get("huber_contrast", {})
    dh = hc.get("delta_huber")
    sh = hc.get("se_huber")
    hc_ok = (
        isinstance(dh, (int, float)) and isinstance(lfc, (int, float)) and abs(float(dh) - float(lfc)) <= tol
        and isinstance(sh, (int, float)) and isinstance(se, (int, float)) and abs(float(sh) - float(se)) <= tol
    )
    checks["huber_engine_consistency"] = {"pass": bool(hc_ok), "delta_huber": dh, "lfc": lfc, "se_huber": sh, "se": se}

    # 6. Wald (lfc/se)^2 vs GH-16 LRT consistency (catches tampered delta/lfc, se, or lrt)
    if (
        isinstance(lfc, (int, float)) and math.isfinite(lfc)
        and isinstance(se, (int, float)) and math.isfinite(se) and float(se) > 0.0
        and isinstance(lrt, (int, float)) and math.isfinite(lrt) and float(lrt) >= 0.0
    ):
        wald = (float(lfc) / float(se)) ** 2
        w_diff = abs(wald - float(lrt))
        w_tol = max(0.05 * max(float(lrt), 1.0), 0.5)
        checks["wald_vs_lrt_consistency"] = {
            "pass": bool(w_diff <= w_tol),
            "wald": wald,
            "lrt": float(lrt),
            "abs_diff": w_diff,
            "tol": w_tol,
        }
    else:
        checks["wald_vs_lrt_consistency"] = {"pass": False, "reason": "non-finite lfc/se/lrt"}

    # 7. df_add == 0 when k_eff < 2
    if isinstance(k_eff, (int, float)) and isinstance(df_add, (int, float)):
        ok_df_guard = not (k_eff < 2.0 and df_add != 0.0)
        checks["df_add_keff_guard"] = {"pass": ok_df_guard, "k_eff": k_eff, "df_add": df_add}
    else:
        checks["df_add_keff_guard"] = {"pass": True, "skipped": True}

    # 8. HARD F_{1, df_use}(LRT) == p_bh == p_f_sf_replay check (catches tampered p_bh/lrt/df_use!)
    p_rep = receipt["gh16_censored_lrt"].get("p_f_sf_replay")
    if (
        isinstance(lrt, (int, float)) and math.isfinite(lrt)
        and isinstance(df_use, (int, float)) and math.isfinite(df_use) and df_use > 0
        and isinstance(p_bh, (int, float)) and math.isfinite(p_bh)
    ):
        p_ref = textbook_f_sf(max(float(lrt), 0.0), 1.0, float(df_use))
        p_tol = max(tol, 1e-12 * max(1.0, p_ref))
        f_err = abs(p_ref - float(p_rep)) if isinstance(p_rep, (int, float)) and math.isfinite(p_rep) else 0.0
        pbh_err = abs(p_ref - float(p_bh))
        checks["f_sf_and_pbh_exact"] = {
            "pass": bool(f_err <= p_tol and pbh_err <= p_tol),
            "p_ref": p_ref,
            "p_rep": p_rep,
            "p_bh": float(p_bh),
            "f_err": f_err,
            "pbh_err": pbh_err,
        }
        max_err = max(max_err, f_err, pbh_err)
    else:
        checks["f_sf_and_pbh_exact"] = {"pass": False, "reason": "non-finite lrt/df_use/p_bh"}

    # 9. q_bh and q_dcov strict bounds + audit-vector replay (catches tampered q_bh=0.99 / q_dcov=0.99!)
    bh_ok = isinstance(q_bh, (int, float)) and math.isfinite(q_bh) and 0.0 <= float(q_bh) <= 1.0
    qd_ok = isinstance(q_dcov, (int, float)) and math.isfinite(q_dcov) and 0.0 <= float(q_dcov) <= 1.0
    if bh_ok and isinstance(p_bh, (int, float)) and math.isfinite(p_bh):
        bh_ok = bh_ok and (float(q_bh) >= float(p_bh) - tol)
    ba = receipt.get("bh_audit")
    q_bh_err = None
    q_dcov_err = None
    if isinstance(ba, Mapping):
        if "q_bh_replayed" in ba and isinstance(ba["q_bh_replayed"], (int, float)) and bh_ok:
            q_bh_err = abs(float(q_bh) - float(ba["q_bh_replayed"]))
            bh_ok = bh_ok and (q_bh_err <= tol)
            max_err = max(max_err, q_bh_err)
        if "p_bh_self" in ba and isinstance(ba["p_bh_self"], (int, float)) and isinstance(p_bh, (int, float)):
            bh_ok = bh_ok and (abs(float(p_bh) - float(ba["p_bh_self"])) <= tol)
        if "q_dcov_expected" in ba and isinstance(ba["q_dcov_expected"], (int, float)) and qd_ok:
            q_dcov_err = abs(float(q_dcov) - float(ba["q_dcov_expected"]))
            qd_ok = qd_ok and (q_dcov_err <= tol)
            max_err = max(max_err, q_dcov_err)
    checks["q_value_replay"] = {
        "pass": bool(bh_ok and qd_ok),
        "q_bh": q_bh,
        "q_dcov": q_dcov,
        "q_bh_err": q_bh_err,
        "q_dcov_err": q_dcov_err,
    }

    # 10. GH-16 log-likelihood reproducibility if dpc_params present
    dpc = receipt.get("dpc_params")
    if dpc is not None and isinstance(dpc, Mapping):
        ll_chk = gh16_censored_cell_loglik(
            float(dpc["x50"]), 0.5, float(dpc["x50"]), float(dpc["beta"]), float(dpc["pi0"])
        )
        checks["gh16_dpc_finite"] = {"pass": bool(math.isfinite(ll_chk)), "cell_ll_at_x50": ll_chk}

    verified = all(v["pass"] for v in checks.values())
    return {
        "protein_id": receipt["protein_id"],
        "dataset": receipt["dataset"],
        "verified": verified,
        "max_abs_err": max_err,
        "checks": checks,
    }


def format_ice_receipt_markdown(receipt: Mapping[str, Any], replay: Mapping[str, Any] | None = None) -> str:
    eng = receipt["engine_reported"]
    qr = receipt["qr_orthogonalized"]
    lines = [
        f"### ICE v7 Protein Receipt: `{receipt['protein_id']}` ({receipt['dataset']})",
        f"- **Shape:** `{receipt['n_peptides']}` peptides × `{receipt['n_samples']}` samples, `P={receipt['n_design_cols']}` (rank `{qr['rank']}`)",
        f"- **Effect / SE:** `lfc={eng['lfc']}`, `se={eng['se']}`",
        f"- **LRT / df / p / q:** `LRT={eng['lrt']}`, `df_use={eng['df_use']}`, `df_add={eng['df_add']}`, `k_eff={eng['k_eff']}`, `p_bh={eng['p_bh']}`, `q_bh={eng['q_bh']}`, `q_dcov={eng['q_dcov']}`",
        f"- **Farkas active runs:** `{sum(bool(x) for x in receipt['farkas_active_mask'])}/{receipt['n_samples']}`",
    ]
    if replay is not None:
        lines.append(f"- **Independent Zero-SciPy Replay:** `verified={replay['verified']}` (`max_abs_err={replay['max_abs_err']:.2e}`)")
    return "\n".join(lines)
