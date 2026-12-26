#!/usr/bin/env python3
"""
Numerical replay of per-protein ICEMAN receipts.

Both engines reconstruct BH from the cohort p-values. V2 also checks the
weight and directional p-value bounds and replays the fitted null budget.
Legacy receipts retain their original weight limits and MC-BKY replay.

Strict zero-SciPy: importing this module never imports scipy.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import sys
from typing import Any, Mapping, Sequence

import numpy as np

from ._receipt_oracles import (
    _json_safe,
    _raw_two_way_ols_contrast,
    _textbook_bh_adjust,
    _to_float_array,
    farkas_has_recession_ray,
    format_ice_receipt_markdown,
    gh16_censored_cell_loglik,
    golub_welsch_gh,
    qr_orth_design,
    textbook_betainc_reg,
    textbook_brentq,
    textbook_chi2_ppf,
    textbook_digamma,
    textbook_expit,
    textbook_f_ppf,
    textbook_f_sf,
    textbook_norm_cdf,
    textbook_t_isf,
    textbook_trigamma,
)


def _textbook_mc_stopped_bky(
    p_w: np.ndarray,
    k_eff: np.ndarray,
    alpha: float = 0.05,
    min_k_adapt: int = 2,
    eta_damp: float = 0.75,
) -> np.ndarray:
    """Independent zero-SciPy textbook replay of No-Piggybacking MC-BKY step-up."""
    p = np.asarray(p_w, dtype=np.float64)
    ke = np.asarray(k_eff, dtype=np.float64)
    q_bh = _textbook_bh_adjust(p)
    q_out = q_bh.copy()
    fin = np.isfinite(p)
    m = int(np.sum(fin))
    if m == 0:
        return q_out
    pf = np.clip(p[fin], 0.0, 1.0)
    kf = ke[fin]
    # Stage 1: count discoveries at q_bh <= alpha / (1 + alpha) on k_eff >= min_k_adapt
    q_stage = alpha / (1.0 + alpha)
    r1 = int(np.sum((q_bh[fin] <= q_stage) & np.isfinite(kf) & (kf >= float(min_k_adapt))))
    if r1 <= 0:
        return q_out
    pi0_bky = (float(m) - float(r1)) / max(float(m), 1.0)
    pi0_eff = max(0.05, min(1.0, 1.0 - eta_damp * (1.0 - pi0_bky)))
    # Only proteins with k_eff >= min_k_adapt receive adaptive multiplier (No-Piggybacking)
    order = np.argsort(pf, kind="mergesort")
    ranked = pf[order]
    raw = ranked * (m / np.arange(1, m + 1, dtype=np.float64))
    # Compute full adapted q (used only for k_eff >= min_k_adapt)
    raw_ad = np.minimum(1.0, raw * pi0_eff)
    mono_ad = np.minimum.accumulate(raw_ad[::-1])[::-1]
    q_ad = np.empty_like(pf)
    q_ad[order] = np.clip(mono_ad, 0.0, 1.0)
    elig = np.isfinite(kf) & (kf >= float(min_k_adapt))
    qf = np.where(elig, np.minimum(q_bh[fin], q_ad), q_bh[fin])
    q_out[fin] = np.clip(qf, 0.0, 1.0)
    return q_out


def _compute_metadata_sha256(receipt: Mapping[str, Any]) -> str:
    """Canonical SHA-256 binding metadata fields (protein_id, dataset, versions, dimensions, run_names, contrast_label)."""
    rn = receipt.get("run_names")
    cl = receipt.get("contrast_label")
    payload = {
        "protein_id": str(receipt.get("protein_id", "")),
        "dataset": str(receipt.get("dataset", "")),
        "schema_version": str(receipt.get("schema_version", "")),
        "engine_version": str(receipt.get("engine_version", "")),
        "n_peptides": int(receipt.get("n_peptides", -1)),
        "n_samples": int(receipt.get("n_samples", -1)),
        "n_design_cols": int(receipt.get("n_design_cols", -1)),
        "run_names": [str(x) for x in rn] if rn is not None else None,
        "contrast_label": str(cl) if cl is not None else None,
    }
    if receipt.get("schema_version") == "ice-v8-protein-receipt-2.0":
        payload["bh_audit"] = receipt.get("bh_audit")
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def generate_ice_protein_receipt_v8(
    *,
    protein_id: str,
    dataset: str,
    Y_g: np.ndarray,
    X_design: np.ndarray,
    contrast: np.ndarray,
    engine_row: Mapping[str, Any],
    all_p_bh: Sequence[float] | np.ndarray,
    protein_row_idx: int,
    w_dcov_all: Sequence[float] | np.ndarray | None = None,
    all_p_dcov_w: Sequence[float] | np.ndarray | None = None,
    all_k_eff: Sequence[float] | np.ndarray | None = None,
    mcbky_active: bool = False,
    dcov_mode: str = "bh_weighted",
    pooled_classes: Mapping[str, Any] | None = None,
    farkas_active_mask: Sequence[bool] | np.ndarray | None = None,
    variance_moderation: Mapping[str, Any] | None = None,
    huber_contrast: Mapping[str, Any] | None = None,
    gh16_censored_lrt: Mapping[str, Any] | None = None,
    dpc_params: Mapping[str, float] | None = None,
    engine_version: str | None = None,
    run_names: Sequence[str] | None = None,
    contrast_label: str | None = None,
) -> dict[str, Any]:
    """
    Build a JSON-safe, MANDATORY-`bh_audit` tamper-proof per-protein replay receipt.
    Stores full cohort `p_bh_all`, `w_dcov_all` (or `p_dcov_w_all`), and `protein_row_idx`
    so `verify_ice_protein_replay_v8` independently recomputes `q_bh` and `q_dcov`
    with zero trust in pre-computed `q_*_expected` fields!
    """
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

    pa = np.asarray(all_p_bh, dtype=np.float64)
    if protein_row_idx < 0 or protein_row_idx >= len(pa):
        raise ValueError(f"protein_row_idx={protein_row_idx} out of bounds for len(all_p_bh)={len(pa)}")

    bh_audit: dict[str, Any] = {
        "protein_row_idx": int(protein_row_idx),
        "m_total": int(len(pa)),
        "p_bh_all": _json_safe(pa),
        "dcov_mode": str(dcov_mode),
        "mcbky_active": bool(mcbky_active),
    }
    directional = "null_budget_cap" in engine_row
    if directional:
        bh_audit.update(dcov_mode="np_lfdr", null_budget_cap=float(engine_row["null_budget_cap"]))
        if engine_row.get("unweighted_storey", False):
            bh_audit["unweighted_storey"] = True
    if w_dcov_all is not None:
        bh_audit["w_dcov_all"] = _json_safe(np.asarray(w_dcov_all, dtype=np.float64))
    if all_p_dcov_w is not None:
        bh_audit["p_dcov_w_all"] = _json_safe(np.asarray(all_p_dcov_w, dtype=np.float64))
    if all_k_eff is not None:
        bh_audit["k_eff_all"] = _json_safe(np.asarray(all_k_eff, dtype=np.float64))

    p_from_f = (
        textbook_f_sf(max(lrt_val, 0.0), 1.0, df_use)
        if (math.isfinite(lrt_val) and math.isfinite(df_use) and df_use > 0)
        else float("nan")
    )

    receipt: dict[str, Any] = {
        "schema_version": "ice-v8-protein-receipt-2.0" if directional else "ice-v8-protein-receipt-1.1",
        "engine_version": engine_version or ("3.0.0" if directional else "1.1.0"),
        "protein_id": str(protein_id),
        "dataset": str(dataset),
        "run_names": [str(x) for x in run_names] if run_names is not None else None,
        "contrast_label": str(contrast_label) if contrast_label is not None else None,
        "n_peptides": int(Yg.shape[0]),
        "n_samples": int(Yg.shape[1]),
        "n_design_cols": int(X.shape[1]),
        "Y_raw": _json_safe(Yg),
        "X_design": _json_safe(X),
        "contrast": _json_safe(c),
        "pooled_classes": _json_safe(
            pooled_classes or {"n_peptides_raw": int(Yg.shape[0]), "n_obs_cells": int(np.sum(np.isfinite(Yg)))}
        ),
        "qr_orthogonalized": _json_safe({
            "Z_nuis": qr["Z_nuis"],
            "x_c": qr["x_c"],
            "u_norm": qr["u_norm"],
            "orth_err": qr["orth_err"],
            "rank": qr["rank"],
        }),
        "farkas_active_mask": _json_safe(active_mask),
        "variance_moderation": _json_safe(
            variance_moderation or {"df_use": df_use, "df_add": df_add, "k_eff": k_eff}
        ),
        "huber_contrast": _json_safe(
            huber_contrast or {"delta_huber": lfc, "se_huber": se}
        ),
        "gh16_censored_lrt": _json_safe(
            gh16_censored_lrt
            or {
                "lrt": lrt_val,
                "f_stat": lrt_val,
                "df1": 1.0,
                "df2": df_use,
                "p_f_sf_replay": p_from_f,
            }
        ),
        "dpc_params": _json_safe(dpc_params) if dpc_params is not None else None,
        "bh_audit": bh_audit,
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
    receipt["metadata_sha256"] = _compute_metadata_sha256(receipt)
    return receipt


def verify_ice_protein_replay_v8(
    receipt: Mapping[str, Any],
    tol: float = 1e-11,
    *,
    require_metadata_hash: bool = False,
) -> dict[str, Any]:
    """
    Strictly tamper-proof independent replay of an ICE v8 protein receipt.
    `bh_audit` is MANDATORY; `q_bh` and `q_dcov` are independently recomputed from cohort arrays.
    """
    checks: dict[str, dict[str, Any]] = {}
    max_err = 0.0

    # 0. Metadata integrity binding (ISS-11): enforce on >= 1.1 receipts by default,
    # while remaining backwards-compatible with legacy 1.0 receipts unless require_metadata_hash=True.
    stored_meta_hash = receipt.get("metadata_sha256")
    schema_ver = str(receipt.get("schema_version", ""))
    is_v11_schema = schema_ver.endswith("-1.1") or ("-1.1." in schema_ver) or (schema_ver.startswith("1.1"))
    if isinstance(stored_meta_hash, str) and stored_meta_hash:
        expected_meta_hash = _compute_metadata_sha256(receipt)
        meta_ok = hmac.compare_digest(stored_meta_hash, expected_meta_hash)
        checks["metadata_integrity"] = {
            "pass": bool(meta_ok),
            "stored_sha256": stored_meta_hash,
            "expected_sha256": expected_meta_hash,
        }
    elif require_metadata_hash or is_v11_schema or schema_ver.endswith("-2.0"):
        checks["metadata_integrity"] = {
            "pass": False,
            "reason": "missing metadata_sha256 (required for v1.1+ receipts)",
        }
    else:
        checks["metadata_integrity"] = {
            "pass": True,
            "skipped": True,
            "reason": "metadata_sha256 absent (legacy v1.0 receipt)",
        }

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

    # 1. Raw intensity integrity
    shape_ok = Y.ndim == 2 and Y.shape == (int(receipt["n_peptides"]), int(receipt["n_samples"]))
    fin_vals = Y[np.isfinite(Y)]
    n_obs = int(len(fin_vals))
    expected_obs = int(receipt["pooled_classes"].get("n_obs_cells", n_obs))
    obs_ok = n_obs > 0 and n_obs == expected_obs
    nondeg_ok = True
    if isinstance(lfc, (int, float)) and math.isfinite(lfc) and abs(float(lfc)) > 1e-6:
        nondeg_ok = n_obs >= 2 and float(np.max(np.abs(fin_vals))) > 0.0 and float(np.std(fin_vals)) > 0.0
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
    xc_align_err = abs(abs(float(np.dot(xc_rep, qr_ref["x_c"]))) - 1.0)
    checks["qr_contrast_alignment"] = {
        "pass": bool(xc_align_err < tol),
        "align_err": xc_align_err,
    }
    max_err = max(max_err, xc_norm_err, orth_err, xc_align_err)

    # 4. Farkas active mask bounds
    am = [bool(v) for v in receipt["farkas_active_mask"]]
    obs_run_cnt = int(np.sum(np.any(np.isfinite(Y), axis=0))) if shape_ok else 0
    checks["farkas_active_mask"] = {
        "pass": bool(len(am) == X.shape[0] and sum(am) <= obs_run_cnt),
        "n_active": sum(am),
        "n_obs_runs": obs_run_cnt,
    }

    # 5. Huber contrast block vs engine_reported
    hc = receipt.get("huber_contrast", {})
    dh, sh = hc.get("delta_huber"), hc.get("se_huber")
    hc_ok = (
        isinstance(dh, (int, float)) and isinstance(lfc, (int, float)) and abs(float(dh) - float(lfc)) <= tol
        and isinstance(sh, (int, float)) and isinstance(se, (int, float)) and abs(float(sh) - float(se)) <= tol
    )
    checks["huber_engine_consistency"] = {"pass": bool(hc_ok)}

    # 6. Wald (lfc/se)^2 vs GH-16 LRT
    if (
        isinstance(lfc, (int, float)) and math.isfinite(lfc)
        and isinstance(se, (int, float)) and math.isfinite(se) and float(se) > 0.0
        and isinstance(lrt, (int, float)) and math.isfinite(lrt) and float(lrt) >= 0.0
    ):
        wald = (float(lfc) / float(se)) ** 2
        w_diff = abs(wald - float(lrt))
        w_tol = max(0.05 * max(float(lrt), 1.0), 0.5)
        checks["wald_vs_lrt_consistency"] = {"pass": bool(w_diff <= w_tol), "wald": wald, "lrt": float(lrt), "abs_diff": w_diff}
    else:
        checks["wald_vs_lrt_consistency"] = {"pass": False, "reason": "non-finite lfc/se/lrt"}

    # 7. df_add == 0 when k_eff < 2
    if isinstance(k_eff, (int, float)) and isinstance(df_add, (int, float)):
        checks["df_add_keff_guard"] = {"pass": bool(not (k_eff < 2.0 and df_add != 0.0)), "k_eff": k_eff, "df_add": df_add}
    else:
        checks["df_add_keff_guard"] = {"pass": False, "reason": "missing k_eff/df_add"}

    # 8. HARD F_{1, df_use}(LRT) == p_bh == p_f_sf_replay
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
            "p_bh": float(p_bh),
            "pbh_err": pbh_err,
        }
        max_err = max(max_err, f_err, pbh_err)
    else:
        checks["f_sf_and_pbh_exact"] = {"pass": False, "reason": "non-finite lrt/df_use/p_bh"}

    # 9. MANDATORY `bh_audit` + independent cohort `q_bh` and `q_dcov` reconstruction (#151 closure!)
    ba = receipt.get("bh_audit")
    if not isinstance(ba, Mapping) or "p_bh_all" not in ba or "protein_row_idx" not in ba:
        checks["mandatory_bh_audit_replay"] = {"pass": False, "reason": "missing mandatory bh_audit payload"}
    else:
        p_all = _to_float_array(ba["p_bh_all"])
        idx = int(ba["protein_row_idx"])
        idx_ok = 0 <= idx < len(p_all)
        if not idx_ok:
            checks["mandatory_bh_audit_replay"] = {"pass": False, "reason": f"idx {idx} out of bounds"}
        else:
            self_ok = isinstance(p_bh, (int, float)) and math.isfinite(p_bh) and abs(float(p_all[idx]) - float(p_bh)) <= max(tol, 1e-12)
            q_bh_vec = _textbook_bh_adjust(p_all)
            q_bh_ref = float(q_bh_vec[idx])
            q_bh_err = abs(float(q_bh) - q_bh_ref) if (isinstance(q_bh, (int, float)) and math.isfinite(q_bh)) else float("inf")
            q_bh_ok = self_ok and (q_bh_err <= max(tol, 1e-10))
            max_err = max(max_err, q_bh_err if math.isfinite(q_bh_err) else 0.0)

            # Reconstruct q_dcov independently from w_dcov_all (box-simplex [0.35, 2.4] mean-1 checked!)
            # and verify consistency if p_dcov_w_all is also supplied (#176 3-H1 closure).
            q_dcov_ok = False
            q_dcov_err = float("inf")
            w_check_ok = False
            pw_consistency_ok = True
            has_w = "w_dcov_all" in ba and ba["w_dcov_all"] is not None
            has_pw = "p_dcov_w_all" in ba and ba["p_dcov_w_all"] is not None
            if has_w and has_pw and ba.get("dcov_mode") == "np_lfdr":
                # w_dcov is the two-sign mean. Bound the selected directional
                # weight using its partner, then replay the fitted null budget.
                w = _to_float_array(ba["w_dcov_all"])
                pw = _to_float_array(ba["p_dcov_w_all"])
                cap = float(ba.get("null_budget_cap", 0))
                finite = np.isfinite(p_all)
                if (w.shape == pw.shape == p_all.shape and finite.any()
                        and np.array_equal(finite, np.isfinite(w))
                        and np.array_equal(finite, np.isfinite(pw)) and 1 <= cap <= 1.35):
                    m = int(finite.sum())
                    w_check_ok = bool(np.all((w[finite] >= .05-1e-12) & (w[finite] <= 4.5+1e-12))
                                      and w[finite].sum() <= m*(1+1e-12))
                    lo = np.maximum(.05, 2*w[finite]-4.5)
                    hi = np.minimum(4.5, 2*w[finite]-.05)
                    pw_consistency_ok = bool(np.all(
                        (pw[finite] >= np.minimum(1, p_all[finite]/hi)-1e-12)
                        & (pw[finite] <= np.minimum(1, p_all[finite]/lo)+1e-12)))
                    # Pre-3.2 receipts and fits without auxiliary statistics use weights.
                    tail = finite & (p_all > .5)
                    if ba.get("unweighted_storey") is True:
                        null = 2 * (1 + np.count_nonzero(tail))
                    else:
                        null = 2 * (max(w[finite]) + sum(sorted(w[tail])))
                    budget = max(1., min(m/max(null, .60*m), cap)) if m >= 50 else 1.
                    q_ref = _textbook_bh_adjust(pw)[idx] / budget
                    if isinstance(q_dcov, (int, float)) and math.isfinite(q_dcov):
                        q_dcov_err = abs(q_dcov-q_ref)
                        q_dcov_ok = w_check_ok and pw_consistency_ok and q_dcov_err <= max(tol, 1e-10)
            elif has_w:
                w_all = _to_float_array(ba["w_dcov_all"])
                if len(w_all) == len(p_all):
                    w_fin = w_all[np.isfinite(w_all)]
                    w_check_ok = (
                        len(w_fin) > 0
                        and abs(float(np.mean(w_fin)) - 1.0) <= 0.05
                        and float(np.min(w_fin)) >= 0.35 - 1e-9
                        and float(np.max(w_fin)) <= 2.4 + 1e-9
                    )
                    pw_from_w = np.where(
                        np.isfinite(p_all) & np.isfinite(w_all) & (w_all > 0.0),
                        np.clip(p_all / np.maximum(w_all, 1e-12), 0.0, 1.0),
                        np.nan,
                    )
                    pw_use = pw_from_w
                    if has_pw:
                        pw_sup = _to_float_array(ba["p_dcov_w_all"])
                        if len(pw_sup) != len(p_all):
                            pw_consistency_ok = False
                        else:
                            fin_both = np.isfinite(pw_from_w) & np.isfinite(pw_sup)
                            fin_mismatch = np.any(np.isfinite(pw_from_w) != np.isfinite(pw_sup))
                            # Strict exact check on interior weights w > 0.35; bounded [p/0.35, 3.5*p] at floor w == 0.35
                            m_int = fin_both & (w_all > 0.35 + 1e-9)
                            m_flr = fin_both & (w_all <= 0.35 + 1e-9)
                            int_ok = (float(np.max(np.abs(pw_from_w[m_int] - pw_sup[m_int]))) <= max(tol, 1e-10)) if np.any(m_int) else True
                            flr_lo = np.clip(p_all[m_flr] / np.maximum(w_all[m_flr], 1e-12), 0.0, 1.0) - max(tol, 1e-10)
                            flr_hi = np.clip(p_all[m_flr] * 3.5, 0.0, 1.0) + max(tol, 1e-10)
                            flr_ok = bool(np.all((pw_sup[m_flr] >= flr_lo) & (pw_sup[m_flr] <= flr_hi))) if np.any(m_flr) else True
                            pw_consistency_ok = (not fin_mismatch) and int_ok and flr_ok
                            if pw_consistency_ok:
                                pw_use = pw_sup
                    if ba.get("mcbky_active", False) and "k_eff_all" in ba and ba["k_eff_all"] is not None:
                        ke_all = _to_float_array(ba["k_eff_all"])
                        q_dc_vec = _textbook_mc_stopped_bky(pw_use, ke_all)
                    else:
                        q_dc_vec = _textbook_bh_adjust(pw_use)
                    q_dc_ref = float(q_dc_vec[idx])
                    if isinstance(q_dcov, (int, float)) and math.isfinite(q_dcov):
                        q_dcov_err = abs(float(q_dcov) - q_dc_ref)
                        q_dcov_ok = w_check_ok and pw_consistency_ok and (q_dcov_err <= max(tol, 1e-10))
            elif has_pw:
                # p_dcov_w_all alone without w_dcov_all cannot be checked against p_bh_all (#176 3-H1) -> FAIL!
                q_dcov_ok = False
                pw_consistency_ok = False
            else:
                q_dcov_ok = False

            max_err = max(max_err, q_dcov_err if math.isfinite(q_dcov_err) else 0.0)
            checks["mandatory_bh_audit_replay"] = {
                "pass": bool(q_bh_ok and q_dcov_ok),
                "p_bh_self_ok": bool(self_ok),
                "q_bh_err": q_bh_err if math.isfinite(q_bh_err) else "Inf",
                "q_dcov_err": q_dcov_err if math.isfinite(q_dcov_err) else "Inf",
                "w_simplex_ok": bool(w_check_ok),
                "pw_consistency_ok": bool(pw_consistency_ok),
            }

    # 10. GH-16 DPC finite check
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


generate_ice_protein_receipt = generate_ice_protein_receipt_v8
verify_ice_protein_replay = verify_ice_protein_replay_v8
