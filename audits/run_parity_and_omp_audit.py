#!/usr/bin/env python3
"""ICEMAN v0.1.0 Cross-Language Parity (30 cases) & OpenMP Thread Determinism (15 cases) Audit.

Verifies:
1. Python vs Native R IEEE-754 binary parity across 30 deterministic test cases covering all 11
   ICEMAN engines, natural cubic splines (`ns_basis`), active `load_shock_guard`, active
   `ortho_multi`, and Weibull survival (`max_abs_diff <= 1e-11`, identical NaN masks).
2. OpenMP thread determinism (`OMP_NUM_THREADS=1` vs `4` vs `16`, capped to host CPU count unless
   explicitly overridden) across 12 Python engine configurations (including 2,000+ protein matrices)
   plus 3 Native R 2,000-protein matrices (15 OpenMP checks total, target `max_abs_diff <= 1e-12`).

Runs with SciPy strictly blocked (`sys.modules["scipy"] = None`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

sys.modules["scipy"] = None  # Strict zero-SciPy enforcement
import numpy as np
import pandas as pd
import iceman  # noqa: E402

THIS_DIR = pathlib.Path(__file__).resolve().parent
TOL_PARITY = 1e-11
TOL_OMP = 1e-12


def save_bin(folder: pathlib.Path, name: str, arr: np.ndarray) -> dict:
    a = np.ascontiguousarray(arr)
    if a.dtype.kind in ("f",):
        a = a.astype("<f8")
        dtype_tag = "f64"
    elif a.dtype.kind in ("i", "u"):
        a = a.astype("<i4")
        dtype_tag = "i32"
    elif a.dtype.kind == "b":
        a = a.astype("<i4")
        dtype_tag = "bool"
    else:
        lst = [str(x) for x in a.ravel().tolist()]
        p = folder / f"{name}.json"
        p.write_text(json.dumps(lst))
        return {"file": p.name, "dtype": "str", "shape": list(a.shape)}
    p = folder / f"{name}.bin"
    a.tofile(p)
    return {"file": p.name, "dtype": dtype_tag, "shape": list(a.shape)}


def save_bundle(folder: pathlib.Path, arrays: dict, scalars: dict | None = None) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    meta = {"arrays": {}, "scalars": scalars or {}}
    for k, v in arrays.items():
        if v is None:
            meta["arrays"][k] = None
        else:
            meta["arrays"][k] = save_bin(folder, k, np.asarray(v))
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))


def save_df_and_diag(out_dir: pathlib.Path, df: pd.DataFrame | None, arrays: dict | None = None, scalars: dict | None = None):
    out_dir.mkdir(parents=True, exist_ok=True)
    arr_map = {}
    if df is not None:
        for col in df.columns:
            s = df[col]
            if pd.api.types.is_bool_dtype(s):
                arr_map[f"col__{col}"] = s.to_numpy(dtype=np.int32)
            elif pd.api.types.is_numeric_dtype(s):
                arr_map[f"col__{col}"] = s.to_numpy(dtype=np.float64)
            else:
                arr_map[f"col__{col}"] = s.astype(str).to_numpy()
    if arrays:
        for k, v in arrays.items():
            if v is not None:
                arr_map[k] = np.asarray(v)
    save_bundle(out_dir, arr_map, scalars or {})


def make_precursor_matrix(rng, G, N, grp, k_min=2, k_max=5, de_frac=0.2,
                          latent_Z=None, load_shock=None, miss_center=17.5, miss_slope=1.4):
    ks = rng.integers(k_min, k_max + 1, size=G)
    M = int(ks.sum())
    pids = np.repeat([f"P{g:04d}" for g in range(G)], ks)
    base_prot = rng.normal(22.0, 2.5, size=G)
    de_mask = np.zeros(G, dtype=bool)
    n_de = int(round(G * de_frac))
    de_mask[:n_de] = True
    eff = np.where(de_mask, rng.choice([-1.0, 1.0], size=G) * rng.uniform(0.7, 1.8, size=G), 0.0)
    mu = base_prot[:, None] + eff[:, None] * grp[None, :]
    if latent_Z is not None:
        K = latent_Z.shape[1]
        loadings = rng.normal(0.0, 1.2, size=(G, K))
        mu = mu + loadings @ latent_Z.T
    bio_noise = rng.normal(0.0, 0.25, size=(G, N))
    prot_eta = mu + bio_noise
    prot_idx = np.repeat(np.arange(G), ks)
    ion_alpha = rng.normal(0.0, 1.0, size=M)
    # Center ion alpha within protein
    for g in range(G):
        m_g = prot_idx == g
        ion_alpha[m_g] -= ion_alpha[m_g].mean()
    Y = prot_eta[prot_idx] + ion_alpha[:, None] + rng.normal(0.0, 0.18, size=(M, N))
    if load_shock is not None:
        # Nonlinear intensity-dependent or run-dependent load shock
        Y = Y + load_shock[None, :]
    # Realistic MNAR + 3% MCAR censoring
    p_det = 0.97 / (1.0 + np.exp(-miss_slope * (Y - miss_center)))
    obs = rng.uniform(size=Y.shape) < p_det
    Y = np.where(obs, Y, np.nan)
    # Ensure no protein is completely empty (keep 1 or 2 sparse ones intentionally)
    return Y, pids, de_mask


def _run_battery1_py(root_dir: pathlib.Path):
    fix_dir = root_dir / 'b1_fixtures'
    py_dir = root_dir / 'b1_py_out'
    fix_dir.mkdir(parents=True, exist_ok=True)
    py_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261225)
    manifest = []

    # ------------------------------------------------------------------
    # 1a. de (csva="off")
    # ------------------------------------------------------------------
    N = 16
    grp = np.array([0] * 8 + [1] * 8, dtype=np.float64)
    Y, pids, _ = make_precursor_matrix(rng, G=120, N=N, grp=grp, miss_center=17.8)
    save_bundle(fix_dir / "1a_de_csva_off", {"Y": Y, "protein_ids": pids, "grp": grp})
    df, diag = iceman.de(Y, pids, grp=grp, csva="off")
    save_df_and_diag(py_dir / "1a_de_csva_off", df, scalars={
        "kappa_hat": float(diag.get("kappa_hat", 0.0)),
        "load_shock_active": bool(diag.get("load_shock_active", False)),
    })
    manifest.append("1a_de_csva_off")

    # ------------------------------------------------------------------
    # 1b. de (csva="auto") with strong latent factor (N=36, df_perp=34 >= 20)
    # ------------------------------------------------------------------
    N = 36
    grp = np.array([0] * 18 + [1] * 18, dtype=np.float64)
    Z_lat = np.column_stack([
        rng.normal(0.0, 1.0, size=N),
        rng.normal(0.0, 0.8, size=N),
    ])
    # Make Z orthogonal-ish to grp with modest confounding
    Z_lat[:, 0] += 0.2 * (grp - 0.5)
    Y, pids, de_mask = make_precursor_matrix(rng, G=160, N=N, grp=grp, de_frac=0.15, latent_Z=Z_lat, miss_center=17.2)
    save_bundle(fix_dir / "1b_de_csva_auto", {"Y": Y, "protein_ids": pids, "grp": grp})
    df, diag = iceman.de(Y, pids, grp=grp, csva="auto")
    save_df_and_diag(py_dir / "1b_de_csva_auto", df, arrays={
        "csva_factors": diag.get("csva_factors"),
    }, scalars={
        "csva_k_hat": int(diag.get("csva_k_hat", -1)),
        "csva_omega_alpha": float(diag.get("csva_omega_alpha", np.nan)),
        "csva_joint_r2": float(diag.get("csva_joint_r2", np.nan)),
        "csva_attenuation": float(diag.get("csva_signal_attenuation_ratio", np.nan)),
        "csva_warning": str(diag.get("csva_warning", "")),
    })
    manifest.append("1b_de_csva_auto")

    # ------------------------------------------------------------------
    # 1c. de (load_shock_guard="auto") with rt, im, charge & injected load shock
    # ------------------------------------------------------------------
    N = 16
    grp = np.array([0] * 8 + [1] * 8, dtype=np.float64)
    # Strong variable sample loading shock + intensity-coupled ion response
    shock_vec = np.array([-2.2, -1.6, -1.1, -0.5, 0.4, 1.0, 1.7, 2.3,
                          -2.0, -1.4, -0.8, -0.2, 0.5, 1.2, 1.9, 2.5], dtype=np.float64)
    Y, pids, _ = make_precursor_matrix(rng, G=120, N=N, grp=grp, k_min=4, k_max=6,
                                       load_shock=shock_vec, miss_center=16.5)
    M = Y.shape[0]
    rt = rng.uniform(10.0, 90.0, size=M)
    im = rng.uniform(0.7, 1.4, size=M)
    charge = rng.choice([2.0, 3.0, 4.0], size=M)
    # Add RT-dependent compression coupled to load shock
    Y = Y + 0.35 * ((rt - 50.0) / 40.0)[:, None] * shock_vec[None, :]
    save_bundle(fix_dir / "1c_de_load_shock_auto", {
        "Y": Y, "protein_ids": pids, "grp": grp, "rt": rt, "im": im, "charge": charge
    })
    df, diag = iceman.de(Y, pids, grp=grp, load_shock_guard="auto", rt=rt, im=im, charge=charge)
    save_df_and_diag(py_dir / "1c_de_load_shock_auto", df, scalars={
        "load_shock_warning": bool(diag.get("load_shock_warning", False)),
        "load_shock_active": bool(diag.get("load_shock_active", False)),
        "load_shock_c": float(diag.get("load_shock_c", np.nan)),
        "load_shock_edf_factor": float(diag.get("load_shock_edf_factor", np.nan)),
    })
    manifest.append("1c_de_load_shock_auto")

    # ------------------------------------------------------------------
    # 1d. de (control_mask + anchor_factors=True)
    # ------------------------------------------------------------------
    N = 36
    grp = np.array([0] * 18 + [1] * 18, dtype=np.float64)
    Z_lat = np.column_stack([rng.normal(0.0, 1.1, size=N), rng.normal(0.0, 0.9, size=N)])
    Y, pids, de_mask = make_precursor_matrix(rng, G=160, N=N, grp=grp, de_frac=0.2, latent_Z=Z_lat, miss_center=17.0)
    # Controls must be in sorted retained protein order; make last 70 proteins (all non-DE) controls
    retained = np.unique(pids[np.isfinite(Y).any(axis=1)])
    ctl_mask = np.zeros(len(retained), dtype=np.int32)
    ctl_mask[-70:] = 1
    save_bundle(fix_dir / "1d_de_control_mask_anchor", {
        "Y": Y, "protein_ids": pids, "grp": grp, "control_mask": ctl_mask
    })
    df, diag = iceman.de(Y, pids, grp=grp, control_mask=ctl_mask.astype(bool), anchor_factors=True)
    save_df_and_diag(py_dir / "1d_de_control_mask_anchor", df, arrays={
        "csva_factors": diag.get("csva_factors"),
    }, scalars={
        "csva_k_hat": int(diag.get("csva_k_hat", -1)),
        "csva_mode": str(diag.get("csva_mode", "")),
        "csva_omega_alpha": float(diag.get("csva_omega_alpha", np.nan)),
        "csva_joint_r2": float(diag.get("csva_joint_r2", np.nan)),
    })
    manifest.append("1d_de_control_mask_anchor")

    # ------------------------------------------------------------------
    # 1e. de (multi-covariate design_matrix + contrast)
    # ------------------------------------------------------------------
    N = 20
    treat = np.array([0] * 10 + [1] * 10, dtype=np.float64)
    age = rng.normal(0.0, 1.0, size=N)
    batch = np.tile([0.0, 1.0], N // 2)
    X_mc = np.column_stack([np.ones(N), treat, age, batch])
    c_mc = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    Y, pids, _ = make_precursor_matrix(rng, G=120, N=N, grp=treat, miss_center=17.5)
    # Add age & batch effects
    prot_idx = np.searchsorted(np.unique(pids), pids)
    age_eff = rng.normal(0.0, 0.5, size=120)
    batch_eff = rng.normal(0.0, 0.6, size=120)
    Y = Y + age_eff[prot_idx, None] * age[None, :] + batch_eff[prot_idx, None] * batch[None, :]
    save_bundle(fix_dir / "1e_de_multi_cov_design", {
        "Y": Y, "protein_ids": pids, "design_matrix": X_mc, "contrast": c_mc
    })
    df, diag = iceman.de(Y, pids, design_matrix=X_mc, contrast=c_mc)
    save_df_and_diag(py_dir / "1e_de_multi_cov_design", df, scalars={
        "ortho_multi": bool(diag.get("ortho_multi", False)),
        "r_aux": int(diag.get("r_aux", 0)),
        "max_beta_norm": float(diag.get("max_beta_norm", np.nan)),
    })
    manifest.append("1e_de_multi_cov_design")

    # ------------------------------------------------------------------
    # 2a-2d. csva (auto, control_mask, anchor_factors=True, k_max=0)
    # ------------------------------------------------------------------
    G_cs, N_cs = 200, 36
    grp_cs = np.array([0] * 18 + [1] * 18, dtype=np.float64)
    X_cs = np.column_stack([np.ones(N_cs), grp_cs])
    c_cs = np.array([0.0, 1.0], dtype=np.float64)
    Z_cs = np.column_stack([rng.normal(0, 1.2, N_cs), rng.normal(0, 0.9, N_cs)])
    Z_cs[:, 0] += 0.25 * (grp_cs - 0.5)
    base = rng.normal(22.0, 2.2, size=(G_cs, 1))
    eff = np.zeros(G_cs)
    eff[:35] = rng.choice([-1.0, 1.0], 35) * rng.uniform(0.7, 1.6, 35)
    load = rng.normal(0.0, 1.0, size=(G_cs, 2))
    Y_cs = base + eff[:, None] * grp_cs[None, :] + load @ Z_cs.T + rng.normal(0, 0.3, (G_cs, N_cs))
    p_det = 0.96 / (1.0 + np.exp(-1.2 * (Y_cs - 18.0)))
    Y_cs = np.where(rng.uniform(size=Y_cs.shape) < p_det, Y_cs, np.nan)
    pids_cs = np.array([f"CS_{i:04d}" for i in range(G_cs)])
    ctl_cs = np.zeros(G_cs, dtype=np.int32)
    ctl_cs[120:] = 1  # 80 null controls

    for tag, kwargs in [
        ("2a_csva_auto", dict(mode="auto")),
        ("2b_csva_control_mask", dict(mode="auto", control_mask=ctl_cs.astype(bool))),
        ("2c_csva_anchor_factors", dict(mode="auto", control_mask=ctl_cs.astype(bool), anchor_factors=True)),
        ("2d_csva_kmax0", dict(mode="auto", k_max=0)),
    ]:
        save_bundle(fix_dir / tag, {
            "Y": Y_cs, "X": X_cs, "c": c_cs, "protein_ids": pids_cs, "control_mask": ctl_cs
        })
        df, diag = iceman.csva(Y_cs, X_cs, c_cs, protein_ids=pids_cs, **kwargs)
        save_df_and_diag(py_dir / tag, df, arrays={
            "factors": diag["factors"],
            "dpc": diag["dpc"],
            "r2_x": diag["r2_x"],
            "alpha": diag["alpha"],
            "V_alpha": diag["V_alpha"],
        }, scalars={
            "k_hat": int(diag["k_hat"]),
            "omega_alpha": float(diag["omega_alpha"]),
            "T2_alpha": float(diag["T2_alpha"]),
            "modal_frac": float(diag["modal_frac"]),
            "guard_triggered": bool(diag["guard_triggered"]),
            "screen": int(diag["screen"]),
            "core": int(diag["core"]),
            "lambda1": float(diag["lambda1"]),
            "MP1": float(diag["MP1"]),
            "joint_r2": float(diag["joint_r2"]),
            "signal_attenuation_ratio": float(diag["signal_attenuation_ratio"]),
            "absorption_risk": bool(diag["absorption_risk"]),
            "warning": str(diag["warning"]),
        })
        manifest.append(tag)

    # ------------------------------------------------------------------
    # 3a. ns_basis
    # ------------------------------------------------------------------
    t_grid = np.linspace(0.0, 10.0, 35)
    t_knots = np.array([2.5, 5.0, 7.5])
    t_bknots = np.array([0.0, 10.0])
    B_auto = iceman.ns_basis(t_grid, df=4)
    B_custom = iceman.ns_basis(t_grid, knots=t_knots, boundary_knots=t_bknots)
    save_bundle(fix_dir / "3a_ns_basis", {"x": t_grid, "knots": t_knots, "bknots": t_bknots})
    save_df_and_diag(py_dir / "3a_ns_basis", None, arrays={"B_auto": B_auto, "B_custom": B_custom})
    manifest.append("3a_ns_basis")

    # ------------------------------------------------------------------
    # 3b & 3c. fit_unified (crossed patient + plate, censored limit+noise, multi-df contrast, k_max=0 & k_max=2)
    # ------------------------------------------------------------------
    n_pat = 24
    n_vis = 4
    N_u = n_pat * n_vis
    G_u = 140
    patient = np.repeat([f"PAT_{i:02d}" for i in range(n_pat)], n_vis)
    visit_t = np.tile([0.0, 1.0, 2.0, 3.0], n_pat)
    # Crossed plates across patients and visits
    plate = np.array([f"PL_{(i * 4 + v) % 4}" for i in range(n_pat) for v in range(n_vis)])
    treat_u = np.repeat(np.array([0.0] * 12 + [1.0] * 12), n_vis)
    B_t = iceman.ns_basis(visit_t, df=2)
    X_u = np.column_stack([np.ones(N_u), treat_u, B_t])  # P=4
    L_multi = np.array([[0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0]], dtype=np.float64)  # 2-df contrast
    L_1df = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    # Simulate crossed random effects + latent factor
    pat_int = np.repeat(np.arange(n_pat), n_vis)
    pl_int = np.array([(i * 4 + v) % 4 for i in range(n_pat) for v in range(n_vis)])
    u_pat = rng.normal(0, 0.6, (G_u, n_pat))
    u_pl = rng.normal(0, 0.35, (G_u, 4))
    z_lat_u = rng.normal(0, 1.2, (N_u, 2))
    z_lat_u[:, 0] += 0.2 * (treat_u - 0.5)
    load_u = rng.normal(0, 0.9, (G_u, 2))
    beta_u = np.zeros((G_u, 4))
    beta_u[:, 0] = rng.normal(3.0, 1.0, G_u)
    beta_u[:25, 1] = rng.choice([-1.0, 1.0], 25) * rng.uniform(0.7, 1.4, 25)
    beta_u[:25, 2] = rng.normal(0.0, 0.7, 25)
    Y_u = beta_u @ X_u.T + u_pat[:, pat_int] + u_pl[:, pl_int] + load_u @ z_lat_u.T + rng.normal(0, 0.45, (G_u, N_u))
    limit_u = 1.2
    noise_u = 0.35
    det_u = (Y_u + rng.normal(0, noise_u, Y_u.shape)) >= limit_u
    Y_u = np.where(det_u, Y_u, np.nan)
    ctl_u = np.zeros(G_u, dtype=np.int32)
    ctl_u[70:] = 1

    for tag, L_use, kmax, use_ctl in [
        ("3b_unified_kmax0_multidf", L_multi, 0, False),
        ("3c_unified_kmax2_multidf", L_multi, 2, False),
        ("3d_unified_kmax2_anchored", L_1df, 2, True),
    ]:
        print(f"Running {tag} ...", flush=True)
        save_bundle(fix_dir / tag, {
            "Y": Y_u, "X": X_u, "patient": patient, "plate": plate,
            "contrast": L_use, "control_mask": ctl_u if use_ctl else None
        }, scalars={"k_max": kmax, "limit": limit_u, "noise": noise_u, "anchor_factors": use_ctl})
        res = iceman.fit_unified(
            Y_u, X_u, patient, plate, contrast=L_use, k_max=kmax,
            limit=limit_u, noise=noise_u,
            control_mask=ctl_u.astype(bool) if use_ctl else None,
            anchor_factors=use_ctl,
        )
        save_df_and_diag(py_dir / tag, None, arrays={
            "beta": res.beta, "se": res.se, "stat": res.stat, "p": res.p, "q_bh": res.q_bh,
            "sigma2_re": res.sigma2_re, "status": res.status, "alpha_c": res.alpha_c,
            "omega": res.omega, "df_test": res.df_test, "joint_r2": res.joint_r2,
            "signal_attenuation_ratio": res.signal_attenuation_ratio,
            "absorption_risk": res.absorption_risk.astype(np.int32),
            "irls_fallback": res.irls_fallback.astype(np.int32),
        }, scalars={"df": int(res.df), "k_used": int(res.k_used), "warning": str(res.warning)})
        manifest.append(tag)

    # ------------------------------------------------------------------
    # 4a & 4b. survival (uncensored + MNAR missing with beta0/beta1/ceiling)
    # ------------------------------------------------------------------
    G_s, N_s = 80, 120
    age_s = rng.normal(0.0, 1.0, N_s)
    X_s = np.column_stack([np.ones(N_s), age_s])
    Y_s = rng.normal(20.0, 1.5, (G_s, N_s))
    # True log-survival time driven by age + first 15 proteins
    linpred = 2.0 - 0.35 * age_s + 0.45 * (Y_s[0] - 20.0) - 0.35 * (Y_s[1] - 20.0)
    t_event = np.exp(linpred + rng.normal(0, 0.7, N_s))
    t_cens = np.exp(rng.normal(2.3, 0.7, N_s))
    time_s = np.minimum(t_event, t_cens)
    status_s = (t_event <= t_cens).astype(np.float64)
    # Guarantee >= 60 events
    assert status_s.sum() >= 50, f"Only {status_s.sum()} events"

    save_bundle(fix_dir / "4a_survival_uncensored", {
        "Y": Y_s, "time": time_s, "status": status_s, "X": X_s
    })
    res_s = iceman.survival(Y_s, time_s, status_s, X=X_s, family="auto")
    save_df_and_diag(py_dir / "4a_survival_uncensored", None, arrays={
        "beta": res_s.beta, "se": res_s.se, "r_firth": res_s.r_firth, "lrt": res_s.lrt,
        "df": res_s.df, "p": res_s.p, "q_bh": res_s.q_bh, "d_obs": res_s.d_obs,
        "d_eff": res_s.d_eff, "status": res_s.status, "refined": res_s.refined.astype(np.int32),
    }, scalars={"family": str(res_s.family)})
    manifest.append("4a_survival_uncensored")

    beta0_s, beta1_s, ceil_s = -24.0, 1.35, 0.98
    p_det_s = ceil_s / (1.0 + np.exp(-(beta0_s + beta1_s * Y_s)))
    Y_s_mnar = np.where(rng.uniform(size=Y_s.shape) < p_det_s, Y_s, np.nan)
    save_bundle(fix_dir / "4b_survival_mnar", {
        "Y": Y_s_mnar, "time": time_s, "status": status_s, "X": X_s
    }, scalars={"beta0": beta0_s, "beta1": beta1_s, "ceiling": ceil_s})
    res_sm = iceman.survival(Y_s_mnar, time_s, status_s, X=X_s,
                             beta0=beta0_s, beta1=beta1_s, ceiling=ceil_s, family="auto")
    save_df_and_diag(py_dir / "4b_survival_mnar", None, arrays={
        "beta": res_sm.beta, "se": res_sm.se, "r_firth": res_sm.r_firth, "lrt": res_sm.lrt,
        "df": res_sm.df, "p": res_sm.p, "q_bh": res_sm.q_bh, "d_obs": res_sm.d_obs,
        "d_eff": res_sm.d_eff, "status": res_sm.status, "refined": res_sm.refined.astype(np.int32),
    }, scalars={"family": str(res_sm.family)})
    manifest.append("4b_survival_mnar")

    # ------------------------------------------------------------------
    # 5a & 5b. lmm (uncensored + fixed-threshold censored)
    # ------------------------------------------------------------------
    n_cl = 20
    n_rep = 4
    N_l = n_cl * n_rep
    cl_l = np.repeat(np.arange(n_cl, dtype=np.int32), n_rep)
    tr_l = np.repeat(np.array([0.0] * 10 + [1.0] * 10), n_rep)
    tm_l = np.tile(np.array([0.0, 1.0, 2.0, 3.0]), n_cl)
    X_l = np.column_stack([np.ones(N_l), tr_l, tm_l])
    u_l = rng.normal(0.0, 0.8, n_cl)[cl_l]
    y_l = 19.5 + 1.1 * tr_l - 0.35 * tm_l + u_l + rng.normal(0.0, 0.5, N_l)

    save_bundle(fix_dir / "5a_lmm_uncensored", {"y": y_l, "design": X_l, "cluster_id": cl_l}, scalars={"limit": 0.0})
    r_l = iceman.lmm(y_l, X_l, cl_l, limit=0.0)
    save_df_and_diag(py_dir / "5a_lmm_uncensored", r_l["contrasts"], arrays={"theta": r_l["theta"]}, scalars={"order": int(r_l["order"])})
    manifest.append("5a_lmm_uncensored")

    lim_l = 19.0
    y_lc = np.where(y_l < lim_l, np.nan, y_l)
    save_bundle(fix_dir / "5b_lmm_censored", {"y": y_lc, "design": X_l, "cluster_id": cl_l}, scalars={"limit": lim_l})
    r_lc = iceman.lmm(y_lc, X_l, cl_l, limit=lim_l)
    save_df_and_diag(py_dir / "5b_lmm_censored", r_lc["contrasts"], arrays={"theta": r_lc["theta"]}, scalars={"order": int(r_lc["order"])})
    manifest.append("5b_lmm_censored")

    # ------------------------------------------------------------------
    # 6a & 6b. glmm (single DPC censored + crossed Tobit limit censored)
    # ------------------------------------------------------------------
    G_g, n_cg, n_rg = 40, 12, 4
    N_g = n_cg * n_rg
    cl_g = np.repeat([f"CL_{i:02d}" for i in range(n_cg)], n_rg)
    ba_g = np.array([f"B_{(i + r) % 4}" for i in range(n_cg) for r in range(n_rg)])
    tr_g = np.repeat(np.array([0.0] * 6 + [1.0] * 6), n_rg)
    tm_g = np.tile(np.array([0.0, 1.0, 2.0, 3.0]), n_cg)
    X_g = np.column_stack([np.ones(N_g), tr_g, tm_g])
    c_g = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    cg_idx = np.repeat(np.arange(n_cg), n_rg)
    bg_idx = np.array([(i + r) % 4 for i in range(n_cg) for r in range(n_rg)])
    eff_g = np.zeros(G_g)
    eff_g[:10] = rng.choice([-1.0, 1.0], 10) * rng.uniform(0.8, 1.5, 10)
    Y_g = (rng.normal(21.0, 1.8, (G_g, 1))
           + eff_g[:, None] * tr_g[None, :]
           + rng.normal(0.0, 0.2, (G_g, 1)) * tm_g[None, :]
           + rng.normal(0.0, 0.6, (G_g, n_cg))[:, cg_idx]
           + rng.normal(0.0, 0.3, (G_g, 4))[:, bg_idx]
           + rng.normal(0.0, 0.4, (G_g, N_g)))
    p_det_g = 0.97 / (1.0 + np.exp(-1.3 * (Y_g - 18.2)))
    Y_g_dpc = np.where(rng.uniform(size=Y_g.shape) < p_det_g, Y_g, np.nan)
    pids_g = np.array([f"G_{i:03d}" for i in range(G_g)])

    save_bundle(fix_dir / "6a_glmm_single_dpc", {
        "Y": Y_g_dpc, "X": X_g, "c": c_g, "cluster_id": cl_g, "protein_ids": pids_g
    })
    df_g1, diag_g1 = iceman.glmm(Y_g_dpc, X_g, c_g, cl_g, topology="single", protein_ids=pids_g)
    save_df_and_diag(py_dir / "6a_glmm_single_dpc", df_g1, arrays={
        "prior_cov": diag_g1["prior_cov"], "dpc": diag_g1["dpc"], "iterations": diag_g1["iterations"]
    }, scalars={"masked": int(diag_g1["masked"]), "eligible": int(diag_g1["eligible"]), "bins": int(diag_g1["bins"])})
    manifest.append("6a_glmm_single_dpc")

    Y_g_tob = np.where(Y_g[:30] <= 18.8, np.nan, Y_g[:30])
    pids_g2 = pids_g[:30]
    save_bundle(fix_dir / "6b_glmm_crossed_limit", {
        "Y": Y_g_tob, "X": X_g, "c": c_g, "cluster_id": cl_g, "batch_id": ba_g, "protein_ids": pids_g2
    }, scalars={"limit": 18.8})
    df_g2, diag_g2 = iceman.glmm(Y_g_tob, X_g, c_g, cl_g, batch_id=ba_g, topology="crossed", limit=18.8, protein_ids=pids_g2)
    save_df_and_diag(py_dir / "6b_glmm_crossed_limit", df_g2, arrays={
        "prior_cov": diag_g2["prior_cov"], "iterations": diag_g2["iterations"]
    }, scalars={"masked": int(diag_g2["masked"]), "eligible": int(diag_g2["eligible"])})
    manifest.append("6b_glmm_crossed_limit")

    # ------------------------------------------------------------------
    # 7a. glmm_precursor (random intercept + slope q=2)
    # ------------------------------------------------------------------
    G_gp = 40
    ks_gp = rng.integers(2, 5, size=G_gp)
    M_gp = int(ks_gp.sum())
    pids_gp = np.repeat([f"GP_{i:03d}" for i in range(G_gp)], ks_gp)
    pidx_gp = np.repeat(np.arange(G_gp), ks_gp)
    Z_gp = np.column_stack([np.ones(N_g), (tm_g - 1.5) / 1.5])
    Y_gp = (Y_g[pidx_gp]
            + rng.normal(0.0, 0.8, (M_gp, 1))
            + rng.normal(0.0, 0.25, (M_gp, N_g)))
    p_det_gp = 0.96 / (1.0 + np.exp(-1.2 * (Y_gp - 18.5)))
    Y_gp = np.where(rng.uniform(size=Y_gp.shape) < p_det_gp, Y_gp, np.nan)
    save_bundle(fix_dir / "7a_glmm_precursor", {
        "Y": Y_gp, "protein_ids": pids_gp, "X": X_g, "c": c_g, "cluster_ids": cl_g, "Z": Z_gp
    })
    res_gp = iceman.glmm_precursor(Y_gp, pids_gp, X_g, c_g, cl_g, Z=Z_gp)
    save_df_and_diag(py_dir / "7a_glmm_precursor", res_gp.table, scalars={
        "masked": int(res_gp.diagnostics["masked"]),
        "reduction_flags": int(res_gp.diagnostics["reduction_flags"]),
        "excluded_cells": int(res_gp.diagnostics["excluded_cells"]),
    })
    manifest.append("7a_glmm_precursor")

    # ------------------------------------------------------------------
    # 8a & 8b. omnibus (summary multi-df L + precursor multi-df L)
    # ------------------------------------------------------------------
    N_o = 24
    arm_o = np.repeat([0, 1, 2], 8)
    cov_o = rng.normal(0.0, 1.0, N_o)
    X_o = np.column_stack([np.ones(N_o), (arm_o == 1).astype(float), (arm_o == 2).astype(float), cov_o])
    L_o = np.array([[0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0]], dtype=np.float64)
    G_os = 100
    b_o = np.zeros((G_os, 4))
    b_o[:, 0] = rng.normal(21.5, 2.0, G_os)
    b_o[:20, 1] = rng.normal(0.9, 0.4, 20)
    b_o[10:30, 2] = rng.normal(-0.9, 0.4, 20)
    b_o[:, 3] = rng.normal(0.0, 0.3, G_os)
    Y_os = b_o @ X_o.T + rng.normal(0.0, 0.4, (G_os, N_o))
    Y_os = np.where(rng.uniform(size=Y_os.shape) < (0.96 / (1.0 + np.exp(-1.3 * (Y_os - 18.0)))), Y_os, np.nan)

    save_bundle(fix_dir / "8a_omnibus_summary", {"Y": Y_os, "X": X_o, "L": L_o})
    res_os = iceman.omnibus(Y_os, X_o, contrast_matrix=L_o)
    save_df_and_diag(py_dir / "8a_omnibus_summary", res_os.to_frame(), scalars={
        "rank": int(res_os.rank),
        "s0_sq": float(res_os.diagnostics["s0_sq"]),
        "d0": float(res_os.diagnostics["d0"]),
        "curve_code": int(res_os.diagnostics["curve_code"]),
    })
    manifest.append("8a_omnibus_summary")

    G_op = 80
    ks_op = rng.integers(2, 5, size=G_op)
    M_op = int(ks_op.sum())
    pids_op = np.repeat([f"OP_{i:03d}" for i in range(G_op)], ks_op)
    pidx_op = np.repeat(np.arange(G_op), ks_op)
    Y_op = (b_o[:G_op] @ X_o.T)[pidx_op] + rng.normal(0, 0.9, (M_op, 1)) + rng.normal(0, 0.35, (M_op, N_o))
    Y_op = np.where(rng.uniform(size=Y_op.shape) < (0.96 / (1.0 + np.exp(-1.3 * (Y_op - 17.8)))), Y_op, np.nan)
    save_bundle(fix_dir / "8b_omnibus_precursor", {"Y": Y_op, "X": X_o, "L": L_o, "protein_ids": pids_op})
    res_op = iceman.omnibus(Y_op, X_o, contrast_matrix=L_o, protein_ids=pids_op)
    save_df_and_diag(py_dir / "8b_omnibus_precursor", res_op.to_frame(), arrays={
        "s0_sq": res_op.diagnostics["s0_sq"], "d0": res_op.diagnostics["d0"], "df_rep": res_op.diagnostics["df_rep"]
    }, scalars={"rank": int(res_op.rank)})
    manifest.append("8b_omnibus_precursor")

    # ------------------------------------------------------------------
    # 9a & 9b. ptm (joint=True and joint=False)
    # ------------------------------------------------------------------
    N_p = 16
    grp_p = np.array([0] * 8 + [1] * 8, dtype=np.float64)
    G_glob = 100
    Y_glob, pids_glob, _ = make_precursor_matrix(rng, G=G_glob, N=N_p, grp=grp_p, k_min=2, k_max=5, de_frac=0.25, miss_center=17.5)
    glob_names = [f"P{g:04d}" for g in range(G_glob)]
    G_site = 80
    ks_site = rng.integers(1, 4, size=G_site)
    M_site = int(ks_site.sum())
    site_names = [f"S{i:03d}" for i in range(G_site)]
    sids = np.repeat(site_names, ks_site)
    # Map first 75 sites to global proteins, last 5 to unmapped hosts
    site_host_unique = [glob_names[i % G_glob] if i < 75 else f"UNMAPPED_{i}" for i in range(G_site)]
    host_per_row = np.repeat(site_host_unique, ks_site)
    # Generate site intensities coupled to host + stoichiometry shifts on first 15 sites
    s_idx = np.repeat(np.arange(G_site), ks_site)
    stoich_eff = np.zeros(G_site)
    stoich_eff[:15] = rng.choice([-1.0, 1.0], 15) * rng.uniform(0.9, 1.8, 15)
    # Approximate host signal per site
    host_sig = np.zeros((G_site, N_p))
    for i in range(75):
        rows_h = pids_glob == site_host_unique[i]
        with np.errstate(all="ignore"):
            hm = np.nanmean(Y_glob[rows_h], axis=0)
        hm = np.where(np.isfinite(hm), hm, 21.0)
        host_sig[i] = hm - np.mean(hm)
    Y_site = (rng.normal(20.5, 2.0, (G_site, 1))[s_idx]
              + host_sig[s_idx]
              + stoich_eff[s_idx, None] * grp_p[None, :]
              + rng.normal(0.0, 0.6, (M_site, 1))
              + rng.normal(0.0, 0.25, (M_site, N_p)))
    Y_site = np.where(rng.uniform(size=Y_site.shape) < (0.96 / (1.0 + np.exp(-1.2 * (Y_site - 17.3)))), Y_site, np.nan)

    for tag, jflag in [("9a_ptm_joint_true", True), ("9b_ptm_joint_false", False)]:
        save_bundle(fix_dir / tag, {
            "Y_site": Y_site, "site_ids": sids, "grp": grp_p,
            "Y_global": Y_glob, "global_protein_ids": pids_glob,
            "host_protein_ids": host_per_row,
        }, scalars={"joint": jflag})
        df_ptm, diag_ptm = iceman.ptm(
            Y_site, sids, grp=grp_p, Y_global=Y_glob,
            global_protein_ids=pids_glob, host_protein_ids=host_per_row, joint=jflag
        )
        save_df_and_diag(py_dir / tag, df_ptm, scalars={
            "joint": bool(jflag),
            "lambda_sh": float(diag_ptm.get("lambda_sh", np.nan)) if isinstance(diag_ptm, dict) else np.nan,
            "n_hc2_raised": int(diag_ptm.get("n_hc2_raised", -1)) if isinstance(diag_ptm, dict) else -1,
        })
        manifest.append(tag)

    # ------------------------------------------------------------------
    # 10a. tmt (rollup_tmt_psms + IsoPure de with isolation_interference & plex_codes)
    # ------------------------------------------------------------------
    G_t = 80
    n_plex = 3
    ch_per_plex = 8
    N_t = n_plex * ch_per_plex
    plex_t = np.repeat([f"PLEX_{b}" for b in range(n_plex)], ch_per_plex)
    grp_t = np.tile([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], n_plex)
    # 3 features per protein, 2-4 PSMs per feature => ~720 PSMs
    psm_p_list, psm_f_list = [], []
    for g in range(G_t):
        for f in range(3):
            n_psm = int(rng.integers(2, 5))
            for _ in range(n_psm):
                psm_p_list.append(f"TP_{g:03d}")
                psm_f_list.append(f"TP_{g:03d}_F{f}")
    psm_pids = np.array(psm_p_list)
    psm_fids = np.array(psm_f_list)
    M_psm = len(psm_pids)
    io_psm = rng.uniform(0.0, 0.65, M_psm)
    # Make ~25% pure spectra (io == 0) so floor axis can operate
    io_psm[rng.uniform(size=M_psm) < 0.25] = 0.0
    rt_psm = rng.uniform(5.0, 120.0, M_psm)
    sn_psm = rng.uniform(20.0, 400.0, M_psm)
    # Linear reporter intensities with coisolation compression toward background
    prot_num = np.array([int(s.split("_")[1]) for s in psm_pids])
    de_t = np.zeros(G_t)
    de_t[:16] = rng.choice([-1.0, 1.0], 16) * rng.uniform(0.8, 1.5, 16)
    base_lin = 2.0 ** rng.normal(12.0, 1.5, M_psm)
    true_log = de_t[prot_num, None] * grp_t[None, :] + rng.normal(0.0, 0.15, (M_psm, N_t))
    sig_lin = base_lin[:, None] * (2.0 ** true_log)
    bg_lin = base_lin[:, None] * (1.0 + 0.15 * rng.normal(0, 1, (1, N_t)))
    bg_lin = np.maximum(bg_lin, 1.0)
    rep_lin = (1.0 - io_psm[:, None]) * sig_lin + io_psm[:, None] * bg_lin
    # Mask one whole plex for ~12% of PSMs
    for i in range(M_psm):
        if rng.uniform() < 0.12:
            b = int(rng.integers(0, n_plex))
            rep_lin[i, b * ch_per_plex:(b + 1) * ch_per_plex] = np.nan

    save_bundle(fix_dir / "10a_tmt_isopure", {
        "reporters": rep_lin, "protein_ids": psm_pids, "feature_ids": psm_fids,
        "isolation_interference": io_psm, "plex_codes": plex_t, "rt": rt_psm,
        "sn": sn_psm, "grp": grp_t
    })
    y_roll, pids_roll, prof_roll = iceman.rollup_tmt_psms(
        rep_lin, psm_pids, psm_fids, io_psm, plex_codes=plex_t, rt=rt_psm, sn=sn_psm
    )
    df_tmt, diag_tmt = iceman.de(
        y_roll, pids_roll, grp=grp_t, isolation_interference=prof_roll, plex_codes=plex_t
    )
    save_df_and_diag(py_dir / "10a_tmt_isopure", df_tmt, arrays={
        "roll_Y": y_roll, "roll_protein_ids": pids_roll,
        "roll_iota": prof_roll["iota"], "roll_background": prof_roll["background"],
        "roll_omega": prof_roll["omega"], "roll_scale": prof_roll["scale"],
        "roll_mode": prof_roll["mode"],
        "roll_floor": np.asarray(prof_roll["estimated_floor"], dtype=float),
    }, scalars={
        "roll_rho": float(prof_roll["rho"]),
        "roll_kappa": float(prof_roll["estimated_kappa"]),
        "de_kappa_hat": float(diag_tmt.get("kappa_hat", np.nan)),
        "de_iso_rho": float(diag_tmt.get("iso_rho", np.nan)),
    })
    manifest.append("10a_tmt_isopure")

    # ------------------------------------------------------------------
    # 11a. bridge_tmt
    # ------------------------------------------------------------------
    G_bt, B_bt, W_bt = 100, 6, 8
    N_bt = B_bt * W_bt
    plex_bt = np.repeat([f"BP_{b}" for b in range(B_bt)], W_bt)
    is_bridge = np.tile([1, 0, 0, 0, 0, 0, 0, 0], B_bt).astype(np.int32)
    arm_bt = np.tile([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], B_bt)
    X_bt = np.column_stack([np.ones(N_bt), arm_bt])
    c_bt = np.array([0.0, 1.0], dtype=np.float64)
    base_bt = rng.normal(21.0, 2.0, (G_bt, 1))
    plex_shift = rng.normal(0.0, 0.8, (G_bt, B_bt))
    eff_bt = np.zeros(G_bt)
    eff_bt[:20] = rng.choice([-1.0, 1.0], 20) * rng.uniform(0.7, 1.5, 20)
    Y_bt = base_bt + np.repeat(plex_shift, W_bt, axis=1) + eff_bt[:, None] * (arm_bt * (1 - is_bridge))[None, :] + rng.normal(0.0, 0.35, (G_bt, N_bt))
    # MS1 plex-level dropout + reporter-level dropout
    for g in range(G_bt):
        for b in range(B_bt):
            mu_gb = float(base_bt[g, 0] + plex_shift[g, b])
            if rng.uniform() > (0.95 / (1.0 + np.exp(-1.2 * (mu_gb - 18.2)))):
                Y_bt[g, b * W_bt:(b + 1) * W_bt] = np.nan
            else:
                for j in range(W_bt):
                    idx = b * W_bt + j
                    if rng.uniform() > (0.97 / (1.0 + np.exp(-1.5 * (Y_bt[g, idx] - 17.5)))):
                        Y_bt[g, idx] = np.nan

    save_bundle(fix_dir / "11a_bridge_tmt", {
        "Y": Y_bt, "X": X_bt, "c": c_bt, "plex_codes": plex_bt, "is_bridge": is_bridge
    })
    df_bt, diag_bt = iceman.bridge_tmt(Y_bt, X_bt, c_bt, plex_bt, is_bridge)
    save_df_and_diag(py_dir / "11a_bridge_tmt", df_bt, arrays={
        "dpc": diag_bt["dpc"],
        "ms1_missing": diag_bt["ms1_missing"],
        "reporter_missing": diag_bt["reporter_missing"],
    }, scalars={"n_clinical": int(diag_bt["n_clinical"])})
    manifest.append("11a_bridge_tmt")

    (root_dir / "b1_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Battery 1 Python complete: {len(manifest)} cases ran cleanly.")





def _load_bundle(folder: pathlib.Path):
    meta = json.loads((folder / "meta.json").read_text())
    arrs = {}
    for k, info in meta["arrays"].items():
        if info is None:
            arrs[k] = None
            continue
        p = folder / info["file"]
        shp = tuple(info["shape"])
        if info["dtype"] == "str":
            arrs[k] = np.array(json.loads(p.read_text()), dtype=object).reshape(shp)
        elif info["dtype"] == "f64":
            arrs[k] = np.fromfile(p, dtype="<f8").reshape(shp)
        elif info["dtype"] in ("i32", "bool"):
            arrs[k] = np.fromfile(p, dtype="<i4").reshape(shp)
    return arrs, meta["scalars"]


def _compare_arrays(a, b, tol=TOL_PARITY):
    if a.dtype == object or b.dtype == object:
        sa = np.asarray(a, dtype=str)
        sb = np.asarray(b, dtype=str)
        if sa.shape != sb.shape:
            return {"ok": False, "reason": f"shape {sa.shape} vs {sb.shape}"}
        mism = int(np.sum(sa != sb))
        return {"ok": mism == 0, "type": "str", "n_mismatch": mism}
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if aa.shape != bb.shape:
        return {"ok": False, "type": "num", "reason": f"shape {aa.shape} vs {bb.shape}", "max_abs_diff": float("inf")}
    fa = aa.ravel()
    fb = bb.ravel()
    if fa.size == 0:
        return {"ok": True, "type": "num", "max_abs_diff": 0.0, "n": 0, "nan_mismatch": 0, "inf_mismatch": 0}
    na = np.isnan(fa)
    nb = np.isnan(fb)
    nan_mism = int(np.sum(na != nb))
    infa = np.isinf(fa)
    infb = np.isinf(fb)
    inf_mism = int(np.sum((infa != infb) | (infa & infb & (np.sign(fa) != np.sign(fb)))))
    both_fin = np.isfinite(fa) & np.isfinite(fb)
    if both_fin.any():
        diff = np.abs(fa[both_fin] - fb[both_fin])
        max_abs = float(diff.max())
        max_rel = float((diff / np.maximum(np.abs(fa[both_fin]), 1e-30)).max())
    else:
        max_abs = 0.0
        max_rel = 0.0
    ok = (nan_mism == 0) and (inf_mism == 0) and (max_abs <= tol)
    return {
        "ok": ok, "type": "num", "n": int(fa.size),
        "max_abs_diff": max_abs, "max_rel_diff": max_rel,
        "nan_mismatch": nan_mism, "inf_mismatch": inf_mism,
    }


def _compare_battery1(root_dir: pathlib.Path) -> tuple[bool, dict]:
    manifest = json.loads((root_dir / "b1_manifest.json").read_text())
    if len(manifest) != 26:
        raise RuntimeError(f"Expected 26 primary parity cases in manifest, got {len(manifest)}")
    py_dir = root_dir / "b1_py_out"
    r_dir = root_dir / "b1_r_out"
    report = {}
    all_pass = True
    for tag in manifest:
        py_arr, py_sc = _load_bundle(py_dir / tag)
        r_arr, r_sc = _load_bundle(r_dir / tag)
        shared_keys = sorted(set(py_arr.keys()) & set(r_arr.keys()))
        py_only_noncol = sorted(k for k in (set(py_arr.keys()) - set(r_arr.keys())) if not k.startswith("col__"))
        r_only_noncol = sorted(k for k in (set(r_arr.keys()) - set(py_arr.keys())) if not k.startswith("col__"))
        case_max_abs = 0.0
        case_flags = []
        if not shared_keys:
            case_flags.append("NO_SHARED_FIELDS: empty field intersection")
        if py_only_noncol:
            case_flags.append(f"PY_ONLY_ARRAYS: {py_only_noncol}")
        if r_only_noncol:
            case_flags.append(f"R_ONLY_ARRAYS: {r_only_noncol}")
        for k in shared_keys:
            res = _compare_arrays(py_arr[k], r_arr[k])
            if res.get("type") == "num":
                case_max_abs = max(case_max_abs, res["max_abs_diff"])
            if not res["ok"]:
                case_flags.append(f"{k}: {res}")
        py_sc = py_sc if isinstance(py_sc, dict) else {}
        r_sc = r_sc if isinstance(r_sc, dict) else {}
        for k in sorted(set(py_sc.keys()) | set(r_sc.keys())):
            vp, vr = py_sc.get(k), r_sc.get(k)
            if isinstance(vp, (int, float)) and not isinstance(vp, bool) and isinstance(vr, (int, float)) and not isinstance(vr, bool):
                if (vp is None or math.isnan(vp)) and (vr is None or math.isnan(vr)):
                    ok = True
                elif vp is None or vr is None or math.isnan(vp) or math.isnan(vr):
                    ok = False
                elif math.isinf(vp) or math.isinf(vr):
                    ok = math.isinf(vp) and math.isinf(vr) and (math.copysign(1.0, vp) == math.copysign(1.0, vr))
                else:
                    diff = abs(float(vp) - float(vr))
                    ok = diff <= TOL_PARITY
                    case_max_abs = max(case_max_abs, diff)
            else:
                if (isinstance(vp, float) and math.isnan(vp)) and vr is None:
                    ok = True
                elif (isinstance(vr, float) and math.isnan(vr)) and vp is None:
                    ok = True
                else:
                    ok = (vp == vr)
            if not ok:
                case_flags.append(f"scalar.{k}: py={vp!r} vs r={vr!r}")
        status = "PASS" if not case_flags else "FAIL"
        if status != "PASS":
            all_pass = False
        report[tag] = {"status": status, "max_abs_diff": case_max_abs, "n_shared_fields": len(shared_keys), "flags": case_flags}
        print(f"  [{status:4s}] {tag:28s} | max_abs_diff={case_max_abs:.3e} | shared={len(shared_keys):2d}", flush=True)
        for fl in case_flags[:4]:
            print(f"         FLAG: {fl}", flush=True)
    return all_pass, report


def _run_battery1b_supp(root_dir: pathlib.Path, rscript: str, r_libs: str | None) -> tuple[bool, dict]:
    sup_dir = root_dir / "b1_supp"
    sup_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(424242)

    N, G = 16, 120
    ks = np.full(G, 5)
    M = int(ks.sum())
    pids = np.repeat([f"P{g:04d}" for g in range(G)], ks)
    pidx = np.repeat(np.arange(G), ks)
    grp = np.array([0] * 8 + [1] * 8, dtype=float)
    load = np.array([-3.0, -2.2, -1.5, -0.8, 0.5, 1.2, 2.0, 2.8,
                     -2.8, -2.0, -1.2, -0.4, 0.7, 1.5, 2.2, 3.0], dtype=float)
    base = rng.normal(22.0, 2.2, G)
    eff = np.zeros(G)
    eff[:20] = rng.choice([-1.0, 1.0], 20) * 1.2
    rt = rng.uniform(10.0, 90.0, M)
    im = rng.uniform(0.7, 1.4, M)
    ch = rng.choice([2.0, 3.0], M)
    ion_a = rng.normal(0.0, 1.5, M)
    Y_ls = (base[pidx, None] + eff[pidx, None] * grp[None, :] + ion_a[:, None] + load[None, :]
            - 0.25 * (ion_a[:, None] / 2.0) * load[None, :] + 0.4 * ((rt - 50.0) / 40.0)[:, None] * load[None, :]
            + rng.normal(0, 0.15, (M, N)))
    p_det = 0.98 / (1.0 + np.exp(-1.5 * (Y_ls - 17.0)))
    Y_ls = np.where(rng.uniform(size=Y_ls.shape) < p_det, Y_ls, np.nan)

    df_ls_auto, diag_ls_auto = iceman.de(Y_ls, pids, grp=grp, load_shock_guard="auto", rt=rt, im=im, charge=ch)
    df_ls_on, diag_ls_on = iceman.de(Y_ls, pids, grp=grp, load_shock_guard="on", rt=rt, im=im, charge=ch)
    if not bool(diag_ls_auto.get("load_shock_active", False)):
        raise RuntimeError(f"Expected load_shock_guard='auto' to activate in Python: {diag_ls_auto}")
    if not bool(diag_ls_on.get("load_shock_active", False)):
        raise RuntimeError(f"Expected load_shock_guard='on' to activate in Python: {diag_ls_on}")

    N2, G2 = 24, 300
    ks2 = rng.integers(3, 5, G2)
    M2 = int(ks2.sum())
    pids2 = np.repeat([f"O{g:04d}" for g in range(G2)], ks2)
    pidx2 = np.repeat(np.arange(G2), ks2)
    arm_om = np.repeat([0, 1, 2, 3], 6)
    c1 = (arm_om == 1).astype(float)
    c2 = (arm_om == 2).astype(float)
    c3 = (arm_om == 3).astype(float)
    X_om = np.column_stack([np.ones(N2), c1, c2, c3])
    con_om = np.array([0.0, 1.0, 0.0, 0.0])
    b0 = rng.normal(22, 2.0, G2)
    b1 = np.zeros(G2)
    b1[:40] = rng.choice([-1.0, 1.0], 40) * 1.0
    b2 = rng.normal(0, 1.8, G2)
    b3 = rng.normal(0, 1.5, G2)
    eta2 = b0[:, None] + b1[:, None] * c1[None, :] + b2[:, None] * c2[None, :] + b3[:, None] * c3[None, :] + rng.normal(0, 0.2, (G2, N2))
    Y_om = eta2[pidx2] + rng.normal(0, 0.8, (M2, 1)) + rng.normal(0, 0.15, (M2, N2))
    Y_om = np.where(rng.uniform(size=Y_om.shape) < 0.96 / (1.0 + np.exp(-1.3 * (Y_om - 17.2))), Y_om, np.nan)
    df_om, diag_om = iceman.de(Y_om, pids2, design_matrix=X_om, contrast=con_om, ortho_multi="auto")
    if not (int(diag_om.get("r_aux", 0)) > 0 and bool(diag_om.get("ortho_multi", False))):
        raise RuntimeError(f"Expected ortho_multi='auto' to activate with r_aux > 0 in Python: {diag_om}")

    G3, N3 = 60, 120
    X3 = np.column_stack([np.ones(N3), rng.normal(0, 1, N3)])
    Y3 = rng.normal(20, 1.2, (G3, N3))
    u = rng.uniform(1e-4, 1.0, N3)
    t3 = (-np.log(u)) ** (1.0 / 2.5) * np.exp(1.5 + 0.3 * X3[:, 1])
    tc3 = rng.exponential(8.0, N3) + 0.2
    time3 = np.minimum(t3, tc3)
    stat3 = (t3 <= tc3).astype(float)
    res_wb = iceman.survival(Y3, time3, stat3, X=X3, family="weibull")
    if str(res_wb.family) != "weibull":
        raise RuntimeError(f"Expected Weibull survival family in Python, got {res_wb.family!r}")

    def wbin(name, arr):
        np.ascontiguousarray(arr, dtype="<f8").tofile(sup_dir / f"{name}.bin")

    wbin("Y_ls", Y_ls); wbin("grp_ls", grp); wbin("rt_ls", rt); wbin("im_ls", im); wbin("ch_ls", ch)
    (sup_dir / "pids_ls.json").write_text(json.dumps(pids.tolist()))
    wbin("Y_om", Y_om); wbin("X_om", X_om); wbin("con_om", con_om)
    (sup_dir / "pids_om.json").write_text(json.dumps(pids2.tolist()))
    wbin("Y_wb", Y3); wbin("t_wb", time3); wbin("st_wb", stat3); wbin("X_wb", X3)

    r_code = f"""
suppressPackageStartupMessages(library(iceman))
d <- "{sup_dir.as_posix()}"
rbin <- function(nm, nr, nc=NULL) {{
  con <- file(file.path(d, paste0(nm, ".bin")), "rb")
  v <- readBin(con, "double", n = if (is.null(nc)) nr else nr*nc, size=8L, endian="little")
  close(con)
  if (is.null(nc)) v else matrix(v, nr, nc, byrow=TRUE)
}}
wbin <- function(nm, x) {{
  stopifnot(is.null(dim(x)))
  con <- file(file.path(d, paste0("r_", nm, ".bin")), "wb")
  writeBin(as.double(x), con, size=8L, endian="little")
  close(con)
}}
pids_ls <- unlist(jsonlite::fromJSON(file.path(d, "pids_ls.json")))
Y_ls <- rbin("Y_ls", {M}, {N}); grp_ls <- rbin("grp_ls", {N})
rt_ls <- rbin("rt_ls", {M}); im_ls <- rbin("im_ls", {M}); ch_ls <- rbin("ch_ls", {M})
a1 <- iceman_de(Y_ls, pids_ls, grp=grp_ls, load_shock_guard="auto", rt=rt_ls, im=im_ls, charge=ch_ls)
a2 <- iceman_de(Y_ls, pids_ls, grp=grp_ls, load_shock_guard="on", rt=rt_ls, im=im_ls, charge=ch_ls)
stopifnot(isTRUE(attr(a1, "diag")$load_shock_active), isTRUE(attr(a2, "diag")$load_shock_active))
for (col in c("delta","se","df_use","p_bh","q_bh","q_dcov")) {{
  wbin(paste0("ls_auto_", col), a1[[col]])
  wbin(paste0("ls_on_", col), a2[[col]])
}}
pids_om <- unlist(jsonlite::fromJSON(file.path(d, "pids_om.json")))
Y_om <- rbin("Y_om", {M2}, {N2}); X_om <- rbin("X_om", {N2}, 4L); con_om <- rbin("con_om", 4L)
a3 <- iceman_de(Y_om, pids_om, design_matrix=X_om, contrast=con_om, ortho_multi="auto")
stopifnot(isTRUE(attr(a3, "diag")$ortho_multi), is.numeric(attr(a3, "diag")$r_aux) && attr(a3, "diag")$r_aux > 0)
for (col in c("delta","se","df_use","p_bh","q_bh","q_dcov")) wbin(paste0("om_", col), a3[[col]])
Y_wb <- rbin("Y_wb", {G3}, {N3}); t_wb <- rbin("t_wb", {N3}); st_wb <- rbin("st_wb", {N3}); X_wb <- rbin("X_wb", {N3}, 2L)
a4 <- iceman_survival(Y_wb, t_wb, st_wb, X=X_wb, family="weibull")
stopifnot(identical(a4$family, "weibull"))
for (nm in c("beta","se","r_firth","lrt","df","p","q_bh")) wbin(paste0("wb_", nm), a4[[nm]])
"""
    env = os.environ.copy()
    env.pop("ICEMAN_ICE_LIB", None); env.pop("ICEMAN_XIC_LIB", None)
    env["OMP_NUM_THREADS"] = "1"; env["OPENBLAS_NUM_THREADS"] = "1"; env["MKL_NUM_THREADS"] = "1"
    if r_libs:
        env["R_LIBS"] = r_libs
    subprocess.run([rscript, "--vanilla", "-e", r_code], env=env, capture_output=True, text=True, check=True)

    out = {}
    all_ok = True
    for tag, df, prefix, cols in [
        ("1c_ls_auto_active", df_ls_auto, "ls_auto", ["delta", "se", "df_use", "p_bh", "q_bh", "q_dcov"]),
        ("1c_ls_on_active", df_ls_on, "ls_on", ["delta", "se", "df_use", "p_bh", "q_bh", "q_dcov"]),
        ("1f_ortho_multi_active", df_om, "om", ["delta", "se", "df_use", "p_bh", "q_bh", "q_dcov"]),
    ]:
        mx = 0.0
        case_ok = True
        for col in cols:
            a = df[col].to_numpy(float)
            b = np.fromfile(sup_dir / f"r_{prefix}_{col}.bin", dtype="<f8")
            res = _compare_arrays(a, b, tol=TOL_PARITY)
            if not res["ok"]:
                case_ok = False
                mx = float("inf")
            else:
                mx = max(mx, res["max_abs_diff"])
        st = "PASS" if (case_ok and mx <= TOL_PARITY) else "FAIL"
        if st != "PASS":
            all_ok = False
        out[tag] = {"status": st, "max_abs_diff": mx}
        print(f"  [{st:4s}] {tag:28s} | max_abs_diff={mx:.3e}", flush=True)

    mx_wb = 0.0
    wb_ok = True
    for nm in ["beta", "se", "r_firth", "lrt", "df", "p", "q_bh"]:
        a = np.asarray(getattr(res_wb, nm), dtype=np.float64)
        b = np.fromfile(sup_dir / f"r_wb_{nm}.bin", dtype="<f8")
        res = _compare_arrays(a, b, tol=TOL_PARITY)
        if not res["ok"]:
            wb_ok = False
            mx_wb = float("inf")
        else:
            mx_wb = max(mx_wb, res["max_abs_diff"])
    st_wb = "PASS" if (wb_ok and mx_wb <= TOL_PARITY) else "FAIL"
    if st_wb != "PASS":
        all_ok = False
    out["4c_survival_weibull"] = {"status": st_wb, "max_abs_diff": mx_wb}
    print(f"  [{st_wb:4s}] {'4c_survival_weibull':28s} | max_abs_diff={mx_wb:.3e}", flush=True)
    return all_ok, out


WORKER_CODE = r"""
import json, os, pathlib, sys, time
sys.modules["scipy"] = None
import numpy as np
import iceman

threads = int(sys.argv[1])
out_dir = pathlib.Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)
if threads > 1:
    import ctypes as _ct
    from iceman._engine_v8 import LIB as _ICE_LIB
    _omp_fn = getattr(_ICE_LIB, "omp_get_max_threads", None)
    if _omp_fn is None:
        raise RuntimeError(
            f"Requested OMP_NUM_THREADS={threads}, but loaded ICEMAN native library does not expose OpenMP (serial build)"
        )
    _omp_fn.restype = _ct.c_int
    _mx = int(_omp_fn())
    if _mx < 2:
        raise RuntimeError(f"Requested OMP_NUM_THREADS={threads} but ICEMAN OpenMP runtime max_threads={_mx} (serial execution)")

def save_res(name, arrays, scalars=None):
    d = out_dir / name
    d.mkdir(parents=True, exist_ok=True)
    meta = {"arrays": {}, "scalars": scalars or {}}
    for k, v in arrays.items():
        if v is None:
            continue
        a = np.ascontiguousarray(v)
        if a.dtype.kind in ("f", "i", "u", "b"):
            a = a.astype("<f8")
            p = d / f"{k}.bin"
            a.tofile(p)
            meta["arrays"][k] = {"file": p.name, "shape": list(a.shape)}
    (d / "meta.json").write_text(json.dumps(meta))

def run_all():
    rng = np.random.default_rng(777777)
    timings = {}

    # 1. de (2,200 proteins, ~7,700 precursors, N=20, sparse/censored)
    t0 = time.monotonic()
    G, N = 2200, 20
    ks = rng.integers(2, 6, size=G)
    M = int(ks.sum())
    pids = np.repeat([f"P{g:05d}" for g in range(G)], ks)
    grp = np.array([0]*10 + [1]*10, dtype=float)
    pidx = np.repeat(np.arange(G), ks)
    base = rng.normal(22.0, 2.3, G)
    eff = np.zeros(G); eff[:300] = rng.choice([-1., 1.], 300) * rng.uniform(0.6, 1.6, 300)
    eta = base[:, None] + eff[:, None]*grp[None, :] + rng.normal(0, 0.25, (G, N))
    Y = eta[pidx] + rng.normal(0, 0.9, (M, 1)) + rng.normal(0, 0.18, (M, N))
    Y = np.where(rng.uniform(size=Y.shape) < 0.96/(1+np.exp(-1.3*(Y-17.8))), Y, np.nan)
    df, diag = iceman.de(Y, pids, grp=grp, csva="off")
    timings["01_de_2200G"] = round(time.monotonic() - t0, 3)
    save_res("01_de_2200G", {c: df[c].to_numpy(float) for c in ["delta","se","df_use","p_bh","q_bh","q_dcov","status"] if c in df.columns})

    # 2. csva (2,200 proteins, N=36, 2 latent factors, censored)
    t0 = time.monotonic()
    G, N = 2200, 36
    grp_c = np.array([0]*18 + [1]*18, dtype=float)
    X_c = np.column_stack([np.ones(N), grp_c])
    c_c = np.array([0., 1.])
    Z_c = rng.normal(0, 1.1, (N, 2)); Z_c[:, 0] += 0.2*(grp_c - 0.5)
    L_c = rng.normal(0, 0.9, (G, 2))
    eff_c = np.zeros(G); eff_c[:250] = rng.choice([-1., 1.], 250) * rng.uniform(0.6, 1.5, 250)
    Y_c = rng.normal(22, 2.0, (G, 1)) + eff_c[:, None]*grp_c[None, :] + L_c @ Z_c.T + rng.normal(0, 0.3, (G, N))
    Y_c = np.where(rng.uniform(size=Y_c.shape) < 0.96/(1+np.exp(-1.2*(Y_c-18.0))), Y_c, np.nan)
    df_c, diag_c = iceman.csva(Y_c, X_c, c_c, mode="auto")
    timings["02_csva_2200G"] = round(time.monotonic() - t0, 3)
    save_res("02_csva_2200G", {
        **{c: df_c[c].to_numpy(float) for c in ["delta","se","df","t_stat","p_bh","q_bh","status"]},
        "factors": diag_c["factors"], "dpc": diag_c["dpc"], "alpha": diag_c["alpha"],
    }, {"k_hat": int(diag_c["k_hat"]), "omega_alpha": float(diag_c["omega_alpha"]), "joint_r2": float(diag_c["joint_r2"])})

    # 3. fit_unified (2,000 proteins, 20 patients x 4 visits = 80, 4 plates, censored, k_max=2)
    t0 = time.monotonic()
    G_u, n_pat, n_vis = 2000, 20, 4
    N_u = n_pat * n_vis
    pat = np.repeat([f"PT{i:02d}" for i in range(n_pat)], n_vis)
    pl = np.array([f"PL{(i*n_vis+v)%4}" for i in range(n_pat) for v in range(n_vis)])
    tr_u = np.repeat(np.array([0.]*10 + [1.]*10), n_vis)
    tm_u = np.tile([0., 1., 2., 3.], n_pat)
    X_u = np.column_stack([np.ones(N_u), tr_u, iceman.ns_basis(tm_u, df=2)])
    L_u = np.array([[0., 1., 0., 0.], [0., 0., 1., 0.]])
    pat_i = np.repeat(np.arange(n_pat), n_vis)
    pl_i = np.array([(i*n_vis+v)%4 for i in range(n_pat) for v in range(n_vis)])
    z_u = rng.normal(0, 1.1, (N_u, 2)); z_u[:, 0] += 0.2*(tr_u - 0.5)
    Y_u = (rng.normal(3.0, 0.9, (G_u, 1))
           + rng.normal(0, 0.5, (G_u, n_pat))[:, pat_i]
           + rng.normal(0, 0.3, (G_u, 4))[:, pl_i]
           + rng.normal(0, 0.7, (G_u, 2)) @ z_u.T
           + rng.normal(0, 0.45, (G_u, N_u)))
    Y_u[:200] += 0.8 * tr_u[None, :]
    Y_u = np.where((Y_u + rng.normal(0, 0.35, Y_u.shape)) >= 1.2, Y_u, np.nan)
    res_u = iceman.fit_unified(Y_u, X_u, pat, pl, contrast=L_u, k_max=2, limit=1.2, noise=0.35)
    timings["03_unified_2000G"] = round(time.monotonic() - t0, 3)
    save_res("03_unified_2000G", {
        "beta": res_u.beta, "se": res_u.se, "stat": res_u.stat, "p": res_u.p, "q_bh": res_u.q_bh,
        "sigma2_re": res_u.sigma2_re, "status": res_u.status, "alpha_c": res_u.alpha_c,
        "omega": res_u.omega, "df_test": res_u.df_test, "joint_r2": res_u.joint_r2,
    }, {"k_used": int(res_u.k_used), "df": int(res_u.df)})

    # 4. survival (2,000 proteins, N=120, MNAR censored)
    t0 = time.monotonic()
    G_s, N_s = 2000, 120
    age_s = rng.normal(0, 1, N_s)
    X_s = np.column_stack([np.ones(N_s), age_s])
    Y_s = rng.normal(20.0, 1.5, (G_s, N_s))
    lp = 2.0 - 0.3*age_s + 0.4*(Y_s[0]-20.0)
    te = np.exp(lp + rng.normal(0, 0.7, N_s))
    tc = np.exp(rng.normal(2.3, 0.7, N_s))
    t_s = np.minimum(te, tc); st_s = (te <= tc).astype(float)
    b0, b1, ceil = -24.0, 1.35, 0.98
    Y_sm = np.where(rng.uniform(size=Y_s.shape) < ceil/(1+np.exp(-(b0+b1*Y_s))), Y_s, np.nan)
    res_s = iceman.survival(Y_sm, t_s, st_s, X=X_s, beta0=b0, beta1=b1, ceiling=ceil, family="auto")
    timings["04_survival_2000G"] = round(time.monotonic() - t0, 3)
    save_res("04_survival_2000G", {
        "beta": res_s.beta, "se": res_s.se, "r_firth": res_s.r_firth, "lrt": res_s.lrt,
        "df": res_s.df, "p": res_s.p, "q_bh": res_s.q_bh, "d_obs": res_s.d_obs,
        "d_eff": res_s.d_eff, "status": res_s.status, "refined": res_s.refined,
    }, {"family": res_s.family})

    # 5. lmm (single protein, censored)
    t0 = time.monotonic()
    n_cl, n_rep = 30, 4
    N_l = n_cl * n_rep
    cl_l = np.repeat(np.arange(n_cl), n_rep)
    tr_l = np.repeat([0.]*15 + [1.]*15, n_rep)
    tm_l = np.tile([0., 1., 2., 3.], n_cl)
    X_l = np.column_stack([np.ones(N_l), tr_l, tm_l])
    y_l = 19.5 + 1.0*tr_l - 0.3*tm_l + rng.normal(0, 0.7, n_cl)[cl_l] + rng.normal(0, 0.5, N_l)
    y_l = np.where(y_l < 19.0, np.nan, y_l)
    res_l = iceman.lmm(y_l, X_l, cl_l, limit=19.0)
    timings["05_lmm"] = round(time.monotonic() - t0, 3)
    save_res("05_lmm", {
        "theta": res_l["theta"], "contrasts": res_l["contrasts"].to_numpy(float)
    }, {"order": int(res_l["order"])})

    # 6. glmm (2,000 proteins, N=40, 10 clusters x 4 visits, censored)
    t0 = time.monotonic()
    G_g, n_cg, n_rg = 2000, 10, 4
    N_g = n_cg * n_rg
    cl_g = np.repeat([f"C{i:02d}" for i in range(n_cg)], n_rg)
    tr_g = np.repeat([0.]*5 + [1.]*5, n_rg)
    X_g = np.column_stack([np.ones(N_g), tr_g])
    c_g = np.array([0., 1.])
    ci_g = np.repeat(np.arange(n_cg), n_rg)
    Y_g = rng.normal(21.0, 1.5, (G_g, 1)) + rng.normal(0, 0.6, (G_g, n_cg))[:, ci_g] + rng.normal(0, 0.4, (G_g, N_g))
    Y_g[:200] += 0.9 * tr_g[None, :]
    Y_g = np.where(rng.uniform(size=Y_g.shape) < 0.96/(1+np.exp(-1.3*(Y_g-18.3))), Y_g, np.nan)
    df_g, diag_g = iceman.glmm(Y_g, X_g, c_g, cl_g, topology="single")
    timings["06_glmm_2000G"] = round(time.monotonic() - t0, 3)
    save_res("06_glmm_2000G", {
        **{c: df_g[c].to_numpy(float) for c in ["delta","se","df","t_stat","p_bh","q_bh","status","var_residual","var_cluster_1"]},
        "prior_cov": diag_g["prior_cov"], "dpc": diag_g["dpc"],
    }, {"masked": int(diag_g["masked"])})

    # 7. glmm_precursor (300 proteins, ~900 precursors, N=40)
    t0 = time.monotonic()
    G_gp = 300
    ks_gp = rng.integers(2, 5, G_gp)
    pidx_gp = np.repeat(np.arange(G_gp), ks_gp)
    pids_gp = np.repeat([f"GP{i:04d}" for i in range(G_gp)], ks_gp)
    Y_gp = Y_g[:G_gp][pidx_gp] + rng.normal(0, 0.6, (len(pidx_gp), 1)) + rng.normal(0, 0.25, (len(pidx_gp), N_g))
    res_gp = iceman.glmm_precursor(Y_gp, pids_gp, X_g, c_g, cl_g)
    timings["07_glmm_precursor_300G"] = round(time.monotonic() - t0, 3)
    save_res("07_glmm_precursor_300G", {
        c: res_gp.table[c].to_numpy(float) for c in ["beta","se","df","stat","p_value","q_value","sigma2_e","sigma2_u","status"]
    })

    # 8. omnibus (2,200 proteins summary + 500 proteins precursor, multi-df L)
    t0 = time.monotonic()
    G_o, N_o = 2200, 24
    arm_o = np.repeat([0, 1, 2], 8)
    X_o = np.column_stack([np.ones(N_o), (arm_o==1).astype(float), (arm_o==2).astype(float), rng.normal(0,1,N_o)])
    L_o = np.array([[0.,1.,0.,0.], [0.,0.,1.,0.]])
    Y_o = rng.normal(21.5, 2.0, (G_o, 1)) + rng.normal(0, 0.4, (G_o, N_o))
    Y_o[:200] += 0.9 * (arm_o == 1)[None, :]
    Y_o = np.where(rng.uniform(size=Y_o.shape) < 0.96/(1+np.exp(-1.3*(Y_o-18.0))), Y_o, np.nan)
    res_o = iceman.omnibus(Y_o, X_o, contrast_matrix=L_o)
    timings["08a_omnibus_summary_2200G"] = round(time.monotonic() - t0, 3)
    save_res("08a_omnibus_summary_2200G", {
        "F_stat": res_o.F_stat, "df2": res_o.df2, "p_value": res_o.p_value,
        "q_bh": res_o.q_bh, "q_dcov": res_o.q_dcov, "valid": res_o.valid,
    })

    t0 = time.monotonic()
    G_op = 500
    ks_op = rng.integers(2, 5, G_op)
    pidx_op = np.repeat(np.arange(G_op), ks_op)
    pids_op = np.repeat([f"OP{i:04d}" for i in range(G_op)], ks_op)
    Y_op = Y_o[:G_op][pidx_op] + rng.normal(0, 0.7, (len(pidx_op), 1)) + rng.normal(0, 0.25, (len(pidx_op), N_o))
    res_op = iceman.omnibus(Y_op, X_o, contrast_matrix=L_o, protein_ids=pids_op)
    timings["08b_omnibus_prec_500G"] = round(time.monotonic() - t0, 3)
    save_res("08b_omnibus_prec_500G", {
        "F_stat": res_op.F_stat, "df2": res_op.df2, "p_value": res_op.p_value,
        "q_bh": res_op.q_bh, "q_dcov": res_op.q_dcov, "valid": res_op.valid,
    })

    # 9. ptm (joint=True, 500 sites, 600 global proteins, N=16)
    t0 = time.monotonic()
    N_p = 16
    grp_p = np.array([0]*8 + [1]*8, dtype=float)
    G_g2 = 600
    ks_g2 = rng.integers(2, 5, G_g2)
    pids_g2 = np.repeat([f"H{i:04d}" for i in range(G_g2)], ks_g2)
    Y_g2 = rng.normal(21.5, 2.0, (len(pids_g2), N_p)) + rng.normal(0, 0.25, (len(pids_g2), N_p))
    Y_g2 = np.where(rng.uniform(size=Y_g2.shape) < 0.96/(1+np.exp(-1.2*(Y_g2-17.8))), Y_g2, np.nan)
    G_s2 = 500
    ks_s2 = rng.integers(1, 4, G_s2)
    sids_2 = np.repeat([f"S{i:04d}" for i in range(G_s2)], ks_s2)
    hp_2 = np.repeat([f"H{i:04d}" for i in range(G_s2)], ks_s2)
    Y_s2 = rng.normal(20.5, 2.0, (len(sids_2), N_p)) + rng.normal(0, 0.3, (len(sids_2), N_p))
    Y_s2 = np.where(rng.uniform(size=Y_s2.shape) < 0.96/(1+np.exp(-1.2*(Y_s2-17.3))), Y_s2, np.nan)
    df_p, diag_p = iceman.ptm(Y_s2, sids_2, grp=grp_p, Y_global=Y_g2, global_protein_ids=pids_g2, host_protein_ids=hp_2, joint=True)
    timings["09_ptm_joint_500G"] = round(time.monotonic() - t0, 3)
    save_res("09_ptm_joint_500G", {
        c: df_p[c].to_numpy(float) for c in ["delta","se","lrt","df_use","t","p_bh","q_bh","q_dcov","status"]
    })

    # 10. tmt (rollup + IsoPure de, 400 proteins, ~2,400 PSMs, 3 plexes x 8 = 24)
    t0 = time.monotonic()
    G_t, N_t = 400, 24
    plex_t = np.repeat(["P0","P1","P2"], 8)
    grp_t = np.tile([0.,0.,0.,0.,1.,1.,1.,1.], 3)
    pids_t = np.repeat([f"TP{g:04d}" for g in range(G_t)], 6)
    fids_t = np.array([f"TP{g:04d}_F{i//2}" for g in range(G_t) for i in range(6)])
    rep_t = 2.0 ** rng.normal(12.0, 1.2, (len(pids_t), N_t))
    io_t = rng.uniform(0, 0.6, len(pids_t)); io_t[rng.uniform(size=len(io_t)) < 0.25] = 0.0
    rt_t = rng.uniform(5, 100, len(pids_t)); sn_t = rng.uniform(20, 300, len(pids_t))
    y_rt, p_rt, prof_rt = iceman.rollup_tmt_psms(rep_t, pids_t, fids_t, io_t, plex_codes=plex_t, rt=rt_t, sn=sn_t)
    df_t, diag_t = iceman.de(y_rt, p_rt, grp=grp_t, isolation_interference=prof_rt, plex_codes=plex_t)
    timings["10_tmt_400G"] = round(time.monotonic() - t0, 3)
    save_res("10_tmt_400G", {
        "roll_Y": y_rt, "roll_iota": prof_rt["iota"], "roll_omega": prof_rt["omega"],
        **{c: df_t[c].to_numpy(float) for c in ["delta","se","df_use","p_bh","q_bh","q_dcov","status"] if c in df_t.columns}
    })

    # 11. bridge_tmt (2,000 proteins, 8 plexes x 8 = 64 channels)
    t0 = time.monotonic()
    G_bt, B_bt, W_bt = 2000, 8, 8
    N_bt = B_bt * W_bt
    plex_bt = np.repeat([f"BP{b}" for b in range(B_bt)], W_bt)
    br_bt = np.tile([1,0,0,0,0,0,0,0], B_bt)
    arm_bt = np.tile([0.,0.,0.,0.,1.,1.,1.,1.], B_bt)
    X_bt = np.column_stack([np.ones(N_bt), arm_bt])
    c_bt = np.array([0., 1.])
    Y_bt = rng.normal(21.0, 1.8, (G_bt, 1)) + rng.normal(0, 0.4, (G_bt, N_bt))
    Y_bt[:200] += 0.9 * (arm_bt * (1 - br_bt))[None, :]
    Y_bt = np.where(rng.uniform(size=Y_bt.shape) < 0.94/(1+np.exp(-1.2*(Y_bt-18.0))), Y_bt, np.nan)
    df_bt, diag_bt = iceman.bridge_tmt(Y_bt, X_bt, c_bt, plex_bt, br_bt)
    timings["11_bridge_tmt_2000G"] = round(time.monotonic() - t0, 3)
    save_res("11_bridge_tmt_2000G", {
        **{c: df_bt[c].to_numpy(float) for c in ["delta","se","df","t_stat","p_bh","q_bh","q_dcov","status"]},
        "dpc": diag_bt["dpc"],
    })

    (out_dir / "timings.json").write_text(json.dumps(timings, indent=2))
    print(f"OMP_NUM_THREADS={threads} finished: {timings}", flush=True)

run_all()
"""


def load_run(run_dir: pathlib.Path):
    out = {}
    for sub in sorted(run_dir.iterdir()):
        if not sub.is_dir():
            continue
        meta = json.loads((sub / "meta.json").read_text())
        arrs = {}
        for k, info in meta["arrays"].items():
            arrs[k] = np.fromfile(sub / info["file"], dtype="<f8").reshape(tuple(info["shape"]))
        out[sub.name] = (arrs, meta["scalars"])
    timings = json.loads((run_dir / "timings.json").read_text())
    return out, timings


def compare_pair(a_arrs, a_sc, b_arrs, b_sc):
    max_abs = 0.0
    nan_mism = 0
    inf_mism = 0
    shape_mism = 0
    key_mism = sorted(set(a_arrs.keys()) ^ set(b_arrs.keys()))
    empty_arrays = (len(a_arrs) == 0 or len(b_arrs) == 0)
    bit_diffs = 0
    worst_field = ""
    fields = {}
    for k in sorted(set(a_arrs.keys()) & set(b_arrs.keys())):
        aa = np.asarray(a_arrs[k], dtype=np.float64)
        bb = np.asarray(b_arrs[k], dtype=np.float64)
        if aa.shape != bb.shape:
            shape_mism += 1
            fields[k] = {"shape_mismatch": [list(aa.shape), list(bb.shape)]}
            max_abs = float("inf")
            worst_field = k
            continue
        fa = np.ascontiguousarray(aa.ravel(), dtype=np.float64)
        fb = np.ascontiguousarray(bb.ravel(), dtype=np.float64)
        na, nb = np.isnan(fa), np.isnan(fb)
        nm = int(np.sum(na != nb))
        ia, ib = np.isinf(fa), np.isinf(fb)
        im = int(np.sum((ia != ib) | (ia & ib & (np.sign(fa) != np.sign(fb)))))
        nan_mism += nm
        inf_mism += im
        both = np.isfinite(fa) & np.isfinite(fb)
        if both.any():
            d = np.abs(fa[both] - fb[both])
            mx = float(d.max())
            bd = int(np.sum(fa[both].view(np.uint64) != fb[both].view(np.uint64)))
        else:
            mx = 0.0
            bd = 0
        bit_diffs += bd
        fields[k] = {"max_abs_diff": mx, "bit_diffs": bd, "nan_mismatch": nm, "inf_mismatch": im}
        if mx > max_abs:
            max_abs = mx
            worst_field = k
    sc_mism = {}
    for k in sorted(set(a_sc.keys()) | set(b_sc.keys())):
        va, vb = a_sc.get(k), b_sc.get(k)
        both_float = isinstance(va, float) and isinstance(vb, float)
        signed_zero_diff = both_float and va == 0.0 and vb == 0.0 and math.copysign(1.0, va) != math.copysign(1.0, vb)
        if k not in a_sc or k not in b_sc or va != vb or signed_zero_diff:
            sc_mism[k] = {"a": va, "b": vb}
            if signed_zero_diff:
                bit_diffs += 1
            if both_float:
                d = abs(va - vb)
                if d > max_abs:
                    max_abs = d
                    worst_field = f"scalar.{k}"
    return {
        "max_abs_diff": max_abs,
        "worst_field": worst_field,
        "bit_diffs": bit_diffs,
        "nan_mismatch": nan_mism,
        "inf_mismatch": inf_mism,
        "shape_mismatch": shape_mism,
        "key_mismatch": key_mism,
        "empty_arrays": empty_arrays,
        "scalar_mismatches": sc_mism,
        "fields": fields,
    }





def _r_ready(rscript: str | None, r_libs: str | None) -> bool:
    if not rscript:
        return False
    env = os.environ.copy()
    if r_libs:
        env["R_LIBS"] = r_libs
    try:
        p = subprocess.run(
            [rscript, "--vanilla", "-e", "quit(status = if (requireNamespace('iceman', quietly=TRUE) && requireNamespace('jsonlite', quietly=TRUE)) 0 else 1)"],
            env=env, capture_output=True, text=True, timeout=15,
        )
        return p.returncode == 0
    except Exception:
        return False


def _run_omp_r(root_dir: pathlib.Path, rscript: str, r_libs: str | None, thread_list: list[int]) -> tuple[bool, dict]:
    r_worker = THIS_DIR / "_omp_r_worker.R"
    r_omp_dir = root_dir / "b3_r_omp"
    for th in thread_list:
        env = os.environ.copy()
        env.pop("ICEMAN_ICE_LIB", None); env.pop("ICEMAN_XIC_LIB", None)
        env.pop("OMP_THREAD_LIMIT", None)
        env["OMP_NUM_THREADS"] = str(th)
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        if r_libs:
            env["R_LIBS"] = r_libs
        subprocess.run([rscript, "--vanilla", str(r_worker), str(r_omp_dir / f"t{th}")], env=env, check=True)

    # Compare t1 vs each higher thread count in R
    high_threads = [t for t in thread_list if t != 1]
    cmp_r = f"""
r1 <- readRDS("{(r_omp_dir / 't1' / 'res.rds').as_posix()}")
highs <- c({','.join(str(t) for t in high_threads)})
out <- list()
chk_vec <- function(va, vb) {{
  stopifnot(identical(dim(va), dim(vb)), identical(length(va), length(vb)), length(va) > 0L)
  stopifnot(identical(is.na(va), is.na(vb)), identical(is.infinite(va), is.infinite(vb)))
  inf_idx <- is.infinite(va)
  if (any(inf_idx)) stopifnot(identical(sign(va[inf_idx]), sign(vb[inf_idx])))
  ok <- is.finite(va) & is.finite(vb)
  mx <- if (any(ok)) max(abs(va[ok] - vb[ok])) else 0.0
  exact_bits <- if (any(ok)) identical(writeBin(as.double(va[ok]), raw()), writeBin(as.double(vb[ok]), raw())) else TRUE
  list(mx = mx, exact_bits = exact_bits)
}}
for (eng in c("de", "csva", "surv")) {{
  mx_all <- 0.0
  bits_all <- TRUE
  for (th in highs) {{
    rt <- readRDS(file.path("{r_omp_dir.as_posix()}", paste0("t", th), "res.rds"))
    a <- r1[[eng]]; b <- rt[[eng]]
    stopifnot(identical(names(a), names(b)), length(names(a)) > 0L)
    n_num <- 0L
    for (nm in names(a)) if (is.numeric(a[[nm]])) {{
      n_num <- n_num + 1L
      r_chk <- chk_vec(a[[nm]], b[[nm]])
      mx_all <- max(mx_all, r_chk$mx)
      if (!r_chk$exact_bits) bits_all <- FALSE
    }}
    stopifnot(n_num > 0L)
  }}
  out[[eng]] <- list(mx = mx_all, exact_bits = bits_all)
}}
cat(jsonlite::toJSON(out, auto_unbox=TRUE), "\n")
"""
    env = os.environ.copy()
    if r_libs:
        env["R_LIBS"] = r_libs
    p = subprocess.run([rscript, "--vanilla", "-e", cmp_r], env=env, capture_output=True, text=True, check=True)
    res = json.loads(p.stdout.strip().splitlines()[-1])
    ok = True
    out = {}
    for eng, info in res.items():
        mx = float(info["mx"])
        exact_bits = bool(info["exact_bits"])
        st = "EXACT_BIT" if (mx == 0.0 and exact_bits) else ("FP_ULP" if mx <= TOL_OMP else "FAIL")
        if st == "FAIL":
            ok = False
        out[f"r_{eng}_2000G"] = {"status": st, "max_abs_diff": mx, "exact_bits": exact_bits}
        print(f"  [{st:9s}] {f'r_{eng}_2000G':28s} | max_abs_diff={mx:.3e}", flush=True)
    return ok, out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run ICEMAN 30-case Python-vs-R parity and 15-case OpenMP determinism audit.")
    ap.add_argument("--python", default=sys.executable, help="Python executable (default: current interpreter).")
    ap.add_argument("--rscript", default=shutil.which("Rscript"), help="Path to Rscript binary.")
    ap.add_argument("--r-libs", default=os.environ.get("R_LIBS"), help="Optional R_LIBS path.")
    ap.add_argument("--skip-r", action="store_true", help="Skip Native R parity and R OpenMP checks.")
    ap.add_argument("--require-native-r", action="store_true", help="Fail if Native R iceman + jsonlite are unavailable.")
    ap.add_argument("--threads", default=None, help="Comma-separated OpenMP thread counts (default: 1,4,16 capped by CPU count).")
    ap.add_argument("--work-dir", type=pathlib.Path, default=None, help="Optional directory for intermediate binary fixtures.")
    ap.add_argument("--out-json", type=pathlib.Path, default=None, help="Optional JSON report path.")
    args = ap.parse_args(argv)

    run_r = (not args.skip_r) and _r_ready(args.rscript, args.r_libs)
    if args.require_native_r and not run_r:
        print("ERROR: --require-native-r set, but Rscript with iceman + jsonlite is unavailable.", file=sys.stderr)
        return 2

    if args.threads:
        raw_threads = [int(x.strip()) for x in args.threads.split(",") if x.strip()]
        if any(t < 1 for t in raw_threads):
            print(f"ERROR: All --threads counts must be positive integers >= 1, got {raw_threads}.", file=sys.stderr)
            return 2
        thread_list = sorted(set(raw_threads))
    else:
        ncpu = os.cpu_count() or 4
        thread_list = [1, 4, 16] if ncpu >= 16 else ([1, 4] if ncpu >= 4 else [1, 2])
    if 1 not in thread_list:
        thread_list = [1] + thread_list
    if len(thread_list) < 2 or max(thread_list) < 2:
        print("ERROR: OpenMP determinism check requires at least 2 distinct positive thread counts including >= 2 (e.g. --threads 1,4).", file=sys.stderr)
        return 2

    t0 = time.monotonic()
    ctx = tempfile.TemporaryDirectory(prefix="iceman_parity_omp_") if args.work_dir is None else None
    root_dir = pathlib.Path(ctx.name) if ctx is not None else args.work_dir
    root_dir.mkdir(parents=True, exist_ok=True)

    try:
        parity_pass = True
        parity_report = {}
        if run_r:
            print("=== PART 1: 30-CASE PYTHON vs NATIVE R IEEE-754 PARITY ===", flush=True)
            _run_battery1_py(root_dir)
            env_r = os.environ.copy()
            env_r.pop("ICEMAN_ICE_LIB", None); env_r.pop("ICEMAN_XIC_LIB", None)
            env_r["OMP_NUM_THREADS"] = "1"; env_r["OPENBLAS_NUM_THREADS"] = "1"; env_r["MKL_NUM_THREADS"] = "1"
            if args.r_libs:
                env_r["R_LIBS"] = args.r_libs
            subprocess.run([args.rscript, "--vanilla", str(THIS_DIR / "_parity_r_worker.R"), str(root_dir)], env=env_r, check=True)
            ok1, rep1 = _compare_battery1(root_dir)
            ok1b, rep1b = _run_battery1b_supp(root_dir, args.rscript, args.r_libs)
            parity_pass = ok1 and ok1b
            parity_report = {**rep1, **rep1b}
        else:
            print("=== PART 1: SKIPPED (Native R iceman + jsonlite not available or --skip-r) ===", flush=True)

        print(f"\n=== PART 2: OPENMP THREAD DETERMINISM (threads={thread_list}) ===", flush=True)
        b3_dir = root_dir / "b3_omp"
        b3_dir.mkdir(parents=True, exist_ok=True)
        worker_path = b3_dir / "_omp_worker.py"
        worker_path.write_text(WORKER_CODE)
        for th in thread_list:
            env = os.environ.copy()
            env.pop("ICEMAN_ICE_LIB", None); env.pop("ICEMAN_XIC_LIB", None)
            env.pop("OMP_THREAD_LIMIT", None)
            env["OMP_NUM_THREADS"] = str(th)
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            print(f"  Running Python OpenMP sweep (OMP_NUM_THREADS={th})...", flush=True)
            proc = subprocess.run([args.python, str(worker_path), str(th), str(b3_dir / f"t{th}")],
                                  env=env, cwd=tempfile.gettempdir(), capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                print(proc.stdout, file=sys.stderr)
                print(proc.stderr, file=sys.stderr)
                return 1

        runs = {th: load_run(b3_dir / f"t{th}") for th in thread_list}
        r1, t1 = runs[1]
        omp_pass = True
        omp_report = {}
        for th in thread_list:
            if th == 1:
                continue
            rt, _ = runs[th]
            if set(rt.keys()) != set(r1.keys()):
                print(f"ERROR: OpenMP case set mismatch for t={th}: {sorted(rt.keys())} vs {sorted(r1.keys())}", file=sys.stderr)
                omp_pass = False
        for name in sorted(r1.keys()):
            diffs = {}
            mx_all = 0.0
            bit_all = 0
            nan_all = 0
            inf_all = 0
            shape_all = 0
            key_bad = False
            empty_bad = False
            sc_bad = False
            for th in thread_list:
                if th == 1:
                    continue
                rt, _ = runs[th]
                if name not in rt:
                    key_bad = True
                    continue
                cmp = compare_pair(*r1[name], *rt[name])
                diffs[f"1_vs_{th}"] = cmp
                mx_all = max(mx_all, cmp["max_abs_diff"])
                bit_all += cmp["bit_diffs"]
                nan_all += cmp["nan_mismatch"]
                inf_all += cmp["inf_mismatch"]
                shape_all += cmp["shape_mismatch"]
                if cmp["key_mismatch"]:
                    key_bad = True
                if cmp["empty_arrays"]:
                    empty_bad = True
                if cmp["scalar_mismatches"]:
                    sc_bad = True
            clean_meta = (nan_all == 0 and inf_all == 0 and shape_all == 0 and not key_bad and not empty_bad and not sc_bad)
            st = "EXACT_BIT" if (mx_all == 0.0 and bit_all == 0 and clean_meta) else ("FP_ULP" if (mx_all <= TOL_OMP and clean_meta) else "FAIL")
            if st == "FAIL":
                omp_pass = False
            omp_report[name] = {
                "status": st, "max_abs_diff": mx_all, "bit_diffs": bit_all,
                "nan_mismatch": nan_all, "inf_mismatch": inf_all, "shape_mismatch": shape_all,
                "diffs": diffs,
            }
            print(f"  [{st:9s}] {name:28s} | max_abs_diff={mx_all:.3e} | 1T={t1[name]}s", flush=True)

        if run_r:
            ok_r_omp, rep_r_omp = _run_omp_r(root_dir, args.rscript, args.r_libs, thread_list)
            omp_pass = omp_pass and ok_r_omp
            omp_report.update(rep_r_omp)

        expected_parity = 30 if run_r else 0
        expected_omp = 15 if run_r else 12
        counts_ok = (len(parity_report) == expected_parity) and (len(omp_report) == expected_omp)
        if not counts_ok:
            print(f"ERROR: Unexpected case counts: parity={len(parity_report)} (expected {expected_parity}), omp={len(omp_report)} (expected {expected_omp})", file=sys.stderr)
        overall = parity_pass and omp_pass and counts_ok
        elapsed = time.monotonic() - t0
        payload = {
            "passed": overall,
            "native_r_tested": run_r,
            "threads_tested": thread_list,
            "elapsed_s": round(elapsed, 2),
            "parity_cases": len(parity_report),
            "parity_passed": parity_pass,
            "omp_cases": len(omp_report),
            "omp_passed": omp_pass,
            "parity": parity_report,
            "omp": omp_report,
        }
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(payload, indent=2))
            print(f"Wrote {args.out_json}")
        print(f"\nOVERALL ({len(parity_report)} parity + {len(omp_report)} OpenMP in {elapsed:.1f}s): {'PASS' if overall else 'FAIL'}")
        return 0 if overall else 1
    finally:
        if ctx is not None:
            ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
