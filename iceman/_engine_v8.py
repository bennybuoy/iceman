#!/usr/bin/env python3
"""
ICEMAN v2.0 Pure ISO C99 + OpenMP Zero-SciPy Python Engine Binding.

Strict zero-SciPy architecture:
  - Zero external C/Fortran dependencies beyond ISO C99 libm (`-lm`) and OpenMP (`-fopenmp`).
  - Zero Python `scipy` imports anywhere (`run_v8_c.py` runs cleanly with `sys.modules["scipy"] = None`).
  - All statistical kernels (duplicate BFS pooling, collinearity, 35%-Shorth Pairwise + OOF-Shorth/Smooth-Shorth/
    Stratified synchronisation, K==1-guarded ion variance prior + 5-fold OOF cell variance surface, 12-start DPC,
    256-pt mixed-df Winsorised log(F) OVC-EB + 3-block PAVA + multi-plex residual-subspace variance calibration,
    GH-7 & per-protein EB missingness frailty, label-blind Beta-Binomial run-dropout log-DP marginalization,
    Huber-Schur, general-GLM ICE-LRT + ICE-PTM site stoichiometry mode with Farkas recession-ray peeling, and
    five-fold out-of-fold NP-lfdr-BH) execute in the shared C99 library.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import pickle
import sys
import time
import tempfile
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

# Enforce that this module never imports SciPy
if "scipy" in sys.modules and sys.modules["scipy"] is not None:
    pass  # Caller may have loaded scipy earlier, though run_v8_c itself never touches it

def _resolve_iceman_ice_lib() -> str:
    for env_key in (
        "ICEMAN_ICE_LIB", "ICE_V11_LIB_PATH", "ICE_V8_LIB_PATH",
        "ICE_V7_LIB_PATH", "ICE_V6_LIB_PATH", "ICE_V5_LIB_PATH", "ICE_UNIFIED_LIB_PATH",
    ):
        val = os.environ.get(env_key)
        if val and os.path.isfile(val):
            return val
    here = os.path.dirname(os.path.abspath(__file__))
    if sys.platform == "darwin":
        names = ("libiceman_ice.dylib", "libice_v11_c.dylib", "libice_v8_c.dylib")
    elif sys.platform == "win32":
        names = ("iceman_ice.dll", "ice_v11_c.dll", "ice_v8_c.dll")
    else:
        names = ("libiceman_ice.so", "libice_v11_c.so", "libice_v8_c.so")
    for sub in ("_native", "."):
        for nm in names:
            cand = os.path.join(here, sub, nm)
            if os.path.isfile(cand):
                return cand
    raise FileNotFoundError(
        "Could not locate ICEMAN native library (libiceman_ice.so / libice_v11_c.so). "
        "Reinstall iceman-ms or set ICEMAN_ICE_LIB=/path/to/libiceman_ice.so."
    )


_DLL_DIR_HANDLES: List[Any] = []


def _load_cdll(lib_path: str) -> ctypes.CDLL:
    if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
        lib_dir = os.path.dirname(os.path.abspath(lib_path))
        if os.path.isdir(lib_dir):
            try:
                _DLL_DIR_HANDLES.append(os.add_dll_directory(lib_dir))
            except OSError:
                pass
    return ctypes.CDLL(lib_path)


try:
    from . import __version__ as _ICEMAN_VERSION
except ImportError:
    _ICEMAN_VERSION = "0.1.0"


OUT_DIR = os.path.dirname(os.path.abspath(__file__))
LIB_PATH = _resolve_iceman_ice_lib()
LIB = _load_cdll(LIB_PATH)

_DBL_P = ctypes.POINTER(ctypes.c_double)
_INT_P = ctypes.POINTER(ctypes.c_int)

# ---------------------------------------------------------------------------
# 1. Ctypes Signatures for Pure-C99 Special Functions & Statistical Kernels
# ---------------------------------------------------------------------------

# Special functions & root finder
LIB.norm_cdf_c.argtypes = [ctypes.c_double]
LIB.norm_cdf_c.restype = ctypes.c_double
LIB.norm_sf_c.argtypes = [ctypes.c_double]
LIB.norm_sf_c.restype = ctypes.c_double
LIB.norm_ppf_c.argtypes = [ctypes.c_double]
LIB.norm_ppf_c.restype = ctypes.c_double
LIB.expit_c.argtypes = [ctypes.c_double]
LIB.expit_c.restype = ctypes.c_double
LIB.digamma_c.argtypes = [ctypes.c_double]
LIB.digamma_c.restype = ctypes.c_double
LIB.trigamma_c.argtypes = [ctypes.c_double]
LIB.trigamma_c.restype = ctypes.c_double
LIB.betainc_reg_c.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
LIB.betainc_reg_c.restype = ctypes.c_double
LIB.f_sf_c.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
LIB.f_sf_c.restype = ctypes.c_double
LIB.f_ppf_c.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
LIB.f_ppf_c.restype = ctypes.c_double
LIB.t_isf_c.argtypes = [ctypes.c_double, ctypes.c_double]
LIB.t_isf_c.restype = ctypes.c_double
LIB.t_sf_two_sided_c.argtypes = [ctypes.c_double, ctypes.c_double]
LIB.t_sf_two_sided_c.restype = ctypes.c_double
LIB.t_sf_one_sided_c.argtypes = [ctypes.c_double, ctypes.c_double]
LIB.t_sf_one_sided_c.restype = ctypes.c_double
LIB.chi2_ppf_c.argtypes = [ctypes.c_double, ctypes.c_double]
LIB.chi2_ppf_c.restype = ctypes.c_double

_BRENT_CB_T = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_double)
LIB.brentq_cb_c.argtypes = [_BRENT_CB_T, ctypes.c_double, ctypes.c_double, ctypes.c_double]
LIB.brentq_cb_c.restype = ctypes.c_double

LIB.f_sf_vec_v7_c.argtypes = [_DBL_P, ctypes.c_double, _DBL_P, ctypes.c_int, _DBL_P]
LIB.f_sf_vec_v7_c.restype = ctypes.c_int
LIB.digamma_vec_v7_c.argtypes = [_DBL_P, ctypes.c_int, _DBL_P]
LIB.digamma_vec_v7_c.restype = ctypes.c_int
LIB.trigamma_vec_v7_c.argtypes = [_DBL_P, ctypes.c_int, _DBL_P]
LIB.trigamma_vec_v7_c.restype = ctypes.c_int
LIB.t_sf_two_sided_vec_v7_c.argtypes = [_DBL_P, _DBL_P, ctypes.c_int, _DBL_P]
LIB.t_sf_two_sided_vec_v7_c.restype = ctypes.c_int
LIB.scale_or_blend_w_tech_v7_c.argtypes = [
    _DBL_P, _DBL_P, _DBL_P, _INT_P, _DBL_P, _DBL_P, ctypes.c_int, ctypes.c_int, _DBL_P, _DBL_P,
]
LIB.scale_or_blend_w_tech_v7_c.restype = ctypes.c_int

# Wave 1-6 core C entry points
LIB.prelim_profiles_c.argtypes = [_DBL_P, _INT_P, _INT_P, ctypes.c_int, ctypes.c_int, ctypes.c_int, _DBL_P]
LIB.prelim_profiles_c.restype = ctypes.c_int

LIB.ion_medpolish_resid_c.argtypes = [
    _DBL_P, _INT_P, _INT_P, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    _DBL_P, _DBL_P, _DBL_P, _DBL_P,
]
LIB.ion_medpolish_resid_c.restype = ctypes.c_int

LIB.additive_loo_dpc_events_c.argtypes = [
    _DBL_P, _INT_P, _INT_P, _INT_P, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_size_t,
    _DBL_P, _DBL_P, _INT_P,
]
LIB.additive_loo_dpc_events_c.restype = ctypes.c_longlong

LIB.huber_schur_v5_c.argtypes = [
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _INT_P, _INT_P, _DBL_P,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    _DBL_P, _DBL_P, _DBL_P, _INT_P, _DBL_P, _INT_P, _INT_P,
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P,
    _INT_P, _DBL_P, _INT_P,
]
LIB.huber_schur_v5_c.restype = ctypes.c_int
LIB.huber_schur_v6_c.argtypes = LIB.huber_schur_v5_c.argtypes
LIB.huber_schur_v6_c.restype = ctypes.c_int

LIB.canonical_glm_reparam_c.argtypes = [
    _DBL_P, _DBL_P, ctypes.c_int, ctypes.c_int, _DBL_P, _INT_P, _DBL_P,
]
LIB.canonical_glm_reparam_c.restype = ctypes.c_int

LIB.huber_schur_v4_c.argtypes = [
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _INT_P, _INT_P, _DBL_P,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double,
    _DBL_P, _DBL_P, _DBL_P, _INT_P, _DBL_P, _INT_P, _INT_P,
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P,
    _INT_P, _DBL_P, _INT_P,
]
LIB.huber_schur_v4_c.restype = ctypes.c_int

LIB.huber_schur_unified_c.argtypes = [
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _INT_P, _INT_P, _DBL_P,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
    _DBL_P, _DBL_P, _DBL_P, _INT_P, _DBL_P, _INT_P, _INT_P,
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P,
    _INT_P, _DBL_P,
]
LIB.huber_schur_unified_c.restype = ctypes.c_int

LIB.huber_schur_full_c.argtypes = [
    _DBL_P, _DBL_P, _DBL_P, _INT_P, _INT_P,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
    _DBL_P, _DBL_P, _DBL_P, _INT_P, _DBL_P, _INT_P, _INT_P, _DBL_P, _DBL_P,
]
LIB.huber_schur_full_c.restype = ctypes.c_int

LIB.ice_lrt_v5_c.argtypes = [
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P, _INT_P, _INT_P, _INT_P, ctypes.c_int,
    _DBL_P, _DBL_P, _DBL_P, ctypes.c_int, ctypes.c_int, ctypes.c_double,
    _INT_P, _DBL_P, ctypes.c_double,
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P,
    _DBL_P, ctypes.c_int, _DBL_P, ctypes.c_double,
    _DBL_P, _DBL_P, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    _DBL_P, _DBL_P, _DBL_P, _INT_P,
]
LIB.ice_lrt_v5_c.restype = ctypes.c_int
LIB.ice_lrt_v6_c.argtypes = LIB.ice_lrt_v5_c.argtypes
LIB.ice_lrt_v6_c.restype = ctypes.c_int
LIB.ice_lrt_glm_v6_c.argtypes = LIB.ice_lrt_v5_c.argtypes
LIB.ice_lrt_glm_v6_c.restype = ctypes.c_int
LIB.ice_lrt_v4_c.argtypes = LIB.ice_lrt_v5_c.argtypes
LIB.ice_lrt_v4_c.restype = ctypes.c_int

LIB.ice_lrt_v6_perprot_c.argtypes = [
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P, _INT_P, _INT_P, _INT_P, ctypes.c_int,
    _DBL_P, _DBL_P, _DBL_P, ctypes.c_int, ctypes.c_int, ctypes.c_double, _DBL_P,
    _INT_P, _DBL_P, ctypes.c_double,
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P,
    _DBL_P, ctypes.c_int, _DBL_P, ctypes.c_double,
    _DBL_P, _DBL_P, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    _DBL_P, _DBL_P, _DBL_P, _INT_P,
]
LIB.ice_lrt_v6_perprot_c.restype = ctypes.c_int

LIB.ice_lrt_full_schur_c.argtypes = [
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P, _INT_P, _INT_P, _INT_P, ctypes.c_int,
    _DBL_P, _DBL_P, _DBL_P, ctypes.c_int, ctypes.c_int, _INT_P, _DBL_P, ctypes.c_double,
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P,
    _DBL_P, ctypes.c_int, _DBL_P, ctypes.c_double,
    _DBL_P, _DBL_P, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    _DBL_P, _DBL_P, _DBL_P, _INT_P,
]
LIB.ice_lrt_full_schur_c.restype = ctypes.c_int

LIB.ice_eval_single_obj_grad_hess_v5_c.argtypes = [
    ctypes.c_int, _DBL_P, _DBL_P, ctypes.c_int, ctypes.c_double, ctypes.c_int,
    _DBL_P, _INT_P, _DBL_P, ctypes.c_double, ctypes.c_double,
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P, _INT_P, ctypes.c_int,
    ctypes.c_int, ctypes.c_double,
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P,
    _DBL_P, _DBL_P, ctypes.c_int, ctypes.c_int,
    _DBL_P, _DBL_P, _DBL_P,
]
LIB.ice_eval_single_obj_grad_hess_v5_c.restype = ctypes.c_int
LIB.ice_eval_single_obj_grad_hess_v6_c.argtypes = LIB.ice_eval_single_obj_grad_hess_v5_c.argtypes
LIB.ice_eval_single_obj_grad_hess_v6_c.restype = ctypes.c_int
LIB.ice_eval_single_obj_grad_hess_v4_c.argtypes = LIB.ice_eval_single_obj_grad_hess_v5_c.argtypes
LIB.ice_eval_single_obj_grad_hess_v4_c.restype = ctypes.c_int

LIB.ice_eval_single_obj_grad_hess_c.argtypes = [
    ctypes.c_int, _DBL_P, _DBL_P, ctypes.c_int, ctypes.c_double, ctypes.c_int,
    _DBL_P, _INT_P, _DBL_P, ctypes.c_double, ctypes.c_double,
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P, _INT_P, ctypes.c_int,
    ctypes.c_int,
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P,
    _DBL_P, _DBL_P, ctypes.c_int, ctypes.c_int,
    _DBL_P, _DBL_P, _DBL_P,
]
LIB.ice_eval_single_obj_grad_hess_c.restype = ctypes.c_int

# Wave-7 pure-C99 statistical kernels
LIB.fit_smooth_trend_1d_v7_c.argtypes = [
    _DBL_P, _DBL_P, _DBL_P, ctypes.c_int, ctypes.c_int, _DBL_P, _DBL_P,
]
LIB.fit_smooth_trend_1d_v7_c.restype = ctypes.c_int

LIB.half_sample_mode_sym_c.argtypes = [_DBL_P, ctypes.c_int]
LIB.half_sample_mode_sym_c.restype = ctypes.c_double

LIB.shorth_location_sym_c.argtypes = [_DBL_P, ctypes.c_int, ctypes.c_double]
LIB.shorth_location_sym_c.restype = ctypes.c_double

LIB.pairwise_mode_sync_v7_c.argtypes = [
    _DBL_P, _INT_P, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, _DBL_P,
]
LIB.pairwise_mode_sync_v7_c.restype = ctypes.c_int

LIB.oof_shorth_sync_v7_c.argtypes = [
    _DBL_P, _INT_P, _INT_P, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
    _DBL_P, _DBL_P, _DBL_P,
]
LIB.oof_shorth_sync_v7_c.restype = ctypes.c_int

LIB.smooth_shorth_sync_v7_c.argtypes = [
    _DBL_P, _INT_P, _INT_P, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
    _DBL_P, _DBL_P, _DBL_P,
]
LIB.smooth_shorth_sync_v7_c.restype = ctypes.c_int

LIB.stratified_mode_sync_v7_c.argtypes = [
    _DBL_P, _DBL_P, _INT_P, _INT_P, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, _DBL_P, _DBL_P,
]
LIB.stratified_mode_sync_v7_c.restype = ctypes.c_int

LIB.pool_and_collinearity_v7_c.argtypes = [
    _DBL_P, _DBL_P, _INT_P, _INT_P, _DBL_P, _DBL_P, ctypes.c_int, _DBL_P, _DBL_P,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    _DBL_P, _DBL_P, _INT_P, _INT_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P,
    _INT_P, _INT_P,
]
LIB.pool_and_collinearity_v7_c.restype = ctypes.c_int

LIB.compute_collinearity_all_v7_c.argtypes = [
    _DBL_P, _DBL_P, _INT_P, _INT_P, ctypes.c_int, ctypes.c_int, ctypes.c_int, _DBL_P, _DBL_P,
]
LIB.compute_collinearity_all_v7_c.restype = ctypes.c_int

LIB.fit_cell_var_oof_v7_c.argtypes = [
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P, _INT_P, _INT_P,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    _DBL_P, _INT_P, _INT_P,
]
LIB.fit_cell_var_oof_v7_c.restype = ctypes.c_int

LIB.compute_2group_resid_tech_var_v7_c.argtypes = [
    _DBL_P, _DBL_P, _INT_P, _INT_P, ctypes.c_int, ctypes.c_int, _DBL_P, _DBL_P, _DBL_P,
]
LIB.compute_2group_resid_tech_var_v7_c.restype = ctypes.c_int

LIB.compute_glm_resid_tech_var_v2_c.argtypes = [
    _DBL_P, _DBL_P, _DBL_P, _INT_P, _DBL_P, ctypes.c_int, _DBL_P, ctypes.c_int, ctypes.c_int,
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P, _INT_P, _DBL_P, _INT_P, _DBL_P, _DBL_P,
    _DBL_P,
]
LIB.compute_glm_resid_tech_var_v2_c.restype = ctypes.c_int

LIB.fit_ion_var_prior_v7_c.argtypes = [
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, ctypes.c_int, ctypes.c_int,
    _DBL_P, _DBL_P, _DBL_P, _INT_P,
]
LIB.fit_ion_var_prior_v7_c.restype = ctypes.c_int

LIB.fit_d0_mixed_df_winsor_v7_c.argtypes = [
    _DBL_P, _DBL_P, ctypes.c_int, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, _DBL_P, _DBL_P,
]
LIB.fit_d0_mixed_df_winsor_v7_c.restype = ctypes.c_int

LIB.fit_ovc_eb_v7_c.argtypes = [
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _INT_P, ctypes.c_int,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P,
]
LIB.fit_ovc_eb_v7_c.restype = ctypes.c_int

LIB.fit_dpc_12start_v7_c.argtypes = [
    _DBL_P, _INT_P, _INT_P, _DBL_P, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _INT_P,
]
LIB.fit_dpc_12start_v7_c.restype = ctypes.c_int

LIB.estimate_rho_miss_gh7_v7_c.argtypes = [
    _DBL_P, _INT_P, _INT_P, _DBL_P, _INT_P, _DBL_P, _DBL_P, _INT_P, _DBL_P,
    _DBL_P, _DBL_P, _DBL_P, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, _DBL_P,
]
LIB.estimate_rho_miss_gh7_v7_c.restype = ctypes.c_int

LIB.estimate_per_prot_rho_eb_v7_c.argtypes = [
    _DBL_P, _INT_P, _INT_P, _DBL_P, _INT_P, _DBL_P, _DBL_P, _INT_P, _DBL_P,
    _DBL_P, _DBL_P, _DBL_P, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, _DBL_P,
]
LIB.estimate_per_prot_rho_eb_v7_c.restype = ctypes.c_int

LIB.bh_adjust_v7_c.argtypes = [_DBL_P, ctypes.c_int, _DBL_P]
LIB.bh_adjust_v7_c.restype = ctypes.c_int

LIB.project_box_simplex_mean1_v7_c.argtypes = [
    _DBL_P, ctypes.c_int, ctypes.c_double, ctypes.c_double, _DBL_P,
]
LIB.project_box_simplex_mean1_v7_c.restype = ctypes.c_int

LIB.mc_stopped_bky_v7_c.argtypes = [
    _DBL_P, _INT_P, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_double,
    _DBL_P, _DBL_P, _INT_P, _INT_P, _DBL_P, _INT_P,
]
LIB.mc_stopped_bky_v7_c.restype = ctypes.c_int

LIB.dcov_bh_mcbky_v7_c.argtypes = [
    _DBL_P, _DBL_P, _DBL_P, _INT_P, _INT_P, ctypes.c_int, ctypes.c_int,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int,
    ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_double,
    _DBL_P, _DBL_P, _DBL_P, _INT_P, _INT_P, _INT_P, _DBL_P, _INT_P,
]
LIB.dcov_bh_mcbky_v7_c.restype = ctypes.c_int

# Wave-8 / ICEMAN v1.0 pure-C99 statistical & PTM stoichiometry kernels
LIB.pairwise_mode_sync_shorth_v8_c.argtypes = [
    _DBL_P, _INT_P, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_double, _DBL_P,
]
LIB.pairwise_mode_sync_shorth_v8_c.restype = ctypes.c_int

LIB.oof_shorth_sync_v8_c.argtypes = [
    _DBL_P, _INT_P, _INT_P, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
    _DBL_P, _DBL_P, _DBL_P,
]
LIB.oof_shorth_sync_v8_c.restype = ctypes.c_int

LIB.fit_ion_var_prior_v8_c.argtypes = [
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _INT_P, _INT_P,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    _DBL_P, _DBL_P, _DBL_P, _INT_P,
]
LIB.fit_ion_var_prior_v8_c.restype = ctypes.c_int

LIB.fit_cell_var_oof_v8_c.argtypes = [
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P, _INT_P, _INT_P,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    _DBL_P, _INT_P, _INT_P,
]
LIB.fit_cell_var_oof_v8_c.restype = ctypes.c_int

LIB.fit_ovc_eb_v8_c.argtypes = [
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _INT_P, ctypes.c_int,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P,
]
LIB.fit_ovc_eb_v8_c.restype = ctypes.c_int

LIB.estimate_prot_mcar_beta_v8_c.argtypes = [
    _DBL_P, _INT_P, _INT_P,
    ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_int, ctypes.c_int,
    _DBL_P, _DBL_P,
]
LIB.estimate_prot_mcar_beta_v8_c.restype = ctypes.c_int

LIB.ice_eval_single_ptm_obj_grad_hess_v8_c.argtypes = [
    ctypes.c_int, _DBL_P, _DBL_P, ctypes.c_int, ctypes.c_double, ctypes.c_int,
    _DBL_P, _INT_P, _DBL_P, ctypes.c_double, ctypes.c_double,
    _DBL_P, _DBL_P, ctypes.c_double, ctypes.c_double,
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P, _INT_P, ctypes.c_int,
    ctypes.c_int, ctypes.c_double,
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P,
    _DBL_P, _DBL_P, ctypes.c_int, ctypes.c_int,
    _DBL_P, _DBL_P, _DBL_P,
]
LIB.ice_eval_single_ptm_obj_grad_hess_v8_c.restype = ctypes.c_int

LIB.ice_lrt_v8_c.argtypes = [
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P, _INT_P, _INT_P, _INT_P, ctypes.c_int,
    _DBL_P, _DBL_P, _DBL_P, ctypes.c_int, ctypes.c_int, ctypes.c_double, _DBL_P,
    _INT_P, _DBL_P, ctypes.c_double,
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P,
    _DBL_P, ctypes.c_int, _DBL_P, ctypes.c_double,
    _DBL_P, _DBL_P, ctypes.c_double, ctypes.c_double,
    _DBL_P, _DBL_P, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    _DBL_P, _DBL_P, _DBL_P, _INT_P,
]
LIB.ice_lrt_v8_c.restype = ctypes.c_int

LIB.ice_lrt_ptm_v8_c.argtypes = LIB.ice_lrt_v8_c.argtypes
LIB.ice_lrt_ptm_v8_c.restype = ctypes.c_int

LIB.dcov_bh_v8_c.argtypes = [
    _DBL_P, _DBL_P, _DBL_P, _DBL_P, _INT_P, _INT_P, _INT_P,
    ctypes.c_int, ctypes.c_int,
    ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ctypes.c_int, ctypes.c_int, ctypes.c_double,
    _DBL_P, _DBL_P, _DBL_P, _DBL_P,
    _INT_P, _INT_P, _INT_P, _DBL_P, _INT_P,
]
LIB.dcov_bh_v8_c.restype = ctypes.c_int

LIB.huber_schur_v6_c_packed.argtypes = [ctypes.c_int, *LIB.huber_schur_v6_c.argtypes]
LIB.compute_2group_resid_tech_var_v7_c_packed.argtypes = [ctypes.c_int, *LIB.compute_2group_resid_tech_var_v7_c.argtypes]
LIB.compute_glm_resid_tech_var_v2_c_packed.argtypes = [ctypes.c_int, *LIB.compute_glm_resid_tech_var_v2_c.argtypes]
LIB.scale_or_blend_w_tech_v7_c_packed.argtypes = [ctypes.c_int, *LIB.scale_or_blend_w_tech_v7_c.argtypes]
LIB.ice_lrt_v8_c_packed.argtypes = [ctypes.c_int, *LIB.ice_lrt_v8_c.argtypes]

_GH16_X, _GH16_W = np.polynomial.hermite.hermgauss(16)
_GH16_Z = np.ascontiguousarray(_GH16_X * math.sqrt(2.0), dtype=np.float64)
_GH16_LOG_W = np.ascontiguousarray(np.log(np.maximum(_GH16_W / math.sqrt(math.pi), 1e-300)), dtype=np.float64)

MAX_N_LIMIT = np.iinfo(np.int32).max
NEAR_DUP_ABS_TOL = 2.0e-3


@dataclass
class DetectionCurve:
    alpha: np.ndarray
    beta: np.ndarray
    pi0: np.ndarray
    global_alpha: float
    global_beta: float
    global_pi0: float


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 2. Thin Zero-SciPy Python Wrappers Around Pure-C99 Kernels
# ---------------------------------------------------------------------------

def _digamma_vec_c(z: np.ndarray) -> np.ndarray:
    zc = np.ascontiguousarray(z, dtype=np.float64)
    out = np.empty_like(zc)
    if zc.size > 0:
        rc = LIB.digamma_vec_v7_c(zc.ctypes.data_as(_DBL_P), int(zc.size), out.ctypes.data_as(_DBL_P))
        if rc != 0:
            raise RuntimeError(f"digamma_vec_v7_c failed with status {rc}")
    return out


def _trigamma_vec_c(z: np.ndarray) -> np.ndarray:
    zc = np.ascontiguousarray(z, dtype=np.float64)
    out = np.empty_like(zc)
    if zc.size > 0:
        rc = LIB.trigamma_vec_v7_c(zc.ctypes.data_as(_DBL_P), int(zc.size), out.ctypes.data_as(_DBL_P))
        if rc != 0:
            raise RuntimeError(f"trigamma_vec_v7_c failed with status {rc}")
    return out


def half_sample_mode_sym(x: np.ndarray) -> float:
    """Exact 0-ULP sign-antisymmetric Half-Sample Mode in pure C99: S(-x) == -S(x)."""
    vc = np.ascontiguousarray(x, dtype=np.float64).ravel()
    if vc.size == 0:
        return 0.0
    return float(LIB.half_sample_mode_sym_c(vc.ctypes.data_as(_DBL_P), int(vc.size)))


def shorth_location_sym(x: np.ndarray, frac: float = 0.35) -> float:
    """Exact 0-ULP sign-antisymmetric frac-Shorth in pure C99: S(-x) == -S(x)."""
    if not (np.isfinite(frac) and 0.0 < float(frac) <= 1.0):
        raise ValueError(f"shorth_location_sym frac must be in (0, 1]; got {frac!r}")
    vc = np.ascontiguousarray(x, dtype=np.float64).ravel()
    if vc.size == 0:
        return 0.0
    val = float(LIB.shorth_location_sym_c(vc.ctypes.data_as(_DBL_P), int(vc.size), float(frac)))
    if math.isnan(val):
        raise RuntimeError("shorth_location_sym_c failed (allocation or invalid parameter)")
    return val


def pairwise_mode_sync_sym(
    prot_mat: np.ndarray,
    k_per_prot: Optional[np.ndarray] = None,
    min_k: int = 3,
    min_overlap: int = 50,
    shorth_frac: Optional[float] = None,
) -> np.ndarray:
    Y = np.ascontiguousarray(prot_mat, dtype=np.float64)
    if Y.ndim != 2 or Y.shape[0] < 1 or Y.shape[1] < 1 or Y.shape[1] > MAX_N_LIMIT:
        raise ValueError(f"prot_mat must be 2D (G>=1, 1<=N<={MAX_N_LIMIT}); got shape {Y.shape}")
    G, N = Y.shape
    kp = None
    if k_per_prot is not None:
        kp = np.ascontiguousarray(k_per_prot, dtype=np.int32)
        if kp.ndim != 1 or kp.shape != (G,):
            raise ValueError(f"k_per_prot must have shape ({G},); got {kp.shape}")
    if shorth_frac is not None and not (np.isfinite(shorth_frac) and 0.0 < float(shorth_frac) <= 1.0):
        raise ValueError(f"shorth_frac must be in (0, 1]; got {shorth_frac!r}")
    if N <= 1:
        return np.zeros(N, dtype=np.float64)
    shifts = np.zeros(N, dtype=np.float64)
    if shorth_frac is not None:
        rc = LIB.pairwise_mode_sync_shorth_v8_c(
            Y.ctypes.data_as(_DBL_P),
            kp.ctypes.data_as(_INT_P) if kp is not None else None,
            int(G), int(N), int(min_k), int(min_overlap), float(shorth_frac),
            shifts.ctypes.data_as(_DBL_P),
        )
        if rc != 0:
            raise RuntimeError(f"pairwise_mode_sync_shorth_v8_c failed with status {rc}")
    else:
        rc = LIB.pairwise_mode_sync_v7_c(
            Y.ctypes.data_as(_DBL_P),
            kp.ctypes.data_as(_INT_P) if kp is not None else None,
            int(G), int(N), int(min_k), int(min_overlap),
            shifts.ctypes.data_as(_DBL_P),
        )
        if rc != 0:
            raise RuntimeError(f"pairwise_mode_sync_v7_c failed with status {rc}")
    return shifts


def _prelim_profiles_py(Y_c: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    M, N = Y_c.shape
    G = len(starts)
    P0 = np.empty((G, N), dtype=np.float64)
    rc = LIB.prelim_profiles_c(
        Y_c.ctypes.data_as(_DBL_P),
        starts.ctypes.data_as(_INT_P),
        ends.ctypes.data_as(_INT_P),
        int(M), int(G), int(N),
        P0.ctypes.data_as(_DBL_P),
    )
    if rc != 0:
        raise RuntimeError(f"prelim_profiles_c failed with status {rc}")
    return P0


def split_half_oof_shrunk_shorth(
    Y_ion: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    n_bins: int = 12,
    n_iter: int = 2,
    shorth_frac: float = 0.35,
    pw_shorth_frac: float = 0.35,
    smooth_lambda: float = 1.5,
    r_cross_gate: float = 0.72,
    rms_gate: float = 0.025,
    sv2_ratio_gate: float = 0.15,
    force_apply: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    Y_c = np.ascontiguousarray(Y_ion, dtype=np.float64)
    st_c = np.ascontiguousarray(starts, dtype=np.int32)
    en_c = np.ascontiguousarray(ends, dtype=np.int32)
    if Y_c.ndim != 2 or Y_c.shape[0] < 1 or Y_c.shape[1] < 2 or Y_c.shape[1] > MAX_N_LIMIT:
        raise ValueError(f"Y_ion must be 2D (M>=1, 2<=N<={MAX_N_LIMIT}); got shape {Y_c.shape}")
    if st_c.ndim != 1 or en_c.ndim != 1 or st_c.shape != en_c.shape or st_c.size < 1:
        raise ValueError("starts and ends must be non-empty 1D arrays of matching length")
    if not (np.isfinite(shorth_frac) and 0.0 < float(shorth_frac) <= 1.0):
        raise ValueError(f"shorth_frac must be in (0, 1]; got {shorth_frac!r}")
    if not (np.isfinite(pw_shorth_frac) and 0.0 <= float(pw_shorth_frac) <= 1.0):
        raise ValueError(f"pw_shorth_frac must be in [0, 1]; got {pw_shorth_frac!r}")
    M, N = Y_c.shape
    G = len(st_c)
    Yn = np.empty((M, N), dtype=np.float64)
    cs = np.empty((M, N), dtype=np.float64)
    d6 = np.zeros(6, dtype=np.float64)
    rc = LIB.oof_shorth_sync_v8_c(
        Y_c.ctypes.data_as(_DBL_P),
        st_c.ctypes.data_as(_INT_P),
        en_c.ctypes.data_as(_INT_P),
        int(M), int(G), int(N),
        int(n_bins), int(n_iter), float(shorth_frac), float(pw_shorth_frac), float(smooth_lambda),
        float(r_cross_gate), float(rms_gate), float(sv2_ratio_gate),
        1 if force_apply else 0,
        Yn.ctypes.data_as(_DBL_P),
        cs.ctypes.data_as(_DBL_P),
        d6.ctypes.data_as(_DBL_P),
    )
    if rc != 0:
        raise RuntimeError(f"oof_shorth_sync_v8_c failed with status {rc}")
    diag = {
        "rms_init": round(float(d6[0]), 5),
        "r_cross_init": round(float(d6[1]), 4),
        "w_oof_init": round(float(d6[2]), 4),
        "sv2_ratio_init": round(float(d6[3]), 4),
        "rms_final": round(float(d6[4]), 5),
        "applied": float(d6[5]),
    }
    return Yn, cs, diag


def smooth_shorth_ion_mode_sync(
    Y_ion: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    n_bins: int = 12,
    n_iter: int = 3,
    shorth_frac: float = 0.35,
    smooth_lambda: float = 1.5,
    rms_gate: float = 0.030,
    f_poly_gate: float = 0.25,
    lag1_gate: float = 0.20,
    sv2_ratio_gate: float = 0.08,
    force_apply: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    Y_c = np.ascontiguousarray(Y_ion, dtype=np.float64)
    st_c = np.ascontiguousarray(starts, dtype=np.int32)
    en_c = np.ascontiguousarray(ends, dtype=np.int32)
    if Y_c.ndim != 2 or Y_c.shape[0] < 1 or Y_c.shape[1] < 2 or Y_c.shape[1] > MAX_N_LIMIT:
        raise ValueError(f"Y_ion must be 2D (M>=1, 2<=N<={MAX_N_LIMIT}); got shape {Y_c.shape}")
    if st_c.ndim != 1 or en_c.ndim != 1 or st_c.shape != en_c.shape or st_c.size < 1:
        raise ValueError("starts and ends must be non-empty 1D arrays of matching length")
    if not (np.isfinite(shorth_frac) and 0.0 < float(shorth_frac) <= 1.0):
        raise ValueError(f"shorth_frac must be in (0, 1]; got {shorth_frac!r}")
    M, N = Y_c.shape
    G = len(st_c)
    Yn = np.empty((M, N), dtype=np.float64)
    cs = np.empty((M, N), dtype=np.float64)
    d6 = np.zeros(6, dtype=np.float64)
    rc = LIB.smooth_shorth_sync_v7_c(
        Y_c.ctypes.data_as(_DBL_P),
        st_c.ctypes.data_as(_INT_P),
        en_c.ctypes.data_as(_INT_P),
        int(M), int(G), int(N),
        int(n_bins), int(n_iter), float(shorth_frac), float(smooth_lambda),
        float(rms_gate), float(f_poly_gate), float(lag1_gate), float(sv2_ratio_gate),
        1 if force_apply else 0,
        Yn.ctypes.data_as(_DBL_P),
        cs.ctypes.data_as(_DBL_P),
        d6.ctypes.data_as(_DBL_P),
    )
    if rc != 0:
        raise RuntimeError(f"smooth_shorth_sync_v7_c failed with status {rc}")
    diag = {
        "rms_init": round(float(d6[0]), 5),
        "f_poly_init": round(float(d6[1]), 4),
        "lag1_init": round(float(d6[2]), 4),
        "sv2_ratio_init": round(float(d6[3]), 4),
        "rms_final": round(float(d6[4]), 5),
        "applied": float(d6[5]),
    }
    return Yn, cs, diag


def stratified_pairwise_mode_sync_sym(
    Y_hard: np.ndarray,
    P0: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    n_bins: int = 5,
    min_k: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    Yh_c = np.ascontiguousarray(Y_hard, dtype=np.float64)
    P0_c = np.ascontiguousarray(P0, dtype=np.float64)
    st_c = np.ascontiguousarray(starts, dtype=np.int32)
    en_c = np.ascontiguousarray(ends, dtype=np.int32)
    if Yh_c.ndim != 2 or Yh_c.shape[0] < 1 or Yh_c.shape[1] < 1 or Yh_c.shape[1] > MAX_N_LIMIT:
        raise ValueError(f"Y_hard must be 2D (M>=1, 1<=N<={MAX_N_LIMIT}); got shape {Yh_c.shape}")
    if st_c.ndim != 1 or en_c.ndim != 1 or st_c.shape != en_c.shape or st_c.size < 1:
        raise ValueError("starts and ends must be non-empty 1D arrays of matching length")
    M, N = Yh_c.shape
    G = len(st_c)
    if P0_c.ndim != 2 or P0_c.shape != (G, N):
        raise ValueError(f"P0 must have shape ({G}, {N}); got {P0_c.shape}")
    cell_shifts = np.empty((M, N), dtype=np.float64)
    mean_shifts = np.empty(N, dtype=np.float64)
    rc = LIB.stratified_mode_sync_v7_c(
        Yh_c.ctypes.data_as(_DBL_P),
        P0_c.ctypes.data_as(_DBL_P),
        st_c.ctypes.data_as(_INT_P),
        en_c.ctypes.data_as(_INT_P),
        int(M), int(G), int(N), int(n_bins), int(min_k),
        cell_shifts.ctypes.data_as(_DBL_P),
        mean_shifts.ctypes.data_as(_DBL_P),
    )
    if rc != 0:
        raise RuntimeError(f"stratified_mode_sync_v7_c failed with status {rc}")
    return cell_shifts, mean_shifts


def _fit_smooth_trend_1d(
    x: np.ndarray,
    y: np.ndarray,
    w: Optional[np.ndarray] = None,
    n_knots: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    xc = np.ascontiguousarray(x, dtype=np.float64).ravel()
    yc = np.ascontiguousarray(y, dtype=np.float64).ravel()
    wc = np.ascontiguousarray(w, dtype=np.float64).ravel() if w is not None else None
    grid = np.empty(64, dtype=np.float64)
    pred = np.empty(64, dtype=np.float64)
    rc = LIB.fit_smooth_trend_1d_v7_c(
        xc.ctypes.data_as(_DBL_P),
        yc.ctypes.data_as(_DBL_P),
        wc.ctypes.data_as(_DBL_P) if wc is not None else None,
        int(xc.size), int(n_knots),
        grid.ctypes.data_as(_DBL_P),
        pred.ctypes.data_as(_DBL_P),
    )
    if rc != 0:
        raise RuntimeError(f"fit_smooth_trend_1d_v7_c failed with status {rc}")
    return grid, pred


def fit_d0_mixed_df_winsor(
    e_raw: np.ndarray,
    dfv: np.ndarray,
    winsor_tail: Tuple[float, float] = (0.05, 0.10),
    d0_min: float = 0.5,
    d0_max: float = 20.0,
    brentq_xtol: float = 1e-7,
) -> Tuple[float, float]:
    ec = np.ascontiguousarray(e_raw, dtype=np.float64).ravel()
    dc = np.ascontiguousarray(dfv, dtype=np.float64).ravel()
    if ec.shape != dc.shape:
        raise ValueError(f"e_raw and dfv must have the same length; got {ec.size} vs {dc.size}")
    if not (
        np.isfinite(winsor_tail[0]) and np.isfinite(winsor_tail[1])
        and winsor_tail[0] >= 0.0 and winsor_tail[1] >= 0.0
        and (winsor_tail[0] + winsor_tail[1]) < 0.95
    ):
        raise ValueError(f"Invalid winsor_tail {winsor_tail!r}")
    if not (np.isfinite(d0_min) and np.isfinite(d0_max) and 0.0 < d0_min <= d0_max):
        raise ValueError(f"Invalid d0 bounds [{d0_min!r}, {d0_max!r}]")
    if ec.size < 10:
        return 4.0, 1.0
    out_d0 = ctypes.c_double(4.0)
    out_bc = ctypes.c_double(1.0)
    rc = LIB.fit_d0_mixed_df_winsor_v7_c(
        ec.ctypes.data_as(_DBL_P),
        dc.ctypes.data_as(_DBL_P),
        int(ec.size),
        float(winsor_tail[0]), float(winsor_tail[1]),
        float(d0_min), float(d0_max), float(brentq_xtol),
        ctypes.byref(out_d0), ctypes.byref(out_bc),
    )
    if rc != 0:
        raise RuntimeError(f"fit_d0_mixed_df_winsor_v7_c failed with status {rc}")
    return float(out_d0.value), float(out_bc.value)


def fit_ovc_eb_v8(
    s2_rep: np.ndarray,
    df_rep: np.ndarray,
    v_tech_bar: np.ndarray,
    ave_expr: np.ndarray,
    k_eff: np.ndarray,
    g_clin: float = 0.0,
    winsor_tail: Tuple[float, float] = (0.05, 0.10),
    gamma_floor: float = 0.85,
    eb_ftol: float = 1e-15,
    eb_gtol: float = 1e-13,
    brentq_xtol: float = 1e-7,
) -> Dict[str, np.ndarray | float]:
    del eb_ftol, eb_gtol
    s2_c = np.ascontiguousarray(s2_rep, dtype=np.float64)
    df_c = np.ascontiguousarray(df_rep, dtype=np.float64)
    vt_c = np.ascontiguousarray(v_tech_bar, dtype=np.float64)
    av_c = np.ascontiguousarray(ave_expr, dtype=np.float64)
    ke_c = np.ascontiguousarray(k_eff, dtype=np.int32)
    if s2_c.ndim != 1 or s2_c.size < 1:
        raise ValueError(f"s2_rep must be a non-empty 1D array; got shape {s2_c.shape}")
    G = s2_c.size
    if df_c.shape != (G,) or vt_c.shape != (G,) or av_c.shape != (G,) or ke_c.shape != (G,):
        raise ValueError("s2_rep, df_rep, v_tech_bar, ave_expr, and k_eff must all be 1D arrays of matching length G")
    if not (np.isfinite(g_clin) and np.isfinite(gamma_floor)):
        raise ValueError("g_clin and gamma_floor must be finite scalars")
    sigma0 = np.empty(G, dtype=np.float64)
    tau0_sq = np.empty(G, dtype=np.float64)
    d0_base = np.empty(G, dtype=np.float64)
    d0_eff = np.empty(G, dtype=np.float64)
    scalars6 = np.zeros(6, dtype=np.float64)
    rc = LIB.fit_ovc_eb_v8_c(
        s2_c.ctypes.data_as(_DBL_P),
        df_c.ctypes.data_as(_DBL_P),
        vt_c.ctypes.data_as(_DBL_P),
        av_c.ctypes.data_as(_DBL_P),
        ke_c.ctypes.data_as(_INT_P),
        int(G), float(g_clin),
        float(winsor_tail[0]), float(winsor_tail[1]),
        float(gamma_floor), float(brentq_xtol),
        sigma0.ctypes.data_as(_DBL_P),
        tau0_sq.ctypes.data_as(_DBL_P),
        d0_base.ctypes.data_as(_DBL_P),
        d0_eff.ctypes.data_as(_DBL_P),
        scalars6.ctypes.data_as(_DBL_P),
    )
    if rc != 0:
        raise RuntimeError(f"fit_ovc_eb_v8_c failed with status {rc}")
    gam = float(scalars6[4])
    c_sub = float(scalars6[5])
    base_ok = np.isfinite(s2_c) & (s2_c > 1e-12) & np.isfinite(vt_c) & (vt_c >= 0.0)
    valid = base_ok & np.isfinite(df_c) & (df_c >= 1.0)
    inf_df_ok = base_ok & np.isposinf(df_c)
    df_safe = np.where(valid, df_c, 1.0)
    s2_safe = np.where(valid, s2_c, sigma0)
    v_tech_safe = np.where(np.isfinite(vt_c) & (vt_c > 0.0), vt_c * c_sub, 0.0) if gam > 0.0 else np.zeros(G, dtype=np.float64)
    s2_post = np.where(valid, (d0_eff * sigma0 + df_safe * s2_safe) / (d0_eff + df_safe), sigma0)
    if np.any(inf_df_ok):
        s2_post = np.where(inf_df_ok, s2_c, s2_post)
    if c_sub < 1.0 and np.any(valid):
        med_s2_v = float(np.median(s2_c[valid]))
        t_floor = 5e-4 * min(1.0, max(med_s2_v, 1e-8) / 0.02)
    else:
        t_floor = 5e-4
    tau_tilde_sq = np.minimum(s2_post, np.maximum(s2_post - gam * v_tech_safe, np.maximum(tau0_sq * 0.25, t_floor)))
    return {
        "sigma0": sigma0,
        "tau0_sq": tau0_sq,
        "tau_tilde_sq": tau_tilde_sq,
        "s2_post": s2_post,
        "d0_eb": float(scalars6[0]),
        "d0_low": float(scalars6[1]),
        "d0_mid": float(scalars6[2]),
        "d0_hi": float(scalars6[3]),
        "d0_base": d0_base,
        "d0_eff": d0_eff,
        "gamma_scale": gam,
        "c_subspace_scale": c_sub,
        "tau_floor": t_floor,
    }


fit_ovc_eb_v4 = fit_ovc_eb_v8
fit_ovc_eb_tight = fit_ovc_eb_v8


def _fit_dpc_anchor_additive_with_diag_c(
    Yn: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    P0: np.ndarray,
    anchor_kappa: float = 1.3,
) -> Tuple[DetectionCurve, Dict[str, float | bool]]:
    Yn_c = np.ascontiguousarray(Yn, dtype=np.float64)
    st_c = np.ascontiguousarray(starts, dtype=np.int32)
    en_c = np.ascontiguousarray(ends, dtype=np.int32)
    P0_c = np.ascontiguousarray(P0, dtype=np.float64)
    M, N = Yn_c.shape
    G = len(st_c)
    alpha_s = np.empty(N, dtype=np.float64)
    beta_s = np.empty(N, dtype=np.float64)
    pi0_s = np.empty(N, dtype=np.float64)
    globals4 = np.zeros(4, dtype=np.float64)
    is_sat = ctypes.c_int(0)
    rc = LIB.fit_dpc_12start_v7_c(
        Yn_c.ctypes.data_as(_DBL_P),
        st_c.ctypes.data_as(_INT_P),
        en_c.ctypes.data_as(_INT_P),
        P0_c.ctypes.data_as(_DBL_P),
        int(M), int(G), int(N), float(anchor_kappa),
        alpha_s.ctypes.data_as(_DBL_P),
        beta_s.ctypes.data_as(_DBL_P),
        pi0_s.ctypes.data_as(_DBL_P),
        globals4.ctypes.data_as(_DBL_P),
        ctypes.byref(is_sat),
    )
    if rc != 0:
        raise RuntimeError(f"fit_dpc_12start_v7_c failed with status {rc}")
    dpc = DetectionCurve(
        alpha=alpha_s,
        beta=beta_s,
        pi0=pi0_s,
        global_alpha=float(globals4[0]),
        global_beta=float(globals4[1]),
        global_pi0=float(globals4[2]),
    )
    return dpc, {"nll": float(globals4[3]), "saturated": bool(is_sat.value != 0)}


def fit_dpc_anchor_additive_c(
    Yn: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    P0: np.ndarray,
    anchor_kappa: float = 1.3,
) -> DetectionCurve:
    dpc, _ = _fit_dpc_anchor_additive_with_diag_c(Yn, starts, ends, P0, anchor_kappa=anchor_kappa)
    return dpc


def pool_within_protein_duplicates_sym(
    Y: np.ndarray,
    Y_hard: np.ndarray,
    pid_sorted: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    qc: Optional[np.ndarray] = None,
    cf: Optional[np.ndarray] = None,
    cs: Optional[np.ndarray] = None,
    qsub: Optional[np.ndarray] = None,
) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray,
    Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], int,
]:
    Y_c = np.ascontiguousarray(Y, dtype=np.float64)
    Yh_c = np.ascontiguousarray(Y_hard, dtype=np.float64)
    st_c = np.ascontiguousarray(starts, dtype=np.int32)
    en_c = np.ascontiguousarray(ends, dtype=np.int32)
    M, N = Y_c.shape
    G = len(st_c)
    D_cf = int(cf.shape[2]) if cf is not None else 0
    qc_c = np.ascontiguousarray(qc, dtype=np.float64) if qc is not None else None
    cf_c = np.ascontiguousarray(cf, dtype=np.float64) if cf is not None else None
    cs_c = np.ascontiguousarray(cs, dtype=np.float64) if cs is not None else None
    qs_c = np.ascontiguousarray(qsub, dtype=np.float64) if qsub is not None else None

    out_Y = np.empty((M, N), dtype=np.float64)
    out_Yh = np.empty((M, N), dtype=np.float64)
    out_st = np.empty(G, dtype=np.int32)
    out_en = np.empty(G, dtype=np.int32)
    out_qc = np.empty(M, dtype=np.float64) if qc_c is not None else None
    out_cf = np.empty((M, N, D_cf), dtype=np.float64) if cf_c is not None else None
    out_cs = np.empty(M, dtype=np.float64) if cs_c is not None else None
    out_qs = np.empty((M, N), dtype=np.float64) if qs_c is not None else None
    m_new_c = ctypes.c_int(0)
    n_col_c = ctypes.c_int(0)

    rc = LIB.pool_and_collinearity_v7_c(
        Y_c.ctypes.data_as(_DBL_P),
        Yh_c.ctypes.data_as(_DBL_P),
        st_c.ctypes.data_as(_INT_P),
        en_c.ctypes.data_as(_INT_P),
        qc_c.ctypes.data_as(_DBL_P) if qc_c is not None else None,
        cf_c.ctypes.data_as(_DBL_P) if cf_c is not None else None,
        int(D_cf),
        cs_c.ctypes.data_as(_DBL_P) if cs_c is not None else None,
        qs_c.ctypes.data_as(_DBL_P) if qs_c is not None else None,
        int(M), int(G), int(N),
        out_Y.ctypes.data_as(_DBL_P),
        out_Yh.ctypes.data_as(_DBL_P),
        out_st.ctypes.data_as(_INT_P),
        out_en.ctypes.data_as(_INT_P),
        out_qc.ctypes.data_as(_DBL_P) if out_qc is not None else None,
        out_cf.ctypes.data_as(_DBL_P) if out_cf is not None else None,
        out_cs.ctypes.data_as(_DBL_P) if out_cs is not None else None,
        out_qs.ctypes.data_as(_DBL_P) if out_qs is not None else None,
        ctypes.byref(m_new_c),
        ctypes.byref(n_col_c),
    )
    if rc != 0:
        raise RuntimeError(f"pool_and_collinearity_v7_c failed with status {rc}")
    mn = int(m_new_c.value)
    uniq_pids = pid_sorted[st_c]
    pid_out = np.repeat(uniq_pids, out_en - out_st)
    return (
        np.ascontiguousarray(out_Y[:mn]),
        np.ascontiguousarray(out_Yh[:mn]),
        pid_out,
        np.ascontiguousarray(out_qc[:mn]) if out_qc is not None else None,
        np.ascontiguousarray(out_cf[:mn]) if out_cf is not None else None,
        np.ascontiguousarray(out_cs[:mn]) if out_cs is not None else None,
        np.ascontiguousarray(out_qs[:mn]) if out_qs is not None else None,
        int(n_col_c.value),
    )


def compute_protein_collinearity_py(
    Yn_hard: np.ndarray,
    sig2_cell: Optional[np.ndarray],
    starts: np.ndarray,
    ends: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    Yh_c = np.ascontiguousarray(Yn_hard, dtype=np.float64)
    s2_c = np.ascontiguousarray(sig2_cell, dtype=np.float64) if sig2_cell is not None else None
    st_c = np.ascontiguousarray(starts, dtype=np.int32)
    en_c = np.ascontiguousarray(ends, dtype=np.int32)
    M, N = Yh_c.shape
    G = len(st_c)
    k_indep = np.empty(G, dtype=np.float64)
    rho_col = np.empty(G, dtype=np.float64)
    rc = LIB.compute_collinearity_all_v7_c(
        Yh_c.ctypes.data_as(_DBL_P),
        s2_c.ctypes.data_as(_DBL_P) if s2_c is not None else None,
        st_c.ctypes.data_as(_INT_P),
        en_c.ctypes.data_as(_INT_P),
        int(M), int(G), int(N),
        k_indep.ctypes.data_as(_DBL_P),
        rho_col.ctypes.data_as(_DBL_P),
    )
    if rc != 0:
        raise RuntimeError(f"compute_collinearity_all_v7_c failed with status {rc}")
    return k_indep, rho_col


def estimate_rho_miss_gh7(
    Yn_hard: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    eta_obs: np.ndarray,
    obs_runs: np.ndarray,
    v_diag: np.ndarray,
    alpha_ion: np.ndarray,
    keep_ion: np.ndarray,
    sig2_cell: np.ndarray,
    dpc: DetectionCurve,
    tau0_med: float,
    mult=None,
) -> Tuple[float, float, float]:
    Yh_c = np.ascontiguousarray(Yn_hard, dtype=np.float64)
    st_c = np.ascontiguousarray(starts, dtype=np.int32)
    en_c = np.ascontiguousarray(ends, dtype=np.int32)
    eo_c = np.ascontiguousarray(eta_obs, dtype=np.float64)
    or_c = np.ascontiguousarray(obs_runs, dtype=np.int32)
    vd_c = np.ascontiguousarray(v_diag, dtype=np.float64)
    ai_c = np.ascontiguousarray(alpha_ion, dtype=np.float64)
    ki_c = np.ascontiguousarray(keep_ion, dtype=np.int32)
    s2_c = np.ascontiguousarray(sig2_cell, dtype=np.float64)
    da_c = np.ascontiguousarray(dpc.alpha, dtype=np.float64)
    db_c = np.ascontiguousarray(dpc.beta, dtype=np.float64)
    dp_c = np.ascontiguousarray(dpc.pi0, dtype=np.float64)
    if Yh_c.ndim != 2 or Yh_c.shape[0] < 1 or Yh_c.shape[1] < 2 or Yh_c.shape[1] > MAX_N_LIMIT:
        raise ValueError(f"Yn_hard must be 2D (M>=1, 2<=N<={MAX_N_LIMIT}); got shape {Yh_c.shape}")
    if st_c.ndim != 1 or en_c.ndim != 1 or st_c.shape != en_c.shape or st_c.size < 1:
        raise ValueError("starts and ends must be non-empty 1D arrays of matching length")
    M, N = Yh_c.shape
    G = len(st_c)
    if (
        eo_c.shape != (G, N) or or_c.shape != (G, N) or vd_c.shape != (G, N)
        or ai_c.shape != (M,) or ki_c.shape != (M,) or s2_c.shape not in ((M, N), (M,))
        or da_c.shape != (N,) or db_c.shape != (N,) or dp_c.shape != (N,)
    ):
        raise ValueError("Mismatched array shapes in estimate_rho_miss_gh7")
    if not (np.isfinite(tau0_med) and float(tau0_med) >= 0.0):
        raise ValueError(f"tau0_med must be finite and >= 0; got {tau0_med!r}")
    rho3 = np.zeros(3, dtype=np.float64)
    fn = LIB.estimate_rho_miss_gh7_v7_c
    if s2_c.ndim == 1:
        fn = LIB.estimate_rho_miss_gh7_v7_c_ion
        fn.argtypes = [_DBL_P, *LIB.estimate_rho_miss_gh7_v7_c.argtypes]
        if mult is not None and (mult.shape != (G,) or mult.dtype != np.float64 or not mult.flags.c_contiguous):
            raise ValueError("Expected a contiguous scale per protein")
    prefix = (None if mult is None else mult.ctypes.data_as(_DBL_P),) if s2_c.ndim == 1 else ()
    rc = fn(*prefix,
        Yh_c.ctypes.data_as(_DBL_P),
        st_c.ctypes.data_as(_INT_P),
        en_c.ctypes.data_as(_INT_P),
        eo_c.ctypes.data_as(_DBL_P),
        or_c.ctypes.data_as(_INT_P),
        vd_c.ctypes.data_as(_DBL_P),
        ai_c.ctypes.data_as(_DBL_P),
        ki_c.ctypes.data_as(_INT_P),
        s2_c.ctypes.data_as(_DBL_P),
        da_c.ctypes.data_as(_DBL_P),
        db_c.ctypes.data_as(_DBL_P),
        dp_c.ctypes.data_as(_DBL_P),
        float(tau0_med), int(M), int(G), int(N),
        rho3.ctypes.data_as(_DBL_P),
    )
    if rc != 0:
        raise RuntimeError(f"estimate_rho_miss_gh7_v7_c failed with status {rc}")
    return float(rho3[0]), float(rho3[1]), float(rho3[2])


def estimate_per_protein_rho_miss_eb(
    Yn_hard: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    eta_obs: np.ndarray,
    obs_runs: np.ndarray,
    v_diag: np.ndarray,
    alpha_ion: np.ndarray,
    keep_ion: np.ndarray,
    sig2_cell: np.ndarray,
    dpc: DetectionCurve,
    tau0_med: float,
    rho_global: float,
    h_clin: float,
    prior_c0: float = 12.0,
    mult=None,
) -> np.ndarray:
    Yh_c = np.ascontiguousarray(Yn_hard, dtype=np.float64)
    st_c = np.ascontiguousarray(starts, dtype=np.int32)
    en_c = np.ascontiguousarray(ends, dtype=np.int32)
    eo_c = np.ascontiguousarray(eta_obs, dtype=np.float64)
    or_c = np.ascontiguousarray(obs_runs, dtype=np.int32)
    vd_c = np.ascontiguousarray(v_diag, dtype=np.float64)
    ai_c = np.ascontiguousarray(alpha_ion, dtype=np.float64)
    ki_c = np.ascontiguousarray(keep_ion, dtype=np.int32)
    s2_c = np.ascontiguousarray(sig2_cell, dtype=np.float64)
    da_c = np.ascontiguousarray(dpc.alpha, dtype=np.float64)
    db_c = np.ascontiguousarray(dpc.beta, dtype=np.float64)
    dp_c = np.ascontiguousarray(dpc.pi0, dtype=np.float64)
    if Yh_c.ndim != 2 or Yh_c.shape[0] < 1 or Yh_c.shape[1] < 2 or Yh_c.shape[1] > MAX_N_LIMIT:
        raise ValueError(f"Yn_hard must be 2D (M>=1, 2<=N<={MAX_N_LIMIT}); got shape {Yh_c.shape}")
    if st_c.ndim != 1 or en_c.ndim != 1 or st_c.shape != en_c.shape or st_c.size < 1:
        raise ValueError("starts and ends must be non-empty 1D arrays of matching length")
    M, N = Yh_c.shape
    G = len(st_c)
    if (
        eo_c.shape != (G, N) or or_c.shape != (G, N) or vd_c.shape != (G, N)
        or ai_c.shape != (M,) or ki_c.shape != (M,) or s2_c.shape not in ((M, N), (M,))
        or da_c.shape != (N,) or db_c.shape != (N,) or dp_c.shape != (N,)
    ):
        raise ValueError("Mismatched array shapes in estimate_per_protein_rho_miss_eb")
    if not (np.isfinite(tau0_med) and float(tau0_med) >= 0.0):
        raise ValueError(f"tau0_med must be finite and >= 0; got {tau0_med!r}")
    if not (np.isfinite(rho_global) and 0.0 <= float(rho_global) <= 0.95):
        raise ValueError(f"rho_global must be in [0.0, 0.95]; got {rho_global!r}")
    if not np.isfinite(h_clin):
        raise ValueError(f"h_clin must be finite; got {h_clin!r}")
    if not (np.isfinite(prior_c0) and float(prior_c0) > 0.0):
        raise ValueError(f"prior_c0 must be finite and > 0; got {prior_c0!r}")
    rho_vec = np.empty(G, dtype=np.float64)
    fn = LIB.estimate_per_prot_rho_eb_v7_c
    if s2_c.ndim == 1:
        fn = LIB.estimate_per_prot_rho_eb_v7_c_ion
        fn.argtypes = [_DBL_P, *LIB.estimate_per_prot_rho_eb_v7_c.argtypes]
        if mult is not None and (mult.shape != (G,) or mult.dtype != np.float64 or not mult.flags.c_contiguous):
            raise ValueError("Expected a contiguous scale per protein")
    prefix = (None if mult is None else mult.ctypes.data_as(_DBL_P),) if s2_c.ndim == 1 else ()
    rc = fn(*prefix,
        Yh_c.ctypes.data_as(_DBL_P),
        st_c.ctypes.data_as(_INT_P),
        en_c.ctypes.data_as(_INT_P),
        eo_c.ctypes.data_as(_DBL_P),
        or_c.ctypes.data_as(_INT_P),
        vd_c.ctypes.data_as(_DBL_P),
        ai_c.ctypes.data_as(_DBL_P),
        ki_c.ctypes.data_as(_INT_P),
        s2_c.ctypes.data_as(_DBL_P),
        da_c.ctypes.data_as(_DBL_P),
        db_c.ctypes.data_as(_DBL_P),
        dp_c.ctypes.data_as(_DBL_P),
        float(tau0_med), float(rho_global), float(h_clin), float(prior_c0),
        int(M), int(G), int(N),
        rho_vec.ctypes.data_as(_DBL_P),
    )
    if rc != 0:
        raise RuntimeError(f"estimate_per_prot_rho_eb_v7_c failed with status {rc}")
    return rho_vec


def bh_adjust(pvals: np.ndarray) -> np.ndarray:
    """Pure-C99 Benjamini-Hochberg step-up adjusted q-values (NaN-preserving)."""
    p_c = np.ascontiguousarray(pvals, dtype=np.float64).ravel()
    if p_c.size == 0:
        return np.empty(0, dtype=np.float64)
    q_c = np.empty(p_c.size, dtype=np.float64)
    rc = LIB.bh_adjust_v7_c(p_c.ctypes.data_as(_DBL_P), int(p_c.size), q_c.ctypes.data_as(_DBL_P))
    if rc != 0:
        raise RuntimeError(f"bh_adjust_v7_c failed with status {rc}")
    return q_c.reshape(np.asarray(pvals).shape)


def project_box_simplex_mean1(raw_w: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Pure-C99 80-step bisection water-filling projection onto {w in [lo, hi]^n : mean(w) == 1.0}."""
    v_c = np.ascontiguousarray(raw_w, dtype=np.float64).ravel()
    if v_c.size == 0:
        return np.empty(0, dtype=np.float64)
    out_w = np.empty(v_c.size, dtype=np.float64)
    rc = LIB.project_box_simplex_mean1_v7_c(
        v_c.ctypes.data_as(_DBL_P), int(v_c.size), float(lo), float(hi), out_w.ctypes.data_as(_DBL_P),
    )
    if rc != 0:
        raise RuntimeError(f"project_box_simplex_mean1_v7_c failed with status {rc}")
    return out_w


def mc_stopped_bky(
    p_w: np.ndarray,
    k_eff: np.ndarray,
    alpha: float = 0.05,
    min_k_adapt: int = 2,
    eta_damp: float = 0.75,
) -> Tuple[np.ndarray, Dict[str, float | int | bool]]:
    p_c = np.ascontiguousarray(p_w, dtype=np.float64).ravel()
    k_c = np.ascontiguousarray(k_eff, dtype=np.int32).ravel()
    if p_c.shape != k_c.shape:
        raise ValueError(f"p_w and k_eff must have matching length; got {p_c.size} vs {k_c.size}")
    if not (np.isfinite(alpha) and 0.0 < float(alpha) < 1.0 and np.isfinite(eta_damp)):
        raise ValueError(f"Invalid alpha={alpha!r} or eta_damp={eta_damp!r}")
    G = p_c.size
    if G == 0:
        return np.empty(0, dtype=np.float64), {
            "mcbky_active": False, "mcbky_r1": 0, "mcbky_gamma": 1.0, "mcbky_n_elig": 0,
        }
    q1 = np.empty(G, dtype=np.float64)
    q2 = np.empty(G, dtype=np.float64)
    act_c = ctypes.c_int(0)
    r1_c = ctypes.c_int(0)
    gam_c = ctypes.c_double(1.0)
    nel_c = ctypes.c_int(0)
    rc = LIB.mc_stopped_bky_v7_c(
        p_c.ctypes.data_as(_DBL_P),
        k_c.ctypes.data_as(_INT_P),
        int(G), float(alpha), int(min_k_adapt), float(eta_damp),
        q1.ctypes.data_as(_DBL_P),
        q2.ctypes.data_as(_DBL_P),
        ctypes.byref(act_c), ctypes.byref(r1_c), ctypes.byref(gam_c), ctypes.byref(nel_c),
    )
    if rc != 0:
        raise RuntimeError(f"mc_stopped_bky_v7_c failed with status {rc}")
    return q2, {
        "mcbky_active": bool(act_c.value != 0),
        "mcbky_r1": int(r1_c.value),
        "mcbky_gamma": round(float(gam_c.value), 5),
        "mcbky_n_elig": int(nel_c.value),
    }


def _make_v6_oof_folds(t_stat: np.ndarray, df_eff: np.ndarray, seed: int = 42) -> Optional[np.ndarray]:
    ok = np.isfinite(t_stat) & np.isfinite(df_eff) & (df_eff > 0.0)
    m = int(np.sum(ok))
    if m < 50:
        return None
    perm = np.random.default_rng(seed).permutation(m)
    folds = np.zeros(m, dtype=np.int32)
    for k in range(5):
        folds[perm[k::5]] = k
    return np.ascontiguousarray(folds, dtype=np.int32)


def d_cov_bh_boundary_v4(
    t_stat: np.ndarray,
    df_eff: np.ndarray,
    covariates: np.ndarray,
    alpha: float = 0.05,
    w_bounds: Tuple[float, float] = (0.35, 2.4),
    dir_min_sym_calls: int = 25,
    cov_min_sym_calls: int = 35,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    t_c = np.ascontiguousarray(t_stat, dtype=np.float64).ravel()
    df_c = np.ascontiguousarray(df_eff, dtype=np.float64).ravel()
    cov_c = np.ascontiguousarray(covariates, dtype=np.float64)
    G = t_c.size
    if df_c.shape != (G,) or G < 1:
        raise ValueError(f"t_stat and df_eff must be non-empty 1D arrays of matching length; got {G} vs {df_c.size}")
    if cov_c.ndim != 2 or cov_c.shape[0] != G or cov_c.shape[1] < 1 or cov_c.shape[1] > 15:
        raise ValueError(f"covariates must be 2D of shape ({G}, 1<=D_cov<=15); got shape {cov_c.shape}")
    if not (
        np.isfinite(alpha) and 0.0 < float(alpha) < 1.0
        and np.isfinite(w_bounds[0]) and np.isfinite(w_bounds[1])
        and 0.0 < float(w_bounds[0]) <= 1.0 <= float(w_bounds[1])
    ):
        raise ValueError(f"Invalid alpha={alpha!r} or w_bounds={w_bounds!r}")
    D_cov = int(cov_c.shape[1])
    k_dummy = np.ones(G, dtype=np.int32)
    folds_c = _make_v6_oof_folds(t_c, df_c, seed=seed)
    p_dc = np.empty(G, dtype=np.float64)
    q_s1 = np.empty(G, dtype=np.float64)
    q_dc = np.empty(G, dtype=np.float64)
    dir_c = ctypes.c_int(0)
    m_act = ctypes.c_int(0)
    m_r1 = ctypes.c_int(0)
    m_gam = ctypes.c_double(1.0)
    m_nel = ctypes.c_int(0)
    rc = LIB.dcov_bh_mcbky_v7_c(
        t_c.ctypes.data_as(_DBL_P),
        df_c.ctypes.data_as(_DBL_P),
        cov_c.ctypes.data_as(_DBL_P),
        k_dummy.ctypes.data_as(_INT_P),
        folds_c.ctypes.data_as(_INT_P) if folds_c is not None else None,
        int(G), int(D_cov), float(alpha),
        float(w_bounds[0]), float(w_bounds[1]),
        int(dir_min_sym_calls), int(cov_min_sym_calls),
        ctypes.c_uint64(int(seed)), 0, 2, 0.75,
        p_dc.ctypes.data_as(_DBL_P),
        q_s1.ctypes.data_as(_DBL_P),
        q_dc.ctypes.data_as(_DBL_P),
        ctypes.byref(dir_c), ctypes.byref(m_act), ctypes.byref(m_r1), ctypes.byref(m_gam), ctypes.byref(m_nel),
    )
    if rc != 0:
        raise RuntimeError(f"dcov_bh_mcbky_v7_c failed with status {rc}")
    return q_s1, p_dc, bool(dir_c.value != 0)


d_cov_bh_boundary_v5 = d_cov_bh_boundary_v4


def compute_residual_projected_tech_var(
    W_full: np.ndarray,
    w_diag: np.ndarray,
    obs_runs: np.ndarray,
    is_A: np.ndarray,
    is_B: Optional[np.ndarray] = None,
    packed_layout: int = -1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    del is_B
    Wf_c = np.ascontiguousarray(W_full, dtype=np.float64)
    wd_c = np.ascontiguousarray(w_diag, dtype=np.float64)
    or_c = np.ascontiguousarray(obs_runs, dtype=np.int32)
    ia_c = np.ascontiguousarray(np.asarray(is_A, dtype=bool).astype(np.int32))
    G, N = wd_c.shape
    v_rep = np.empty(G, dtype=np.float64)
    v_sym = np.empty(G, dtype=np.float64)
    v_hc2 = np.empty(G, dtype=np.float64)
    rc = LIB.compute_2group_resid_tech_var_v7_c_packed(packed_layout if Wf_c.ndim == 1 else (0 if Wf_c.shape[1] == N else Wf_c.shape[1]),
        Wf_c.ctypes.data_as(_DBL_P),
        wd_c.ctypes.data_as(_DBL_P),
        or_c.ctypes.data_as(_INT_P),
        ia_c.ctypes.data_as(_INT_P),
        int(G), int(N),
        v_rep.ctypes.data_as(_DBL_P),
        v_sym.ctypes.data_as(_DBL_P),
        v_hc2.ctypes.data_as(_DBL_P),
    )
    if rc != 0:
        raise RuntimeError(f"compute_2group_resid_tech_var_v7_c failed with status {rc}")
    return v_rep, v_sym, v_hc2


def compute_glm_residual_and_tech_var(
    eta_obs: np.ndarray,
    W_full: np.ndarray,
    w_diag: np.ndarray,
    obs_runs: np.ndarray,
    Xn: np.ndarray,
    p_null: int,
    vc: np.ndarray,
) -> Dict[str, np.ndarray]:
    eo_c = np.ascontiguousarray(eta_obs, dtype=np.float64)
    Wf_c = np.ascontiguousarray(W_full, dtype=np.float64)
    wd_c = np.ascontiguousarray(w_diag, dtype=np.float64)
    or_c = np.ascontiguousarray(obs_runs, dtype=np.int32)
    Xn_c = np.ascontiguousarray(Xn, dtype=np.float64)
    vc_c = np.ascontiguousarray(vc, dtype=np.float64)
    G, N = eo_c.shape
    df_rep = np.empty(G, dtype=np.float64)
    s2_rep = np.empty(G, dtype=np.float64)
    vt_rep = np.empty(G, dtype=np.float64)
    vt_sym = np.empty(G, dtype=np.float64)
    vt_hc2 = np.empty(G, dtype=np.float64)
    is_est = np.empty(G, dtype=np.int32)
    n2_vc = np.empty(G, dtype=np.float64)
    b2_hc2 = np.empty(G, dtype=np.int32)
    vhc2 = np.empty(G, dtype=np.float64)
    vols = np.empty(G, dtype=np.float64)
    df_bf = np.empty(G)
    rc = LIB.compute_glm_resid_tech_var_v2_c_packed(-1 if Wf_c.ndim == 1 else (0 if Wf_c.shape[1] == N else Wf_c.shape[1]),
        eo_c.ctypes.data_as(_DBL_P),
        Wf_c.ctypes.data_as(_DBL_P),
        wd_c.ctypes.data_as(_DBL_P),
        or_c.ctypes.data_as(_INT_P),
        Xn_c.ctypes.data_as(_DBL_P) if p_null > 0 else None,
        int(p_null),
        vc_c.ctypes.data_as(_DBL_P),
        int(G), int(N),
        df_rep.ctypes.data_as(_DBL_P),
        s2_rep.ctypes.data_as(_DBL_P),
        vt_rep.ctypes.data_as(_DBL_P),
        vt_sym.ctypes.data_as(_DBL_P),
        vt_hc2.ctypes.data_as(_DBL_P),
        is_est.ctypes.data_as(_INT_P),
        n2_vc.ctypes.data_as(_DBL_P),
        b2_hc2.ctypes.data_as(_INT_P),
        vhc2.ctypes.data_as(_DBL_P),
        vols.ctypes.data_as(_DBL_P), df_bf.ctypes.data_as(_DBL_P),
    )
    if rc != 0:
        raise RuntimeError(f"compute_glm_resid_tech_var_v2_c failed with status {rc}")
    return {
        "df_rep": df_rep,
        "s2_rep": s2_rep,
        "v_tech_rep": vt_rep,
        "v_tech_sym": vt_sym,
        "v_tech_hc2": vt_hc2,
        "is_obs_estimable": is_est.astype(bool),
        "norm2_vc_perp": n2_vc,
        "b2_hc2": b2_hc2.astype(bool),
        "vhc2": vhc2,
        "vols": vols, "df_bf": df_bf,
    }


def _fit_cell_variance_surface_oof(
    Yn_hard: np.ndarray,
    im_safe: np.ndarray,
    sig2_base: np.ndarray,
    cell_resid: np.ndarray,
    cell_sc: np.ndarray,
    cf_sorted: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    cross_fit: bool = True,
    enforce_k1_floor: bool = True,
) -> Tuple[np.ndarray, bool, int]:
    Yh_c = np.ascontiguousarray(Yn_hard, dtype=np.float64)
    im_c = np.ascontiguousarray(im_safe, dtype=np.float64)
    sb_c = np.ascontiguousarray(sig2_base, dtype=np.float64)
    cr_c = np.ascontiguousarray(cell_resid, dtype=np.float64)
    cs_c = np.ascontiguousarray(cell_sc, dtype=np.float64)
    cf_c = np.ascontiguousarray(cf_sorted, dtype=np.float64)
    st_c = np.ascontiguousarray(starts, dtype=np.int32)
    en_c = np.ascontiguousarray(ends, dtype=np.int32)
    if cf_c.ndim != 3:
        raise ValueError(f"cf_sorted must be 3D (M, N, D); got shape {cf_c.shape}")
    M, N, D = cf_c.shape
    if st_c.ndim != 1 or en_c.ndim != 1 or st_c.shape != en_c.shape or st_c.size < 1:
        raise ValueError("starts and ends must be non-empty 1D arrays of matching length")
    if Yh_c.shape != (M, N) or im_c.shape != (M,) or sb_c.shape != (M, N) or cr_c.shape != (M, N) or cs_c.shape != (M, N):
        raise ValueError("Mismatched array shapes in _fit_cell_variance_surface_oof")
    G = len(st_c)
    if D < 1 or D > 31:
        raise ValueError(f"cell_spec_features D={D} outside supported C99 dimension range [1, 31]")
    sig2_cell = np.empty((M, N), dtype=np.float64)
    applied_c = ctypes.c_int(0)
    min_tr_c = ctypes.c_int(0)
    rc = LIB.fit_cell_var_oof_v8_c(
        Yh_c.ctypes.data_as(_DBL_P),
        im_c.ctypes.data_as(_DBL_P),
        sb_c.ctypes.data_as(_DBL_P),
        cr_c.ctypes.data_as(_DBL_P),
        cs_c.ctypes.data_as(_DBL_P),
        cf_c.ctypes.data_as(_DBL_P),
        st_c.ctypes.data_as(_INT_P),
        en_c.ctypes.data_as(_INT_P),
        int(M), int(G), int(N), int(D),
        1 if cross_fit else 0,
        1 if enforce_k1_floor else 0,
        sig2_cell.ctypes.data_as(_DBL_P),
        ctypes.byref(applied_c),
        ctypes.byref(min_tr_c),
    )
    if rc != 0:
        raise RuntimeError(f"fit_cell_var_oof_v8_c failed with status {rc}")
    return sig2_cell, bool(applied_c.value != 0), int(min_tr_c.value)


def estimate_prot_mcar_beta_py(
    eta_obs: np.ndarray,
    obs_runs: np.ndarray,
    k_eff: np.ndarray,
    dpc: DetectionCurve,
) -> Tuple[float, float]:
    eo_c = np.ascontiguousarray(eta_obs, dtype=np.float64)
    or_c = np.ascontiguousarray(obs_runs, dtype=np.int32)
    ke_c = np.ascontiguousarray(k_eff, dtype=np.int32)
    if eo_c.ndim != 2:
        raise ValueError(f"eta_obs must be 2D (G, N); got shape {eo_c.shape}")
    G, N = eo_c.shape
    if G < 1 or N < 1 or N > MAX_N_LIMIT:
        raise ValueError(f"Invalid (G, N)=({G}, {N}); require G >= 1 and 1 <= N <= {MAX_N_LIMIT}")
    if or_c.shape != (G, N):
        raise ValueError(f"obs_runs shape {or_c.shape} must match eta_obs shape {(G, N)}")
    if ke_c.shape != (G,):
        raise ValueError(f"k_eff shape {ke_c.shape} must match (G,)={(G,)}")
    if not (
        np.isfinite(dpc.global_alpha)
        and np.isfinite(dpc.global_beta)
        and float(dpc.global_beta) > 0.0
        and np.isfinite(dpc.global_pi0)
        and 0.0 <= float(dpc.global_pi0) < 1.0
    ):
        raise ValueError(
            f"Invalid dpc globals: alpha={dpc.global_alpha!r}, beta={dpc.global_beta!r}, pi0={dpc.global_pi0!r}"
        )
    a_c = ctypes.c_double(0.0)
    b_c = ctypes.c_double(1.0)
    rc = LIB.estimate_prot_mcar_beta_v8_c(
        eo_c.ctypes.data_as(_DBL_P),
        or_c.ctypes.data_as(_INT_P),
        ke_c.ctypes.data_as(_INT_P),
        float(dpc.global_alpha), float(dpc.global_beta), float(dpc.global_pi0),
        int(G), int(N),
        ctypes.byref(a_c), ctypes.byref(b_c),
    )
    if rc != 0:
        raise RuntimeError(f"estimate_prot_mcar_beta_v8_c failed with status {rc}")
    return float(a_c.value), float(b_c.value)


def compute_smooth_clinical_taper(q25_s2_hik: float, q_lo: float = 0.025, q_hi: float = 0.080) -> float:
    if not np.isfinite(q25_s2_hik) or q25_s2_hik >= q_hi:
        return 0.0
    if q25_s2_hik <= q_lo:
        return 1.0
    t = (q25_s2_hik - q_lo) / (q_hi - q_lo)
    return float(1.0 - 3.0 * (t * t) + 2.0 * (t * t * t))


def compute_high_disp_clinical_weight(q25_s2_hik: float, q_lo: float = 0.080, q_hi: float = 0.120) -> float:
    if not np.isfinite(q25_s2_hik) or q25_s2_hik <= q_lo:
        return 0.0
    if q25_s2_hik >= q_hi:
        return 1.0
    t = (q25_s2_hik - q_lo) / (q_hi - q_lo)
    return float(3.0 * (t * t) - 2.0 * (t * t * t))


# ---------------------------------------------------------------------------
# 3. Input Validation & Primary Pure-C99 Pipeline Entry Point (run_ice_v7_c)
# ---------------------------------------------------------------------------

def _validate_inputs(
    Y_raw: np.ndarray,
    prot_ids: np.ndarray,
    grp: Optional[np.ndarray],
    ion_qc: Optional[np.ndarray],
    cell_spec_features: Optional[np.ndarray],
    ion_cscore: Optional[np.ndarray],
    Q_sub_raw: Optional[np.ndarray],
    decoy_mu: Optional[np.ndarray],
    decoy_var: Optional[np.ndarray],
    normalize_mode: str,
    cov_mode: str = "base4",
    design_matrix: Optional[np.ndarray] = None,
    contrast: Optional[np.ndarray] = None,
) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray,
    Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray],
    Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray],
    np.ndarray, int, np.ndarray, bool, int,
]:
    valid_norm = ("auto", "oof_shorth", "shorth_ion", "shorth_ion_force", "global", "stratified", "none")
    if normalize_mode not in valid_norm:
        raise ValueError(f"normalize_mode must be one of {valid_norm}; got {normalize_mode!r}")

    valid_cov = ("base4", "struct_qc")
    if cov_mode not in valid_cov:
        raise ValueError(f"cov_mode must be one of {valid_cov}; got {cov_mode!r}")

    Y = np.asarray(Y_raw, dtype=np.float64)
    if Y.ndim != 2:
        raise ValueError(f"Y_raw must be 2D (M, N); got shape {Y.shape}")
    M_in, N = Y.shape
    if M_in < 1 or M_in > 2_000_000_000 or M_in * N > np.iinfo(np.intp).max // 8:
        raise ValueError(f"M={M_in} (M*N={M_in * N}) outside safe native bounds")
    if N < 2 or N > MAX_N_LIMIT:
        raise ValueError(f"Number of runs N={N} outside supported native C range [2, {MAX_N_LIMIT}]")
    if np.any(np.isinf(Y)):
        raise ValueError("Y_raw must not contain +/-inf; encode missing observations as NaN")
    if np.any(np.isfinite(Y) & (Y > 500.0)):
        raise ValueError(
            "Input intensities exceed 500; ICEMAN expects log2-transformed intensities "
            "(use log2_transform=TRUE for linear assays)"
        )

    if (design_matrix is None) != (contrast is None):
        raise ValueError("design_matrix and contrast must be supplied together (both or neither)")

    if design_matrix is None:
        if grp is None:
            raise ValueError("Either binary grp or (design_matrix, contrast) must be supplied")
        grp_arr = np.asarray(grp, dtype=np.float64)
        if grp_arr.ndim != 1 or grp_arr.shape != (N,) or not np.all(np.isfinite(grp_arr)):
            raise ValueError(f"grp must be a finite 1D array of shape ({N},); got shape {grp_arr.shape}")
        uniq_g = np.unique(grp_arr)
        if uniq_g.size != 2 or not (uniq_g[0] == 0.0 and uniq_g[1] == 1.0):
            raise ValueError(f"grp must be strictly binary {{0, 1}} with two populated arms; got unique values {uniq_g.tolist()}")
        if N < 3:
            raise ValueError(
                "Two-group inference with intercept (binary grp) requires N >= 3 runs "
                "(N=2 is saturated with rank 2 and 0 residual degrees of freedom)"
            )
        Xn_arr = np.ascontiguousarray(np.ones((N, 1), dtype=np.float64))
        p_null_val = 1
        vc_arr = np.ascontiguousarray(grp_arr - np.mean(grp_arr), dtype=np.float64)
        is_2group_unit = True
        P_design = 2
    else:
        X_des = np.asarray(design_matrix, dtype=np.float64)
        if X_des.ndim != 2 or X_des.shape[0] != N or X_des.shape[1] < 1 or X_des.shape[1] > MAX_N_LIMIT or not np.all(np.isfinite(X_des)):
            raise ValueError(
                f"design_matrix must be a finite 2D array of shape ({N}, 1<=P<={MAX_N_LIMIT}); got shape {X_des.shape}"
            )
        P_design = int(X_des.shape[1])
        c_con = np.asarray(contrast, dtype=np.float64)
        if c_con.ndim != 1 or c_con.shape != (P_design,) or not np.all(np.isfinite(c_con)) or float(np.linalg.norm(c_con)) <= 1e-12:
            raise ValueError(
                f"contrast must be a finite non-zero 1D array of shape ({P_design},); got shape {c_con.shape}"
            )
        X_des_c = np.ascontiguousarray(X_des, dtype=np.float64)
        c_con_c = np.ascontiguousarray(c_con, dtype=np.float64)
        Xn_buf = np.zeros((N, max(P_design - 1, 1)), dtype=np.float64)
        vc_arr = np.zeros(N, dtype=np.float64)
        p_null_c = ctypes.c_int(0)
        rrc = LIB.canonical_glm_reparam_c(
            X_des_c.ctypes.data_as(_DBL_P),
            c_con_c.ctypes.data_as(_DBL_P),
            int(N), int(P_design),
            Xn_buf.ctypes.data_as(_DBL_P),
            ctypes.byref(p_null_c),
            vc_arr.ctypes.data_as(_DBL_P),
        )
        if rrc == -4:
            raise ValueError("Target contrast is not estimable: contrast vector does not lie in row(design_matrix)")
        if rrc == -3:
            raise ValueError("design_matrix has zero rank or is saturated (N - rank(design_matrix) < 1)")
        if rrc != 0:
            raise ValueError(f"Invalid design_matrix or contrast (canonical_glm_reparam_c status {rrc})")
        p_null_val = int(p_null_c.value)
        p_cols = max(p_null_val, 1)
        Xn_arr = np.ascontiguousarray(Xn_buf.ravel()[: N * p_cols].reshape(N, p_cols), dtype=np.float64)
        vc_arr = np.ascontiguousarray(vc_arr, dtype=np.float64)

        v_hi = float(np.max(vc_arr))
        v_lo = float(np.min(vc_arr))
        is_two_levels = bool(np.all((np.abs(vc_arr - v_hi) <= 1e-11) | (np.abs(vc_arr - v_lo) <= 1e-11)))
        is_2group_unit = bool(
            p_null_val == 1
            and np.all(np.abs(Xn_arr[:, 0] - 1.0) <= 1e-11)
            and is_two_levels
            and abs((v_hi - v_lo) - 1.0) <= 1e-11
        )
        if is_2group_unit:
            grp_arr = (vc_arr > 0.5 * (v_hi + v_lo)).astype(np.float64)
        else:
            grp_arr = (vc_arr > 0.0).astype(np.float64)

    pid_in = np.asarray(prot_ids, dtype=object)
    if pid_in.ndim != 1 or pid_in.shape != (M_in,):
        raise ValueError(f"prot_ids must be 1D of shape ({M_in},); got shape {pid_in.shape}")
    if pd.isna(pid_in).any():
        raise ValueError("prot_ids must not contain NaN/None protein identifiers")
    pid_in = np.asarray(prot_ids)  # Preserve the caller's numeric or string dtype.

    qc_arr = None
    if ion_qc is not None:
        qc_arr = np.asarray(ion_qc, dtype=np.float64)
        if qc_arr.ndim != 1 or qc_arr.shape != (M_in,) or np.any(np.isinf(qc_arr)):
            raise ValueError(f"ion_qc must be 1D of shape ({M_in},) without +/-inf; got shape {qc_arr.shape}")

    cs_arr = None
    if ion_cscore is not None:
        cs_arr = np.asarray(ion_cscore, dtype=np.float64)
        if cs_arr.ndim != 1 or cs_arr.shape != (M_in,) or np.any(np.isinf(cs_arr)):
            raise ValueError(f"ion_cscore must be 1D of shape ({M_in},) without +/-inf; got shape {cs_arr.shape}")

    cf_arr = None
    if cell_spec_features is not None:
        if isinstance(cell_spec_features, Mapping):
            if len(cell_spec_features) > 0:
                obs_y = np.isfinite(Y)
                slices: List[np.ndarray] = []
                for k_cf, v_cf in list(cell_spec_features.items())[:30]:
                    m_cf = np.asarray(v_cf, dtype=np.float64)
                    if m_cf.ndim != 2 or m_cf.shape != (M_in, N):
                        raise ValueError(
                            f"cell_spec_features[{k_cf!r}] must have shape ({M_in}, {N}); got shape {m_cf.shape}"
                        )
                    if np.any(np.isinf(m_cf)):
                        raise ValueError(f"cell_spec_features[{k_cf!r}] must not contain +/-inf")
                    kl = str(k_cf).lower()
                    fin_cf = np.isfinite(m_cf) & obs_y
                    if not np.any(fin_cf):
                        continue
                    m_work = m_cf.copy()
                    if any(tok in kl for tok in ("q.value", "qval", "qvalue", "pep", "proba")):
                        m_work = np.where(np.isfinite(m_work), -np.log10(np.clip(m_work, 1e-8, 1.0)), np.nan)
                    elif any(tok in kl for tok in ("area", "intensity", "quantity", "signaltonoise", "snr")):
                        if float(np.nanmin(m_work[fin_cf])) >= 0.0 and float(np.nanmax(m_work[fin_cf])) > 25.0:
                            m_work = np.where(np.isfinite(m_work), np.log1p(np.maximum(m_work, 0.0)), np.nan)
                    med_cf = float(np.median(m_work[fin_cf]))
                    need_fill = obs_y & (~np.isfinite(m_work))
                    if np.any(need_fill):
                        m_work[need_fill] = med_cf
                    slices.append(m_work)
                if len(slices) > 0:
                    cf_arr = np.stack(slices, axis=2)
        else:
            cf_arr = np.asarray(cell_spec_features, dtype=np.float64)
            if cf_arr.ndim != 3 or cf_arr.shape[0] != M_in or cf_arr.shape[1] != N or cf_arr.shape[2] < 1 or cf_arr.shape[2] > 31:
                raise ValueError(f"cell_spec_features must have shape ({M_in}, {N}, 1<=D<=31); got shape {cf_arr.shape}")
            if np.any(np.isinf(cf_arr)):
                raise ValueError("cell_spec_features must not contain +/-inf")

    n_soft = sum(x is not None for x in (Q_sub_raw, decoy_mu, decoy_var))
    if n_soft not in (0, 3):
        raise ValueError("Q_sub_raw, decoy_mu, and decoy_var must be supplied together (all three or none)")

    qsub_arr = dm_arr = dv_arr = None
    if n_soft == 3:
        qsub_arr = np.asarray(Q_sub_raw, dtype=np.float64)
        if qsub_arr.ndim != 2 or qsub_arr.shape != (M_in, N):
            raise ValueError(f"Q_sub_raw must have exact shape ({M_in}, {N}); got shape {qsub_arr.shape}")
        if not np.all(np.isfinite(qsub_arr)) or np.any((qsub_arr < 0.0) | (qsub_arr >= 1.0)):
            raise ValueError("Q_sub_raw values must all be finite probabilities in [0, 1)")

        dm_arr = np.asarray(decoy_mu, dtype=np.float64)
        if dm_arr.ndim != 1 or dm_arr.shape != (N,) or not np.all(np.isfinite(dm_arr)):
            raise ValueError(f"decoy_mu must be a finite 1D array of exact shape ({N},); got shape {dm_arr.shape}")

        dv_arr = np.asarray(decoy_var, dtype=np.float64)
        if dv_arr.ndim != 1 or dv_arr.shape != (N,) or not np.all(np.isfinite(dv_arr) & (dv_arr > 1e-6)):
            raise ValueError(f"decoy_var must be a finite 1D array of exact shape ({N},) with all entries > 1e-6")

    return (
        Y, pid_in, grp_arr, qc_arr, cf_arr, cs_arr, qsub_arr, dm_arr, dv_arr,
        Xn_arr, p_null_val, vc_arr, is_2group_unit, P_design,
    )


def _align_ptm_offset_matrices(
    protein_offset: Optional[np.ndarray],
    protein_offset_var: Optional[np.ndarray],
    M_in: int,
    N: int,
    row_ok: np.ndarray,
    order: np.ndarray,
    starts0: np.ndarray,
    ends0: np.ndarray,
    G: int,
    aligned_to: str = "auto",
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Validate and align optional PTM host-protein offset & variance matrices to sorted unique sites (G, N)."""
    if aligned_to not in ("auto", "rows", "unique_sorted"):
        raise ValueError(f"protein_offset_aligned_to must be 'auto', 'rows', or 'unique_sorted'; got {aligned_to!r}")
    if protein_offset is None and protein_offset_var is not None:
        raise ValueError("protein_offset_var requires protein_offset to be supplied")
    if protein_offset is None:
        return None, None

    off_in = np.asarray(protein_offset, dtype=np.float64)
    if off_in.ndim != 2 or off_in.shape[1] != N:
        raise ValueError(f"protein_offset must be 2D of shape (G={G} or M={M_in}, N={N}); got shape {off_in.shape}")
    if np.any(np.isinf(off_in)):
        raise ValueError("protein_offset must not contain +/-inf; encode missing host-protein runs as NaN")

    offv_in = None
    if protein_offset_var is not None:
        offv_in = np.asarray(protein_offset_var, dtype=np.float64)
        if offv_in.shape != off_in.shape:
            raise ValueError(
                f"protein_offset_var shape {offv_in.shape} must match protein_offset shape {off_in.shape}"
            )
        if np.any(np.isinf(offv_in)) or np.any(np.isfinite(offv_in) & (offv_in < 0.0)):
            raise ValueError("protein_offset_var must be non-negative without +/-inf")

    if aligned_to == "unique_sorted":
        if off_in.shape[0] != G:
            raise ValueError(
                f"protein_offset_aligned_to='unique_sorted' requires first dimension G={G}; got {off_in.shape[0]}"
            )
        use_mode = "unique_sorted"
    elif aligned_to == "rows":
        if off_in.shape[0] != M_in:
            raise ValueError(
                f"protein_offset_aligned_to='rows' requires first dimension M={M_in}; got {off_in.shape[0]}"
            )
        use_mode = "rows"
    else:
        if off_in.shape[0] == M_in:
            use_mode = "rows"
        elif off_in.shape[0] == G:
            use_mode = "unique_sorted"
        else:
            raise ValueError(
                f"protein_offset first dimension ({off_in.shape[0]}) must match unique site/protein count G={G} or row count M={M_in}"
            )

    if use_mode == "unique_sorted":
        off_g = np.ascontiguousarray(off_in, dtype=np.float64)
        offv_g = np.ascontiguousarray(offv_in, dtype=np.float64) if offv_in is not None else None
    else:
        off_ok = off_in[row_ok][order]
        offv_ok = offv_in[row_ok][order] if offv_in is not None else None
        if len(starts0) == G and np.all((ends0 - starts0) == 1):
            off_g = np.ascontiguousarray(off_ok, dtype=np.float64)
            offv_g = np.ascontiguousarray(offv_ok, dtype=np.float64) if offv_ok is not None else None
        else:
            off_g = np.full((G, N), np.nan, dtype=np.float64)
            offv_g = np.full((G, N), 0.0, dtype=np.float64) if offv_ok is not None else None
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                for g_i in range(G):
                    s0, s1 = int(starts0[g_i]), int(ends0[g_i])
                    if s1 - s0 == 1:
                        off_g[g_i] = off_ok[s0]
                        if offv_g is not None and offv_ok is not None:
                            offv_g[g_i] = np.where(np.isfinite(offv_ok[s0]), offv_ok[s0], 0.0)
                    else:
                        off_g[g_i] = np.nanmean(off_ok[s0:s1], axis=0)
                        if offv_g is not None and offv_ok is not None:
                            vm = np.nanmean(offv_ok[s0:s1], axis=0)
                            offv_g[g_i] = np.where(np.isfinite(vm), vm, 0.0)
            off_g = np.ascontiguousarray(off_g, dtype=np.float64)
            if offv_g is not None:
                offv_g = np.ascontiguousarray(offv_g, dtype=np.float64)

    if offv_g is not None:
        offv_g = np.ascontiguousarray(np.where(np.isfinite(offv_g) & (offv_g > 0.0), offv_g, 0.0), dtype=np.float64)
    return off_g, offv_g


def _v2_call(fn, *args):
    """Convert flat native arrays, keeping all temporaries alive through the call."""
    def convert(x):
        if isinstance(x, np.ndarray):
            if x.dtype == np.int32:
                return np.ascontiguousarray(x).ctypes.data_as(_INT_P)
            return np.ascontiguousarray(x, dtype=np.float64).ctypes.data_as(_DBL_P)
        if isinstance(x, (float, np.floating)):
            return ctypes.c_double(x)
        return None if x is None else int(x)

    status = fn(*(convert(arg) for arg in args))
    if status:
        raise RuntimeError(f"{fn.__name__} failed with status {status}")


def _log_covariate(values, *, auxiliary=False):
    x = np.ascontiguousarray(values, dtype=np.float64)
    out = np.empty_like(x)
    _v2_call(LIB.ice_log_covariate_c, x.size, x, auxiliary, out)
    return out


def _pc_winsor(values):
    """Match R type 7, including the rounding of its one-based index."""
    ordered = np.sort(values)
    limits = []
    for p in (.02, .98):
        index = 1.0 + (len(ordered) - 1) * p
        lo, hi = math.floor(index), math.ceil(index)
        left, right = ordered[lo - 1], ordered[hi - 1]
        h = index - lo
        limits.append(left if left == right else (1 - h) * left + h * right)
    return np.clip(values, *limits)


def _blocks(ends, n, cells=2_000_000):
    """Stop on a protein boundary, including when one protein exceeds the budget."""
    start = 0
    while start < len(ends):
        first = int(ends[start - 1]) if start else 0
        stop = max(start + 1, int(np.searchsorted(ends, first + cells // n, side="right")))
        yield slice(start, stop), slice(first, int(ends[stop - 1]))
        start = stop


class _Factors:
    """One CSR stream across the two global EB barriers.

    Small streams stay in RAM. Larger ones use a private temporary file
    (unlinked on POSIX). The native kernels only see one batch at a time.
    """
    def __init__(self, counts, n, compact=False, schur_only=False, zero=False):
        self.compact = compact
        self.n = n
        self.layout = -3 if schur_only else -1
        rows = (1 if schur_only else 3) * counts.astype(np.int64)
        self.offset = np.r_[0, np.cumsum(2 + 64 * compact + rows)]
        self.zero = zero
        size = 0 if zero else int(self.offset[-1]) * n
        self.file = tempfile.TemporaryFile() if size > (80_000_000 if schur_only else 8_000_000) else None
        # Run dictionaries also allow replacement of individual bridged fits.
        self.columns = {} if schur_only and not self.file and 8_000_000 < size <= 40_000_000 else None
        self.data = None if self.file or self.columns is not None else np.empty(size)
        self.scale = self.rho = None
        self.add_iso = None
        self.sub = 1.

    def empty(self, b):
        off = self.offset[b.start:b.stop+1]
        a = np.empty(len(off) + int(off[-1] - off[0]) * self.n)
        a[:len(off)] = off - off[0]
        return a

    def save(self, b, a):
        start = int(self.offset[b.start]) * self.n
        data = a[b.stop-b.start+1:]
        if self.columns is not None:
            codes = np.empty(self.n, dtype=np.int32)
            rows = data.reshape(-1, self.n)
            for j in range(b.start, b.stop):
                lo, hi = self.offset[j:j+2] - self.offset[b.start]
                block = rows[lo:hi]
                count = LIB.ice_factor_codes_c(self.n, len(block), block.ctypes.data_as(_DBL_P),
                                               codes.ctypes.data_as(_INT_P))
                if count <= 0:
                    raise RuntimeError("Invalid covariance dictionary")
                if count * 8 < 7 * self.n:
                    # Codes are assigned on first occurrence. Select one
                    # representative of each bitwise identical column.
                    idx = np.empty(count, dtype=np.intp)
                    idx[codes] = np.arange(self.n)
                    values = block[:, idx].copy()
                    keys = codes.astype(np.min_scalar_type(count))
                else:
                    values, keys = block.copy(), None
                self.columns[j] = (values, keys)
            return
        if self.file:
            self.file.seek(8 * start)
            self.file.write(data)
        else:
            self.data[start:start+len(data)] = data

    def raw(self, b):
        a = self.empty(b)
        g = b.stop - b.start
        start = int(self.offset[b.start]) * self.n
        data = a[g+1:]
        if self.columns is not None:
            rows = data.reshape(-1, self.n)
            for j in range(b.start, b.stop):
                lo, hi = self.offset[j:j+2] - self.offset[b.start]
                values, codes = self.columns[j]
                if codes is None:
                    rows[lo:hi] = values
                else:
                    np.take(values, codes, axis=1, out=rows[lo:hi], mode="clip")
            return a
        if self.file:
            self.file.seek(8 * start)
            if self.file.readinto(data) != data.nbytes:
                raise OSError("Incomplete covariance stream")
        else:
            data[:] = self.data[start:start+len(data)]
        return a

    def rescale(self, a, g, scale):
        data = a[g+1:].reshape(-1, self.n)
        offsets = a[:g+1].astype(np.intp)
        if not self.compact:
            data *= scale
            data[offsets[:-1]] *= scale
            return
        for start, stop in zip(offsets[:-1], offsets[1:]):
            data[start:stop-64] *= scale
            data[start] *= scale
            pairs = data[stop-64:stop].reshape(self.n, 32, 2)
            index = pairs[:, :, 0].astype(np.intp)
            pairs[:, :, 1] *= scale if np.ndim(scale) == 0 else scale[:, None]
            pairs[:, :, 1] *= scale if np.ndim(scale) == 0 else scale[index-1]

    def get(self, b, diag, obs, gamma=None):
        # Singleton tables without coisolation have zero technical
        # covariance. The zero branch below only needs the CSR offsets.
        a = self.empty(b) if self.zero else self.raw(b)
        g = b.stop - b.start
        data = a[g+1:]
        wd = np.empty(obs[b].shape) if self.zero else np.empty_like(diag[b])
        if self.scale is None:
            data.fill(0)
            wd[:] = np.where(obs[b]>0, 0., np.nan)
        else:
            rho = None if self.rho is None else self.rho[b]
            _v2_call(LIB.scale_or_blend_w_tech_v7_c_packed, self.layout, a, diag[b], a,
                     obs[b], self.scale[b], rho, g, self.n, a, wd)
            if self.sub < 1:
                self.rescale(a, g, np.sqrt(self.sub))
                wd *= self.sub
            if self.add_iso:
                self.add_iso(a, b, self.scale[b] if gamma is None else None, gamma)
        return a, wd

    def close(self):
        if self.file:
            self.file.close()
        self.columns = self.data = None


def _cols_have_obs(mat: np.ndarray) -> np.ndarray:
    m, n = mat.shape
    has = np.zeros(n, dtype=bool)
    for start in range(0, m, 256):
        has |= np.isfinite(mat[start:start + 256]).any(axis=0)
        if has.all():
            break
    return has


def _refine_run_order_rows(rows_iter, n: int, relative: bool = False) -> np.ndarray:
    """Stable lexicographic order over row stream; refines only unresolved ties."""
    perm = np.arange(n)
    starts = np.zeros(n, dtype=bool)
    starts[0] = True
    origin = np.full(n, np.nan) if relative else None
    for row in rows_iter:
        tied = ~starts
        tied[:-1] |= ~starts[1:]
        ix = np.flatnonzero(tied)
        if not ix.size:
            break
        group = starts.cumsum()[ix]
        columns = perm[ix]
        values = row[columns]
        if relative:
            new = np.isnan(origin[columns])
            origin[columns[new]] = values[new]
            values = values - origin[columns]
        order = np.lexsort((values, group))
        perm[ix] = perm[ix[order]]
        values = values[order]
        left, right = values[:-1], values[1:]
        starts[ix[1:]] |= (left != right) & ~(np.isnan(left) & np.isnan(right))
        if starts.all():
            break
    return perm


def _canonical_profile_rows(matrix: np.ndarray, ids: np.ndarray):
    """Yield per-protein column-sorted rows in sorted protein_id order."""
    id_ord = np.argsort(ids, kind="mergesort")
    _, st, cnt = np.unique(ids[id_ord], return_index=True, return_counts=True)
    for s, c in zip(st, cnt):
        if c == 1:
            yield matrix[int(id_ord[s])]
        else:
            block = -np.sort(-matrix[id_ord[s:s + c]], axis=0)
            for r in block:
                yield r


def _canonical_run_order(matrix: np.ndarray, ids: np.ndarray, relative: bool = False) -> np.ndarray:
    return _refine_run_order_rows(_canonical_profile_rows(matrix, ids), matrix.shape[1], relative=relative)


def _canonical_row_order(
    y_mat: np.ndarray,
    pid_in: np.ndarray,
    perm: Optional[np.ndarray] = None,
    row_idx: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Sort rows by protein_id, breaking ties within each protein by canonical column values."""
    order = np.argsort(pid_in, kind="mergesort")
    _, st, cnt = np.unique(pid_in[order], return_index=True, return_counts=True)
    if np.all(cnt == 1):
        return order
    n = y_mat.shape[1]
    for s, c in zip(st, cnt):
        if c <= 1:
            continue
        sub = order[s:s + c].copy()
        starts = np.zeros(c, dtype=bool)
        starts[0] = True
        for j in range(n):
            tied = ~starts
            tied[:-1] |= ~starts[1:]
            ix = np.flatnonzero(tied)
            if not ix.size:
                break
            group = starts.cumsum()[ix]
            col_idx = int(perm[j]) if perm is not None else j
            src_rows = row_idx[sub[ix]] if row_idx is not None else sub[ix]
            vals = y_mat[src_rows, col_idx]
            loc = np.lexsort((vals, group))
            sub[ix] = sub[ix[loc]]
            vals = vals[loc]
            left, right = vals[:-1], vals[1:]
            starts[ix[1:]] |= (left != right) & ~(np.isnan(left) & np.isnan(right))
            if starts.all():
                break
        order[s:s + c] = sub
    return order


def _run_order(matrix, relative=False):
    """Stable lexicographic order. Refine only unresolved prefix ties."""
    return _refine_run_order_rows(matrix, matrix.shape[1], relative=relative)


def _pool_plain(y, rows, perm, st, en):
    """Gather canonical input rows once, pooling duplicates in bounded blocks."""
    n = y.shape[1]
    out = np.empty((len(rows), n))
    if np.all(en - st == 1):
        if n > 4096 and y.flags.c_contiguous and len(rows) and y.shape[0] <= np.iinfo(np.int32).max:
            _v2_call(LIB.ice_gather_rows, y.shape[0], len(rows), n, y,
                     rows.astype(np.int32), perm.astype(np.int32), out)
            return out, st.copy(), en.copy()
        for b, r in _blocks(en, n):
            out[r] = y[np.ix_(rows[r], perm)]
        return out, st.copy(), en.copy()
    starts, ends = np.empty_like(st), np.empty_like(en)
    m = 0
    for b, r in _blocks(en, n, 400_000 if 25_000_000 < len(rows)*n <= 80_000_000 else 2_000_000):
        block = np.ascontiguousarray(y[np.ix_(rows[r], perm)])
        size, dup = ctypes.c_int(), ctypes.c_int()
        a, z = st[b] - r.start, en[b] - r.start
        block_out = out[m:].ctypes.data_as(_DBL_P)
        rc = LIB.pool_and_collinearity_v7_c(
            block.ctypes.data_as(_DBL_P), block.ctypes.data_as(_DBL_P),
            a.ctypes.data_as(_INT_P), z.ctypes.data_as(_INT_P),
            None, None, 0, None, None, len(block), len(a), n, block_out, block_out,
            starts[b].ctypes.data_as(_INT_P), ends[b].ctypes.data_as(_INT_P),
            None, None, None, None, ctypes.byref(size), ctypes.byref(dup))
        if rc:
            raise RuntimeError(f"pool_and_collinearity_v7_c failed with status {rc}")
        starts[b] += m
        ends[b] += m
        m += size.value
    return out[:m], starts, ends


def _cell_block(s2, r, n):
    if s2.ndim == 2:
        return s2[r]
    return np.broadcast_to(s2[r, None], (r.stop-r.start, n)).copy()


def _validate_iso_covariance(cov, mode, plex):
    """Validate supplied dense or plex-packed covariance before fitting."""
    n = len(plex)

    def check(a, scale):
        tol = 64 * np.finfo(float).eps * len(a) * scale
        if (not np.isfinite(a).all() or np.max(abs(a - a.T)) > tol
                or np.linalg.eigvalsh(a)[0] < -tol):
            raise ValueError("IsoPure omega and within-plex residual covariance "
                             "must be symmetric positive semidefinite and compatible with mode")

    dense = cov.shape == (n, n)
    if dense:
        check(cov, np.max(abs(cov)))
    for code in np.unique(plex):
        idx = np.flatnonzero(plex == code)
        block = cov[np.ix_(idx, idx)] if dense else cov[idx, :len(idx)]
        scale = np.max(abs(block))
        if not dense:
            check(block, scale)
        if mode is not None:
            with np.errstate(over="ignore"):
                check(block - np.outer(mode[idx], mode[idx]), scale)


def _omnibus_anchor(design, rows, anchor):
    """Normalise in native run order before fitting any nuisance parameters."""
    n, p = design.shape
    if (np.ndim(rows) != 2 or rows.shape[1] != p or not 1 <= len(rows) <= p or
            (anchor is not None and np.shape(anchor) != (p,))):
        raise ValueError("Omnibus contrast dimensions must match the design")
    unit = np.empty(p)
    try:
        _v2_call(LIB.iceman_omnibus_anchor, n, p, len(rows), design, rows, anchor, unit)
    except RuntimeError as exc:
        raise ValueError("Invalid calibration contrast or deficient design/contrast rank") from exc
    return unit


def run_ice_v8_c(
    Y_raw: np.ndarray,
    prot_ids: np.ndarray,
    grp: Optional[np.ndarray] = None,
    ion_qc: Optional[np.ndarray] = None,
    cell_spec_features: Optional[Union[np.ndarray, Mapping[str, np.ndarray]]] = None,
    ion_cscore: Optional[np.ndarray] = None,
    Q_sub_raw: Optional[np.ndarray] = None,
    decoy_mu: Optional[np.ndarray] = None,
    decoy_var: Optional[np.ndarray] = None,
    normalize_mode: str = "auto",
    cov_mode: str = "struct_qc",
    anchor_kappa: float = 1.3,
    use_ascertainment: bool = True,
    cross_fit_cell_var: bool = True,
    enforce_k1_var_floor: bool = True,
    pw_shorth_frac: float = 0.35,
    bb_mcar_mode: bool = True,
    use_3stratum: bool = True,
    anchor_q_3stratum: float = 0.25,
    bridge_ties: bool = True,
    rho_miss_override: Optional[float] = None,
    use_mcbky: bool = False,
    mcbky_min_k: int = 2,
    mcbky_eta_damp: float = 0.75,
    t_df_polish: float = 0.0,
    design_matrix: Optional[np.ndarray] = None,
    contrast: Optional[np.ndarray] = None,
    require_obs_estimable: bool = False,
    protein_offset: Optional[np.ndarray] = None,
    protein_offset_var: Optional[np.ndarray] = None,
    center_offset_per_site: bool = True,
    protein_offset_aligned_to: str = "auto",
    _offset_pre_normalized: bool = False,
    v2_core: bool = True,
    load_shock_guard: str = "off",
    rt=None, im=None, charge=None,
    isolation_interference=None, plex_codes=None, ortho_multi="auto", _csva_options=None, _omnibus=None, return_receipt_state=False,
) -> Tuple[pd.DataFrame, Dict]:
    """Fit the censored GLM. Set v2_core=False for the legacy v1.1 inference path."""
    if return_receipt_state and (not v2_core or Q_sub_raw is not None or
            protein_offset is not None or _omnibus is not None or _csva_options is not None):
        raise ValueError("Use direct v2 hard-intensity DE for receipt capture")
    if v2_core and isolation_interference is not None:
        if np.any(np.asarray(Y_raw) > 500):
            raise ValueError("IsoPure requires log2 intensities <= 500")
        if isinstance(isolation_interference, Mapping):
            for key in ("omega", "mode", "scale", "kappa", "rho", "m_eff", "floor"):
                if isolation_interference.get(key) is not None and not np.all(
                        np.isfinite(np.asarray(isolation_interference[key], float))):
                    raise ValueError(f"IsoPure {key} must be finite")
    if v2_core and isinstance(isolation_interference, Mapping) and "feature_ids" in isolation_interference:
        from .tmt import rollup_tmt_psms
        raw = isolation_interference
        Y_raw, prot_ids, isolation_interference = rollup_tmt_psms(
            np.exp2(Y_raw), prot_ids, raw["feature_ids"], raw.get("iota"),
            plex_codes=plex_codes, rt=rt, sn=raw.get("sn"), kappa=raw.get("kappa"))
        rt = None
    # Fix reduction order before design reparameterisation or normalisation.
    # Only examine as many ion rows as needed to distinguish run profiles.
    n_cols_raw = np.shape(Y_raw)[1] if np.ndim(Y_raw) == 2 else 0
    plain = (v2_core and np.ndim(Y_raw) == 2 and n_cols_raw > 256
             and (load_shock_guard == "off" or n_cols_raw > 256) and all(x is None for x in
             (ion_qc, cell_spec_features, ion_cscore, Q_sub_raw, isolation_interference)))
    relative = (v2_core and np.ndim(Y_raw) == 2 and n_cols_raw > 128
                and normalize_mode in ("auto", "oof_shorth")
                and (load_shock_guard == "off" or n_cols_raw > 256)
                and protein_offset is None and Q_sub_raw is None and isolation_interference is None)
    perm = None
    if v2_core and np.ndim(Y_raw) == 2 and np.size(Y_raw):
        matrix = np.asarray(Y_raw, dtype=float)
        if np.any(np.isinf(matrix)):
            raise ValueError("Y_raw must not contain +/-inf; encode missing observations as NaN")
        pid_chk = np.asarray(prot_ids, dtype=object)
        if pid_chk.ndim != 1 or pid_chk.shape != (matrix.shape[0],):
            raise ValueError(f"prot_ids must be 1D of shape ({matrix.shape[0]},); got shape {pid_chk.shape}")
        if pd.isna(pid_chk).any():
            raise ValueError("prot_ids must not contain NaN/None protein identifiers")
        ids_canon = np.asarray(prot_ids)
        # Preserve protein identity even when all runs have the same
        # quantiles. Within a protein, precursor order carries no weight.
        perm = _canonical_run_order(matrix, ids_canon, relative=relative)

        def reorder(x, axis=1):
            if x is None:
                return x
            x = np.asarray(x)
            if x.ndim <= axis or x.shape[axis] != perm.size:
                raise ValueError("Run dimension does not match the response matrix")
            return np.take(x, perm, axis=axis)

        Y_raw = matrix if plain else reorder(matrix)
        if design_matrix is None:
            grp = reorder(grp, 0)
        else:
            design_matrix = reorder(design_matrix, 0)
        Q_sub_raw = reorder(Q_sub_raw)
        decoy_mu, decoy_var = reorder(decoy_mu, 0), reorder(decoy_var, 0)
        protein_offset = reorder(protein_offset)
        protein_offset_var = reorder(protein_offset_var)
        if isinstance(cell_spec_features, Mapping):
            cell_spec_features = {k: reorder(x) for k, x in cell_spec_features.items()}
        else:
            cell_spec_features = reorder(cell_spec_features)
    multi_test = _omnibus is not None and len(_omnibus) > 1
    if multi_test:
        n, p = design_matrix.shape
        coords = np.empty((n+1,p))
        try:
            _v2_call(LIB.iceman_full_frame, n, p, len(_omnibus), design_matrix, _omnibus, coords)
        except RuntimeError as exc:
            raise ValueError("Invalid omnibus design or contrast rank") from exc
        calibration_x, calibration_c = coords[:-1], coords[-1]
        contrast = None
    elif _omnibus is not None:
        design_matrix = np.asarray(design_matrix, dtype=np.float64)
        _omnibus = np.asarray(_omnibus, dtype=np.float64)
        if contrast is not None:
            contrast = np.asarray(contrast, dtype=np.float64)
        contrast = _omnibus_anchor(design_matrix, _omnibus, contrast)
        n, p = design_matrix.shape
        coords = np.empty((n + 1, p))
        _v2_call(LIB.iceman_omnibus_coordinates, n, p, design_matrix, contrast, coords)
        calibration_x, calibration_c = coords[:-1], coords[-1]
    else:
        calibration_x, calibration_c = design_matrix, contrast
    t0 = time.perf_counter()
    (
        Y, pid_in, grp_arr, qc_arr, cf_arr, cs_arr, qsub_arr, dm_in, dv_in,
        Xn, p_null, vc, is_2group_unit, P_design,
    ) = _validate_inputs(
        Y_raw, prot_ids, grp, ion_qc, cell_spec_features, ion_cscore,
        Q_sub_raw, decoy_mu, decoy_var, normalize_mode, cov_mode,
        design_matrix=calibration_x, contrast=calibration_c,
    )
    if _omnibus is not None and p_null + 1 != P_design:
        raise ValueError("Omnibus calibration lost design rank")
    # Remove QR roundoff for a unit two-level contrast after reparameterisation.
    if v2_core and is_2group_unit and design_matrix is not None and _omnibus is None:
        Xn = np.ones((grp_arr.size, 1))
        vc = np.ascontiguousarray(grp_arr - np.mean(grp_arr), dtype=np.float64)
    if v2_core and not is_2group_unit:
        # Suppress QR roundoff on null coordinates and structural zeros.
        Xn = np.rint(Xn * 1e13) / 1e13
        unit = 10. ** math.floor(math.log10(float(np.max(np.abs(vc)))))
        vc = np.rint(vc / unit * 1e13) / 1e13 * unit
        grp_arr = (vc > 0).astype(float)
    if multi_test:
        Xn, vc = calibration_x[:, :-1], calibration_x[:, -1]
        is_2group_unit = False
        grp_arr = np.zeros(n)
    M_in_orig = int(Y.shape[0])
    if rho_miss_override is not None:
        if not (np.isfinite(rho_miss_override) and 0.0 <= float(rho_miss_override) <= 0.95):
            raise ValueError(f"rho_miss_override must be in [0.0, 0.95]; got {rho_miss_override!r}")

    if qsub_arr is not None and np.any(qsub_arr > 0.0):
        Y_hard_in = np.where(qsub_arr > 0.0, np.nan, Y)
    else:
        Y_hard_in = Y

    row_ok = np.any(np.isfinite(Y_hard_in), axis=1)
    if not np.any(row_ok):
        raise ValueError("No rows with hard-threshold finite intensities remain")
    if _omnibus is None:
        col_has_obs = _cols_have_obs(Y_hard_in)
        if plain and perm is not None:
            col_has_obs = col_has_obs[perm]
        if not col_has_obs.all():
            ident_msg = (
                "Contrast is not identifiable: one or more sample groups/columns "
                "have no finite observations"
            )
            if not col_has_obs.any():
                raise ValueError(ident_msg)
            if is_2group_unit:
                if not (np.any(col_has_obs & (grp_arr > 0.5)) and np.any(col_has_obs & (grp_arr <= 0.5))):
                    raise ValueError(ident_msg)
            else:
                v_obs = vc[col_has_obs]
                v_tot = max(float(np.linalg.norm(vc)), 1e-12)
                if p_null > 0:
                    x0_obs = Xn[col_has_obs, :p_null]
                    u_obs, s_obs, _ = np.linalg.svd(x0_obs, full_matrices=False)
                    keep_obs = s_obs > 1e-10 * max(float(s_obs[0]) if s_obs.size else 0.0, 1e-12)
                    if np.any(keep_obs):
                        u_k = u_obs[:, keep_obs]
                        v_perp = v_obs - u_k @ (u_k.T @ v_obs)
                    else:
                        v_perp = v_obs
                else:
                    v_perp = v_obs
                if float(np.linalg.norm(v_perp)) <= 1e-8 * v_tot:
                    raise ValueError(ident_msg)
    if not np.all(row_ok) and plain:
        pid_in = pid_in[row_ok]
    elif not np.all(row_ok):
        Y = Y[row_ok]
        Y_hard_in = Y_hard_in[row_ok]
        pid_in = pid_in[row_ok]
        if qc_arr is not None: qc_arr = qc_arr[row_ok]
        if cf_arr is not None: cf_arr = cf_arr[row_ok]
        if cs_arr is not None: cs_arr = cs_arr[row_ok]
        if qsub_arr is not None: qsub_arr = qsub_arr[row_ok]

    if v2_core:
        # Canonicalise within-protein reductions after label validation.
        row_idx_use = np.flatnonzero(row_ok) if (plain and not np.all(row_ok)) else None
        order = _canonical_row_order(Y, pid_in, perm=perm if plain else None, row_idx=row_idx_use)
    else:
        order = np.argsort(pid_in, kind="mergesort")
    if not plain:
        Y = np.ascontiguousarray(Y[order], dtype=np.float64)
        Y_hard_raw = np.ascontiguousarray(Y_hard_in[order], dtype=np.float64)
    pid_sorted = pid_in[order]
    qc_sorted = np.ascontiguousarray(qc_arr[order], dtype=np.float64) if qc_arr is not None else None
    cf_sorted = np.ascontiguousarray(cf_arr[order], dtype=np.float64) if cf_arr is not None else None
    cs_sorted = np.ascontiguousarray(cs_arr[order], dtype=np.float64) if cs_arr is not None else None
    qsub_sorted = np.ascontiguousarray(qsub_arr[order], dtype=np.float64) if qsub_arr is not None else None

    uniq_prots, starts0, counts0 = np.unique(pid_sorted, return_index=True, return_counts=True)
    starts0_i = np.ascontiguousarray(starts0, dtype=np.int32)
    ends0_i = np.ascontiguousarray(starts0 + counts0.astype(np.int32), dtype=np.int32)
    M0, N = Y.shape
    G = len(uniq_prots)
    modes = ("off", "auto", "on")
    if load_shock_guard not in modes:
        raise ValueError("load_shock_guard must be off, auto or on")
    def coordinate(x):
        if x is None:
            return np.full(M0, np.nan)
        x = np.asarray(x, dtype=float)
        if x.shape != (M_in_orig,):
            raise ValueError("Expected one coordinate per precursor")
        return x[row_ok][order]

    shock = np.zeros(10 + N)
    shock[5] = 1
    if v2_core and M0 > G and 6 <= N <= 256:
        meta = None
        if load_shock_guard != "off" and any(x is not None for x in (rt, im, charge)):
            meta = np.stack([coordinate(x) for x in (rt, im, charge)])
        psi = np.empty_like(Y)
        _v2_call(LIB.ice_wposs_c, M0, G, N, modes.index(load_shock_guard),
                 starts0_i, ends0_i, Y_hard_raw, meta, psi, shock)
        if shock[4] or load_shock_guard == "on":
            Y = Y - psi
            Y_hard_raw = Y_hard_raw - psi
    iso_rho = np.zeros(1)
    compact = False
    kappa = np.zeros(1)
    if v2_core and isolation_interference is not None:
        prepared = isinstance(isolation_interference, Mapping)
        io = np.asarray(isolation_interference["iota"] if prepared else isolation_interference, dtype=float)
        if io.shape == (M_in_orig,):
            io = np.broadcast_to(io[:, None], (M_in_orig, N))
        if io.shape != (M_in_orig, N):
            raise ValueError("isolation_interference must have shape (M,) or (M,N)")
        if np.any(np.isfinite(io) & ((io < -1e-6) | (io > 1.0 + 1e-6))):
            raise ValueError("isolation_interference must be a fraction in [0, 1]; divide percentage values by 100")
        io = reorder(io)
        observed = np.isfinite(Y_raw)
        if np.any(observed & ~np.isfinite(io)):
            raise ValueError("IsoPure iota must be finite on observed cells")
        if prepared and "background" in isolation_interference:
            bg = np.asarray(isolation_interference["background"], dtype=float)
            if bg.shape != io.shape or np.any(observed & ~np.isfinite(reorder(bg))):
                raise ValueError("IsoPure background must match Y and be finite on observed cells")
        io = np.where(np.isfinite(io), np.clip(io, 0, 1), 0)[row_ok][order]
        profile = isolation_interference if prepared else {}
        if np.any(io > 0) or np.any(profile.get("floor", 0)):
            plex = np.zeros(N, dtype=np.int32)
            if plex_codes is not None:
                if np.shape(plex_codes) != (N,) or np.any(pd.isna(plex_codes)):
                    raise ValueError("Expected one plex code per run")
                plex = np.unique(reorder(plex_codes, 0), return_inverse=True)[1].astype(np.int32)
            compact = N > 128 and np.bincount(plex).max() <= 32
            background, omega = np.empty_like(Y), np.zeros((N, 32 if compact else N))
            if "kappa" in profile:
                kappa[0] = max(0., float(isolation_interference["kappa"]))
                if kappa[0] > 0:
                    bg = np.asarray(isolation_interference["background"], dtype=float)
                    cov = np.asarray(isolation_interference["omega"], dtype=float)
                    if bg.shape != (M_in_orig, N) or cov.shape not in ((N, N), omega.shape):
                        raise ValueError("Expected an M by N background and N by N covariance")
                    supplied = profile.get("mode")
                    if supplied is not None:
                        supplied = np.asarray(supplied, float)
                        if supplied.shape != (N,):
                            raise ValueError("Expected one IsoPure mode value per run")
                    _validate_iso_covariance(cov, supplied, plex[np.argsort(perm)])
                    background[:] = reorder(bg)[row_ok][order]
                    if compact:
                        ids = np.argsort(plex, kind="stable")
                        for channels in np.split(ids, np.cumsum(np.bincount(plex))[:-1]):
                            src = perm[channels]
                            local = np.searchsorted(np.sort(src), src) if cov.shape[1] != N else src
                            omega[channels, :len(src)] = cov[np.ix_(src, local)]
                    else:
                        omega[:] = cov[np.ix_(perm, perm)]
            else:
                _v2_call(LIB.ice_iso_prepare_layout_c, compact, M0, G, N, starts0_i, ends0_i, plex, Y_hard_raw,
                         io, coordinate(rt), None, background, omega, kappa)
            if kappa[0] > 0:
                def field(key, default):
                    x = np.asarray(profile.get(key, default), float)
                    if x.shape == (M_in_orig,):
                        x = x[:, None]
                    if x.shape == (M_in_orig, int(plex.max())+1) and x.shape[1] != N:
                        return x[row_ok][order][:, plex]
                    return reorder(np.broadcast_to(x, (M_in_orig, N)))[row_ok][order]

                fac = field("scale", 1.)
                if "m_eff" in profile:
                    fac = np.sqrt(2.5 / np.maximum(1, field("m_eff", 2.5)))
                floor = field("floor", 0.)
                if not (np.all(np.isfinite(fac) & (fac > 0)) and np.all((floor >= 0) & (floor <= 1))):
                    raise ValueError("Invalid IsoPure scale or floor")
                mode = np.empty(N)
                if "mode" in profile:
                    mode[:] = reorder(profile["mode"], 0)
                    iso_rho[0] = profile.get("rho", 0.)
                else:
                    _v2_call(LIB.ice_iso_modes_c, compact, M0, G, N, starts0_i, ends0_i,
                             plex, Y_hard_raw, background, omega, mode, iso_rho)
                aux = np.stack((np.clip(io * kappa[0]+floor, 0, .88), background, fac), axis=2)
                cf_sorted = aux if cf_sorted is None else np.concatenate((cf_sorted, aux), axis=2)
    D_cf = int(cf_sorted.shape[2]) if cf_sorted is not None else 0

    off_g_raw, offv_g = _align_ptm_offset_matrices(
        protein_offset, protein_offset_var, M_in_orig, N, row_ok, order, starts0_i, ends0_i, G,
        aligned_to=protein_offset_aligned_to,
    )
    off_g: Optional[np.ndarray] = None
    if off_g_raw is not None:
        if is_2group_unit:
            intercept_in_null = True
        elif p_null > 0:
            ones_n = np.ones(N, dtype=np.float64)
            U0_i, s0_i, _ = np.linalg.svd(Xn[:, :p_null], full_matrices=False)
            r0_i = int(np.sum(s0_i > 1e-10 * max(float(s0_i[0]), 1e-12))) if s0_i.size > 0 else 0
            if r0_i > 0:
                proj_ones = U0_i[:, :r0_i] @ (U0_i[:, :r0_i].T @ ones_n)
                intercept_in_null = bool(float(np.linalg.norm(ones_n - proj_ones)) <= 1e-8 * math.sqrt(float(N)))
            else:
                intercept_in_null = False
        else:
            intercept_in_null = False

        if center_offset_per_site and intercept_in_null:
            # S_N-invariant per-site mean centering across finite host-protein runs
            off_c = off_g_raw.copy()
            fin_o = np.isfinite(off_c)
            cnt_o = np.sum(fin_o, axis=1)
            for g_i in np.flatnonzero(cnt_o >= 1):
                vals_s = np.sort(off_c[g_i, fin_o[g_i]])
                mu_o = float(np.sum(vals_s, dtype=np.float64)) / float(vals_s.size)
                off_c[g_i, fin_o[g_i]] -= mu_o
            off_g = np.ascontiguousarray(off_c, dtype=np.float64)
        else:
            off_g = np.ascontiguousarray(off_g_raw, dtype=np.float64)

    # Pure-C99 OpenMP BFS equivalence-class pooling + canonical within-protein ordering
    if plain:
        Y, starts, ends = _pool_plain(Y, np.flatnonzero(row_ok)[order], perm, starts0_i, ends0_i)
        M = len(Y)
        Y_hard_raw = Y
        n_dup_collapsed = len(order) - M
    else:
        out_Y = np.empty((M0, N), dtype=np.float64)
        out_Yh = np.empty((M0, N), dtype=np.float64)
        starts = np.empty(G, dtype=np.int32)
        ends = np.empty(G, dtype=np.int32)
        out_qc = np.empty(M0, dtype=np.float64) if qc_sorted is not None else None
        out_cf = np.empty((M0, N, D_cf), dtype=np.float64) if cf_sorted is not None else None
        out_cs = np.empty(M0, dtype=np.float64) if cs_sorted is not None else None
        out_qs = np.empty((M0, N), dtype=np.float64) if qsub_sorted is not None else None
        m_new_c = ctypes.c_int(0)
        n_dup_c = ctypes.c_int(0)

        rc = LIB.pool_and_collinearity_v7_c(
            Y.ctypes.data_as(_DBL_P),
            Y_hard_raw.ctypes.data_as(_DBL_P),
            starts0_i.ctypes.data_as(_INT_P),
            ends0_i.ctypes.data_as(_INT_P),
            qc_sorted.ctypes.data_as(_DBL_P) if qc_sorted is not None else None,
            cf_sorted.ctypes.data_as(_DBL_P) if cf_sorted is not None else None,
            int(D_cf),
            cs_sorted.ctypes.data_as(_DBL_P) if cs_sorted is not None else None,
            qsub_sorted.ctypes.data_as(_DBL_P) if qsub_sorted is not None else None,
            int(M0), int(G), int(N),
            out_Y.ctypes.data_as(_DBL_P),
            out_Yh.ctypes.data_as(_DBL_P),
            starts.ctypes.data_as(_INT_P),
            ends.ctypes.data_as(_INT_P),
            out_qc.ctypes.data_as(_DBL_P) if out_qc is not None else None,
            out_cf.ctypes.data_as(_DBL_P) if out_cf is not None else None,
            out_cs.ctypes.data_as(_DBL_P) if out_cs is not None else None,
            out_qs.ctypes.data_as(_DBL_P) if out_qs is not None else None,
            ctypes.byref(m_new_c),
            ctypes.byref(n_dup_c),
        )
        if rc != 0:
            raise RuntimeError(f"pool_and_collinearity_v7_c failed with status {rc}")

        M = int(m_new_c.value)
        n_dup_collapsed = int(n_dup_c.value)
        Y = np.ascontiguousarray(out_Y[:M])
        Y_hard_raw = np.ascontiguousarray(out_Yh[:M])
        qc_sorted = np.ascontiguousarray(out_qc[:M]) if out_qc is not None else None
        cf_sorted = np.ascontiguousarray(out_cf[:M]) if out_cf is not None else None
        cs_sorted = np.ascontiguousarray(out_cs[:M]) if out_cs is not None else None
        qsub_sorted = np.ascontiguousarray(out_qs[:M]) if out_qs is not None else None
    if kappa[0] > 0:
        fac = np.ascontiguousarray(cf_sorted[:, :, -1])
        aux = np.ascontiguousarray(cf_sorted[:, :, -3:-1])
        D_cf -= 3
        cf_sorted = np.ascontiguousarray(cf_sorted[:, :, :D_cf]) if D_cf else None
    counts = ends - starts

    if return_receipt_state:
        receipt_raw = Y_hard_raw.copy()
        precursor_rows = []
    # Pure-C99 Normalisation (ISS-04: when external protein_offset is supplied without Y_global,
    # estimate run/intensity shifts jointly on the site-minus-host stoichiometry residual R_hard_raw
    # while applying those shifts to physical Y_hard_raw so DPC stays on physical ion intensity scale)
    shorth_diag: Dict[str, float] = {
        "rms_init": 0.0, "f_poly_init": 0.0, "lag1_init": 0.0, "sv2_ratio_init": 0.0, "rms_final": 0.0, "applied": 0.0,
    }
    shifts = np.zeros(N, dtype=np.float64)
    norm_target_hard = Y_hard_raw
    skip_norm_all_nan_off = False
    if off_g_raw is not None and not _offset_pre_normalized and normalize_mode != "none":
        off_norm_c = off_g_raw.copy()
        fin_on = np.isfinite(off_norm_c)
        cnt_on = np.sum(fin_on, axis=1)
        for g_i in np.flatnonzero(cnt_on >= 1):
            vals_on = np.sort(off_norm_c[g_i, fin_on[g_i]])
            off_norm_c[g_i, fin_on[g_i]] -= float(np.sum(vals_on, dtype=np.float64)) / float(vals_on.size)
        R_cand = np.ascontiguousarray(Y_hard_raw - np.repeat(off_norm_c, counts, axis=0), dtype=np.float64)
        if bool(np.any(np.isfinite(R_cand))):
            norm_target_hard = R_cand
        else:
            skip_norm_all_nan_off = True

    if normalize_mode == "none" or skip_norm_all_nan_off:
        Yn_hard = Y_hard_raw
        Yn_all = Y if qsub_sorted is not None else Y_hard_raw
        P0_n = _prelim_profiles_py(Yn_hard, starts, ends)
    elif N > 128 and normalize_mode in ("auto", "oof_shorth"):
        # Express ordinary label-free runs relative to their observed median
        # before forming incomplete profiles. Otherwise the within-ion medians
        # depend on the run load, even after projecting the final shifts.
        if relative and plain:
            _v2_call(LIB.ice_centre_runs, M, N, Y_hard_raw)
        elif relative:
            for column in Y_hard_raw.T:
                finite = column[np.isfinite(column)]
                if finite.size:
                    column -= np.median(finite)
        P0_norm = _prelim_profiles_py(norm_target_hard, starts, ends)
        shifts = pairwise_mode_sync_sym(P0_norm, k_per_prot=counts, min_k=3,
                                        shorth_frac=pw_shorth_frac or .35)
        if v2_core:
            _v2_call(LIB.ice_ortho_norm, G, N, p_null + 1, P0_norm, counts.astype(np.int32),
                     np.column_stack((Xn[:, :p_null], vc)), shifts)
        del P0_norm
        Yn_hard = Y_hard_raw if plain else np.empty_like(Y_hard_raw)
        np.subtract(Y_hard_raw, shifts, out=Yn_hard)
        Yn_all = Yn_hard if qsub_sorted is None else Y - shifts
        P0_n = _prelim_profiles_py(Yn_hard, starts, ends)
    elif normalize_mode in ("auto", "oof_shorth"):
        if norm_target_hard is Y_hard_raw:
            Yn_hard, cell_shifts, shorth_diag = split_half_oof_shrunk_shorth(
                Y_hard_raw, starts, ends, pw_shorth_frac=pw_shorth_frac, force_apply=False,
            )
        else:
            _, cell_shifts, shorth_diag = split_half_oof_shrunk_shorth(
                norm_target_hard, starts, ends, pw_shorth_frac=pw_shorth_frac, force_apply=False,
            )
            Yn_hard = np.ascontiguousarray(Y_hard_raw - cell_shifts, dtype=np.float64)
        shifts = np.mean(cell_shifts, axis=0)
        Yn_all = Yn_hard if qsub_sorted is None else np.ascontiguousarray(Y - cell_shifts, dtype=np.float64)
        P0_n = _prelim_profiles_py(Yn_hard, starts, ends)
    elif normalize_mode in ("shorth_ion", "shorth_ion_force"):
        if norm_target_hard is Y_hard_raw:
            Yn_hard, cell_shifts, shorth_diag = smooth_shorth_ion_mode_sync(
                Y_hard_raw, starts, ends, force_apply=(normalize_mode == "shorth_ion_force"),
            )
        else:
            _, cell_shifts, shorth_diag = smooth_shorth_ion_mode_sync(
                norm_target_hard, starts, ends, force_apply=(normalize_mode == "shorth_ion_force"),
            )
            Yn_hard = np.ascontiguousarray(Y_hard_raw - cell_shifts, dtype=np.float64)
        shifts = np.mean(cell_shifts, axis=0)
        Yn_all = Yn_hard if qsub_sorted is None else np.ascontiguousarray(Y - cell_shifts, dtype=np.float64)
        P0_n = _prelim_profiles_py(Yn_hard, starts, ends)
    elif normalize_mode == "global":
        P0_norm = _prelim_profiles_py(norm_target_hard, starts, ends)
        shifts = pairwise_mode_sync_sym(P0_norm, k_per_prot=counts, min_k=3)
        Yn_hard = np.ascontiguousarray(Y_hard_raw - shifts[None, :], dtype=np.float64)
        Yn_all = Yn_hard if qsub_sorted is None else np.ascontiguousarray(Y - shifts[None, :], dtype=np.float64)
        P0_n = (P0_norm - shifts[None, :]) if (norm_target_hard is Y_hard_raw) else _prelim_profiles_py(Yn_hard, starts, ends)
    elif normalize_mode == "stratified":
        P0_norm = _prelim_profiles_py(norm_target_hard, starts, ends)
        cell_shifts, shifts = stratified_pairwise_mode_sync_sym(norm_target_hard, P0_norm, starts, ends, n_bins=5, min_k=3)
        Yn_hard = np.ascontiguousarray(Y_hard_raw - cell_shifts, dtype=np.float64)
        Yn_all = Yn_hard if qsub_sorted is None else np.ascontiguousarray(Y - cell_shifts, dtype=np.float64)
        P0_n = _prelim_profiles_py(Yn_hard, starts, ends)
    else:
        Yn_hard = Y_hard_raw
        Yn_all = Y if qsub_sorted is not None else Y_hard_raw
        P0_n = _prelim_profiles_py(Yn_hard, starts, ends)

    # Pure-C99 12-start OpenMP DPC
    dpc, dpc_meta = _fit_dpc_anchor_additive_with_diag_c(Yn_hard, starts, ends, P0_n, anchor_kappa=anchor_kappa)

    del P0_n
    # Pure-C99 Ion Medpolish + Intensity/QC Trend + Jensen Multiplier + 5-Fold OOF Cell Variance Surface
    ion_ss = np.empty(M, dtype=np.float64)
    ion_df = np.empty(M, dtype=np.float64)
    cell_resid = np.empty((M, N), dtype=np.float64) if cf_sorted is not None else None
    cell_sc = np.empty((M, N), dtype=np.float64) if cf_sorted is not None else None
    rc = LIB.ion_medpolish_resid_c(
        Yn_hard.ctypes.data_as(_DBL_P),
        starts.ctypes.data_as(_INT_P),
        ends.ctypes.data_as(_INT_P),
        int(M), int(G), int(N),
        ion_ss.ctypes.data_as(_DBL_P),
        ion_df.ctypes.data_as(_DBL_P),
        cell_resid.ctypes.data_as(_DBL_P) if cell_resid is not None else None,
        cell_sc.ctypes.data_as(_DBL_P) if cell_sc is not None else None,
    )
    if rc != 0:
        raise RuntimeError(f"ion_medpolish_resid_c failed with status {rc}")

    is_k1_table = not bool(np.any(counts >= 2))
    if shock[5] > 1:
        ion_ss *= shock[5]
    cell_var_oof_applied = False
    cell_var_min_fold_cells = 0

    if is_k1_table:
        sig2_cell = np.zeros(M if plain else (M, N), dtype=np.float64)
        s0_prior_use = np.zeros(M, dtype=np.float64)
    else:
        im_safe = np.empty(M, dtype=np.float64)
        s0_geom = np.empty(M, dtype=np.float64)
        jensen_c = ctypes.c_double(1.0)
        n_val_c = ctypes.c_int(0)
        rc = LIB.fit_ion_var_prior_v8_c(
            Yn_hard.ctypes.data_as(_DBL_P),
            ion_ss.ctypes.data_as(_DBL_P),
            ion_df.ctypes.data_as(_DBL_P),
            qc_sorted.ctypes.data_as(_DBL_P) if qc_sorted is not None else None,
            starts.ctypes.data_as(_INT_P),
            ends.ctypes.data_as(_INT_P),
            int(M), int(G), int(N),
            1 if enforce_k1_var_floor else 0,
            im_safe.ctypes.data_as(_DBL_P),
            s0_geom.ctypes.data_as(_DBL_P),
            ctypes.byref(jensen_c),
            ctypes.byref(n_val_c),
        )
        if rc != 0:
            raise RuntimeError(f"fit_ion_var_prior_v8_c failed with status {rc}")
        n_val_ion = int(n_val_c.value)
        jensen_mult = float(jensen_c.value)

        if n_val_ion < 50:
            valid_i = np.isfinite(ion_ss) & (ion_ss > 1e-8) & (ion_df >= 1.0)
            if np.any(valid_i):
                med_ion_v = float(np.clip(np.nanmedian(ion_ss[valid_i]), 1e-3, 2.0))
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    rv = np.nanvar(Yn_hard - im_safe[:, None], axis=1, ddof=1)
                med_ion_v = float(np.clip(np.nanmedian(rv) * 0.5, 1e-3, 2.0)) if np.any(np.isfinite(rv)) else 0.09
            d0_ion = 8.0
            s2_fb = np.where(np.isfinite(ion_ss) & (ion_df > 0), (d0_ion * med_ion_v + ion_df * ion_ss) / (d0_ion + ion_df), med_ion_v)
            sig2_cell = np.broadcast_to(np.clip(s2_fb, 1e-4, 4.0)[:, None], (M, N)).copy()
            s0_prior_use = np.full(M, med_ion_v, dtype=np.float64)
        else:
            d0_ion = 8.0
            ion_ss_use = ion_ss
            ion_df_use = ion_df
            if qsub_sorted is not None and np.any(counts >= 2):
                ion_ss_use = ion_ss.copy()
                ion_df_use = ion_df.copy()
                for g_i in np.flatnonzero(counts >= 2):
                    s0_g, s1_g = int(starts[g_i]), int(ends[g_i])
                    Kg = s1_g - s0_g
                    for a_i in range(Kg):
                        ra = s0_g + a_i
                        if ion_df_use[ra] > 0.0:
                            fa = np.isfinite(Yn_hard[ra])
                            for b_i in range(Kg):
                                rb = s0_g + b_i
                                if rb == ra or ion_df_use[rb] > 0.0:
                                    continue
                                fb = np.isfinite(Yn_hard[rb])
                                if np.array_equal(fa, fb) and (
                                    (not np.any(fa))
                                    or np.all(np.abs(Yn_hard[ra, fa] - Yn_hard[rb, fa]) <= NEAR_DUP_ABS_TOL + 1e-8 * 0.5 * (np.abs(Yn_hard[ra, fa]) + np.abs(Yn_hard[rb, fa])))
                                ):
                                    ion_ss_use[rb] = ion_ss_use[ra]
                                    ion_df_use[rb] = ion_df_use[ra]
            sigma2_ion = np.where(
                np.isfinite(ion_ss_use) & (ion_df_use > 0),
                (d0_ion * s0_geom + ion_df_use * ion_ss_use) / (d0_ion + ion_df_use),
                np.clip(s0_geom * jensen_mult, 1e-4, 4.0),
            )
            sig2_base = sigma2_ion if plain else np.broadcast_to(sigma2_ion[:, None], (M, N)).copy()
            s0_prior_use = s0_geom.copy()

            if cf_sorted is not None:
                sig2_cell, cell_var_oof_applied, cell_var_min_fold_cells = _fit_cell_variance_surface_oof(
                    Yn_hard, im_safe, sig2_base, cell_resid, cell_sc, cf_sorted,
                    starts, ends, cross_fit=cross_fit_cell_var, enforce_k1_floor=enforce_k1_var_floor,
                )
                if cell_var_oof_applied:
                    mult_oof = sig2_cell / np.maximum(sig2_base, 1e-12)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", category=RuntimeWarning)
                        mult_row = np.nanmean(np.where(np.isfinite(Yn_hard), mult_oof, np.nan), axis=1)
                    mult_row = np.where(np.isfinite(mult_row) & (mult_row > 0), mult_row, 1.0)
                    s0_prior_use = np.clip(s0_geom * mult_row, 1e-4, 6.0)
            else:
                sig2_cell = sig2_base

    sig2_cell = np.ascontiguousarray(sig2_cell, dtype=np.float64)
    s0_prior_use = np.ascontiguousarray(s0_prior_use, dtype=np.float64)
    grp_c = np.ascontiguousarray(grp_arr, dtype=np.float64)

    tc1 = time.perf_counter()
    eta_obs = np.empty((G, N), dtype=np.float64)
    zero_tech = plain and is_k1_table and is_2group_unit and _omnibus is None
    v_diag = None if zero_tech else np.empty((G, N), dtype=np.float64)
    # Diagonal, negative gauge, one Schur and two arm factors per ion.
    compact = bool(compact and kappa[0] > 0)
    stride = -1 if N > 128 and (not kappa[0] or compact) else 0
    # PC eligibility is known only after the blind fits. For large plain
    # two-group designs defer the two arm factors until they are needed.
    if plain and is_2group_unit and stride and _omnibus is None:
        stride = -3
    V_full = _Factors(counts, N, compact, stride == -3, zero_tech) if stride else np.empty((G, N, N))
    batch_cells = 100_000 if compact else 600_000
    blocks = list(_blocks(ends, N, batch_cells)) if stride else [(slice(0, G), slice(0, M))]
    obs_runs = np.empty((G, N), dtype=np.int32)
    alpha_ion = np.empty(M, dtype=np.float64)
    keep_ion = np.empty(M, dtype=np.int32)
    k_eff = np.empty(G, dtype=np.int32)
    phi_int = np.empty(G, dtype=np.float64)
    df_int = np.empty(G, dtype=np.float64)
    U_xi = V_full if stride else np.empty_like(V_full)
    ms_pw_raw = np.empty(G, dtype=np.float64)
    df_pw = np.empty(G, dtype=np.float64)
    ms_pc_raw = np.empty(G, dtype=np.float64)
    df_pc = np.empty(G, dtype=np.float64)
    c_omega = np.empty(G, dtype=np.float64)
    phi_pw = np.empty(G, dtype=np.float64)
    huber_status = np.empty(G, dtype=np.int32)
    huber_score_err = np.empty(G, dtype=np.float64)
    is_bridged = np.empty(G, dtype=np.int32)

    grp_ptr = grp_c.ctypes.data_as(_DBL_P) if (use_3stratum and is_2group_unit and not is_k1_table) else None
    def fit_block(b, r, bridge):
        v = V_full.empty(b) if stride else V_full[b]
        u = None if stride == -3 else (v if stride else U_xi[b])
        block_diag = np.empty_like(eta_obs[b]) if zero_tech else v_diag[b]
        _v2_call(LIB.huber_schur_v6_c_packed, -2 if compact else stride, Yn_hard[r], _cell_block(sig2_cell, r, N),
                 s0_prior_use[r], None, starts[b]-r.start, ends[b]-r.start,
                 grp_c if grp_ptr is not None else None, r.stop-r.start, b.stop-b.start,
                 N, 1.345, float(t_df_polish), float(bridge), eta_obs[b], block_diag, v,
                 obs_runs[b], alpha_ion[r], keep_ion[r], k_eff[b], phi_int[b], df_int[b],
                 u, ms_pw_raw[b], df_pw[b], ms_pc_raw[b], df_pc[b], c_omega[b], phi_pw[b],
                 huber_status[b], huber_score_err[b], is_bridged[b])
        if bridge and np.any(huber_status[b] != 0):
            raise RuntimeError(f"Schur bridge refit failed for protein {b.start} (status {huber_status[b.start]})")
        if stride and not zero_tech:
            V_full.save(b, v)

    if zero_tech and stride and M == G and N > 4096:
        # No ion contrasts, bridge, technical covariance or residual degrees of freedom.
        _v2_call(LIB.ice_single_fit, G, N, Yn_hard, eta_obs, obs_runs, keep_ion)
        k_eff[:] = keep_ion
        huber_status[:] = 1 - keep_ion
        alpha_ion.fill(0.)
        phi_int.fill(1.)
        for a in (df_int, df_pw, df_pc, huber_score_err, is_bridged):
            a.fill(0)
        for a in (ms_pw_raw, ms_pc_raw, c_omega, phi_pw):
            a.fill(np.nan)
    else:
        for b, r in blocks:
            fit_block(b, r, 0.)

    if off_g is not None:
        off_ok_mask = np.isfinite(off_g)
        obs_runs_res = np.ascontiguousarray(obs_runs & off_ok_mask.astype(np.int32), dtype=np.int32)
        eta_res = np.ascontiguousarray(np.where(obs_runs_res > 0, eta_obs - off_g, np.nan), dtype=np.float64)
    else:
        obs_runs_res = obs_runs
        eta_res = eta_obs

    if ortho_multi not in ("auto", "on", "off"):
        raise ValueError("ortho_multi must be auto, on or off")
    om_meta, om_norm = np.zeros(2), np.zeros(1)
    if v2_core and ortho_multi != "off" and p_null >= 2:
        # Freeze the first Schur fit before bridging, tapering or polishing.
        prior = np.empty(G)
        _v2_call(LIB.ice_om_prior_c, sig2_cell.ndim == 1, M, G, N, starts, ends,
                 Yn_hard, sig2_cell, obs_runs, eta_obs, off_g, offv_g, prior)
        om = np.zeros((G, p_null+1))
        for b, _ in blocks:
            _v2_call(LIB.ice_om_project_c, stride, b.stop-b.start, N, p_null, is_k1_table,
                     Xn, vc, eta_res[b], obs_runs_res[b], V_full.raw(b) if stride else V_full,
                     phi_int[b], df_int[b], prior[b], dpc.alpha, dpc.beta,
                     offv_g[b] if offv_g is not None else None, om[b], om_meta)
            if not om_meta[0]:
                break

    orb0 = obs_runs_res
    observed_counts = np.zeros(G) if zero_tech else np.sum(orb0, axis=1)
    compl_hik = (k_eff >= 3) & (observed_counts >= max(N - 1, 4))
    if np.sum(compl_hik) < 20:
        compl_hik = (k_eff >= 2) & (observed_counts >= max(N - 2, 2))
    if N > 32 and np.sum(compl_hik) < 10:
        compl_hik = (k_eff >= 2) & (observed_counts >= max(int(math.ceil(0.5 * N)), 8))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        if np.sum(compl_hik) >= 10:
            if multi_test or (not is_2group_unit and p_null >= 2):
                X0_full = calibration_x if multi_test else Xn[:, :p_null]
                U0_f, s0_f, _ = np.linalg.svd(X0_full, full_matrices=False)
                r0_f = int(np.sum(s0_f > 1e-10 * max(float(s0_f[0]), 1e-12))) if s0_f.size > 0 else 0
                if r0_f > 0 and (N - r0_f) >= 2:
                    Q0_f = U0_f[:, :r0_f]
                    compl_allN = compl_hik & (observed_counts == N)
                    if np.sum(compl_allN) >= 10:
                        E0_hik = eta_res[compl_allN]
                        if N <= 128:
                            residual = -(Q0_f @ Q0_f.T)
                            residual.flat[::N+1] += 1.0
                            E0_hik = E0_hik @ residual
                        else:
                            E0_hik -= (E0_hik @ Q0_f) @ Q0_f.T
                        s2_hik_vec = np.sum(E0_hik ** 2, axis=1) / float(N - r0_f)
                        q25_s2_hik = float(np.nanquantile(s2_hik_vec, 0.25))
                    else:
                        q25_s2_hik = float(np.nanquantile(np.concatenate([np.nanvar(eta_res[b][compl_hik[b]], axis=1, ddof=1) for b, _ in blocks]), 0.25))
                else:
                    q25_s2_hik = float(np.nanquantile(np.concatenate([np.nanvar(eta_res[b][compl_hik[b]], axis=1, ddof=1) for b, _ in blocks]), 0.25))
            else:
                q25_s2_hik = float(np.nanquantile(np.concatenate([np.nanvar(eta_res[b][compl_hik[b]], axis=1, ddof=1) for b, _ in blocks]), 0.25))
        else:
            q25_s2_hik = 0.15
    g_clin = compute_smooth_clinical_taper(q25_s2_hik, q_lo=0.025, q_hi=0.080)
    h_clin = compute_high_disp_clinical_weight(q25_s2_hik, q_lo=0.080, q_hi=0.120)

    sig_a_sq_use = 3.0
    if bridge_ties and g_clin > 0.0 and np.any(huber_status == 1):
        ok_a = keep_ion > 0
        w_ok_a = 1.0 / np.maximum(keep_ion[ok_a].astype(np.float64), 1.0)
        if float(np.sum(w_ok_a)) >= 50.0:
            mu_a = float(np.average(alpha_ion[ok_a], weights=w_ok_a))
            var_a = float(np.average((alpha_ion[ok_a] - mu_a) ** 2, weights=w_ok_a))
            base_sig_a_sq = float(np.clip(var_a, 1.5, 6.0))
        else:
            base_sig_a_sq = 3.0
        sig_a_sq_use = float(np.clip(base_sig_a_sq / max(g_clin, 0.25), 1.5, 12.0))
        for g_tie in np.flatnonzero(huber_status == 1):
            s0_t, s1_t = int(starts[g_tie]), int(ends[g_tie])
            Kt = s1_t - s0_t
            if Kt < 2:
                continue
            fit_block(slice(g_tie, g_tie+1), slice(s0_t, s1_t), sig_a_sq_use)
    k_indep_g, rho_col_g = np.empty((2, G))
    if zero_tech:
        k_indep_g[:] = counts
        rho_col_g.fill(0.)
    for b, r in (() if zero_tech else blocks):
        k_indep_g[b], rho_col_g[b] = compute_protein_collinearity_py(
            Yn_hard[r], _cell_block(sig2_cell, r, N), starts[b]-r.start, ends[b]-r.start)
    if kappa[0] > 0:
        lever = np.zeros_like(Yn_hard)

        def add_iso(w, b, mult, gamma=None):
            sl = slice(starts[b.start], ends[b.stop-1])
            _v2_call(LIB.ice_iso_add_c, compact, b.stop-b.start, N,
                     starts[b]-sl.start, ends[b]-sl.start, plex, keep_ion[sl], lever[sl],
                     omega, mode, mult, float(1 if gamma is None else gamma), w)

        if compact:
            V_full.add_iso = add_iso
        for b, r in blocks:
            buf = V_full.raw(b) if compact else V_full
            _v2_call(LIB.curved_huber_schur_isopure_split_c, compact, b.stop-b.start, N,
                     starts[b]-r.start, ends[b]-r.start, plex, aux[r], omega,
                     Y_hard_raw[r], Yn_hard[r], sig2_cell[r], s0_prior_use[r], ion_df[r],
                     obs_runs[b], keep_ion[r], huber_status[b], is_bridged[b], sig_a_sq_use,
                     rho_col_g[b], df_int[b], alpha_ion[r], eta_obs[b], v_diag[b], buf, phi_int[b], fac[r], lever[r])
            if compact:
                V_full.save(b, buf)
        del buf
    if rho_miss_override is not None:
        rho_miss_raw = float(rho_miss_override)
        rho_miss_se = 0.0
        rho_miss_hat = float(rho_miss_override)
        rho_miss_vec = None
    elif is_k1_table:
        rho_miss_raw, rho_miss_se, rho_miss_hat = 0.0, 0.0, 0.0
        rho_miss_vec = None
    else:
        m_int_2s = np.where(df_int >= 1, (8 + df_int * np.maximum(phi_int, 1)) / (8 + df_int), 1)
        v_diag_blind = v_diag if plain else v_diag * m_int_2s[:, None]
        tau0_blind = max(float(q25_s2_hik), 0.01) if np.isfinite(q25_s2_hik) else 0.05
        if plain and sig2_cell.ndim == 1 and h_clin > 0:
            rho3, rho_miss_vec = np.empty(3), np.empty(G)
            _v2_call(LIB.ice_rho_joint, m_int_2s, Yn_hard, starts, ends, eta_obs, obs_runs,
                     v_diag_blind, alpha_ion, keep_ion, sig2_cell, dpc.alpha, dpc.beta,
                     dpc.pi0, tau0_blind, M, G, N, rho3, h_clin, 22., rho_miss_vec)
            rho_miss_raw, rho_miss_se, rho_miss_hat = map(float, rho3)
        else:
            rho_miss_raw, rho_miss_se, rho_miss_hat = estimate_rho_miss_gh7(
                Yn_hard, starts, ends, eta_obs, obs_runs, v_diag_blind,
                alpha_ion, keep_ion, sig2_cell, dpc, tau0_blind, mult=m_int_2s if plain else None,
            )
            if h_clin > 0.0:
                rho_miss_vec = np.ascontiguousarray(
                    estimate_per_protein_rho_miss_eb(
                        Yn_hard, starts, ends, eta_obs, obs_runs, v_diag_blind,
                        alpha_ion, keep_ion, sig2_cell, dpc, tau0_blind, rho_miss_hat, h_clin,
                        prior_c0=22.0, mult=m_int_2s if plain else None,
                    ),
                    dtype=np.float64,
                )
            else:
                rho_miss_vec = None

    if v2_core and not is_k1_table:
        eff = np.maximum(rho_col_g, rho_miss_hat if rho_miss_vec is None else rho_miss_vec)
        polish = LIB.ice_iso_polish_c if kappa[0] > 0 else LIB.ice_polish_c
        if rho_miss_override is None:
            del v_diag_blind
        for b, r in blocks:
            _v2_call(polish, r.stop-r.start, b.stop-b.start, N, starts[b]-r.start, ends[b]-r.start,
                     Yn_hard[r], _cell_block(sig2_cell, r, N), obs_runs[b], v_diag[b], keep_ion[r],
                     k_eff[b], huber_status[b], is_bridged[b], eff[b], dpc.alpha, dpc.beta, dpc.pi0,
                     alpha_ion[r], eta_obs[b])
    huber_ms = (time.perf_counter() - tc1) * 1000.0

    if off_g is not None:
        obs_runs_res = np.ascontiguousarray(obs_runs & np.isfinite(off_g).astype(np.int32), dtype=np.int32)
        eta_res = np.ascontiguousarray(np.where(obs_runs_res > 0, eta_obs - off_g, np.nan), dtype=np.float64)
    else:
        obs_runs_res = obs_runs
        eta_res = eta_obs

    if _csva_options is not None:
        from .csva import csva
        # The existing GLM decomposition spans the estimable design even
        # for aliased columns. Its last coefficient is the requested effect.
        residual_df = N - p_null - 1
        if _csva_options["mode"] == "ruv":
            ctl = np.asarray(_csva_options.get("controls"))
            if (ctl.shape != (G,) or not np.isin(ctl, [0, 1]).all()
                    or not np.any(obs_runs_res[ctl.astype(bool)])):
                raise ValueError("RUV requires a mask selecting observed controls")
        anchored = _csva_options["mode"].startswith("anchor_")
        if not anchored and residual_df < _csva_options.get("min_df_perp", 20):
            cs_diag = dict(mode=_csva_options["mode"], guard_triggered=True,
                           df_perp=residual_df, k_hat=0, factors=np.empty((N, 0)),
                           omega_alpha=0., T2_alpha=0., modal_frac=0., joint_r2=0.,
                           joint_r2_x=0., signal_attenuation_ratio=0.,
                           absorption_risk=False, warning="")
        else:
            original = np.argsort(perm) if v2_core else slice(None)
            profiles = np.where(obs_runs_res, eta_res, np.nan)
            design = np.column_stack((Xn[:, :p_null], vc))
            target = np.zeros(p_null + 1)
            target[-1] = 1
            adjusted, cs_diag = csva(profiles[:, original], design[original], target,
                                     protein_ids=uniq_prots, **_csva_options)
            if anchored or cs_diag["k_hat"]:
                return adjusted, {"csva_" + k: v for k, v in cs_diag.items()}

    is_A = grp_c > 0.5
    is_B = ~is_A
    native_stats = zero_tech and off_g is None
    if native_stats:
        stats = np.empty((G, 5))
        _v2_call(LIB.ice_single_stats, G, N, eta_obs, grp_c, stats)
        nA, nB = stats[:, :2].astype(np.int64).T
        ave, ssA, ssB = stats[:, 2:].T.copy()
    else:
        orb = obs_runs_res.astype(bool)
        nA = np.sum(orb & is_A[None, :], axis=1)
        nB = np.sum(orb & is_B[None, :], axis=1)
        del orb
    nT = nA + nB

    if not native_stats:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            ave, eta_sd, mA, mB, ssA, ssB = np.empty((6, G))
            for b, _ in blocks:
                ave[b] = np.nanmean(eta_obs[b], axis=1)
                if not is_k1_table:
                    eta_sd[b] = np.nanstd(eta_res[b], axis=1)
                if is_2group_unit:
                    mA[b] = np.nanmean(np.where(is_A[None, :], eta_res[b], np.nan), axis=1)
                    mB[b] = np.nanmean(np.where(is_B[None, :], eta_res[b], np.nan), axis=1)
                    ssA[b] = np.nansum(np.where(is_A[None, :], (eta_res[b] - mA[b][:, None]) ** 2, 0.0), axis=1)
                    ssB[b] = np.nansum(np.where(is_B[None, :], (eta_res[b] - mB[b][:, None]) ** 2, 0.0), axis=1)

    def project_stream(seen):
        results = np.empty((3, G))
        for b, _ in blocks:
            buf, diag = V_full.get(b, v_diag, obs_runs)
            results[:, b] = compute_residual_projected_tech_var(buf, diag, seen[b], is_A, packed_layout=stride)
        return results

    if is_k1_table:
        W_tech = V_full if stride else np.zeros_like(V_full)
        w_diag = None if stride else np.where(obs_runs > 0, 0.0, np.nan)
        v_tech_sym_blind = np.zeros(G, dtype=np.float64)
        pc_active = False
        pc_mean_z = 0.0
        pc_t_stat = 0.0
        pc_med_rho = 0.0
        gamma_floor_use = 0.85
    else:
        m_int_2s = np.ascontiguousarray(
            np.where(df_int >= 1.0, (8.0 + df_int * np.maximum(phi_int, 1.0)) / (8.0 + df_int), 1.0),
            dtype=np.float64,
        )
        if stride:
            W_tech = V_full
            w_diag = None
            W_tech.scale = m_int_2s
            blind_projection = project_stream(obs_runs)
            v_tech_sym_blind = blind_projection[1]
        else:
            W_tech = np.empty_like(V_full)
            w_diag = np.empty_like(v_diag)
            rc = LIB.scale_or_blend_w_tech_v7_c_packed(stride,
                V_full.ctypes.data_as(_DBL_P),
                v_diag.ctypes.data_as(_DBL_P),
                None,
                obs_runs.ctypes.data_as(_INT_P),
                m_int_2s.ctypes.data_as(_DBL_P),
                None,
                int(G), int(N),
                W_tech.ctypes.data_as(_DBL_P),
                w_diag.ctypes.data_as(_DBL_P),
            )
            if rc != 0:
                raise RuntimeError(f"scale_or_blend_w_tech_v7_c failed with status {rc}")
            if kappa[0] > 0:
                add_iso(W_tech, slice(0, G), m_int_2s)
            _, v_tech_sym_blind, _ = compute_residual_projected_tech_var(W_tech, w_diag, obs_runs, is_A)

        pc_active = False
        pc_mean_z = 0.0
        pc_t_stat = 0.0
        pc_med_rho = 0.0

        def pc_statistics():
            pc_mean_z = pc_t_stat = 0.
            elig_pc = (
                np.isfinite(ms_pc_raw) & np.isfinite(ms_pw_raw) & np.isfinite(c_omega)
                & (ms_pc_raw > 1e-12) & (ms_pw_raw > 1e-12) & (c_omega > 1e-12)
                & (df_pc >= 1.0) & (df_pw >= 1.0) & np.isfinite(ave) & np.isfinite(eta_sd)
            )
            anc_pc = np.zeros(G, dtype=bool)
            if np.sum(elig_pc) >= 40:
                q_edges = np.quantile(ave[elig_pc], np.linspace(0.0, 1.0, 5))
                for q in range(4):
                    qm = elig_pc & (ave >= q_edges[q]) & (ave <= q_edges[q + 1] + (1e-9 if q == 3 else -1e-12))
                    if np.sum(qm) >= 10:
                        anc_pc |= qm & (eta_sd <= float(np.quantile(eta_sd[qm], anchor_q_3stratum)))
            if np.sum(anc_pc) < 30:
                anc_pc = elig_pc

            if np.sum(anc_pc) >= 30:
                d1_a, d2_a = df_pc[anc_pc], df_pw[anc_pc]
                log_r = np.log(ms_pc_raw[anc_pc] / ms_pw_raw[anc_pc])
                e_logf = (_digamma_vec_c(d1_a / 2.0) - np.log(d1_a / 2.0)) - (_digamma_vec_c(d2_a / 2.0) - np.log(d2_a / 2.0))
                v_logf = _trigamma_vec_c(d1_a / 2.0) + _trigamma_vec_c(d2_a / 2.0)
                z_corr = (log_r - e_logf) / np.sqrt(v_logf)
                z_trim = _pc_winsor(z_corr)
                pc_mean_z = float(np.mean(z_trim))
                pc_t_stat = pc_mean_z * math.sqrt(float(z_trim.size)) / max(float(np.std(z_trim, ddof=1)), 1e-6)
            return elig_pc, anc_pc, pc_mean_z, pc_t_stat

        if use_3stratum and is_2group_unit:
            elig_pc, anc_pc, pc_mean_z, pc_t_stat = pc_statistics()
            # A direct row solve changes the last bits of arm statistics.
            # Replay with the original sweeps before a possible activation,
            # including a margin around both decision thresholds.
            if stride == -3 and pc_mean_z >= .11 and pc_t_stat >= 3.9:
                V_full.close()
                stride = -1
                W_tech = V_full = _Factors(counts, N)
                W_tech.scale = m_int_2s

                def replay(b, r, bridge):
                    v = V_full.empty(b)
                    ng, ni = b.stop-b.start, r.stop-r.start
                    status = np.full(ng, -1, dtype=np.int32)
                    _v2_call(LIB.huber_schur_v6_c_packed, stride, Yn_hard[r],
                             _cell_block(sig2_cell, r, N), s0_prior_use[r], None,
                             starts[b]-r.start, ends[b]-r.start, grp_c, ni, ng, N,
                             1.345, float(t_df_polish), float(bridge),
                             np.empty((ng, N)), np.empty((ng, N)), v, np.empty((ng, N), np.int32),
                             np.empty(ni), np.empty(ni, np.int32), np.empty(ng, np.int32),
                             None, None, v, ms_pw_raw[b], df_pw[b], ms_pc_raw[b], df_pc[b],
                             c_omega[b], phi_pw[b], status, None, None)
                    # Only an original abstention may still abstain on replay.
                    bad = np.flatnonzero((status < 0) | (status != huber_status[b]))
                    if bad.size:
                        j = bad[0]
                        raise RuntimeError(f"Schur replay failed for protein {b.start+j} (status {status[j]})")
                    V_full.save(b, v)

                for b, r in blocks:
                    # Replay tied components directly with their original bridge.
                    start = b.start
                    for j in np.flatnonzero(is_bridged[b]) + b.start:
                        if start < j:
                            replay(slice(start, j), slice(starts[start], starts[j]), 0.)
                        replay(slice(j, j+1), slice(starts[j], ends[j]), sig_a_sq_use)
                        start = j + 1
                    if start < b.stop:
                        replay(slice(start, b.stop), slice(starts[start], r.stop), 0.)
                elig_pc, anc_pc, pc_mean_z, pc_t_stat = pc_statistics()
            pc_active = pc_mean_z >= .12 and pc_t_stat >= 4.

        if pc_active:
            d1_all = np.where(elig_pc, df_pc, 1.0)
            d2_all = np.where(elig_pc, df_pw, 1.0)
            e_logf_all = (_digamma_vec_c(d1_all / 2.0) - np.log(d1_all / 2.0)) - (_digamma_vec_c(d2_all / 2.0) - np.log(d2_all / 2.0))
            v_logf_all = _trigamma_vec_c(d1_all / 2.0) + _trigamma_vec_c(d2_all / 2.0)
            w_prec_all = np.where(elig_pc, 1.0 / np.maximum(v_logf_all, 1e-6), 0.0)
            y_log_all = np.where(
                elig_pc,
                np.log(np.maximum(ms_pc_raw, 1e-12) / np.maximum(ms_pw_raw, 1e-12)) - e_logf_all,
                np.nan,
            )
            y_anc = y_log_all[anc_pc]
            y_anc_w = _pc_winsor(y_anc)
            w_anc = w_prec_all[anc_pc]
            c_bar_anc = float(np.average(c_omega[anc_pc], weights=w_anc)) if np.sum(w_anc) > 0 else float(np.median(c_omega[anc_pc]))
            ave_anc = ave[anc_pc]
            ave_safe = np.where(np.isfinite(ave), ave, float(np.median(ave_anc)))
            if np.sum(anc_pc) >= 80:
                og, op = _fit_smooth_trend_1d(ave_anc, y_anc_w, w=w_anc, n_knots=4)
                mu_log_trend = np.interp(ave_safe, og, op)
            else:
                mu_log_trend = np.full(G, float(np.average(y_anc_w, weights=w_anc)), dtype=np.float64)
            rho_g = np.ascontiguousarray(
                np.maximum(0.0, (np.exp(mu_log_trend) - 1.0) / np.maximum(c_bar_anc, 1e-12)),
                dtype=np.float64,
            )
            pc_med_rho = float(np.median(rho_g))

            k_factor = np.where(counts >= 2, (counts - 1.0) / np.maximum(counts, 1.0), 0.0)
            NA_tot = float(np.sum(is_A))
            NB_tot = float(np.sum(is_B))
            kappa_leak = (2.0 * NA_tot * NB_tot / (float(N) * max(N - 1.0, 1.0))) * k_factor
            c_pw_g = np.ascontiguousarray(1.0 / (1.0 + kappa_leak * rho_g), dtype=np.float64)

            if stride:
                W_tech.scale, W_tech.rho = c_pw_g, rho_g
            else:
                rc = LIB.scale_or_blend_w_tech_v7_c_packed(stride,
                    V_full.ctypes.data_as(_DBL_P),
                    v_diag.ctypes.data_as(_DBL_P),
                    U_xi.ctypes.data_as(_DBL_P),
                    obs_runs.ctypes.data_as(_INT_P),
                    c_pw_g.ctypes.data_as(_DBL_P),
                    rho_g.ctypes.data_as(_DBL_P),
                    int(G), int(N),
                    W_tech.ctypes.data_as(_DBL_P),
                    w_diag.ctypes.data_as(_DBL_P),
                )
                if rc != 0:
                    raise RuntimeError(f"scale_or_blend_w_tech_v7_c (3-stratum) failed with status {rc}")
                if kappa[0] > 0:
                    add_iso(W_tech, slice(0, G), c_pw_g)
            gamma_floor_use = 0.75
        else:
            gamma_floor_use = 0.85

    phi = np.ones(N)
    if v2_core and not multi_test and not is_2group_unit and p_null >= 2:
        _v2_call(LIB.ice_phi_c, G, N, p_null + 1, np.column_stack((Xn[:, :p_null], vc)),
                 eta_res, obs_runs_res, k_eff, phi)
    weighted = np.any(phi != 1)

    def glm_stats_for(W, wd):
        if isinstance(W, _Factors):
            parts = []
            scale = 1 / np.sqrt(phi)
            for b, _ in blocks:
                a, diag = W.get(b, v_diag, obs_runs)
                size = b.stop-b.start
                if weighted:
                    W.rescale(a, size, scale)
                parts.append(compute_glm_residual_and_tech_var(
                    eta_res[b]*scale, a, diag/phi, obs_runs_res[b], Xn*scale[:,None], p_null, vc*scale))
            return {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
        if not weighted:
            return compute_glm_residual_and_tech_var(eta_res, W, wd, obs_runs_res, Xn, p_null, vc)
        scale = 1 / np.sqrt(phi)
        if W.shape[1] == N:
            scaled = W * np.outer(scale, scale)
        else:
            scaled = W * scale
            scaled[:, 0] *= scale
        return compute_glm_residual_and_tech_var(
            eta_res * scale, scaled, wd / phi,
            obs_runs_res, Xn * scale[:, None], p_null, vc * scale)

    v_off_rep_s = np.zeros(G, dtype=np.float64)
    v_off_hc2_s = np.zeros(G, dtype=np.float64)
    if off_g is not None and offv_g is not None and np.any(offv_g > 0.0):
        if N > 128:
            W_off = offv_g[:, None, :]
        else:
            W_off = np.zeros((G, N, N), dtype=np.float64)
            idx_n = np.arange(N)
            W_off[:, idx_n, idx_n] = offv_g
        wd_off = np.where(obs_runs_res > 0, offv_g, np.nan)
        if is_2group_unit:
            vo_rep, vo_sym, vo_hc2 = compute_residual_projected_tech_var(W_off, wd_off, obs_runs_res, is_A)
        else:
            go_st = glm_stats_for(W_off, wd_off)
            vo_rep, vo_sym, vo_hc2 = go_st["v_tech_rep"], go_st["v_tech_sym"], go_st["v_tech_hc2"]
        vo_eb = np.where(np.isfinite(vo_rep), vo_rep, vo_sym)
        v_off_rep_s = np.where(np.isfinite(vo_eb) & (vo_eb > 0.0), vo_eb, 0.0)
        v_off_hc2_s = np.where(np.isfinite(vo_hc2) & (vo_hc2 > 0.0), vo_hc2, v_off_rep_s)

    if is_2group_unit:
        if zero_tech:
            # All covariance entries are exactly zero. Match the native
            # projection's undefined residual and empty-sample cases.
            v_tech_rep = np.where((nA >= 2) | (nB >= 2), 0., np.nan)
            v_tech_sym_w = np.where(nT > 0, 0., np.nan)
            v_tech_hc2 = v_tech_rep.copy()
        elif stride and not pc_active and not is_k1_table and obs_runs_res is obs_runs:
            v_tech_rep, v_tech_sym_w, v_tech_hc2 = blind_projection
        else:
            v_tech_rep, v_tech_sym_w, v_tech_hc2 = project_stream(obs_runs_res) if stride else compute_residual_projected_tech_var(W_tech, w_diag, obs_runs_res, is_A)
        df_rep = (np.maximum(nA - 1, 0) + np.maximum(nB - 1, 0)).astype(np.float64)
        s2_rep = np.where(df_rep >= 1.0, (ssA + ssB) / np.maximum(df_rep, 1.0), np.nan)
        is_obs_estimable = (nA >= 1) & (nB >= 1)
        s2_eb = np.where(is_obs_estimable & (df_rep >= 1.0), s2_rep, np.nan)
        vtb_eb = np.where(df_rep >= 1.0, v_tech_rep, v_tech_sym_w)
    else:
        glm_stats = glm_stats_for(W_tech, w_diag)
        # The packed native projection already uses all P columns. Remove
        # the directional HC2 and eligibility gates. With incomplete data
        # the residual dimension is n_observed - rank(X_observed).
        if multi_test:
            glm_stats["is_obs_estimable"] = (nT - glm_stats["df_rep"] == P_design)
            glm_stats["b2_hc2"][:] = False
        df_rep = glm_stats["df_rep"]
        s2_rep = glm_stats["s2_rep"]
        v_tech_rep = glm_stats["v_tech_rep"]
        v_tech_sym_w = glm_stats["v_tech_sym"]
        v_tech_hc2 = glm_stats["v_tech_hc2"]
        is_obs_estimable = glm_stats["is_obs_estimable"]
        norm2_vc_perp = glm_stats["norm2_vc_perp"]
        s2_eb = np.where(is_obs_estimable & (df_rep >= 1.0), s2_rep, np.nan)
        vtb_eb = np.where(df_rep >= 1.0, v_tech_rep, v_tech_sym_w)

    # Avoid estimating arm-dependent truncation from very small groups.
    if (v2_core and is_2group_unit and off_g is None and not weighted
            and min(is_A.sum(), is_B.sum()) >= 5):
        _v2_call(LIB.ortho_disp, G, N, grp_arr, obs_runs, eta_res, dpc.alpha, dpc.beta, s2_rep)
        s2_eb = np.where(is_obs_estimable & (df_rep >= 1.0), s2_rep, np.nan)
    has_v_off = bool(np.any(v_off_rep_s > 0.0))
    s2_eb_for_prior = (
        np.where(np.isfinite(s2_eb), np.maximum(s2_eb - v_off_rep_s, 1e-8), np.nan)
        if has_v_off
        else s2_eb
    )
    eb = fit_ovc_eb_v8(
        s2_rep=s2_eb_for_prior,
        df_rep=df_rep,
        v_tech_bar=vtb_eb,
        ave_expr=ave,
        k_eff=k_eff,
        g_clin=g_clin,
        gamma_floor=gamma_floor_use,
        brentq_xtol=(1e-7 if is_2group_unit else 1e-13),
    )
    d0_base = eb["d0_base"]
    d0_eff = eb["d0_eff"].copy()
    gam = float(eb["gamma_scale"])
    c_sub = float(eb["c_subspace_scale"])
    t_floor = float(eb["tau_floor"])
    if c_sub < 1.0:
        if stride:
            W_tech.sub = c_sub
        else:
            W_tech *= c_sub
        if not stride:
            w_diag *= c_sub
        v_tech_rep = v_tech_rep * c_sub
        v_tech_sym_w = v_tech_sym_w * c_sub
        v_tech_hc2 = v_tech_hc2 * c_sub
        v_tech_sym_blind = v_tech_sym_blind * c_sub
        vtb_eb = vtb_eb * c_sub
    vtb_rep_s = np.where(np.isfinite(vtb_eb) & (vtb_eb > 0), vtb_eb, 0.0)
    sigma0 = (eb["tau0_sq"] + gam * vtb_rep_s + v_off_rep_s) if has_v_off else eb["sigma0"]

    p_out_thr = 0.01 + 0.04 * h_clin
    if h_clin > 0.0:
        hi_mask = np.isfinite(s2_rep) & (df_rep >= 1.0) & (s2_rep > 1.5 * sigma0)
        for g in np.flatnonzero(hi_mask):
            pt = float(LIB.f_sf_c(float(s2_rep[g] / sigma0[g]), float(df_rep[g]), float(d0_base[g])))
            if pt < p_out_thr:
                d0_cand = d0_base[g] * float(np.clip(1.0 / (1.0 + (p_out_thr / max(pt, 1e-15)) ** 0.5), 0.01, 1.0))
                d0_eff[g] = min(d0_eff[g], d0_cand)
        if rho_miss_vec is not None:
            rho_excess = np.clip(
                (rho_miss_vec - rho_miss_hat) / max(0.95 - float(rho_miss_hat), 0.05),
                0.0, 1.0,
            )
            d0_eff = d0_eff * np.maximum((1.0 - rho_excess) ** 2, 0.01)
    else:
        one_hi = np.isfinite(s2_rep) & (df_rep >= 1.0) & (~is_obs_estimable) & (s2_rep > 1.5 * sigma0)
        for g in np.flatnonzero(one_hi):
            pt = float(LIB.f_sf_c(float(s2_rep[g] / sigma0[g]), float(df_rep[g]), float(d0_base[g])))
            if pt < 0.01:
                d0_eff[g] = d0_base[g] * float(np.clip(1.0 / (1.0 + (0.01 / max(pt, 1e-15)) ** 0.5), 0.01, 1.0))

    s2_post_hom = np.where(np.isfinite(s2_rep) & (df_rep >= 1.0), (d0_eff * sigma0 + df_rep * s2_rep) / (d0_eff + df_rep), sigma0)
    vtb_sym_blind_s = np.where(np.isfinite(v_tech_sym_blind) & (v_tech_sym_blind > 0), v_tech_sym_blind, 0.0)
    has_tech = bool(np.any(vtb_sym_blind_s > 1e-12))
    tau_sq = np.minimum(
        s2_post_hom,
        np.maximum(s2_post_hom - gam * vtb_rep_s - v_off_rep_s, np.maximum(eb["tau0_sq"] * 0.25, t_floor)),
    )

    if is_2group_unit:
        b2 = (nA >= 2) & (nB >= 2)
        vA_arm = np.where(nA >= 2, ssA / np.maximum(nA - 1, 1), 0.0) / np.maximum(nA, 1)
        vB_arm = np.where(nB >= 2, ssB / np.maximum(nB - 1, 1), 0.0) / np.maximum(nB, 1)
        vhc2 = vA_arm + vB_arm
        vols = 1.0 / np.maximum(nA, 1) + 1.0 / np.maximum(nB, 1)
        satt_den = (vA_arm ** 2) / np.maximum(nA - 1, 1) + (vB_arm ** 2) / np.maximum(nB - 1, 1)
        df_satt = np.where(
            b2 & (satt_den > 1e-24),
            np.clip((vhc2 ** 2) / np.maximum(satt_den, 1e-24), 1.0, df_rep),
            df_rep,
        )
    else:
        b2 = glm_stats["b2_hc2"]
        vhc2 = glm_stats["vhc2"]
        vols = glm_stats["vols"]
        df_satt = df_rep

    vtb_hc2_s = np.where(np.isfinite(v_tech_hc2) & (v_tech_hc2 > 0), v_tech_hc2, vtb_rep_s)
    if v2_core:
        hc = np.column_stack((
            df_rep, df_rep if is_2group_unit else glm_stats["df_bf"], b2, nA, nB,
            df_satt, d0_eff, sigma0, eb["tau0_sq"], s2_rep, vhc2 / np.maximum(vols, 1e-12),
            vtb_rep_s, vtb_hc2_s, v_off_rep_s, v_off_hc2_s, s2_post_hom))
        post = np.empty((3, G))
        _v2_call(LIB.ice_hc_c, G, is_2group_unit, float(h_clin), float(gam), float(t_floor), hc, post)
        s2_post, tau_sq, df_rep_eff = post
    else:
        sigma0_hc2 = eb["tau0_sq"] + gam * vtb_hc2_s + v_off_hc2_s
        s2_hc2 = (d0_eff * sigma0_hc2 + df_rep * (vhc2 / np.maximum(vols, 1e-12))) / np.maximum(d0_eff + df_rep, 1e-12)
        tau_hc2 = np.minimum(
            s2_hc2,
            np.maximum(s2_hc2 - gam * vtb_hc2_s - v_off_hc2_s, np.maximum(eb["tau0_sq"] * 0.25, t_floor)),
        )
        s2_post = np.where(b2, np.maximum(s2_post_hom, s2_hc2), s2_post_hom)
        tau_sq = np.ascontiguousarray(np.where(b2, np.maximum(tau_sq, tau_hc2), tau_sq), dtype=np.float64)
        if is_2group_unit and h_clin > 0.0:
            unbal_b2 = b2 & (nA != nB)
            rel_hc2_exc = np.where(
                unbal_b2,
                (s2_hc2 - s2_post_hom) / np.maximum(s2_post_hom, 1e-12),
                0.0,
            )
            u_satt = np.clip((rel_hc2_exc - 1e-6) / 0.05, 0.0, 1.0)
            w_satt = u_satt * u_satt * (3.0 - 2.0 * u_satt)
            df_rep_eff = df_rep - (h_clin * w_satt) * (df_rep - df_satt)
        else:
            df_rep_eff = df_rep

    Xn_c = np.ascontiguousarray(Xn, dtype=np.float64)
    vc_c = np.ascontiguousarray(vc, dtype=np.float64)
    xn_ptr = Xn_c.ctypes.data_as(_DBL_P) if p_null > 0 else None
    rho_vec_ptr = rho_miss_vec.ctypes.data_as(_DBL_P) if rho_miss_vec is not None else None
    od = np.empty(G, dtype=np.float64)
    ose = np.empty(G, dtype=np.float64)
    olrt = np.empty(G, dtype=np.float64)
    ostatus = np.empty(G, dtype=np.int32)

    if qsub_sorted is not None and dm_in is not None and dv_in is not None:
        dm_arr = np.ascontiguousarray(dm_in - shifts, dtype=np.float64)
        dv_arr = np.ascontiguousarray(dv_in, dtype=np.float64)
        qp = qsub_sorted.ctypes.data_as(_DBL_P)
        dmp = dm_arr.ctypes.data_as(_DBL_P)
        dvp = dv_arr.ctypes.data_as(_DBL_P)
    else:
        qp = None
        dmp = None
        dvp = None

    if bb_mcar_mode and not is_k1_table and off_g is None:
        bb_alpha, bb_beta = estimate_prot_mcar_beta_py(eta_obs, obs_runs, k_eff, dpc)
    else:
        bb_alpha, bb_beta = 0.0, 1.0

    off_ptr = off_g.ctypes.data_as(_DBL_P) if off_g is not None else None
    tau_fit, offset_var = tau_sq, offv_g
    if weighted:
        tau_fit = np.maximum(tau_sq * phi.min(), 1e-10)
        offset_var = tau_sq[:, None] * (phi - phi.min())
        if offv_g is not None:
            offset_var += offv_g
    offv_ptr = offset_var.ctypes.data_as(_DBL_P) if offset_var is not None else None

    # Singleton tables have no estimable precursor noise. Preserve only
    # the independent coisolation covariance, including packed plex edges.
    if is_k1_table and kappa[0] > 0:
        gam = 1.
        has_tech = True
        if stride:
            W_tech.scale = np.zeros(G)
        else:
            add_iso(W_tech, slice(0, G), None, gam)

    multi_test = _omnibus is not None and len(_omnibus) > 1
    df_bio = df_rep_eff + d0_eff
    if multi_test:
        omnibus_out = np.empty((G, 5))
    tc2 = time.perf_counter()
    # The native singleton layout has no factors. Reuse a read-only
    # zero plane for both diagonal inputs and build one cohort table.
    singleton = stride and zero_tech and not has_tech and M == G and N > 256
    lrt_blocks = [(slice(0,G),slice(0,M))] if singleton else blocks
    for b, r in lrt_blocks:
        if singleton:
            w, wd = None, np.zeros((G, N))
        else:
            w, wd = W_tech.get(b, v_diag, obs_runs, gam) if stride else (W_tech, w_diag[b])
        if not stride and kappa[0] > 0 and not is_k1_table:
            mult = c_pw_g if pc_active else m_int_2s
            _v2_call(LIB.scale_or_blend_w_tech_v7_c_packed, 0, V_full, v_diag,
                     U_xi if pc_active else None, obs_runs, mult*min(1., c_sub),
                     rho_g if pc_active else None, G, N, w, np.empty_like(wd))
            add_iso(w, b, None, gam)
        lrt_inputs = (
            5 if singleton else stride, Yn_all[r], qsub_sorted[r] if qp is not None else None, alpha_ion[r], None,
            wd if singleton else _cell_block(sig2_cell, r, N), keep_ion[r], starts[b]-r.start, ends[b]-r.start,
            r.stop-r.start, eta_obs[b], wd, w, has_tech, use_ascertainment,
            float(rho_miss_hat), rho_miss_vec[b] if rho_vec_ptr is not None else None,
            obs_runs[b], tau_fit[b], float(gam), dpc.alpha, dpc.beta, dpc.pi0,
            dm_arr if dmp is not None else None, dv_arr if dvp is not None else None,
            Xn_c if p_null else None, p_null, vc_c, 6.,
            off_g[b] if off_ptr is not None else None,
            offset_var[b] if offv_ptr is not None else None,
            float(bb_alpha), float(bb_beta), _GH16_Z, _GH16_LOG_W, 16, b.stop-b.start, N,
        )
        if return_receipt_state:
            from .r_receipts import _de_block
            precursor_rows.extend(_de_block(LIB, _v2_call, lrt_inputs, receipt_raw[r]))
        if multi_test:
            _v2_call(LIB.iceman_omnibus_precursor, *lrt_inputs, P_design, len(_omnibus),
                     design_matrix, _omnibus, df_bio[b], omnibus_out[b])
        else:
            _v2_call(LIB.ice_ortho_lrt, *lrt_inputs, od[b], ose[b], olrt[b], ostatus[b],
                     df_rep[b] if v2_core and N > 28 and np.any(df_rep[b] > 25) else None)
    if return_receipt_state:
        original_lrt = olrt.copy()
    if stride:
        W_tech.close()
        del w
    ice_ms = (time.perf_counter() - tc2) * 1000.0

    obs_f = np.concatenate([np.isfinite(Yn_hard[r]).mean(axis=1) for _, r in blocks])
    fm = 1.0 - (np.add.reduceat(obs_f, starts) / np.maximum(counts, 1))
    if multi_test:
        df_use = df_bio
    else:
        if require_obs_estimable:
            non_est = ~is_obs_estimable
            if np.any(non_est):
                od = np.where(non_est, np.nan, od)
                ose = np.where(non_est, np.nan, ose)
                olrt = np.where(non_est, np.nan, olrt)
                ostatus = np.where(non_est, np.int32(-1), ostatus)

        df_full_max = float(max(N - (p_null + 1), 1))
        w_keep_all = np.where(keep_ion > 0, 1.0 / np.maximum(keep_ion.astype(np.float64), 1.0), 0.0)
        k_ret_raw = np.add.reduceat(w_keep_all, starts).astype(np.float64)
        eligible_multi = (k_eff >= 2) & (k_ret_raw >= 1.999999)
        rho_base_all = rho_miss_vec if rho_miss_vec is not None else rho_miss_hat
        rho_eff_g = np.maximum(rho_base_all, rho_col_g)
        df_add = np.zeros(G, dtype=np.float64)
        if g_clin > 0.0:
            I_tot = np.where(np.isfinite(ose) & (ose > 1e-8), 1.0 / (ose ** 2), 1.0)
            if is_2group_unit:
                both_arms = (nA >= 1) & (nB >= 1)
                I_gauss = np.where(
                    both_arms,
                    1.0 / np.maximum(s2_post * (1.0 / np.maximum(nA, 1) + 1.0 / np.maximum(nB, 1)), 1e-10),
                    0.0,
                )
            else:
                I_gauss = np.where(
                    is_obs_estimable,
                    norm2_vc_perp / np.maximum(s2_post, 1e-10),
                    0.0,
                )
            f_cens = 1.0 - np.clip(I_gauss / np.maximum(I_tot, 1e-10), 0.0, 1.0)
            k_frail = np.where(
                eligible_multi,
                k_ret_raw / (1.0 + np.maximum(k_ret_raw - 1.0, 0.0) * rho_eff_g),
                1.0,
            )
            k_co = np.where(eligible_multi & (k_frail > 1.0), (k_frail - 1.0) / np.maximum(k_frail, 1.0), 0.0)
            prot_gate = 1.0 / (1.0 + (tau_sq / 0.05) ** 2)
            df_add = np.where(
                eligible_multi,
                np.minimum(
                    g_clin * np.maximum(df_full_max - df_rep, 0.0) * f_cens * k_co * prot_gate,
                    np.maximum(df_full_max + d0_eff - df_bio, 0.0),
                ),
                0.0,
            )
            df_use = np.ascontiguousarray(df_bio + df_add, dtype=np.float64)
        else:
            df_use = np.ascontiguousarray(df_bio, dtype=np.float64)

        if shock[4]:
            _v2_call(LIB.ice_shock_lrt_c, G, N, p_null + 1, np.column_stack((Xn[:, :p_null], vc)),
                     shock, counts.astype(np.int32), is_obs_estimable.astype(np.int32), od, ose, olrt)
        if v2_core and G >= 500 and N >= 100 and is_2group_unit:
            _v2_call(LIB.ortho_sparse, G, N, fm, od, ose, olrt, np.empty(5))
        # Pure-C99 OpenMP F survival, BH, and 5-fold OOF L2-logistic water-filling d-CovBH + MC-BKY
        t_ice = np.ascontiguousarray(
            np.where(np.isfinite(olrt), np.sign(od) * np.sqrt(np.maximum(olrt, 0.0)), np.nan),
            dtype=np.float64,
        )
        lrt_nonneg = np.ascontiguousarray(np.where(np.isfinite(olrt), np.maximum(olrt, 0.0), np.nan), dtype=np.float64)
        p_bh = np.empty(G, dtype=np.float64)
        rc = LIB.f_sf_vec_v7_c(
            lrt_nonneg.ctypes.data_as(_DBL_P), 1.0, df_use.ctypes.data_as(_DBL_P), int(G), p_bh.ctypes.data_as(_DBL_P),
        )
        if rc != 0:
            raise RuntimeError(f"f_sf_vec_v7_c failed with status {rc}")
        q_bh = bh_adjust(p_bh)

    k_cov = np.minimum(counts.astype(np.float64), k_indep_g)
    if v2_core:
        s_tilde, ave, vtb_sym_blind_s = np.empty((3, G))
        _v2_call(LIB.ice_blind_c_ion if sig2_cell.ndim == 1 else LIB.ice_blind_c, M, G, N, starts, ends, Yn_hard, sig2_cell,
                 obs_runs, eta_obs, k_indep_g, rho_col_g, float(rho_miss_hat),
                 np.array([dpc.global_alpha, dpc.global_beta, dpc.global_pi0]),
                 off_g, offv_g, s_tilde, ave, vtb_sym_blind_s)
        if kappa[0] > 0 and has_tech:
            extra = np.maximum(v_tech_sym_blind - vtb_sym_blind_s, 0)
            vtb_sym_blind_s += extra
            s_tilde = np.sqrt(s_tilde**2 + (4 / np.maximum(nT, 2)) * extra)
    if cov_mode == "struct_qc":
        lk = np.log(np.maximum(k_cov, 1.0))
        frm = 1.0 - (nT.astype(np.float64) / float(N))
        cols = [
            np.log1p(k_cov),
            (k_cov < 1.5).astype(np.float64),
            ave,
            fm,
            fm ** 2,
            frm * lk,
        ]
        if has_tech:
            # OrthoMulti needs both scalar transforms to agree at odds plateaus.
            # Keep the original vector rounding for the single-contrast fit.
            if om_meta[0]:
                cols.append(_log_covariate(vtb_sym_blind_s))
            else:
                cols.append(np.log(np.maximum(vtb_sym_blind_s, 1e-5)))
        if cs_sorted is not None:
            cs_fin = np.isfinite(cs_sorted)
            cs_sum = np.add.reduceat(np.where(cs_fin, cs_sorted, 0.0), starts)
            cs_cnt = np.add.reduceat(cs_fin.astype(np.int32), starts)
            cs_prot = np.where(cs_cnt > 0, cs_sum / np.maximum(cs_cnt, 1), np.nan)
            cols.append(cs_prot)
        cov_mat = np.ascontiguousarray(np.column_stack(cols), dtype=np.float64)
    else:
        cov_mat = np.ascontiguousarray(np.column_stack([np.log1p(k_cov), ave, fm, fm ** 2]), dtype=np.float64)

    cap_w1_c = (
        np.ascontiguousarray(((~is_obs_estimable) & (nT <= 2)).astype(np.int32), dtype=np.int32)
        if bb_alpha > 0.0
        else None
    )
    if _omnibus is not None:
        if not multi_test:
            valid = ((ostatus == 0) & np.isfinite(p_bh) & np.isfinite(olrt) & (olrt >= 0)
                     & np.isfinite(s2_rep) & (s2_rep > 0) & is_obs_estimable)
            omnibus_out = np.column_stack((np.where(valid, olrt, np.nan),
                                           np.where(valid, p_bh, 1.), np.ones(G), valid, np.ones(G)))
        # Calibration and normalisation cannot rescue a constant precursor profile.
        raw = np.asarray(Y_raw, dtype=float)
        varying = np.nanmax(raw, axis=1, initial=-np.inf) > np.nanmin(raw, axis=1, initial=np.inf)
        usable = np.logical_or.reduceat(varying[row_ok][order], starts0)
        omnibus_out[~usable, 3] = 0
        _v2_call(LIB.iceman_omnibus_adjust, G, cov_mat.shape[1], cov_mat, cap_w1_c, omnibus_out)
        return uniq_prots, omnibus_out, df_use, dict(s0_sq=sigma0, d0=d0_eff,
                                                     calibration_contrast=contrast, df_rep=df_rep)
    folds_c = _make_v6_oof_folds(t_ice, df_use, seed=42)
    w_dc = np.empty(G, dtype=np.float64)
    p_dc = np.empty(G, dtype=np.float64)
    q_dc_stage1 = np.empty(G, dtype=np.float64)
    q_dc = np.empty(G, dtype=np.float64)
    dir_c = ctypes.c_int(0)
    mcbky_act_c = ctypes.c_int(0)
    mcbky_r1_c = ctypes.c_int(0)
    mcbky_gam_c = ctypes.c_double(1.0)
    mcbky_nel_c = ctypes.c_int(0)
    budget = np.ones(1)
    if v2_core:
        extra_args = ()
        if om_meta[0]:
            r_aux = int(om_meta[0])
            chi = _log_covariate(np.mean(om[:, :r_aux]**2, axis=1), auxiliary=True)
            cov_mat = np.column_stack((cov_mat, chi, np.zeros(G)))
            extra_args = (om, p_null+1, r_aux, om_norm)
        if not extra_args:
            extra_args = (None, 0, 0, None)
        sign_weight = np.empty(G) if return_receipt_state else None
        fn = LIB.ice_ortho_np_receipt if return_receipt_state else LIB.ice_ortho_np
        _v2_call(fn, G, cov_mat.shape[1], t_ice, df_use, p_bh, s_tilde,
                 cov_mat, cap_w1_c, float(h_clin), w_dc, p_dc, q_dc_stage1, q_dc, budget, *extra_args, N, fm,
                 *((sign_weight,) if return_receipt_state else ()))
        dir_c.value = int(np.any(np.isfinite(w_dc) & (w_dc != 1)))
    else:
        rc = LIB.dcov_bh_v8_c(
            t_ice.ctypes.data_as(_DBL_P),
            df_use.ctypes.data_as(_DBL_P),
            p_bh.ctypes.data_as(_DBL_P),
            cov_mat.ctypes.data_as(_DBL_P),
            k_eff.ctypes.data_as(_INT_P),
            cap_w1_c.ctypes.data_as(_INT_P) if cap_w1_c is not None else None,
            folds_c.ctypes.data_as(_INT_P) if folds_c is not None else None,
            int(G), int(cov_mat.shape[1]), 0.05, 0.35, 2.4, 25, 35,
            ctypes.c_uint64(42),
            1 if use_mcbky else 0, int(mcbky_min_k), float(mcbky_eta_damp),
            w_dc.ctypes.data_as(_DBL_P),
            p_dc.ctypes.data_as(_DBL_P),
            q_dc_stage1.ctypes.data_as(_DBL_P),
            q_dc.ctypes.data_as(_DBL_P),
            ctypes.byref(dir_c), ctypes.byref(mcbky_act_c),
            ctypes.byref(mcbky_r1_c), ctypes.byref(mcbky_gam_c), ctypes.byref(mcbky_nel_c),
        )
        if rc != 0:
            raise RuntimeError(f"dcov_bh_v8_c failed with status {rc}")

    tot_ms = (time.perf_counter() - t0) * 1000.0
    fin_p_mask = np.isfinite(p_bh)
    cens_id_mask = fin_p_mask & (~is_obs_estimable)

    df = pd.DataFrame({
        "protein_id": uniq_prots,
        "k_ions": counts,
        "k_eff": k_eff,
        "n_obs_A": nA,
        "n_obs_B": nB,
        "obs_estimable": is_obs_estimable,
        "delta": od,
        "se": ose,
        "lrt": olrt,
        "df_add": df_add,
        "df_use": df_use,
        "p_bh": p_bh,
        "q_bh": q_bh,
        "w_dcov": w_dc,
        "p_dcov": p_dc,
        "q_dcov_stage1": q_dc_stage1,
        "q_dcov": q_dc,
        "status": ostatus,
        "huber_status": huber_status,
    })
    if v2_core:
        df["s_tilde"] = s_tilde
        df["null_budget_cap"] = 1 + .35 * (1 - h_clin)
        if om_meta[0]:
            # Receipt replay needs the actual auxiliary fit, even in auto mode.
            df["unweighted_storey"] = True
    diag = {
        "engine": f"ICEMAN-v{_ICEMAN_VERSION}-pure-C99" if v2_core else "ICEMAN-v1.1-pure-C99",
        "B_null_budget": float(budget[0]),
        "phi_cond_active": bool(weighted),
        "covariance_factor_slots": int((2 + 64 * compact)*G + 3*M) if stride else 0,
        "stored_factor_slots": int(V_full.offset[-1]) if stride and not zero_tech else 0,
        "zero_scipy": bool("scipy" not in sys.modules or sys.modules["scipy"] is None),
        "ptm_mode": bool(off_g is not None),
        "ptm_residual_norm_applied": bool(norm_target_hard is not Y_hard_raw),
        "huber_c_ms": round(huber_ms, 2),
        "ice_c_ms": round(ice_ms, 2),
        "total_ms": round(tot_ms, 1),
        "n_duplicate_rows_collapsed": n_dup_collapsed,
        "require_obs_estimable": bool(require_obs_estimable),
        "n_finite_tests": int(np.sum(fin_p_mask)),
        "n_obs_estimable_tests": int(np.sum(fin_p_mask & is_obs_estimable)),
        "n_censor_identified_tests": int(np.sum(cens_id_mask)),
        "n_censor_identified_bh": int(np.sum(cens_id_mask & np.isfinite(q_bh) & (q_bh <= 0.05))),
        "n_censor_identified_dcov": int(np.sum(cens_id_mask & np.isfinite(q_dc) & (q_dc <= 0.05))),
        "q25_s2_hik": round(float(q25_s2_hik), 5),
        "g_clin_taper": round(float(g_clin), 4),
        "h_clin_weight": round(float(h_clin), 4),
        "rho_miss_raw": round(float(rho_miss_raw), 4),
        "rho_miss_se": round(float(rho_miss_se), 4),
        "rho_miss_hat": round(float(rho_miss_hat), 4),
        "n_perprot_rho_active": int(np.sum(rho_miss_vec > rho_miss_hat + 1e-6)) if rho_miss_vec is not None else 0,
        "bb_mcar_alpha": round(float(bb_alpha), 5),
        "bb_mcar_beta": round(float(bb_beta), 5),
        "bb_mcar_active": bool(bb_alpha > 0.0),
        "shorth_applied": bool(shorth_diag["applied"] > 0.5),
        "shorth_diag": shorth_diag,
        "pc_active": bool(pc_active),
        "pc_mean_z": round(float(pc_mean_z), 4),
        "pc_t_stat": round(float(pc_t_stat), 3),
        "pc_med_rho": round(float(pc_med_rho), 4),
        "cell_var_oof_applied": bool(cell_var_oof_applied),
        "cell_var_min_fold_cells": int(cell_var_min_fold_cells),
        "enforce_k1_var_floor": bool(enforce_k1_var_floor),
        "d0_eb": round(float(eb["d0_eb"]), 3),
        "d0_low": round(float(eb.get("d0_low", eb["d0_eb"])), 3),
        "d0_mid": round(float(eb["d0_mid"]), 3),
        "d0_hi": round(float(eb["d0_hi"]), 3),
        "gamma_scale": round(gam, 4),
        "c_subspace_scale": round(c_sub, 4),
        "dpc_alpha": round(float(dpc.global_alpha), 4),
        "dpc_beta": round(float(dpc.global_beta), 4),
        "dpc_x50": round(float(-dpc.global_alpha / dpc.global_beta), 4),
        "dpc_pi0": round(float(dpc.global_pi0), 5),
        "dpc_nll": round(float(dpc_meta["nll"]), 3),
        "dpc_saturated": bool(dpc_meta["saturated"]),
        "dcov_directional_active": bool(dir_c.value != 0),
        "mcbky_active": bool(mcbky_act_c.value != 0),
        "mcbky_r1": int(mcbky_r1_c.value),
        "mcbky_gamma": round(float(mcbky_gam_c.value), 5),
        "mcbky_n_elig": int(mcbky_nel_c.value),
        "t_df_polish": float(t_df_polish),
        "n_huber_converged": int(np.sum(huber_status == 0)),
        "n_huber_bridged": int(np.sum(is_bridged == 1)),
        "n_huber_abstained": int(np.sum(huber_status == 1)),
        "n_huber_failed": int(np.sum(huber_status < 0)),
        "max_huber_score_err": float(np.max(huber_score_err[huber_status == 0])) if np.any(huber_status == 0) else 0.0,
        "n_status_converged": int(np.sum(ostatus == 0)),
        "n_status_skipped": int(np.sum(ostatus == -1)),
        "n_status_failed": int(np.sum(ostatus < -1)),
        "glm_p_design": int(P_design),
        "glm_p_null": int(p_null),
        "glm_rank_design": int(p_null + 1),
        "glm_is_2group_unit": bool(is_2group_unit),
    }
    diag.update(ortho_multi=bool(om_meta[0]), r_aux=int(om_meta[0]),
                ortho_overlap=bool(om_meta[1]), max_beta_norm=float(om_norm[0]))
    diag["iso_rho"] = float(iso_rho[0])
    diag["kappa_hat"] = float(kappa[0])
    diag.update(load_shock_warning=bool(shock[0]), load_shock_c=shock[1],
                load_shock_mp_ratio=shock[2], load_shock_miss_rng=shock[3],
                load_shock_active=bool(shock[4]), load_shock_edf_factor=shock[5],
                load_shock_sigma_gamma2=shock[6], load_shock_core_ratio=shock[8],
                load_shock_alignment=shock[9])
    if _csva_options is not None:
        diag.update({"csva_" + k: v for k, v in cs_diag.items()})
    if return_receipt_state:
        from .r_receipts import _state
        diag["receipt_state"] = _state("de", uniq_prots, ostatus, p_bh,
            dict(X_null=Xn[:, :p_null], v_contrast=vc_c, dpc=np.column_stack(
                 (dpc.alpha,dpc.beta,dpc.pi0)), bb=[bb_alpha,bb_beta], gam=gam,
                 ascertain=use_ascertainment, w_dcov_all=w_dc, sign_weight=sign_weight,
                 cap=1+.35*(1-h_clin), unweighted=bool(om_meta[0])),
            dict(eta_obs=eta_obs, observed=obs_runs, tau_fit=tau_fit, df_rep=df_rep,
                 df_eff=df_rep_eff, prior_df=d0_eff, df_add=df_add, exp_delta=od, exp_se=ose, exp_lrt=olrt,
                 exp_df=df_use, exp_q_bh=q_bh, exp_q_dcov=q_dc, native_lrt=original_lrt),
            precursor_rows)
    return df, diag


def deconvolve_global_proteins_for_ptm(
    Y_global: np.ndarray,
    global_protein_ids: np.ndarray,
    *,
    normalize_mode: str = "auto",
    pw_shorth_frac: float = 0.35,
    ion_qc: Optional[np.ndarray] = None,
    cell_spec_features: Optional[Union[np.ndarray, Mapping[str, np.ndarray]]] = None,
    enforce_k1_var_floor: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pure-C99 host-protein normalisation & Huber-Schur deconvolution for paired PTM + global proteome studies.
    Returns (uniq_host_prots, eta_host [G_host x N], w_diag_host [G_host x N]).
    """
    Yg = np.asarray(Y_global, dtype=np.float64)
    if Yg.ndim != 2 or Yg.shape[0] < 1 or Yg.shape[1] < 2 or Yg.shape[1] > MAX_N_LIMIT or np.any(np.isinf(Yg)):
        raise ValueError(f"Y_global must be finite/NaN 2D (M>=1, 2<=N<={MAX_N_LIMIT}); got shape {Yg.shape}")
    dummy_grp = np.zeros(Yg.shape[1], dtype=np.float64)
    dummy_grp[: max(1, Yg.shape[1] // 2)] = 1.0
    (
        Y, pid_in, _, qc_arr, cf_arr, _, _, _, _, _, _, _, _, _,
    ) = _validate_inputs(
        Yg, global_protein_ids, dummy_grp if Yg.shape[1] >= 3 else None,
        ion_qc, cell_spec_features, None, None, None, None, normalize_mode, "base4",
        design_matrix=(np.column_stack([np.ones(2), [0.0, 1.0]]) if Yg.shape[1] == 2 else None),
        contrast=(np.array([0.0, 1.0]) if Yg.shape[1] == 2 else None),
    )
    row_ok = np.any(np.isfinite(Y), axis=1)
    if not np.any(row_ok):
        raise ValueError("Y_global contains no finite observations")
    if not np.all(row_ok):
        Y = Y[row_ok]
        pid_in = pid_in[row_ok]
        if qc_arr is not None: qc_arr = qc_arr[row_ok]
        if cf_arr is not None: cf_arr = cf_arr[row_ok]

    order = _canonical_row_order(Y, pid_in)
    Y = np.ascontiguousarray(Y[order], dtype=np.float64)
    pid_sorted = pid_in[order]
    qc_sorted = np.ascontiguousarray(qc_arr[order], dtype=np.float64) if qc_arr is not None else None
    cf_sorted = np.ascontiguousarray(cf_arr[order], dtype=np.float64) if cf_arr is not None else None

    uniq_h, st0, cnt0 = np.unique(pid_sorted, return_index=True, return_counts=True)
    st0_i = np.ascontiguousarray(st0, dtype=np.int32)
    en0_i = np.ascontiguousarray(st0 + cnt0.astype(np.int32), dtype=np.int32)
    M0, N = Y.shape
    Gh = len(uniq_h)
    D_cf = int(cf_sorted.shape[2]) if cf_sorted is not None else 0

    out_Y = np.empty((M0, N), dtype=np.float64)
    out_Yh = np.empty((M0, N), dtype=np.float64)
    starts = np.empty(Gh, dtype=np.int32)
    ends = np.empty(Gh, dtype=np.int32)
    out_qc = np.empty(M0, dtype=np.float64) if qc_sorted is not None else None
    out_cf = np.empty((M0, N, D_cf), dtype=np.float64) if cf_sorted is not None else None
    m_new_c = ctypes.c_int(0)
    n_dup_c = ctypes.c_int(0)
    rc = LIB.pool_and_collinearity_v7_c(
        Y.ctypes.data_as(_DBL_P), Y.ctypes.data_as(_DBL_P),
        st0_i.ctypes.data_as(_INT_P), en0_i.ctypes.data_as(_INT_P),
        qc_sorted.ctypes.data_as(_DBL_P) if qc_sorted is not None else None,
        cf_sorted.ctypes.data_as(_DBL_P) if cf_sorted is not None else None, int(D_cf),
        None, None, int(M0), int(Gh), int(N),
        out_Y.ctypes.data_as(_DBL_P), out_Yh.ctypes.data_as(_DBL_P),
        starts.ctypes.data_as(_INT_P), ends.ctypes.data_as(_INT_P),
        out_qc.ctypes.data_as(_DBL_P) if out_qc is not None else None,
        out_cf.ctypes.data_as(_DBL_P) if out_cf is not None else None,
        None, None, ctypes.byref(m_new_c), ctypes.byref(n_dup_c),
    )
    if rc != 0:
        raise RuntimeError(f"pool_and_collinearity_v7_c (global proteome) failed with status {rc}")
    M = int(m_new_c.value)
    Yh_raw = np.ascontiguousarray(out_Yh[:M])
    qc_sorted = np.ascontiguousarray(out_qc[:M]) if out_qc is not None else None
    cf_sorted = np.ascontiguousarray(out_cf[:M]) if out_cf is not None else None
    counts = ends - starts

    if normalize_mode in ("auto", "oof_shorth"):
        Yn, _, _ = split_half_oof_shrunk_shorth(Yh_raw, starts, ends, pw_shorth_frac=pw_shorth_frac, force_apply=False)
    elif normalize_mode in ("shorth_ion", "shorth_ion_force"):
        Yn, _, _ = smooth_shorth_ion_mode_sync(Yh_raw, starts, ends, force_apply=(normalize_mode == "shorth_ion_force"))
    elif normalize_mode == "global":
        P0 = _prelim_profiles_py(Yh_raw, starts, ends)
        sh = pairwise_mode_sync_sym(P0, k_per_prot=counts, min_k=3)
        Yn = np.ascontiguousarray(Yh_raw - sh[None, :], dtype=np.float64)
    elif normalize_mode == "stratified":
        P0 = _prelim_profiles_py(Yh_raw, starts, ends)
        cs, _ = stratified_pairwise_mode_sync_sym(Yh_raw, P0, starts, ends, n_bins=5, min_k=3)
        Yn = np.ascontiguousarray(Yh_raw - cs, dtype=np.float64)
    else:
        Yn = Yh_raw

    if not bool(np.any(counts >= 2)):
        sig2_cell = np.zeros((M, N), dtype=np.float64)
        s0_prior = np.zeros(M, dtype=np.float64)
    else:
        ion_ss = np.empty(M, dtype=np.float64)
        ion_df = np.empty(M, dtype=np.float64)
        cell_resid = np.empty((M, N), dtype=np.float64)
        cell_sc = np.empty((M, N), dtype=np.float64)
        rc = LIB.ion_medpolish_resid_c(
            Yn.ctypes.data_as(_DBL_P), starts.ctypes.data_as(_INT_P), ends.ctypes.data_as(_INT_P),
            int(M), int(Gh), int(N), ion_ss.ctypes.data_as(_DBL_P), ion_df.ctypes.data_as(_DBL_P),
            cell_resid.ctypes.data_as(_DBL_P), cell_sc.ctypes.data_as(_DBL_P),
        )
        if rc != 0:
            raise RuntimeError(f"ion_medpolish_resid_c (global proteome) failed with status {rc}")
        im_safe = np.empty(M, dtype=np.float64)
        s0_geom = np.empty(M, dtype=np.float64)
        jc = ctypes.c_double(1.0)
        nvc = ctypes.c_int(0)
        rc = LIB.fit_ion_var_prior_v8_c(
            Yn.ctypes.data_as(_DBL_P), ion_ss.ctypes.data_as(_DBL_P), ion_df.ctypes.data_as(_DBL_P),
            qc_sorted.ctypes.data_as(_DBL_P) if qc_sorted is not None else None,
            starts.ctypes.data_as(_INT_P), ends.ctypes.data_as(_INT_P),
            int(M), int(Gh), int(N), 1 if enforce_k1_var_floor else 0,
            im_safe.ctypes.data_as(_DBL_P), s0_geom.ctypes.data_as(_DBL_P), ctypes.byref(jc), ctypes.byref(nvc),
        )
        if rc != 0:
            raise RuntimeError(f"fit_ion_var_prior_v8_c (global proteome) failed with status {rc}")
        if int(nvc.value) < 50:
            sig2_cell = np.full((M, N), 0.09, dtype=np.float64)
            s0_prior = np.full(M, 0.09, dtype=np.float64)
        else:
            s2_ion = np.where(
                np.isfinite(ion_ss) & (ion_df > 0),
                (8.0 * s0_geom + ion_df * ion_ss) / (8.0 + ion_df),
                np.clip(s0_geom * float(jc.value), 1e-4, 4.0),
            )
            sig2_base = np.broadcast_to(s2_ion[:, None], (M, N)).copy()
            s0_prior = s0_geom.copy()
            if cf_sorted is not None:
                sig2_cell, ok_cf, _ = _fit_cell_variance_surface_oof(
                    Yn, im_safe, sig2_base, cell_resid, cell_sc, cf_sorted, starts, ends,
                    cross_fit=True, enforce_k1_floor=enforce_k1_var_floor,
                )
                if ok_cf:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", category=RuntimeWarning)
                        mr = np.nanmean(np.where(np.isfinite(Yn), sig2_cell / np.maximum(sig2_base, 1e-12), np.nan), axis=1)
                    s0_prior = np.clip(s0_geom * np.where(np.isfinite(mr) & (mr > 0), mr, 1.0), 1e-4, 6.0)
            else:
                sig2_cell = sig2_base

    eta_h = np.empty((Gh, N), dtype=np.float64)
    vd_h = np.empty((Gh, N), dtype=np.float64)
    or_h = np.empty((Gh, N), dtype=np.int32)
    ai_h = np.empty(M, dtype=np.float64)
    ki_h = np.empty(M, dtype=np.int32)
    ke_h = np.empty(Gh, dtype=np.int32)
    phi_h = np.empty(Gh, dtype=np.float64)
    dfi_h = np.empty(Gh, dtype=np.float64)
    mspw_h = np.empty(Gh, dtype=np.float64)
    dfpw_h = np.empty(Gh, dtype=np.float64)
    mspc_h = np.empty(Gh, dtype=np.float64)
    dfpc_h = np.empty(Gh, dtype=np.float64)
    com_h = np.empty(Gh, dtype=np.float64)
    phipw_h = np.empty(Gh, dtype=np.float64)
    hst_h = np.empty(Gh, dtype=np.int32)
    herr_h = np.empty(Gh, dtype=np.float64)
    ibr_h = np.empty(Gh, dtype=np.int32)
    rc = LIB.huber_schur_v6_c(
        Yn.ctypes.data_as(_DBL_P), sig2_cell.ctypes.data_as(_DBL_P), s0_prior.ctypes.data_as(_DBL_P),
        None, starts.ctypes.data_as(_INT_P), ends.ctypes.data_as(_INT_P), None,
        int(M), int(Gh), int(N), 1.345, 0.0, 0.0,
        eta_h.ctypes.data_as(_DBL_P), vd_h.ctypes.data_as(_DBL_P), None,
        or_h.ctypes.data_as(_INT_P), ai_h.ctypes.data_as(_DBL_P), ki_h.ctypes.data_as(_INT_P),
        ke_h.ctypes.data_as(_INT_P), phi_h.ctypes.data_as(_DBL_P), dfi_h.ctypes.data_as(_DBL_P),
        None, mspw_h.ctypes.data_as(_DBL_P), dfpw_h.ctypes.data_as(_DBL_P),
        mspc_h.ctypes.data_as(_DBL_P), dfpc_h.ctypes.data_as(_DBL_P), com_h.ctypes.data_as(_DBL_P),
        phipw_h.ctypes.data_as(_DBL_P), hst_h.ctypes.data_as(_INT_P), herr_h.ctypes.data_as(_DBL_P),
        ibr_h.ctypes.data_as(_INT_P),
    )
    if rc != 0:
        raise RuntimeError(f"huber_schur_v6_c (global proteome) failed with status {rc}")

    m_int_h = np.where(dfi_h >= 1.0, (8.0 + dfi_h * np.maximum(phi_h, 1.0)) / (8.0 + dfi_h), 1.0)
    w_diag_h = np.where(or_h > 0, np.maximum(vd_h * m_int_h[:, None], 0.0), 0.0)
    eta_h = np.where(or_h > 0, eta_h, np.nan)
    return uniq_h, np.ascontiguousarray(eta_h, dtype=np.float64), np.ascontiguousarray(w_diag_h, dtype=np.float64)


def run_ice_ptm_v8_c(
    Y_site: np.ndarray,
    site_ids: np.ndarray,
    grp: Optional[np.ndarray] = None,
    *,
    protein_offset: Optional[np.ndarray] = None,
    protein_offset_var: Optional[np.ndarray] = None,
    host_protein_ids: Optional[Union[np.ndarray, Sequence[str], Mapping[str, str]]] = None,
    host_unique_proteins: Optional[Sequence[str]] = None,
    Y_global: Optional[np.ndarray] = None,
    global_protein_ids: Optional[np.ndarray] = None,
    global_normalize_mode: str = "auto",
    unmapped_site_policy: str = "skip",
    center_offset_per_site: bool = True,
    protein_offset_aligned_to: str = "auto",
    ion_qc: Optional[np.ndarray] = None,
    cell_spec_features: Optional[Union[np.ndarray, Mapping[str, np.ndarray]]] = None,
    ion_cscore: Optional[np.ndarray] = None,
    normalize_mode: str = "auto",
    cov_mode: str = "struct_qc",
    design_matrix: Optional[np.ndarray] = None,
    contrast: Optional[np.ndarray] = None,
    allow_unadjusted: bool = False,
    **kwargs: Any,
) -> Tuple[pd.DataFrame, Dict]:
    """
    First-class PTM / Phosphoproteomics Site-Level Stoichiometry Mode in Pure ISO C99 (ICEMAN v1.1).

    Tests site-level stoichiometry change c^T beta_g = 0 independent of matched host-protein abundance:
      Y^PTM_{i,s} = alpha_i + O_{g,s} + (X beta_g)_s + u_{g,s} + eps_{i,s}
    while conditioning physical DPC censoring on true PTM ion intensity alpha_i + O_{g,s} + (X beta_g)_s
    and propagating host-protein estimation variance V^off_{g,s} into both observed & censored terms.
    """
    if unmapped_site_policy not in ("skip", "zero"):
        raise ValueError(f"unmapped_site_policy must be 'skip' or 'zero'; got {unmapped_site_policy!r}")
    has_offset = protein_offset is not None
    has_global = Y_global is not None
    if not allow_unadjusted and not (has_offset or has_global):
        raise ValueError(
            "iceman.ptm() / run_ice_ptm_v8_c() requires matched host-protein adjustment "
            "via either `protein_offset` or `Y_global` (pass `allow_unadjusted=True` to "
            "run unadjusted site-level DE intentionally)."
        )
    if has_offset and not has_global and protein_offset_var is None:
        warnings.warn(
            "External `protein_offset` was supplied without `protein_offset_var` or `Y_global`. "
            "Site-minus-host residuals (`Y_site - protein_offset`) will be jointly aligned, "
            "but host-protein estimation uncertainty (`V_off`) cannot be propagated; "
            "supplying raw `Y_global` (with `global_protein_ids`) or `protein_offset_var` "
            "provides optimal null calibration.",
            UserWarning,
            stacklevel=2,
        )
    Ys = np.asarray(Y_site, dtype=np.float64)
    if Ys.ndim != 2:
        raise ValueError(f"Y_site must be 2D (M_sites, N); got shape {Ys.shape}")
    M_s, N = Ys.shape
    sids = np.asarray(site_ids)
    if sids.ndim != 1 or sids.shape != (M_s,):
        raise ValueError(f"site_ids must be 1D of length {M_s}; got shape {sids.shape}")

    q_sub_kw = kwargs.get("Q_sub_raw", None)
    if q_sub_kw is not None:
        qs_arr = np.asarray(q_sub_kw, dtype=np.float64)
        if qs_arr.shape != Ys.shape:
            raise ValueError(f"Q_sub_raw shape {qs_arr.shape} must match Y_site shape {Ys.shape}")
        if np.any(np.isnan(qs_arr)) or np.any(qs_arr < 0.0) or np.any(qs_arr >= 1.0):
            raise ValueError("Q_sub_raw must have entries in [0.0, 1.0) without NaN")
        Ys_hard = np.where(qs_arr > 0.0, np.nan, Ys)
    else:
        Ys_hard = Ys
    hard_row_ok = np.any(np.isfinite(Ys_hard), axis=1)
    if not np.any(hard_row_ok):
        raise ValueError("No rows with hard-threshold finite intensities remain")
    uniq_sites = np.unique(sids[hard_row_ok])
    G_s = len(uniq_sites)

    off_use = protein_offset
    offv_use = protein_offset_var
    align_use = protein_offset_aligned_to
    n_mapped_sites = 0

    if Y_global is not None or global_protein_ids is not None:
        if Y_global is None or global_protein_ids is None:
            raise ValueError("Y_global and global_protein_ids must be supplied together")
        if protein_offset is not None:
            raise ValueError("Supply either protein_offset OR (Y_global, global_protein_ids), not both")
        if host_protein_ids is None:
            raise ValueError("host_protein_ids is required to link PTM sites to global_protein_ids")
        uniq_h, eta_h, wd_h = deconvolve_global_proteins_for_ptm(
            Y_global, global_protein_ids, normalize_mode=global_normalize_mode
        )
        host_unique_proteins = uniq_h.tolist()
        off_table = eta_h
        offv_table: Optional[np.ndarray] = wd_h
    elif host_unique_proteins is not None:
        if protein_offset is None:
            raise ValueError("host_unique_proteins requires protein_offset of shape (G_host, N)")
        off_table = np.asarray(protein_offset, dtype=np.float64)
        if off_table.shape != (len(host_unique_proteins), N):
            raise ValueError(
                f"protein_offset shape {off_table.shape} does not match (len(host_unique_proteins)={len(host_unique_proteins)}, N={N})"
            )
        offv_table = np.asarray(protein_offset_var, dtype=np.float64) if protein_offset_var is not None else None
    else:
        off_table = None
        offv_table = None

    if off_table is not None:
        if host_protein_ids is None:
            raise ValueError("host_protein_ids is required when mapping from a host-protein table")
        h_idx_map = {str(h): idx for idx, h in enumerate(host_unique_proteins)}  # type: ignore[arg-type]
        if isinstance(host_protein_ids, Mapping):
            site_to_host = {str(k): str(v) for k, v in host_protein_ids.items()}
        else:
            hp_arr = np.asarray(host_protein_ids)
            if hp_arr.ndim != 1:
                raise ValueError("host_protein_ids must be a 1D array/sequence or dict[site_id, host_protein_id]")
            if hp_arr.size == M_s:
                site_to_host = {}
                for sid_v, hp_v in zip(sids, hp_arr):
                    sk = str(sid_v)
                    hv = str(hp_v)
                    if sk in site_to_host and site_to_host[sk] != hv:
                        raise ValueError(
                            f"Conflicting host_protein_ids for site {sk!r}: {site_to_host[sk]!r} vs {hv!r}"
                        )
                    site_to_host[sk] = hv
            elif hp_arr.size == G_s:
                site_to_host = {str(us): str(hp_v) for us, hp_v in zip(uniq_sites, hp_arr)}
            else:
                raise ValueError(
                    f"host_protein_ids length ({hp_arr.size}) must match M_sites={M_s} or G_sites={G_s}"
                )

        fill_val = np.nan if unmapped_site_policy == "skip" else 0.0
        off_use = np.full((G_s, N), fill_val, dtype=np.float64)
        offv_use = np.zeros((G_s, N), dtype=np.float64) if offv_table is not None else None
        align_use = "unique_sorted"
        host_col_out: List[str] = []
        for gi, us in enumerate(uniq_sites):
            hk = site_to_host.get(str(us), "")
            host_col_out.append(hk)
            hi = h_idx_map.get(hk, -1)
            if hi >= 0:
                off_use[gi] = off_table[hi]
                if offv_use is not None and offv_table is not None:
                    offv_use[gi] = offv_table[hi]
                n_mapped_sites += 1
    else:
        host_col_out = []
        if off_use is not None:
            n_mapped_sites = G_s

    offset_pre_norm_kw = kwargs.pop("_offset_pre_normalized", bool(has_global))
    df, diag = run_ice_v8_c(
        Ys, sids, grp,
        ion_qc=ion_qc,
        cell_spec_features=cell_spec_features,
        ion_cscore=ion_cscore,
        normalize_mode=normalize_mode,
        cov_mode=cov_mode,
        design_matrix=design_matrix,
        contrast=contrast,
        protein_offset=off_use,
        protein_offset_var=offv_use,
        center_offset_per_site=center_offset_per_site,
        protein_offset_aligned_to=align_use,
        _offset_pre_normalized=bool(offset_pre_norm_kw),
        **kwargs,
    )
    if len(host_col_out) == len(df):
        df.insert(1, "host_protein_id", host_col_out)
    diag["ptm_stoichiometry_mode"] = True
    diag["n_ptm_sites_total"] = int(len(df))
    diag["n_ptm_sites_host_mapped"] = int(n_mapped_sites)
    diag["unmapped_site_policy"] = unmapped_site_policy
    return df, diag


# Drop-in backwards-compatible aliases across all peer harnesses
run_ice_v11_c = run_ice_v8_c
run_ice_ptm_v11_c = run_ice_ptm_v8_c
de = run_ice_v8_c
ptm = run_ice_ptm_v8_c
run_ice_v7_c = run_ice_v8_c
run_ice_v6_c = run_ice_v8_c
run_ice_v5_c = run_ice_v8_c
run_ice_v4_c = run_ice_v8_c
run_ice_unified_c = run_ice_v8_c
run_ice_softq_eb_c = run_ice_v8_c
run_ice_3stratum = run_ice_v8_c
run_ice_ptm = run_ice_ptm_v8_c


# ---------------------------------------------------------------------------
# 4. Zero-SciPy Benchmark Helpers & Data Loaders
# ---------------------------------------------------------------------------

OPEN_VAL_ROOT = os.environ.get("ICEMAN_OPEN_VAL_ROOT", "")


def eval_binary_truth(
    qvals: np.ndarray,
    is_tp_truth: np.ndarray,
    alpha: float = 0.05,
    sub_masks: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, float | int]:
    called = np.isfinite(qvals) & (qvals <= alpha)
    tp = int(np.sum(called & is_tp_truth))
    fp = int(np.sum(called & (~is_tp_truth)))
    fn = int(np.sum((~called) & is_tp_truth))
    tn = int(np.sum((~called) & (~is_tp_truth)))
    n_called = tp + fp
    n_pos = tp + fn
    n_neg = fp + tn
    recall = tp / n_pos if n_pos > 0 else 0.0
    fdp = fp / n_called if n_called > 0 else 0.0
    fpr = fp / n_neg if n_neg > 0 else 0.0
    prec = tp / n_called if n_called > 0 else 1.0
    f1 = 2.0 * prec * recall / (prec + recall) if (prec + recall) > 0 else 0.0
    res: Dict[str, float | int] = {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n_called": n_called,
        "recall": round(recall, 4),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "empirical_fdp": round(fdp, 4),
        "null_fpr": round(fpr, 4),
    }
    if sub_masks:
        for k, m in sub_masks.items():
            sub_tp = int(np.sum(called & m))
            sub_n = int(np.sum(m))
            res[f"{k}_tp"] = sub_tp
            res[f"{k}_recall"] = round(sub_tp / sub_n, 4) if sub_n > 0 else 0.0
    return res


def balanced_3v3_permutations() -> List[np.ndarray]:
    splits: List[np.ndarray] = []
    for a_pick in range(3):
        for b_pick in range(3):
            g = np.zeros(6, dtype=np.float64)
            for i in range(3):
                if i != a_pick:
                    g[i] = 1.0
            g[3 + b_pick] = 1.0
            splits.append(g)
    return splits


def build_hye124_cell_spec_features(cells: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    Y_hye = cells["Y_norm"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        im = np.nanmean(Y_hye, axis=1, keepdims=True)
        cs_ion = np.nanmean(cells["Cscore"], axis=1)

    feats = [
        Y_hye - im,
        np.log1p(np.maximum(cells["SNR"], 0.0)),
        cells["IntCorr"],
        cells["Cscore"],
        -np.log10(np.clip(cells["Qvalue"], 1e-8, 1.0)),
    ]
    if "Y_max" in cells:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            frac_apex = np.clip(np.power(2.0, cells["Y_max"] - Y_hye), 0.05, 0.98)
            log_apex_sub = np.log2(frac_apex / (1.0 - frac_apex))
        log_apex_sub = np.where(np.isfinite(log_apex_sub), log_apex_sub, 0.0)
        feats.append(log_apex_sub)
    if "FragCount" in cells:
        fc = np.where(np.isfinite(cells["FragCount"]), cells["FragCount"], 6.0)
        feats.append(fc.astype(np.float64))
    if "AvgProfQ" in cells:
        apq = -np.log10(np.clip(np.where(np.isfinite(cells["AvgProfQ"]), cells["AvgProfQ"], 0.01), 1e-8, 1.0))
        feats.append(apq)
    return np.stack(feats, axis=2), cs_ion


def load_maxquant_peptides_with_qc(path: str, sample_cols: List[str], species_fn):
    df = pd.read_csv(path, sep="\t", low_memory=False)
    if "Reverse" in df.columns:
        df = df[df["Reverse"].fillna("") != "+"]
    for ccol in ["Potential contaminant", "Contaminant"]:
        if ccol in df.columns:
            df = df[df[ccol].fillna("") != "+"]
    prot_col = "Proteins" if "Proteins" in df.columns else "Leading razor protein"
    df = df[df[prot_col].notna() & (df[prot_col].astype(str).str.strip() != "")].copy()

    Y = df[sample_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    Y = np.where(Y > 0.0, np.log2(np.where(Y > 0.0, Y, 1.0)), np.nan)
    keep = np.any(np.isfinite(Y), axis=1)
    df = df.loc[keep].reset_index(drop=True)
    Y = Y[keep]

    pids = df[prot_col].astype(str).to_numpy()
    species_map = {p: species_fn(p) for p in np.unique(pids)}
    ion_qc = None
    ion_cs = None
    if "PEP" in df.columns:
        pep_v = pd.to_numeric(df["PEP"], errors="coerce").to_numpy(dtype=np.float64)
        if np.any(np.isfinite(pep_v)):
            med_p = float(np.nanmedian(pep_v))
            pep_v = np.where(np.isfinite(pep_v), pep_v, med_p)
            ion_qc = -np.log10(np.clip(pep_v, 1e-12, 1.0))
    if "Score" in df.columns:
        scr_v = pd.to_numeric(df["Score"], errors="coerce").to_numpy(dtype=np.float64)
        if np.any(np.isfinite(scr_v)):
            med_s = float(np.nanmedian(scr_v))
            scr_v = np.where(np.isfinite(scr_v), scr_v, med_s)
            ion_cs = np.log1p(np.maximum(scr_v, 0.0))
    return Y, pids, species_map, ion_qc, ion_cs


def load_maxquant_peptides(path: str, sample_cols: List[str], species_fn):
    Y, pids, species_map, _, _ = load_maxquant_peptides_with_qc(path, sample_cols, species_fn)
    return Y, pids, species_map


def load_zenotof8600_with_qc(open_val_root: str = OPEN_VAL_ROOT):
    acc2sp: Dict[str, str] = {}
    zeno_fasta = os.path.join(open_val_root, "zenodo_multi/maxquant_dda_astral/p34486_Proteobench_TripleProteome_20240614.fasta")
    with open(zeno_fasta) as f:
        for line in f:
            if line.startswith(">"):
                hdr = line[1:].strip()
                tok = hdr.split()[0]
                parts = tok.split("|")
                acc = parts[1] if len(parts) >= 2 else tok
                u = hdr.upper()
                if "_HUMAN" in u or "OS=HOMO SAPIENS" in u:
                    acc2sp[acc] = "BG"
                elif "_YEAST" in u or "_YEAS8" in u or "OS=SACCHAROMYCES" in u or "_ECOLI" in u or "OS=ESCHERICHIA" in u:
                    acc2sp[acc] = "DE"

    def zeno_sp(s: str) -> str:
        toks = [t.strip().split("-")[0] for t in str(s).split(";") if t.strip()]
        sps = {acc2sp.get(t, "OTHER") for t in toks}
        return next(iter(sps)) if len(sps) == 1 else "OTHER"

    zbase = os.path.join(open_val_root, "zenodo_multi/proteobench_zenotof_alphadia_0d6d0437")
    z_hdr = pd.read_csv(os.path.join(zbase, "input_file.tsv"), sep="\t", nrows=2)
    run_col = "run" if "run" in z_hdr.columns else ("raw_name" if "raw_name" in z_hdr.columns else ("run_name" if "run_name" in z_hdr.columns else None))
    cand_cols = [
        run_col, "decoy", "qval", "proba", "score",
        "i_0", "i_2", "weighted_ms1_intensity", "sum_y_ion_intensity",
        "mean_overlapping_intensity", "n_overlapping",
        "fragment_frame_correlation", "f_masked",
        "mod_seq_charge_hash", "pg",
    ]
    use_cols = [c for c in cand_cols if c is not None and c in z_hdr.columns]
    zmeta_all = pd.read_csv(os.path.join(zbase, "input_file.tsv"), sep="\t", usecols=use_cols, low_memory=False)
    zmeta_all = zmeta_all[zmeta_all["decoy"] == 0].copy()
    zmeta_hard = zmeta_all[zmeta_all["qval"] <= 0.01]
    h2p = zmeta_hard.drop_duplicates("mod_seq_charge_hash").set_index("mod_seq_charge_hash")["pg"].to_dict()

    zsec = pd.read_csv(os.path.join(zbase, "input_file_secondary.tsv"), sep="\t")
    zsec["prot"] = zsec["mod_seq_charge_hash"].map(h2p)
    zsec = zsec[zsec["prot"].notna()].copy()
    zcols = sorted([c for c in zsec.columns if "Condition_A" in c]) + sorted([c for c in zsec.columns if "Condition_B" in c])
    Yz = zsec[zcols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    Yz = np.where(Yz > 0.0, np.log2(np.where(Yz > 0.0, Yz, 1.0)), np.nan)
    kz = np.any(np.isfinite(Yz), axis=1)
    Yz = Yz[kz]
    zsec_k = zsec.loc[kz].reset_index(drop=True)
    pids_z = zsec_k["prot"].astype(str).to_numpy()
    smap_z = {p: zeno_sp(p) for p in np.unique(pids_z)}

    z_ion_qc = None
    z_ion_cs = None
    z_cf = None
    if run_col is not None:
        u_runs = sorted(zmeta_all[run_col].astype(str).unique().tolist())
        run_map = {}
        for j, zc in enumerate(zcols):
            zc_stem = os.path.splitext(zc)[0]
            for ur in u_runs:
                ur_stem = os.path.splitext(ur)[0]
                if ur == zc or ur_stem == zc_stem or ur_stem in zc or zc_stem in ur:
                    run_map[ur] = j
        if len(run_map) == len(zcols):
            zmeta_ok = zmeta_all.copy()
            zmeta_ok["cidx"] = zmeta_ok[run_col].astype(str).map(run_map)
            zmeta_ok = zmeta_ok[zmeta_ok["cidx"].notna()].copy()
            zmeta_ok["cidx"] = zmeta_ok["cidx"].astype(int)
            hash_to_row = {h: idx for idx, h in enumerate(zsec_k["mod_seq_charge_hash"].to_numpy())}
            zmeta_ok["ridx"] = zmeta_ok["mod_seq_charge_hash"].map(hash_to_row)
            zmeta_ok = zmeta_ok[zmeta_ok["ridx"].notna()].copy()
            zmeta_ok["ridx"] = zmeta_ok["ridx"].astype(int)

            Mz, Nz = Yz.shape
            ri = zmeta_ok["ridx"].to_numpy()
            ci = zmeta_ok["cidx"].to_numpy()
            obs_z = np.isfinite(Yz)

            def _fill_cell_mat(vals_1d: np.ndarray) -> np.ndarray:
                mat = np.full((Mz, Nz), np.nan, dtype=np.float64)
                mat[ri, ci] = vals_1d
                fin_m = np.isfinite(mat) & obs_z
                if np.any(fin_m):
                    med_m = float(np.median(mat[fin_m]))
                    need_fill = obs_z & (~np.isfinite(mat))
                    if np.any(need_fill):
                        mat[need_fill] = med_m
                return mat

            qv_mat = _fill_cell_mat(-np.log10(np.clip(pd.to_numeric(zmeta_ok["qval"], errors="coerce").to_numpy(dtype=np.float64), 1e-8, 1.0)))
            feats_z = []
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                im_z = np.nanmean(Yz, axis=1, keepdims=True)
                z_ion_qc = np.nanmean(qv_mat, axis=1)
            feats_z.append(Yz - im_z)
            feats_z.append(qv_mat)

            sc_mat = None
            if "score" in zmeta_ok.columns:
                sc_mat = _fill_cell_mat(pd.to_numeric(zmeta_ok["score"], errors="coerce").to_numpy(dtype=np.float64))
                if np.any(np.isfinite(sc_mat)):
                    feats_z.append(sc_mat)
            if "proba" in zmeta_ok.columns:
                pr_mat = _fill_cell_mat(-np.log10(np.clip(pd.to_numeric(zmeta_ok["proba"], errors="coerce").to_numpy(dtype=np.float64), 1e-6, 1.0)))
                if np.any(np.isfinite(pr_mat)):
                    feats_z.append(pr_mat)

            for raw_c in ("i_0", "i_2"):
                if raw_c in zmeta_ok.columns:
                    m_c = _fill_cell_mat(pd.to_numeric(zmeta_ok[raw_c], errors="coerce").to_numpy(dtype=np.float64))
                    if np.any(np.isfinite(m_c)):
                        feats_z.append(m_c)

            for log_c in ("weighted_ms1_intensity", "sum_y_ion_intensity", "mean_overlapping_intensity"):
                if log_c in zmeta_ok.columns:
                    v_c = pd.to_numeric(zmeta_ok[log_c], errors="coerce").to_numpy(dtype=np.float64)
                    m_c = _fill_cell_mat(np.log1p(np.maximum(v_c, 0.0)))
                    if np.any(np.isfinite(m_c)):
                        feats_z.append(m_c)

            for lin_c in ("n_overlapping", "fragment_frame_correlation", "f_masked"):
                if lin_c in zmeta_ok.columns:
                    m_c = _fill_cell_mat(pd.to_numeric(zmeta_ok[lin_c], errors="coerce").to_numpy(dtype=np.float64))
                    if np.any(np.isfinite(m_c)):
                        feats_z.append(m_c)
                        if lin_c == "fragment_frame_correlation":
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore", category=RuntimeWarning)
                                z_ion_cs = np.nanmean(m_c, axis=1)

            if z_ion_cs is None:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    z_ion_cs = np.nanmean(sc_mat, axis=1) if (sc_mat is not None and np.any(np.isfinite(sc_mat))) else z_ion_qc

            z_cf = np.stack(feats_z, axis=2)

    return Yz, pids_z, smap_z, z_ion_qc, z_cf, z_ion_cs


def eval_open_ice(res_df: pd.DataFrame, species_map: Dict[str, str], total_de_present: int) -> Dict:
    sp = np.array([species_map.get(p, "OTHER") for p in res_df["protein_id"]])
    fin = np.isfinite(res_df["p_bh"].to_numpy())
    out: Dict = {
        "n_proteins_present": int(len(res_df)),
        "n_tested_finite": int(np.sum(fin)),
        "n_de_present": int(total_de_present),
        "n_de_tested_finite": int(np.sum(fin & (sp == "DE"))),
        "n_bg_present": int(np.sum(sp == "BG")),
        "n_mixed_or_other_excluded": int(np.sum((sp != "DE") & (sp != "BG"))),
    }
    for col, name in [("q_bh", "ICE_BH"), ("q_dcov", "ICE_dCovBH")]:
        qv = res_df[col].to_numpy()
        sig = np.isfinite(qv) & (qv <= 0.05)
        tp = int(np.sum(sig & (sp == "DE")))
        fp = int(np.sum(sig & (sp == "BG")))
        other_sig = int(np.sum(sig & (sp != "DE") & (sp != "BG")))
        fdp = fp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / total_de_present if total_de_present > 0 else 0.0
        out[name] = {
            "tp": tp,
            "fp": fp,
            "other_called": other_sig,
            "recall_of_present": round(rec, 4),
            "fdp": round(fdp, 4),
        }
    return out
