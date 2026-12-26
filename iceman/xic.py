#!/usr/bin/env python3
"""
ICEMAN General Raw MS1 XIC Recovery Module (`iceman.xic`).

Zero SciPy, zero scikit-learn, zero pyteomics. Requires only Python stdlib,
NumPy, and the portable pure ISO C99 shared library `libraw_xic_v8.so`
(or `libiceman_xic.so` when installed inside the `iceman` package).

Public API:
  - parse_mzml_ms1(mzml_path, cache_npz=None, min_intensity=0.0)
  - align_runs_lowess(RT_mat, MZ_mat, ...)
  - run_xic_recovery(mzml_files, precursor_table, *, occupied_peaks=None, lib_path=None, ...)
  - Optional Proteome Discoverer .msf adapter: transfer_msf_ms1(...)
"""
from __future__ import annotations

import base64
import csv
import ctypes
import gzip
import hashlib
import os
import pickle
import sys
import time
import warnings
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

N_C_FEATS = 12
PROTON_MASS = 1.007276467
_LIB_CACHE: Dict[str, ctypes.CDLL] = {}
_DLL_DIR_HANDLES: List[Any] = []


# ---------------------------------------------------------------------------
# Pure-NumPy mathematical primitives (Zero SciPy / Zero scikit-learn)
# ---------------------------------------------------------------------------

def pava_nondecreasing(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Exact weighted Pool Adjacent Violators Algorithm (PAVA), non-decreasing."""
    blocks: List[List[float]] = []  # [sum_wy, sum_w, start_idx, end_idx]
    for i in range(len(y)):
        wi = float(max(w[i], 1e-12))
        blocks.append([wi * float(y[i]), wi, i, i])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b2 = blocks.pop()
            b1 = blocks[-1]
            b1[0] += b2[0]
            b1[1] += b2[1]
            b1[3] = b2[3]
    out = np.empty(len(y), dtype=np.float64)
    for swy, sw, i0, i1 in blocks:
        out[int(i0) : int(i1) + 1] = swy / sw
    return out


def rankdata_average(a: np.ndarray) -> np.ndarray:
    """Pure-NumPy average-tie rankdata (exact parity with scipy.stats.rankdata)."""
    arr = np.asarray(a, dtype=np.float64)
    n = int(arr.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sa = arr[order]
    edges = np.flatnonzero(np.concatenate(([True], sa[1:] != sa[:-1], [True])))
    ranks = np.empty(n, dtype=np.float64)
    for k in range(edges.shape[0] - 1):
        lo = int(edges[k])
        hi = int(edges[k + 1])
        ranks[order[lo:hi]] = 0.5 * (lo + hi - 1) + 1.0
    return ranks


def spearman_rho_np(x: np.ndarray, y: np.ndarray) -> float:
    """Pure-NumPy tie-aware Spearman rank correlation."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.shape[0] < 3 or xa.shape[0] != ya.shape[0]:
        return float("nan")
    rx = rankdata_average(xa)
    ry = rankdata_average(ya)
    rx -= float(np.mean(rx))
    ry -= float(np.mean(ry))
    denom = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    if not np.isfinite(denom) or denom <= 0.0:
        return float("nan")
    return float(np.dot(rx, ry) / denom)


def lowess_1d_grid(
    x: np.ndarray,
    y: np.ndarray,
    grid_x: np.ndarray,
    frac: float = 0.02,
    n_iter: int = 2,
    min_k: int = 30,
) -> np.ndarray:
    """Strictly order-invariant robust tricube local-linear LOWESS evaluated on sorted grid_x."""
    ord_i = np.lexsort((y, x))
    xs = x[ord_i]
    ys = y[ord_i]
    n = int(xs.shape[0])
    if n < 5:
        return np.full(grid_x.shape[0], float(np.median(ys)) if n > 0 else 0.0, dtype=np.float64)
    k = max(min(int(np.ceil(frac * n)), n), min(min_k, n))
    rob_w = np.ones(n, dtype=np.float64)
    g_out = np.empty(grid_x.shape[0], dtype=np.float64)

    for it in range(n_iter + 1):
        for j in range(grid_x.shape[0]):
            gx = float(grid_x[j])
            idx = int(np.searchsorted(xs, gx))
            l_i = max(0, idx - k)
            r_i = min(n, idx + k)
            sub_x = xs[l_i:r_i]
            sub_y = ys[l_i:r_i]
            sub_rw = rob_w[l_i:r_i]
            dx = np.abs(sub_x - gx)
            if dx.shape[0] > k:
                o_d = np.lexsort((sub_x, dx))[:k]
                sub_x = sub_x[o_d]
                sub_y = sub_y[o_d]
                sub_rw = sub_rw[o_d]
                dx = dx[o_d]
            h = float(np.max(dx))
            if h <= 1e-12:
                g_out[j] = float(np.median(sub_y))
                continue
            u = dx / (h * 1.0001)
            w = ((1.0 - u ** 3) ** 3) * sub_rw
            sw = float(np.sum(w))
            if sw <= 1e-12:
                g_out[j] = float(np.median(sub_y))
                continue
            dx_c = sub_x - gx
            s0 = sw
            s1 = float(np.sum(w * dx_c))
            s2 = float(np.sum(w * dx_c * dx_c))
            t0 = float(np.sum(w * sub_y))
            t1 = float(np.sum(w * dx_c * sub_y))
            det = s0 * s2 - s1 * s1
            if det > 1e-12 * s0 * max(s2, 1e-12):
                g_out[j] = (s2 * t0 - s1 * t1) / det
            else:
                g_out[j] = t0 / s0
        if it < n_iter:
            res = np.abs(ys - np.interp(xs, grid_x, g_out))
            scale = float(np.median(res)) * 6.0
            if scale <= 1e-12:
                break
            rob_w = (1.0 - np.clip(res / scale, 0.0, 1.0) ** 2) ** 2
    return g_out


def weighted_row_median(mat: np.ndarray, col_w: np.ndarray) -> np.ndarray:
    """Strictly column-order-invariant weighted median along axis=1 ignoring NaNs."""
    M = int(mat.shape[0])
    out = np.full(M, np.nan, dtype=np.float64)
    for i in range(M):
        row = mat[i]
        ok = np.isfinite(row)
        if not np.any(ok):
            continue
        vals = row[ok]
        ws = col_w[ok]
        if vals.shape[0] == 1:
            out[i] = float(vals[0])
            continue
        ord_v = np.argsort(vals, kind="mergesort")
        sv = vals[ord_v]
        sw = ws[ord_v]
        cw = np.cumsum(sw)
        half = 0.5 * cw[-1]
        idx = int(np.searchsorted(cw, half))
        idx = min(idx, sv.shape[0] - 1)
        out[i] = float(sv[idx])
    return out


def invert_lowess_rt_warp(ref_rt: np.ndarray, gx: np.ndarray, g_drt: np.ndarray) -> np.ndarray:
    """Invert raw_rt + interp(raw_rt, gx, g_drt) = ref_rt via 4 fixed-point iterations."""
    r = ref_rt - np.interp(ref_rt, gx, g_drt)
    for _ in range(3):
        r = ref_rt - np.interp(r, gx, g_drt)
    return r


def _fit_l2_logistic_irls(
    X: np.ndarray,
    y: np.ndarray,
    sample_w: np.ndarray,
    lam: float = 2.0,
    max_iter: int = 25,
    tol: float = 1e-9,
) -> Tuple[float, np.ndarray]:
    """Exact pure-NumPy Newton-Raphson (IRLS) weighted L2-regularised logistic regression."""
    n, d = X.shape
    Xb = np.column_stack([np.ones(n, dtype=np.float64), X])
    theta = np.zeros(d + 1, dtype=np.float64)
    reg = np.zeros(d + 1, dtype=np.float64)
    reg[1:] = lam
    reg_mat = np.diag(reg)

    for _ in range(max_iter):
        eta = np.clip(Xb @ theta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        g = Xb.T @ (sample_w * (p - y)) + reg * theta
        w_cur = sample_w * np.maximum(p * (1.0 - p), 1e-8)
        H = (Xb.T * w_cur) @ Xb + reg_mat
        H[0, 0] += 1e-10
        step = np.linalg.solve(H, g)
        theta -= step
        if float(np.max(np.abs(step))) < tol:
            break
    return float(theta[0]), theta[1:].copy()


# ---------------------------------------------------------------------------
# Native C99 shared library loader & ctypes binding
# ---------------------------------------------------------------------------

def _default_lib_candidates() -> List[Path]:
    here = Path(__file__).resolve().parent
    cands: List[Path] = []
    env_p = os.environ.get("ICEMAN_XIC_LIB")
    if env_p:
        cands.append(Path(env_p))
    if sys.platform == "win32":
        lib_names = (
            "iceman_xic.dll",
            "raw_xic_v8.dll",
            "libiceman_xic.dll",
            "libraw_xic_v8.so",
            "libiceman_xic.so",
            "_iceman_xic.so",
            "libraw_xic_v8.dylib",
            "libiceman_xic.dylib",
        )
    elif sys.platform == "darwin":
        lib_names = (
            "libraw_xic_v8.dylib",
            "libiceman_xic.dylib",
            "iceman_xic.dll",
            "libraw_xic_v8.so",
            "libiceman_xic.so",
            "_iceman_xic.so",
        )
    else:
        lib_names = (
            "libraw_xic_v8.so",
            "libiceman_xic.so",
            "_iceman_xic.so",
            "iceman_xic.dll",
            "libraw_xic_v8.dylib",
            "libiceman_xic.dylib",
        )
    for name in lib_names:
        cands.append(here / "_native" / name)
        cands.append(here / name)
        cands.append(here / "native" / name)
        cands.append(here.parent / "native" / name)
    for pat in ("_iceman_xic*.so", "libiceman_xic*.so", "*iceman_xic*.dll"):
        cands.extend(sorted(here.glob(pat)))
    return cands


def load_xic_lib(lib_path: Optional[Union[str, Path]] = None) -> Tuple[ctypes.CDLL, Any]:
    """Load `libraw_xic_v8.so` (or packaged `iceman` XIC shared library) and bind C ABI."""
    resolved: Optional[Path] = None
    if lib_path is not None:
        resolved = Path(lib_path).resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Requested XIC native library not found: {resolved}")
    else:
        for cand in _default_lib_candidates():
            if cand.exists():
                resolved = cand.resolve()
                break
        if resolved is None:
            raise FileNotFoundError(
                "Could not locate libraw_xic_v8.so / libiceman_xic.so / iceman_xic.dll. "
                "Pass lib_path=... or set ICEMAN_XIC_LIB."
            )

    key = str(resolved)
    lib = _LIB_CACHE.get(key)
    if lib is None:
        if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
            dll_dir = str(resolved.parent)
            if os.path.isdir(dll_dir):
                try:
                    _DLL_DIR_HANDLES.append(os.add_dll_directory(dll_dir))
                except OSError:
                    pass
        lib = ctypes.CDLL(key)
        _LIB_CACHE[key] = lib

    fn = getattr(lib, "extract_raw_xic_v8_c", None)
    if fn is None:
        fn = getattr(lib, "extract_raw_xic_v6_c", None)
    if fn is None:
        raise AttributeError(f"Library {resolved} exports neither extract_raw_xic_v8_c nor extract_raw_xic_v6_c")

    if not getattr(fn, "_iceman_bound", False):
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        fn.restype = ctypes.c_int
        fn._iceman_bound = True
    return lib, fn


def run_c_xic_batch(
    scan_rts: np.ndarray,
    scan_offsets: np.ndarray,
    all_mzs: np.ndarray,
    all_ints: np.ndarray,
    q_mz: np.ndarray,
    q_rt: np.ndarray,
    q_chg: np.ndarray,
    ppm_tol: float,
    rt_tol: float,
    ppm_mad: float,
    rt_mad: float,
    min_consec_m0: int = 3,
    min_consec_m01: int = 2,
    min_corr_m01: float = 0.60,
    max_iso_err1: float = 1.5,
    min_snr: float = 3.0,
    lib_path: Optional[Union[str, Path]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Preflight-checked ctypes call into `extract_raw_xic_v8_c`."""
    if scan_rts.ndim != 1 or scan_offsets.ndim != 1:
        raise ValueError("scan_rts and scan_offsets must be 1D")
    if scan_offsets.shape[0] != scan_rts.shape[0] + 1:
        raise ValueError("scan_offsets length must equal len(scan_rts) + 1")
    if all_mzs.ndim != 1 or all_ints.ndim != 1 or all_mzs.shape[0] != all_ints.shape[0]:
        raise ValueError("all_mzs and all_ints must be 1D of equal length")
    if int(scan_offsets[0]) != 0 or int(scan_offsets[-1]) != int(all_mzs.shape[0]):
        raise ValueError("scan_offsets endpoints must match [0, len(all_mzs)]")
    if q_mz.ndim != 1 or q_rt.ndim != 1 or q_chg.ndim != 1:
        raise ValueError("q_mz, q_rt, q_chg must be 1D")
    if not (q_mz.shape[0] == q_rt.shape[0] == q_chg.shape[0]):
        raise ValueError("q_mz, q_rt, q_chg lengths must match")

    n_q = int(q_mz.shape[0])
    st = np.zeros(n_q, dtype=np.int32)
    l2a = np.full(n_q, np.nan, dtype=np.float64)
    amz = np.full(n_q, np.nan, dtype=np.float64)
    art = np.full(n_q, np.nan, dtype=np.float64)
    ps = np.full(n_q, np.nan, dtype=np.float64)
    feats = np.full((n_q, N_C_FEATS), np.nan, dtype=np.float64)
    if n_q == 0:
        return st, l2a, amz, art, ps, feats

    scan_rts_c = np.ascontiguousarray(scan_rts, dtype=np.float64)
    scan_offsets_c = np.ascontiguousarray(scan_offsets, dtype=np.int64)
    all_mzs_c = np.ascontiguousarray(all_mzs, dtype=np.float64)
    all_ints_c = np.ascontiguousarray(all_ints, dtype=np.float32)
    q_mz_c = np.ascontiguousarray(q_mz, dtype=np.float64)
    q_rt_c = np.ascontiguousarray(q_rt, dtype=np.float64)
    q_chg_c = np.ascontiguousarray(q_chg, dtype=np.int32)

    _, fn = load_xic_lib(lib_path=lib_path)
    rc = fn(
        scan_rts_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        scan_offsets_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        int(scan_rts_c.shape[0]),
        all_mzs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        all_ints_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(all_mzs_c.shape[0]),
        q_mz_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        q_rt_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        q_chg_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        n_q,
        float(ppm_tol),
        float(rt_tol),
        float(ppm_mad),
        float(rt_mad),
        int(min_consec_m0),
        int(min_consec_m01),
        float(min_corr_m01),
        float(max_iso_err1),
        float(min_snr),
        st.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        l2a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        amz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        art.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ps.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        feats.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        raise RuntimeError(f"extract_raw_xic_v8_c failed with rc={rc}")
    return st, l2a, amz, art, ps, feats


# ---------------------------------------------------------------------------
# Pure-stdlib streaming .mzML MS1 CSR parser (Zero pyteomics / Zero SciPy)
# ---------------------------------------------------------------------------

def _strip_ns(tag: str) -> str:
    idx = tag.rfind("}")
    return tag[idx + 1 :] if idx != -1 else tag


def _decode_mzml_binary(bda_elem: ET.Element) -> Tuple[Optional[str], Optional[np.ndarray]]:
    kind: Optional[str] = None
    dtype: Optional[np.dtype] = None
    compressed = False
    b64_text: Optional[str] = None

    for child in bda_elem:
        ctag = _strip_ns(child.tag)
        if ctag == "cvParam":
            acc = child.attrib.get("accession", "")
            if acc == "MS:1000514":
                kind = "mz"
            elif acc == "MS:1000515":
                kind = "int"
            elif acc == "MS:1000523":
                dtype = np.dtype("<f8")
            elif acc == "MS:1000521":
                dtype = np.dtype("<f4")
            elif acc == "MS:1000574":
                compressed = True
            elif acc == "MS:1000576":
                compressed = False
        elif ctag == "binary":
            b64_text = child.text

    if kind is None or dtype is None:
        return kind, None
    if not b64_text:
        return kind, np.empty(0, dtype=dtype)
    raw = base64.b64decode(b64_text)
    if compressed:
        raw = zlib.decompress(raw)
    if len(raw) == 0:
        return kind, np.empty(0, dtype=dtype)
    return kind, np.frombuffer(raw, dtype=dtype)


def _sha256_file(path: Union[str, Path]) -> str:
    """Compute SHA-256 hex digest of a file using streaming 1 MiB reads."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_mzml_cache_key(mzml_path: Union[str, Path], min_intensity: float = 0.0) -> str:
    """Return the content-addressed SHA-256 cache key for an `.mzML` source file."""
    return _sha256_file(mzml_path)


def parse_mzml_ms1(
    mzml_path: Union[str, Path],
    cache_npz: Optional[Union[str, Path]] = None,
    min_intensity: float = 0.0,
) -> Dict[str, np.ndarray]:
    """
    Stream-parse MS1 scans from a .mzML (or .mzML.gz) file into CSR arrays using
    ONLY Python stdlib XML + base64 + zlib + NumPy (zero pyteomics, zero SciPy).

    If `mzml_path` is already a `.npz` CSR cache, loads it directly.
    If `cache_npz` is provided, verifies the stored `source_sha256` against the
    source `.mzML` file before reusing it; stale or unkeyed caches are invalidated
    and rebuilt automatically.

    Returns dict with contiguous arrays:
      - scan_rts: float64 (n_scans,) in minutes, non-decreasing
      - scan_offsets: int64 (n_scans + 1,)
      - all_mzs: float64 (total_peaks,), sorted ascending within each scan
      - all_ints: float32 (total_peaks,), finite and > min_intensity
    """
    p = Path(mzml_path)
    if p.suffix.lower() == ".npz":
        with np.load(p) as npz:
            return {
                "scan_rts": np.ascontiguousarray(npz["scan_rts"], dtype=np.float64),
                "scan_offsets": np.ascontiguousarray(npz["scan_offsets"], dtype=np.int64),
                "all_mzs": np.ascontiguousarray(npz["all_mzs"], dtype=np.float64),
                "all_ints": np.ascontiguousarray(npz["all_ints"], dtype=np.float32),
            }

    if not p.exists():
        raise FileNotFoundError(f"mzML file not found: {p}")

    src_sha: Optional[str] = None
    if cache_npz is not None:
        src_sha = _sha256_file(p)
        cp = Path(cache_npz)
        if cp.exists():
            try:
                with np.load(cp) as npz:
                    cached_sha = str(npz["source_sha256"].item()) if "source_sha256" in npz.files else None
                    cached_min_int = float(npz["min_intensity"].item()) if "min_intensity" in npz.files else None
                    if cached_sha == src_sha and (cached_min_int is None or cached_min_int == float(min_intensity)):
                        return {
                            "scan_rts": np.ascontiguousarray(npz["scan_rts"], dtype=np.float64),
                            "scan_offsets": np.ascontiguousarray(npz["scan_offsets"], dtype=np.int64),
                            "all_mzs": np.ascontiguousarray(npz["all_mzs"], dtype=np.float64),
                            "all_ints": np.ascontiguousarray(npz["all_ints"], dtype=np.float32),
                        }
            except Exception:
                pass

    scan_rts_list: List[float] = []
    mz_chunks: List[np.ndarray] = []
    int_chunks: List[np.ndarray] = []

    opener = gzip.open if p.suffix.lower() == ".gz" else open
    with opener(p, "rb") as fh:
        context = ET.iterparse(fh, events=("end",))
        for _, elem in context:
            tag = _strip_ns(elem.tag)
            if tag != "spectrum":
                continue

            ms_level: Optional[int] = None
            is_ms1_cv = False
            rt_min: Optional[float] = None
            bda_list: Optional[ET.Element] = None

            for child in elem:
                ctag = _strip_ns(child.tag)
                if ctag == "cvParam":
                    acc = child.attrib.get("accession", "")
                    if acc == "MS:1000511":
                        try:
                            ms_level = int(child.attrib.get("value", "0"))
                        except ValueError:
                            ms_level = 0
                    elif acc == "MS:1000579":
                        is_ms1_cv = True
                elif ctag == "scanList":
                    for scan in child:
                        if _strip_ns(scan.tag) == "scan":
                            for sc in scan:
                                if _strip_ns(sc.tag) == "cvParam" and sc.attrib.get("accession") == "MS:1000016":
                                    val_s = sc.attrib.get("value")
                                    if val_s is not None:
                                        v = float(val_s)
                                        u_acc = sc.attrib.get("unitAccession", "")
                                        u_name = sc.attrib.get("unitName", "").lower()
                                        if u_acc == "UO:0000010" or "second" in u_name:
                                            v /= 60.0
                                        rt_min = v
                                        break
                        if rt_min is not None:
                            break
                elif ctag == "binaryDataArrayList":
                    bda_list = child

            if (ms_level == 1 or (ms_level is None and is_ms1_cv)) and rt_min is not None and np.isfinite(rt_min):
                mzs_arr: Optional[np.ndarray] = None
                ints_arr: Optional[np.ndarray] = None
                if bda_list is not None:
                    for bda in bda_list:
                        if _strip_ns(bda.tag) == "binaryDataArray":
                            k, arr = _decode_mzml_binary(bda)
                            if k == "mz":
                                mzs_arr = arr
                            elif k == "int":
                                ints_arr = arr

                if mzs_arr is not None and ints_arr is not None and mzs_arr.shape[0] == ints_arr.shape[0] and mzs_arr.shape[0] > 0:
                    mzs64 = mzs_arr.astype(np.float64, copy=False)
                    ints32 = ints_arr.astype(np.float32, copy=False)
                    # Preserve non-finite or negative intensities verbatim so the C99 kernel
                    # applies the exact same fail-closed NO-PEAK policy to .mzML and direct CSR inputs (#176 2-M1).
                    keep = (
                        np.isfinite(mzs64)
                        & (mzs64 > 0.0)
                        & (~np.isfinite(ints32) | (ints32 < 0.0) | (ints32 > min_intensity))
                    )
                    if not np.all(keep):
                        mzs64 = mzs64[keep]
                        ints32 = ints32[keep]
                    if mzs64.shape[0] > 1 and np.any(mzs64[1:] < mzs64[:-1]):
                        ord_m = np.argsort(mzs64, kind="mergesort")
                        mzs64 = mzs64[ord_m]
                        ints32 = ints32[ord_m]
                    scan_rts_list.append(rt_min)
                    mz_chunks.append(np.ascontiguousarray(mzs64, dtype=np.float64))
                    int_chunks.append(np.ascontiguousarray(ints32, dtype=np.float32))
                else:
                    scan_rts_list.append(rt_min)
                    mz_chunks.append(np.empty(0, dtype=np.float64))
                    int_chunks.append(np.empty(0, dtype=np.float32))

            elem.clear()

    n_scans = len(scan_rts_list)
    if n_scans == 0:
        out = {
            "scan_rts": np.empty(0, dtype=np.float64),
            "scan_offsets": np.zeros(1, dtype=np.int64),
            "all_mzs": np.empty(0, dtype=np.float64),
            "all_ints": np.empty(0, dtype=np.float32),
        }
    else:
        scan_rts = np.array(scan_rts_list, dtype=np.float64)
        if n_scans > 1 and np.any(scan_rts[1:] < scan_rts[:-1]):
            ord_s = np.argsort(scan_rts, kind="mergesort")
            scan_rts = scan_rts[ord_s]
            mz_chunks = [mz_chunks[int(i)] for i in ord_s]
            int_chunks = [int_chunks[int(i)] for i in ord_s]
        lengths = np.array([c.shape[0] for c in mz_chunks], dtype=np.int64)
        scan_offsets = np.empty(n_scans + 1, dtype=np.int64)
        scan_offsets[0] = 0
        np.cumsum(lengths, out=scan_offsets[1:])
        all_mzs = np.concatenate(mz_chunks) if int(scan_offsets[-1]) > 0 else np.empty(0, dtype=np.float64)
        all_ints = np.concatenate(int_chunks) if int(scan_offsets[-1]) > 0 else np.empty(0, dtype=np.float32)
        out = {
            "scan_rts": np.ascontiguousarray(scan_rts, dtype=np.float64),
            "scan_offsets": np.ascontiguousarray(scan_offsets, dtype=np.int64),
            "all_mzs": np.ascontiguousarray(all_mzs, dtype=np.float64),
            "all_ints": np.ascontiguousarray(all_ints, dtype=np.float32),
        }

    if cache_npz is not None:
        cp = Path(cache_npz)
        cp.parent.mkdir(parents=True, exist_ok=True)
        if src_sha is None:
            src_sha = _sha256_file(p)
        np.savez(
            cp,
            source_sha256=np.array(src_sha),
            min_intensity=np.array(float(min_intensity), dtype=np.float64),
            **out,
        )

    return out


# ---------------------------------------------------------------------------
# Strictly S_N-invariant 2-pass iterated anchor-only LOWESS RT + ppm(RT)
# ---------------------------------------------------------------------------

def align_runs_lowess(
    RT_mat: np.ndarray,
    MZ_mat: np.ndarray,
    *,
    lowess_rt_frac: float = 0.02,
    lowess_ppm_frac: float = 0.06,
    n_grid: int = 400,
) -> Dict[str, Any]:
    """
    Strictly label-blind, S_N run-order invariant 2-pass iterated anchor-only
    tricube LOWESS RT alignment + anchor-only LOWESS ppm(RT) mass calibration.
    """
    RT_mat = np.asarray(RT_mat, dtype=np.float64)
    MZ_mat = np.asarray(MZ_mat, dtype=np.float64)
    M, N = RT_mat.shape

    n_hard_runs = np.sum(np.isfinite(RT_mat), axis=1)
    anc_p1 = n_hard_runs >= max(N - 1, 2)
    if int(np.sum(anc_p1)) < 500:
        anc_p1 = n_hard_runs >= max(min(N // 2, 4), 2)
    if int(np.sum(anc_p1)) < 300:
        anc_p1 = n_hard_runs >= 2

    anc_p2 = n_hard_runs >= max(min(N // 2, 4), 2)
    if int(np.sum(anc_p2)) < 500:
        anc_p2 = n_hard_runs >= 2

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        ref_mz_init = np.nanmedian(MZ_mat, axis=1)
        ref_rt = np.nanmedian(RT_mat, axis=1)

    rt_warps: List[Tuple[np.ndarray, np.ndarray]] = []
    rt_mads = np.full(N, 0.10, dtype=np.float64)
    RT_al = RT_mat.copy()

    # Pass 1
    for s in range(N):
        ok = np.isfinite(RT_mat[:, s]) & anc_p1
        if int(np.sum(ok)) < 50:
            ok = np.isfinite(RT_mat[:, s]) & (n_hard_runs >= 2)
        if int(np.sum(ok)) < 2:
            gx = np.array([0.0, 1.0], dtype=np.float64)
            g_drt = np.zeros(2, dtype=np.float64)
            RT_al[:, s] = RT_mat[:, s]
            rt_mads[s] = 0.10
            continue
        rt_s = RT_mat[ok, s]
        ref_s = ref_rt[ok]
        gx = np.linspace(float(np.min(rt_s)), float(np.max(rt_s)), n_grid)
        g_drt = lowess_1d_grid(rt_s, ref_s - rt_s, gx, frac=lowess_rt_frac, n_iter=2)
        RT_al[:, s] = RT_mat[:, s] + np.interp(RT_mat[:, s], gx, g_drt)
        rt_mads[s] = max(float(np.median(np.abs(RT_al[ok, s] - ref_s)) * 1.4826), 0.02)

    # Pass 2
    col_w = 1.0 / np.maximum(rt_mads, 0.02) ** 2
    ref_rt = weighted_row_median(RT_al, col_w)
    rt_warps = []
    for s in range(N):
        ok = np.isfinite(RT_mat[:, s]) & anc_p2
        if int(np.sum(ok)) < 50:
            ok = np.isfinite(RT_mat[:, s]) & (n_hard_runs >= 2)
        if int(np.sum(ok)) < 2:
            gx = np.array([0.0, 1.0], dtype=np.float64)
            g_drt = np.zeros(2, dtype=np.float64)
            rt_warps.append((gx, g_drt))
            RT_al[:, s] = RT_mat[:, s]
            rt_mads[s] = 0.10
            continue
        rt_s = RT_mat[ok, s]
        ref_s = ref_rt[ok]
        gx = np.linspace(float(np.min(rt_s)), float(np.max(rt_s)), n_grid)
        g_drt = lowess_1d_grid(rt_s, ref_s - rt_s, gx, frac=lowess_rt_frac, n_iter=2)
        rt_warps.append((gx, g_drt))
        RT_al[:, s] = RT_mat[:, s] + np.interp(RT_mat[:, s], gx, g_drt)
        rt_mads[s] = max(float(np.median(np.abs(RT_al[ok, s] - ref_s)) * 1.4826), 0.02)

    col_w2 = 1.0 / np.maximum(rt_mads, 0.02) ** 2
    ref_rt = weighted_row_median(RT_al, col_w2)

    ppm_warps: List[Tuple[np.ndarray, np.ndarray]] = []
    ppm_mads = np.full(N, 0.50, dtype=np.float64)
    ppm_shifts = np.zeros(N, dtype=np.float64)
    MZ_al = MZ_mat.copy()
    for s in range(N):
        ok = np.isfinite(MZ_mat[:, s]) & np.isfinite(RT_mat[:, s]) & anc_p2
        if int(np.sum(ok)) < 50:
            ok = np.isfinite(MZ_mat[:, s]) & np.isfinite(RT_mat[:, s]) & (n_hard_runs >= 2)
        gx = rt_warps[s][0]
        if int(np.sum(ok)) < 2:
            g_ppm = np.zeros_like(gx)
            ppm_warps.append((gx, g_ppm))
            ppm_shifts[s] = 0.0
            ppm_mads[s] = 0.50
            MZ_al[:, s] = MZ_mat[:, s]
            continue
        rt_s = RT_mat[ok, s]
        dppm = 1e6 * (MZ_mat[ok, s] - ref_mz_init[ok]) / ref_mz_init[ok]
        g_ppm = lowess_1d_grid(rt_s, dppm, gx, frac=lowess_ppm_frac, n_iter=2)
        ppm_warps.append((gx, g_ppm))
        p_hat = np.interp(rt_s, gx, g_ppm)
        ppm_shifts[s] = float(np.median(dppm))
        ppm_mads[s] = max(float(np.median(np.abs(dppm - p_hat)) * 1.4826), 0.35)
        MZ_al[:, s] = MZ_mat[:, s] / (1.0 + np.interp(RT_mat[:, s], gx, g_ppm) * 1e-6)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        ref_mz = np.nanmedian(MZ_al, axis=1)

    rt_tols = np.clip(4.5 * rt_mads, 0.15, 0.45)

    return {
        "ref_mz": ref_mz,
        "ref_rt": ref_rt,
        "rt_warps": rt_warps,
        "ppm_warps": ppm_warps,
        "ppm_shifts": ppm_shifts,
        "rt_mads": rt_mads,
        "ppm_mads": ppm_mads,
        "rt_tols": rt_tols,
        "MZ_al": MZ_al,
        "RT_al": RT_al,
    }


# ---------------------------------------------------------------------------
# Strict 1-to-1 occupancy filter + union-find collision resolution + 5-fold OOF
# ---------------------------------------------------------------------------

def _filter_occupied_and_resolve_1to1(
    miss_idx: np.ndarray,
    st: np.ndarray,
    l2a: np.ndarray,
    amz: np.ndarray,
    art: np.ndarray,
    ps: np.ndarray,
    feats: np.ndarray,
    occ_mz: np.ndarray,
    occ_rt: np.ndarray,
    precs: np.ndarray,
    pids: np.ndarray,
    occ_ppm: float = 5.0,
    occ_rt_tol: float = 0.20,
    col_ppm: float = 5.0,
    col_rt_tol: float = 0.15,
    collision_margin: float = 2.0,
) -> Tuple[List[Tuple[int, float, float, float, float, np.ndarray]], int, int, int]:
    """Identical occupancy exclusion + order-independent union-find 1-to-1 resolution."""
    hits = np.where(st == 1)[0]
    if hits.size == 0:
        return [], 0, 0, 0

    n_occ = int(occ_mz.shape[0])
    kept: List[int] = []
    n_occ_drop = 0
    for h in hits:
        mz_h = float(amz[h])
        rt_h = float(art[h])
        if n_occ > 0:
            tol = mz_h * (occ_ppm * 1e-6)
            i0 = int(np.searchsorted(occ_mz, mz_h - tol, side="left"))
            i1 = int(np.searchsorted(occ_mz, mz_h + tol, side="right"))
            if i1 > i0 and np.any(np.abs(occ_rt[i0:i1] - rt_h) <= occ_rt_tol):
                n_occ_drop += 1
                continue
        kept.append(int(h))

    nk = len(kept)
    if nk == 0:
        return [], n_occ_drop, 0, 0

    kept_arr = np.array(kept, dtype=np.int64)
    order = np.argsort(amz[kept_arr], kind="mergesort")
    sk = kept_arr[order]
    s_mz = amz[sk]
    s_rt = art[sk]

    parent = list(range(nk))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for a in range(nk):
        mz_a = s_mz[a]
        rt_a = s_rt[a]
        mz_hi = mz_a * (1.0 + col_ppm * 1e-6)
        b = a + 1
        while b < nk and s_mz[b] <= mz_hi:
            if abs(s_rt[b] - rt_a) <= col_rt_tol:
                union(a, b)
            b += 1

    comps: Dict[int, List[int]] = {}
    for a in range(nk):
        comps.setdefault(find(a), []).append(int(sk[a]))

    winners: List[Tuple[int, float, float, float, float, np.ndarray]] = []
    n_col_drop = 0
    n_abstained = 0
    for members in comps.values():
        if len(members) == 1:
            h = members[0]
            winners.append((int(miss_idx[h]), float(l2a[h]), float(ps[h]), float(amz[h]), float(art[h]), feats[h].copy()))
        else:
            members.sort(key=lambda h: (float(ps[h]), str(precs[int(miss_idx[h])])))
            top_h = members[0]
            top_sc = float(ps[top_h])
            top_prot = str(pids[int(miss_idx[top_h])])
            ambig = any(
                str(pids[int(miss_idx[h])]) != top_prot and (float(ps[h]) - top_sc) <= collision_margin
                for h in members[1:]
            )
            if ambig:
                n_col_drop += len(members)
                n_abstained += 1
            else:
                n_col_drop += len(members) - 1
                winners.append(
                    (int(miss_idx[top_h]), float(l2a[top_h]), top_sc, float(amz[top_h]), float(art[top_h]), feats[top_h].copy())
                )

    return winners, n_occ_drop, n_col_drop, n_abstained


def _select_features(F12: np.ndarray) -> np.ndarray:
    if F12.shape[0] == 0:
        return np.empty((0, 11), dtype=np.float64)
    return F12[:, :11].copy()


def _score_5fold_oof_logistic(
    t_recs: List[Tuple[int, int, str, float, float, float, float, np.ndarray]],
    c_recs: List[Tuple[int, str, float, np.ndarray]],
    v_recs: List[Tuple[int, str, float, np.ndarray]],
    precs: np.ndarray,
    reg_C: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """5-fold CRC32 out-of-fold IRLS L2 logistic classifier trained ONLY on Target vs Cal Decoys."""
    nt = len(t_recs)
    nc = len(c_recs)
    nv = len(v_recs)
    if nt < 60 or nc < 40:
        return (
            np.array([r[4] for r in t_recs], dtype=np.float64),
            np.array([r[2] for r in c_recs], dtype=np.float64),
            np.array([r[2] for r in v_recs], dtype=np.float64),
            {"classifier": "fallback_prelim_score", "n_targ": nt, "n_cal_dec": nc},
        )

    Xt = _select_features(np.vstack([r[7] for r in t_recs]))
    Xc = _select_features(np.vstack([r[3] for r in c_recs]))
    Xv = _select_features(np.vstack([r[3] for r in v_recs])) if nv > 0 else np.empty((0, 11), dtype=np.float64)

    ft_fold = np.array([zlib.crc32(str(precs[r[0]]).encode("utf-8")) % 5 for r in t_recs], dtype=np.int32)
    fc_fold = np.array([zlib.crc32(str(precs[r[0]]).encode("utf-8")) % 5 for r in c_recs], dtype=np.int32)
    fv_fold = (
        np.array([zlib.crc32(str(precs[r[0]]).encode("utf-8")) % 5 for r in v_recs], dtype=np.int32)
        if nv > 0
        else np.empty(0, dtype=np.int32)
    )

    st_oof = np.empty(nt, dtype=np.float64)
    sc_oof = np.empty(nc, dtype=np.float64)
    sv_oof = np.empty(nv, dtype=np.float64)
    coefs = []
    lam = 1.0 / max(reg_C, 1e-6)

    for f in range(5):
        tr_t = np.where(ft_fold != f)[0]
        tr_c = np.where(fc_fold != f)[0]
        te_t = np.where(ft_fold == f)[0]
        te_c = np.where(fc_fold == f)[0]
        te_v = np.where(fv_fold == f)[0]

        X_tr = np.vstack([Xt[tr_t], Xc[tr_c]])
        y_tr = np.concatenate([np.ones(tr_t.size, dtype=np.float64), np.zeros(tr_c.size, dtype=np.float64)])
        n_tot = float(tr_t.size + tr_c.size)
        sw = np.concatenate([
            np.full(tr_t.size, 0.5 * n_tot / max(tr_t.size, 1), dtype=np.float64),
            np.full(tr_c.size, 0.5 * n_tot / max(tr_c.size, 1), dtype=np.float64),
        ])

        mu = np.mean(X_tr, axis=0)
        sd = np.std(X_tr, axis=0)
        sd = np.where(sd > 1e-8, sd, 1.0)
        X_tr_z = np.clip((X_tr - mu) / sd, -8.0, 8.0)

        b0, beta = _fit_l2_logistic_irls(X_tr_z, y_tr, sw, lam=lam)
        coefs.append(beta.copy())

        if te_t.size > 0:
            st_oof[te_t] = -(b0 + np.clip((Xt[te_t] - mu) / sd, -8.0, 8.0) @ beta)
        if te_c.size > 0:
            sc_oof[te_c] = -(b0 + np.clip((Xc[te_c] - mu) / sd, -8.0, 8.0) @ beta)
        if te_v.size > 0:
            sv_oof[te_v] = -(b0 + np.clip((Xv[te_v] - mu) / sd, -8.0, 8.0) @ beta)

    mean_coef = np.mean(np.vstack(coefs), axis=0)
    feat_names = [
        "abs_dppm_z", "abs_drt_z", "ppm_sd", "one_minus_corr01", "iso_err1",
        "has_m2", "corr02", "iso_err2", "shape_sym", "log_snr", "log2_nc01",
    ]
    return st_oof, sc_oof, sv_oof, {
        "classifier": "5fold_crc32_oof_l2_logistic_irls",
        "reg_C": reg_C,
        "n_targ": nt,
        "n_cal_dec": nc,
        "n_ortho_val_dec": nv,
        "mean_std_coef": {feat_names[j]: round(float(mean_coef[j]), 4) for j in range(11)},
    }


# ---------------------------------------------------------------------------
# General .mzML + Precursor-Table Entry Point (`run_xic_recovery`)
# ---------------------------------------------------------------------------

def _normalize_precursor_table(
    precursor_table: Any,
    run_names_hint: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Normalise either a wide dict (`Y_hard`, `MZ_mat`, `RT_mat`, `precs`, `pids`, `chg_arr`,
    `run_names`) or a long-format table (DataFrame / dict-of-arrays / list-of-dicts with
    columns `precursor_id`, `protein_id`, `sample`, `charge`, `mz`, `rt_min`, `log2_intensity`)
    into canonical wide arrays.
    """
    if isinstance(precursor_table, Mapping) and "Y_hard" in precursor_table:
        Y_hard = np.asarray(precursor_table["Y_hard"], dtype=np.float64)
        M, N = Y_hard.shape
        Y_base = np.asarray(precursor_table.get("Y_base", Y_hard), dtype=np.float64)
        prov_base = precursor_table.get("prov_base")
        if prov_base is None:
            prov_base = np.where(np.isfinite(Y_base), 1, 0).astype(np.int8)
        else:
            prov_base = np.asarray(prov_base, dtype=np.int8)
        run_names = np.array(
            precursor_table.get("run_names", run_names_hint if run_names_hint is not None else [f"run_{i}" for i in range(N)]),
            dtype=object,
        )
        prior_mask = precursor_table.get("prior_ms2_mask")
        if prior_mask is None:
            prior_mask = precursor_table.get("has_ms2")
        if prior_mask is not None:
            prior_mask = np.asarray(prior_mask, dtype=bool)
        return {
            "Y_hard": Y_hard,
            "Y_base": Y_base,
            "prov_base": prov_base,
            "MZ_mat": np.asarray(precursor_table["MZ_mat"], dtype=np.float64) if "MZ_mat" in precursor_table else None,
            "RT_mat": np.asarray(precursor_table["RT_mat"], dtype=np.float64) if "RT_mat" in precursor_table else None,
            "precs": np.asarray(precursor_table["precs"], dtype=object),
            "pids": np.asarray(precursor_table["pids"], dtype=object),
            "chg_arr": np.asarray(precursor_table["chg_arr"], dtype=np.int32),
            "run_names": run_names,
            "alignment": precursor_table.get("alignment"),
            "prior_ms2_mask": prior_mask,
        }

    # Long-format table (pandas DataFrame, dict of equal-length columns, or sequence of row dicts)
    req_cols = ("precursor_id", "protein_id", "sample", "charge", "mz", "rt_min", "log2_intensity")
    if hasattr(precursor_table, "columns") and hasattr(precursor_table, "__getitem__"):
        cols = {c: np.asarray(precursor_table[c]) for c in req_cols}
    elif isinstance(precursor_table, Mapping):
        cols = {c: np.asarray(precursor_table[c]) for c in req_cols}
    elif isinstance(precursor_table, Sequence) and len(precursor_table) > 0 and isinstance(precursor_table[0], Mapping):
        cols = {c: np.array([row[c] for row in precursor_table], dtype=object) for c in req_cols}
    else:
        raise TypeError(
            "precursor_table must be a wide dict containing 'Y_hard' or a long table with columns "
            + ", ".join(req_cols)
        )

    p_col = [str(x) for x in cols["precursor_id"]]
    pr_col = [str(x) for x in cols["protein_id"]]
    s_col = [str(x) for x in cols["sample"]]
    z_col = np.asarray(cols["charge"], dtype=np.int32)
    mz_col = np.asarray(cols["mz"], dtype=np.float64)
    rt_col = np.asarray(cols["rt_min"], dtype=np.float64)
    y_col = np.asarray(cols["log2_intensity"], dtype=np.float64)

    if run_names_hint is not None:
        run_names_list = [str(r) for r in run_names_hint]
    else:
        run_names_list = sorted(set(s_col))
    run_idx = {r: j for j, r in enumerate(run_names_list)}

    # Canonical unique precursor -> protein mapping (drop ambiguous cross-protein precursors)
    prec_to_prot: Dict[str, str] = {}
    prec_to_chg: Dict[str, int] = {}
    ambig: set[str] = set()
    for p_id, pr_id, z_v in zip(p_col, pr_col, z_col):
        prev = prec_to_prot.get(p_id)
        if prev is None:
            prec_to_prot[p_id] = pr_id
            prec_to_chg[p_id] = int(z_v)
        elif prev != pr_id:
            ambig.add(p_id)
    for k in ambig:
        prec_to_prot.pop(k, None)
        prec_to_chg.pop(k, None)

    precs_list = sorted(prec_to_prot.keys())
    prec_idx = {k: i for i, k in enumerate(precs_list)}
    M = len(precs_list)
    N = len(run_names_list)

    Y_hard = np.full((M, N), np.nan, dtype=np.float64)
    MZ_mat = np.full((M, N), np.nan, dtype=np.float64)
    RT_mat = np.full((M, N), np.nan, dtype=np.float64)

    for p_id, s_id, mz_v, rt_v, y_v in zip(p_col, s_col, mz_col, rt_col, y_col):
        i = prec_idx.get(p_id)
        j = run_idx.get(s_id)
        if i is None or j is None:
            continue
        if not (np.isfinite(y_v) and np.isfinite(mz_v) and np.isfinite(rt_v)):
            continue
        # Deterministic max-intensity retention on duplicate (precursor, sample) rows
        if not np.isfinite(Y_hard[i, j]) or y_v > Y_hard[i, j]:
            Y_hard[i, j] = float(y_v)
            MZ_mat[i, j] = float(mz_v)
            RT_mat[i, j] = float(rt_v)

    return {
        "Y_hard": Y_hard,
        "Y_base": Y_hard.copy(),
        "prov_base": np.where(np.isfinite(Y_hard), 1, 0).astype(np.int8),
        "MZ_mat": MZ_mat,
        "RT_mat": RT_mat,
        "precs": np.array(precs_list, dtype=object),
        "pids": np.array([prec_to_prot[k] for k in precs_list], dtype=object),
        "chg_arr": np.array([prec_to_chg[k] for k in precs_list], dtype=np.int32),
        "run_names": np.array(run_names_list, dtype=object),
        "alignment": None,
    }


def _resolve_scan_source(
    src: Union[str, Path, Mapping[str, np.ndarray]],
    cache_dir: Optional[Path] = None,
) -> Dict[str, np.ndarray]:
    if isinstance(src, Mapping):
        return {
            "scan_rts": np.ascontiguousarray(src["scan_rts"], dtype=np.float64),
            "scan_offsets": np.ascontiguousarray(src["scan_offsets"], dtype=np.int64),
            "all_mzs": np.ascontiguousarray(src["all_mzs"], dtype=np.float64),
            "all_ints": np.ascontiguousarray(src["all_ints"], dtype=np.float32),
        }
    p = Path(src)
    cache_npz = None
    if cache_dir is not None and p.suffix.lower() != ".npz":
        stem = p.name
        if stem.endswith(".mzML.gz"):
            stem = stem[:-8]
        elif stem.endswith(".mzML"):
            stem = stem[:-5]
        else:
            stem = p.stem
        src_sha = _sha256_file(p)
        cache_npz = cache_dir / f"{stem}_{src_sha[:16]}.npz"
    return parse_mzml_ms1(p, cache_npz=cache_npz)


def load_sage_for_xic(
    sage_tsv_path: Union[str, Path],
    *,
    run_names: Optional[Sequence[str]] = None,
    spectrum_q_max: float = 0.01,
    peptide_q_max: float = 0.01,
    protein_q_max: Optional[float] = 0.01,
    unique_only: bool = True,
    proton_mass: float = PROTON_MASS,
) -> Dict[str, Any]:
    """
    Load a Sage `results.sage.tsv` file for raw MS1 XIC recovery (zero SciPy / zero pandas).

    - Filters targets using `is_decoy == 0` when present, otherwise `label == 1`.
    - Auto-subtracts Sage's `isotope_error` (in Da) from `expmass` to recover exact
      monoisotopic M0 `m/z = (expmass - isotope_error + charge * PROTON_MASS) / charge`.
    - Reserves ALL pre-filter target PSMs with `spectrum_q <= spectrum_q_max` (including
      shared/multi-protein PSMs) in `occupied_peaks` so XIC recovery never steals an
      already-identified MS2 peak.
    - Builds wide `(M, N)` `MZ_mat`, `RT_mat`, `has_ms2` (and `prior_ms2_mask`) tables
      for unique-protein target identifications passing `spectrum_q`, `peptide_q`, and
      optional `protein_q` thresholds. `Y_hard` is initialised to NaN so callers can
      quantify directly from `.mzML` via `quantify_hard_anchors()` or pass
      `quantify_anchors=True` to `run_xic_recovery()`.
    """
    p = Path(sage_tsv_path)
    if not p.exists():
        raise FileNotFoundError(f"Sage TSV not found: {p}")

    run_filter = set(str(r) for r in run_names) if run_names is not None else None
    seen_stems: set[str] = set()
    occupied_peaks: Dict[str, List[Tuple[int, float, float]]] = (
        {str(r): [] for r in run_names} if run_names is not None else {}
    )
    # best_by_key[(prec_id, stem)] = (posterior_error, -hyperscore, mono_mz, rt, prot, chg)
    best_by_key: Dict[Tuple[str, str], Tuple[float, float, float, float, str, int]] = {}
    n_psms_all = 0
    n_psms_hard = 0

    with open(p, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        fields = set(reader.fieldnames or [])
        use_is_decoy = "is_decoy" in fields
        use_label = "label" in fields
        if not (use_is_decoy or use_label):
            raise ValueError("Sage TSV must contain either 'is_decoy' or 'label' column")
        has_prot_q = "protein_q" in fields
        has_num_prots = "num_proteins" in fields
        has_iso_err = "isotope_error" in fields
        has_pep_err = "posterior_error" in fields
        has_hscore = "hyperscore" in fields

        for row in reader:
            stem = Path(row["filename"]).stem
            if run_filter is not None and stem not in run_filter:
                continue
            seen_stems.add(stem)

            if use_is_decoy:
                if int(float(row["is_decoy"])) != 0:
                    continue
            else:
                if int(float(row["label"])) != 1:
                    continue

            spec_q = float(row["spectrum_q"])
            if spec_q > spectrum_q_max:
                continue

            chg = int(float(row["charge"]))
            if chg < 1:
                continue
            expmass = float(row["expmass"])
            iso_err = float(row["isotope_error"]) if has_iso_err and row["isotope_error"] != "" else 0.0
            mono_mass = expmass - iso_err
            mono_mz = (mono_mass + chg * proton_mass) / chg
            rt_val = float(row["rt"])

            if stem not in occupied_peaks:
                occupied_peaks[stem] = []
            occupied_peaks[stem].append((chg, mono_mz, rt_val))
            n_psms_all += 1

            pep_q = float(row["peptide_q"])
            if pep_q > peptide_q_max:
                continue
            if protein_q_max is not None and has_prot_q:
                if float(row["protein_q"]) > protein_q_max:
                    continue
            if unique_only and has_num_prots:
                if int(float(row["num_proteins"])) != 1:
                    continue

            n_psms_hard += 1
            prot = str(row["proteins"])
            prec_id = f"{row['peptide']}||{chg}"
            pep_err = float(row["posterior_error"]) if has_pep_err else 0.0
            hscore = float(row["hyperscore"]) if has_hscore else 0.0
            cand = (pep_err, -hscore, mono_mz, rt_val, prot, chg)
            key = (prec_id, stem)
            prev = best_by_key.get(key)
            if prev is None or (cand[0], cand[1]) < (prev[0], prev[1]):
                best_by_key[key] = cand

    if run_names is not None:
        run_list = [str(r) for r in run_names]
    else:
        run_list = sorted(seen_stems)
        for r in run_list:
            occupied_peaks.setdefault(r, [])

    prec_prots: Dict[str, set[str]] = {}
    for (prec_id, _), cand in best_by_key.items():
        prec_prots.setdefault(prec_id, set()).add(cand[4])

    if unique_only:
        valid_precs = sorted(k for k, ps in prec_prots.items() if len(ps) == 1)
    else:
        valid_precs = sorted(prec_prots.keys())

    prec_idx = {k: i for i, k in enumerate(valid_precs)}
    run_idx = {r: j for j, r in enumerate(run_list)}
    M = len(valid_precs)
    N = len(run_list)

    MZ_mat = np.full((M, N), np.nan, dtype=np.float64)
    RT_mat = np.full((M, N), np.nan, dtype=np.float64)
    has_ms2 = np.zeros((M, N), dtype=bool)
    Y_hard = np.full((M, N), np.nan, dtype=np.float64)
    prec_to_prot: Dict[str, str] = {}
    prec_to_chg: Dict[str, int] = {}

    for (prec_id, stem), (_, _, mono_mz, rt_val, prot, chg) in best_by_key.items():
        i = prec_idx.get(prec_id)
        j = run_idx.get(stem)
        if i is None or j is None:
            continue
        MZ_mat[i, j] = mono_mz
        RT_mat[i, j] = rt_val
        has_ms2[i, j] = True
        prec_to_prot.setdefault(prec_id, prot)
        prec_to_chg.setdefault(prec_id, chg)

    pids = np.array([prec_to_prot[k] for k in valid_precs], dtype=object)
    chg_arr = np.array([prec_to_chg[k] for k in valid_precs], dtype=np.int32)
    n_occ_total = sum(len(v) for v in occupied_peaks.values())

    return {
        "Y_hard": Y_hard,
        "MZ_mat": MZ_mat,
        "RT_mat": RT_mat,
        "has_ms2": has_ms2,
        "prior_ms2_mask": has_ms2.copy(),
        "precs": np.array(valid_precs, dtype=object),
        "pids": pids,
        "chg_arr": chg_arr,
        "run_names": np.array(run_list, dtype=object),
        "occupied_peaks": occupied_peaks,
        "n_occ_total": n_occ_total,
        "n_psms_1pct_all": n_psms_all,
        "n_psms_1pct_unique": n_psms_hard,
    }


def quantify_hard_anchors(
    mzml_files: Union[Sequence[Union[str, Path, Mapping[str, np.ndarray]]], Mapping[str, Union[str, Path, Mapping[str, np.ndarray]]]],
    MZ_mat: np.ndarray,
    RT_mat: np.ndarray,
    chg_arr: np.ndarray,
    *,
    run_names: Optional[Sequence[str]] = None,
    ppm_tol: float = 8.0,
    rt_tol: float = 0.50,
    ppm_mad: float = 1.0,
    rt_mad: float = 0.15,
    min_consec_m0: int = 3,
    min_consec_m01: int = 2,
    min_corr_m01: float = 0.60,
    max_iso_err1: float = 1.5,
    min_snr: float = 3.0,
    lib_path: Optional[Union[str, Path]] = None,
    cache_dir: Optional[Union[str, Path]] = None,
) -> np.ndarray:
    """
    Quantify hard-MS2 `(mz, rt)` anchors directly from raw `.mzML` (or cached CSR
    MS1 arrays) using the C99 3-isotope XIC extractor (`run_c_xic_batch`).

    Returns float64 array `Y_hard` of shape `(M, N)` containing log2 MS1 apex areas
    where a valid 3-isotope peak was quantified and `np.nan` elsewhere.
    """
    MZ_mat = np.asarray(MZ_mat, dtype=np.float64)
    RT_mat = np.asarray(RT_mat, dtype=np.float64)
    chg_arr = np.asarray(chg_arr, dtype=np.int32)
    M, N = MZ_mat.shape

    if isinstance(mzml_files, Mapping):
        if run_names is None:
            run_list = list(mzml_files.keys())
        else:
            run_list = [str(r) for r in run_names]
        scan_sources = [mzml_files[rn] for rn in run_list]
    else:
        scan_sources = list(mzml_files)
    if len(scan_sources) != N:
        raise ValueError(f"Expected {N} mzML/CSR inputs matching MZ_mat columns, got {len(scan_sources)}")

    cache_dir_p = Path(cache_dir) if cache_dir is not None else None
    Y_hard = np.full((M, N), np.nan, dtype=np.float64)
    for s in range(N):
        obs = np.where(np.isfinite(MZ_mat[:, s]) & np.isfinite(RT_mat[:, s]))[0]
        if obs.size == 0:
            continue
        sc = _resolve_scan_source(scan_sources[s], cache_dir=cache_dir_p)
        st, l2a, _, _, _, _ = run_c_xic_batch(
            sc["scan_rts"],
            sc["scan_offsets"],
            sc["all_mzs"],
            sc["all_ints"],
            MZ_mat[obs, s],
            RT_mat[obs, s],
            chg_arr[obs],
            ppm_tol,
            rt_tol,
            ppm_mad,
            rt_mad,
            min_consec_m0=min_consec_m0,
            min_consec_m01=min_consec_m01,
            min_corr_m01=min_corr_m01,
            max_iso_err1=max_iso_err1,
            min_snr=min_snr,
            lib_path=lib_path,
        )
        ok = st == 1
        Y_hard[obs[ok], s] = l2a[ok]
    return Y_hard


def _extract_occupied_for_run(
    occupied_peaks: Optional[Any],
    s: int,
    run_name: str,
    MZ_mat: Optional[np.ndarray],
    RT_mat: Optional[np.ndarray],
    Y_hard: np.ndarray,
    include_hard_as_occupied: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    pairs: List[Tuple[float, float]] = []
    if occupied_peaks is not None:
        raw_occ = occupied_peaks.get(run_name, []) if isinstance(occupied_peaks, Mapping) else occupied_peaks[s]
        if isinstance(raw_occ, np.ndarray) and raw_occ.ndim == 2 and raw_occ.shape[0] > 0:
            if raw_occ.shape[1] >= 3:
                for row in raw_occ:
                    pairs.append((float(row[1]), float(row[2])))
            elif raw_occ.shape[1] == 2:
                for row in raw_occ:
                    pairs.append((float(row[0]), float(row[1])))
        else:
            for item in raw_occ:
                if len(item) >= 3:
                    pairs.append((float(item[1]), float(item[2])))
                elif len(item) == 2:
                    pairs.append((float(item[0]), float(item[1])))

    if include_hard_as_occupied and MZ_mat is not None and RT_mat is not None:
        ok = np.isfinite(Y_hard[:, s]) & np.isfinite(MZ_mat[:, s]) & np.isfinite(RT_mat[:, s])
        for mz_h, rt_h in zip(MZ_mat[ok, s], RT_mat[ok, s]):
            pairs.append((float(mz_h), float(rt_h)))

    if not pairs:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    arr = np.array(pairs, dtype=np.float64)
    ord_o = np.argsort(arr[:, 0], kind="mergesort")
    return (
        np.ascontiguousarray(arr[ord_o, 0], dtype=np.float64),
        np.ascontiguousarray(arr[ord_o, 1], dtype=np.float64),
    )


def run_xic_recovery(
    mzml_files: Union[Sequence[Union[str, Path, Mapping[str, np.ndarray]]], Mapping[str, Union[str, Path, Mapping[str, np.ndarray]]]],
    precursor_table: Any,
    *,
    occupied_peaks: Optional[Any] = None,
    lib_path: Optional[Union[str, Path]] = None,
    cache_dir: Optional[Union[str, Path]] = None,
    ppm_tol: float = 5.0,
    shift_ppm: float = 35.0,
    shift_rt: float = 1.5,
    min_consec_m0: int = 3,
    min_consec_m01: int = 2,
    min_corr_m01: float = 0.60,
    max_iso_err1: float = 1.5,
    min_snr: float = 3.0,
    tier1_pep_max: float = 0.05,
    cum_fdr_cap: float = 0.045,
    collision_margin: float = 2.0,
    n_calib_bins: int = 25,
    reg_C: float = 0.5,
    lowess_rt_frac: float = 0.02,
    lowess_ppm_frac: float = 0.06,
    n_grid: int = 400,
    do_masked_audit: bool = True,
    include_hard_as_occupied: bool = True,
    quantify_anchors: bool = False,
    anchor_ppm_tol: float = 8.0,
    anchor_rt_tol: float = 0.50,
    anchor_ppm_mad: float = 1.0,
    anchor_rt_mad: float = 0.15,
    prior_ms2_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Strictly label-blind, S_N run-order invariant Raw MS1 (M0/M+1/M+2) XIC Tier-1 recovery
    on any .mzML (or pre-cached CSR .npz) dataset + precursor table.

    When `quantify_anchors=True`, hard-MS2 `(mz, rt)` coordinates are quantified directly
    from raw `.mzML` via `quantify_hard_anchors()` before alignment and recovery.
    When `quantify_anchors=False` (default), behaviour is bit-for-bit identical to baseline XIC recovery.
    """
    t0 = time.perf_counter()

    run_names_hint = list(mzml_files.keys()) if isinstance(mzml_files, Mapping) else None
    norm = _normalize_precursor_table(precursor_table, run_names_hint=run_names_hint)

    Y_hard = norm["Y_hard"]
    Y_base = norm["Y_base"]
    prov_base = norm["prov_base"]
    MZ_mat = norm["MZ_mat"]
    RT_mat = norm["RT_mat"]
    precs = norm["precs"]
    pids = norm["pids"]
    chg_arr = norm["chg_arr"]
    run_names = norm["run_names"]

    M, N = Y_hard.shape
    if isinstance(mzml_files, Mapping):
        scan_sources = [mzml_files[str(rn)] for rn in run_names]
    else:
        if len(mzml_files) != N:
            raise ValueError(f"Expected {N} mzML/CSR inputs matching precursor_table columns, got {len(mzml_files)}")
        scan_sources = list(mzml_files)

    # Fail-closed validation of occupied_peaks run-name alignment (prevents silent reservation bypass)
    if occupied_peaks is not None:
        if isinstance(occupied_peaks, Mapping):
            if len(occupied_peaks) > 0:
                missing_occ = [str(rn) for rn in run_names if str(rn) not in occupied_peaks]
                if missing_occ:
                    raise ValueError(
                        f"occupied_peaks mapping is missing {len(missing_occ)}/{N} run_name key(s) "
                        f"(first missing: {missing_occ[:5]}; available keys sample: {sorted(map(str, occupied_peaks.keys()))[:5]}). "
                        "Pass matching 'run_names' inside precursor_table (or via mzml_files dict keys)."
                    )
        else:
            if len(occupied_peaks) != N:
                raise ValueError(f"Expected {N} occupied_peaks entries matching precursor_table columns, got {len(occupied_peaks)}")

    cache_dir_p = Path(cache_dir) if cache_dir is not None else None
    resolved_scans: Optional[List[Dict[str, np.ndarray]]] = None

    eff_prior_ms2_mask: Optional[np.ndarray] = (
        np.asarray(prior_ms2_mask, dtype=bool)
        if prior_ms2_mask is not None
        else norm.get("prior_ms2_mask")
    )

    if quantify_anchors:
        if RT_mat is None or MZ_mat is None:
            raise ValueError("MZ_mat and RT_mat are required when quantify_anchors=True")
        has_ms2_orig = np.isfinite(MZ_mat) & np.isfinite(RT_mat)
        if eff_prior_ms2_mask is None:
            eff_prior_ms2_mask = has_ms2_orig
        resolved_scans = [_resolve_scan_source(scan_sources[s], cache_dir=cache_dir_p) for s in range(N)]
        Y_hard = quantify_hard_anchors(
            resolved_scans,
            MZ_mat,
            RT_mat,
            chg_arr,
            ppm_tol=anchor_ppm_tol,
            rt_tol=anchor_rt_tol,
            ppm_mad=anchor_ppm_mad,
            rt_mad=anchor_rt_mad,
            min_consec_m0=min_consec_m0,
            min_consec_m01=min_consec_m01,
            min_corr_m01=min_corr_m01,
            max_iso_err1=max_iso_err1,
            min_snr=min_snr,
            lib_path=lib_path,
        )
        Y_base = Y_hard
        prov_base = np.where(np.isfinite(Y_hard), 1, 0).astype(np.int8)
        MZ_mat = np.where(np.isfinite(Y_hard), MZ_mat, np.nan)
        RT_mat = np.where(np.isfinite(Y_hard), RT_mat, np.nan)
    elif eff_prior_ms2_mask is None and MZ_mat is not None and RT_mat is not None:
        eff_prior_ms2_mask = np.isfinite(MZ_mat) & np.isfinite(RT_mat) & ~np.isfinite(Y_base)

    al = norm["alignment"]
    if al is None:
        if RT_mat is None or MZ_mat is None:
            raise ValueError("MZ_mat and RT_mat are required when alignment is not precomputed")
        al = align_runs_lowess(
            RT_mat, MZ_mat,
            lowess_rt_frac=lowess_rt_frac,
            lowess_ppm_frac=lowess_ppm_frac,
            n_grid=n_grid,
        )

    ref_mz = al["ref_mz"]
    ref_rt = al["ref_rt"]
    rt_warps = al["rt_warps"]
    ppm_warps = al["ppm_warps"]
    rt_mads = al["rt_mads"]
    ppm_mads = al["ppm_mads"]
    rt_tols = al["rt_tols"]
    MZ_al = al["MZ_al"]
    RT_al = al["RT_al"]

    n_hard_per_prec = np.sum(np.isfinite(Y_hard), axis=1)
    split_bit = np.array([zlib.crc32(str(k).encode("utf-8")) & 1 for k in precs], dtype=np.int8)

    cal_shifts = [(shift_ppm, shift_rt), (-shift_ppm, -shift_rt)]
    val_shifts = [(shift_ppm, -shift_rt), (-shift_ppm, shift_rt)]

    c_scale = np.zeros(N, dtype=np.float64)
    masked_pd_all: List[np.ndarray] = []
    masked_xic_cal_all: List[np.ndarray] = []
    masked_mass_all: List[np.ndarray] = []
    n_masked_queried = 0
    n_masked_recovered = 0

    targ_recs: List[Tuple[int, int, str, float, float, float, float, np.ndarray]] = []
    cal_recs: List[Tuple[int, str, float, np.ndarray]] = []
    val_recs: List[Tuple[int, str, float, np.ndarray]] = []

    n_occ_drop_tot = 0
    n_col_drop_tot = 0
    n_abs_comp_tot = 0
    n_miss_queried_tot = 0

    occ_sorted_by_run: List[Tuple[np.ndarray, np.ndarray]] = []

    for s in range(N):
        rn_s = str(run_names[s])
        scans = resolved_scans[s] if resolved_scans is not None else _resolve_scan_source(scan_sources[s], cache_dir=cache_dir_p)
        scan_rts = scans["scan_rts"]
        scan_offsets = scans["scan_offsets"]
        all_mzs = scans["all_mzs"]
        all_ints = scans["all_ints"]

        gx_r, gd_r = rt_warps[s]
        gx_p, gp_p = ppm_warps[s]
        p_mad = float(ppm_mads[s])
        r_mad = float(rt_mads[s])
        rt_tol_s = float(rt_tols[s])

        # 1. Held-out LOO scale calibration (split_bit==0 ONLY) & masked audit (split_bit==1)
        hard_in_s = np.where(np.isfinite(Y_hard[:, s]) & (n_hard_per_prec >= 2))[0]
        if hard_in_s.size > 0 and N >= 2:
            other_cols = [c for c in range(N) if c != s]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                loo_mz = np.nanmedian(MZ_al[hard_in_s][:, other_cols], axis=1)
                loo_rt = np.nanmedian(RT_al[hard_in_s][:, other_cols], axis=1)
            exp_rt_h = invert_lowess_rt_warp(loo_rt, gx_r, gd_r)
            exp_mz_h = loo_mz * (1.0 + np.interp(exp_rt_h, gx_p, gp_p) * 1e-6)
            chg_h = chg_arr[hard_in_s]

            st_h, l2a_h, _, _, _, _ = run_c_xic_batch(
                scan_rts, scan_offsets, all_mzs, all_ints,
                exp_mz_h, exp_rt_h, chg_h,
                ppm_tol, rt_tol_s, p_mad, r_mad,
                min_consec_m0, min_consec_m01, min_corr_m01, max_iso_err1, min_snr,
                lib_path=lib_path,
            )
            is_cal = split_bit[hard_in_s] == 0
            cal_ok = is_cal & (st_h == 1)
            if int(np.sum(cal_ok)) > 0:
                c_scale[s] = float(np.median(Y_hard[hard_in_s[cal_ok], s] - l2a_h[cal_ok]))
            else:
                c_scale[s] = 0.0

            if do_masked_audit:
                is_val = split_bit[hard_in_s] == 1
                val_ok = is_val & (st_h == 1)
                n_masked_queried += int(np.sum(is_val))
                n_masked_recovered += int(np.sum(val_ok))
                if int(np.sum(val_ok)) > 0:
                    idx_v = hard_in_s[val_ok]
                    masked_pd_all.append(Y_hard[idx_v, s])
                    masked_xic_cal_all.append(l2a_h[val_ok] + c_scale[s])
                    mass_v = loo_mz[val_ok] * chg_h[val_ok] - chg_h[val_ok] * 1.007276467
                    masked_mass_all.append(mass_v)

        # 2. Sorted occupied peak coordinates
        occ_mz, occ_rt = _extract_occupied_for_run(
            occupied_peaks, s, rn_s, MZ_mat, RT_mat, Y_hard,
            include_hard_as_occupied=include_hard_as_occupied,
        )
        occ_sorted_by_run.append((occ_mz, occ_rt))

        # 3. Query missing cells
        miss_idx = np.where(~np.isfinite(Y_base[:, s]))[0]
        if miss_idx.size == 0:
            continue
        n_miss_queried_tot += int(miss_idx.size)

        base_rt = invert_lowess_rt_warp(ref_rt[miss_idx], gx_r, gd_r)
        base_mz = ref_mz[miss_idx] * (1.0 + np.interp(base_rt, gx_p, gp_p) * 1e-6)
        q_chg = chg_arr[miss_idx]

        # Target query
        st_t, l2a_t, amz_t, art_t, ps_t, f_t = run_c_xic_batch(
            scan_rts, scan_offsets, all_mzs, all_ints,
            base_mz, base_rt, q_chg,
            ppm_tol, rt_tol_s, p_mad, r_mad,
            min_consec_m0, min_consec_m01, min_corr_m01, max_iso_err1, min_snr,
            lib_path=lib_path,
        )
        t_win, n_od, n_cd, n_ab = _filter_occupied_and_resolve_1to1(
            miss_idx, st_t, l2a_t, amz_t, art_t, ps_t, f_t,
            occ_mz, occ_rt, precs, pids,
            collision_margin=collision_margin,
        )
        n_occ_drop_tot += n_od
        n_col_drop_tot += n_cd
        n_abs_comp_tot += n_ab
        for i_w, l2a_w, ps_w, amz_w, art_w, fw in t_win:
            targ_recs.append((i_w, s, rn_s, l2a_w + c_scale[s], ps_w, amz_w, art_w, fw))

        # 2 Symmetric Calibration Decoys
        for q_idx, (sp_d, sr_d) in enumerate(cal_shifts):
            d_rt = invert_lowess_rt_warp(ref_rt[miss_idx] + sr_d, gx_r, gd_r)
            d_mz = ref_mz[miss_idx] * (1.0 + (np.interp(d_rt, gx_p, gp_p) + sp_d) * 1e-6)
            st_d, l2a_d, amz_d, art_d, ps_d, f_d = run_c_xic_batch(
                scan_rts, scan_offsets, all_mzs, all_ints,
                d_mz, d_rt, q_chg,
                ppm_tol, rt_tol_s, p_mad, r_mad,
                min_consec_m0, min_consec_m01, min_corr_m01, max_iso_err1, min_snr,
                lib_path=lib_path,
            )
            d_win, _, _, _ = _filter_occupied_and_resolve_1to1(
                miss_idx, st_d, l2a_d, amz_d, art_d, ps_d, f_d,
                occ_mz, occ_rt, precs, pids,
                collision_margin=collision_margin,
            )
            for i_w, _, ps_w, _, _, fw in d_win:
                cal_recs.append((i_w, f"{rn_s}#{q_idx}", ps_w, fw))

        # 2 Untouched Orthogonal Validation Decoys
        for q_idx, (sp_d, sr_d) in enumerate(val_shifts):
            v_rt = invert_lowess_rt_warp(ref_rt[miss_idx] + sr_d, gx_r, gd_r)
            v_mz = ref_mz[miss_idx] * (1.0 + (np.interp(v_rt, gx_p, gp_p) + sp_d) * 1e-6)
            st_v, l2a_v, amz_v, art_v, ps_v, f_v = run_c_xic_batch(
                scan_rts, scan_offsets, all_mzs, all_ints,
                v_mz, v_rt, q_chg,
                ppm_tol, rt_tol_s, p_mad, r_mad,
                min_consec_m0, min_consec_m01, min_corr_m01, max_iso_err1, min_snr,
                lib_path=lib_path,
            )
            v_win, _, _, _ = _filter_occupied_and_resolve_1to1(
                miss_idx, st_v, l2a_v, amz_v, art_v, ps_v, f_v,
                occ_mz, occ_rt, precs, pids,
                collision_margin=collision_margin,
            )
            for i_w, _, ps_w, _, _, fw in v_win:
                val_recs.append((i_w, f"{rn_s}#{q_idx}", ps_w, fw))

    # 4. Canonical deterministic sort BEFORE OOF logistic -> exact 0.0 ULP S_N invariance
    targ_recs.sort(key=lambda r: (str(precs[r[0]]), r[2]))
    cal_recs.sort(key=lambda r: (str(precs[r[0]]), r[1]))
    val_recs.sort(key=lambda r: (str(precs[r[0]]), r[1]))

    ts_arr, cs_arr, vs_arr, clf_meta = _score_5fold_oof_logistic(
        targ_recs, cal_recs, val_recs, precs, reg_C=reg_C,
    )

    # 5. Symmetric 2-quadrant weighted PAVA calibration on strictly out-of-fold scores
    edges = (
        np.unique(np.quantile(ts_arr, np.linspace(0.0, 1.0, n_calib_bins + 1)))
        if ts_arr.size >= 50
        else np.array([-1e9, 1e9])
    )
    if edges.size < 2:
        edges = np.array([-1e9, 1e9], dtype=np.float64)
    edges[0] = -1e9
    edges[-1] = 1e9
    nb = len(edges) - 1
    nt_bins = np.zeros(nb, dtype=np.float64)
    nd_cal_bins = np.zeros(nb, dtype=np.float64)
    nd_val_bins = np.zeros(nb, dtype=np.float64)
    for b in range(nb):
        nt_bins[b] = float(np.sum((ts_arr > edges[b]) & (ts_arr <= edges[b + 1])))
        nd_cal_bins[b] = 0.5 * float(np.sum((cs_arr > edges[b]) & (cs_arr <= edges[b + 1])))
        nd_val_bins[b] = 0.5 * float(np.sum((vs_arr > edges[b]) & (vs_arr <= edges[b + 1])))

    raw_pep = np.clip((nd_cal_bins + 0.5) / np.maximum(nt_bins + 0.5, 1.0), 0.001, 0.99)
    iso_pep = np.clip(pava_nondecreasing(raw_pep, np.maximum(nt_bins, 1.0)), 0.001, 0.99)

    t1_mask = np.zeros(nb, dtype=bool)
    cum_nt = 0.0
    cum_nd = 0.0
    for b in range(nb):
        if iso_pep[b] > tier1_pep_max:
            break
        cand_nt = cum_nt + nt_bins[b]
        cand_nd = cum_nd + nd_cal_bins[b]
        if cand_nt > 0.0 and ((cand_nd + 1.0) / cand_nt) <= cum_fdr_cap:
            t1_mask[b] = True
            cum_nt = cand_nt
            cum_nd = cand_nd
        else:
            break

    # 6. Populate Tier-1 Raw XIC & self-verify ZERO overlaps against all occupied peaks
    Y_recovered = Y_base.copy()
    prov_xic = prov_base.copy()

    n_xic_t1 = 0
    n_xic_rej = 0
    n_overlap_check = 0
    n_prior_failed_ms2_recoveries = 0
    n_t1_with_m2 = 0
    for idx_r, (i_w, s_w, _, l2a_cal_w, _, amz_w, art_w, fw) in enumerate(targ_recs):
        b = int(np.clip(np.searchsorted(edges[1:], ts_arr[idx_r]), 0, nb - 1))
        if t1_mask[b]:
            omz, ort = occ_sorted_by_run[s_w]
            if omz.size > 0:
                tol = amz_w * 5.0e-6
                i0 = int(np.searchsorted(omz, amz_w - tol, side="left"))
                i1 = int(np.searchsorted(omz, amz_w + tol, side="right"))
                if i1 > i0 and np.any(np.abs(ort[i0:i1] - art_w) <= 0.20):
                    n_overlap_check += 1
            if eff_prior_ms2_mask is not None and bool(eff_prior_ms2_mask[i_w, s_w]):
                n_prior_failed_ms2_recoveries += 1
            Y_recovered[i_w, s_w] = l2a_cal_w
            prov_xic[i_w, s_w] = 5
            n_xic_t1 += 1
            if fw[5] > 0.5:
                n_t1_with_m2 += 1
        else:
            n_xic_rej += 1
    assert n_overlap_check == 0, f"H1 violation: {n_overlap_check} Raw XIC overlaps!"

    nt_t1 = float(np.sum(nt_bins[t1_mask]))
    nd_c_t1 = float(np.sum(nd_cal_bins[t1_mask]))
    nd_v_t1 = float(np.sum(nd_val_bins[t1_mask]))
    nom_t1 = float(np.sum(nt_bins[t1_mask] * iso_pep[t1_mask]) / max(nt_t1, 1.0)) if nt_t1 > 0 else 0.0

    masked_audit: Dict[str, Any] = {}
    if do_masked_audit and masked_pd_all:
        mpd = np.concatenate(masked_pd_all)
        mxc = np.concatenate(masked_xic_cal_all)
        mmas = np.concatenate(masked_mass_all)
        diff = mpd - mxc
        med_b = float(np.median(diff))
        mad_b = float(np.median(np.abs(diff - med_b)) * 1.4826)
        pr = float(np.corrcoef(mpd, mxc)[0, 1]) if mpd.size >= 3 else float("nan")
        sr = spearman_rho_np(mpd, mxc) if mpd.size >= 3 else float("nan")
        slp, _ = np.polyfit(mxc, mpd, 1) if mpd.size >= 3 else (float("nan"), float("nan"))
        mslp, _ = np.polyfit(mmas, diff, 1) if mpd.size >= 3 else (float("nan"), float("nan"))
        masked_audit = {
            "n_masked_queried": int(n_masked_queried),
            "n_masked_recovered": int(n_masked_recovered),
            "recovery_rate": round(n_masked_recovered / max(n_masked_queried, 1), 4),
            "pearson_r": round(pr, 4),
            "spearman_rho": round(sr, 4),
            "median_bias_log2": round(med_b, 4),
            "mad_log2": round(mad_b, 4),
            "linear_slope": round(float(slp), 4),
            "mass_slope_log2_per_kda": round(float(mslp * 1000.0), 4),
        }

    return {
        "Y_recovered": Y_recovered,
        "Y_t1_plus_raw_xic": Y_recovered,
        "prov": prov_xic,
        "prov_xic": prov_xic,
        "c_scale": c_scale,
        "precs": precs,
        "pids": pids,
        "chg_arr": chg_arr,
        "run_names": run_names,
        "alignment": al,
        "diag_xic": {
            "n_missing_queried": n_miss_queried_tot,
            "n_raw_xic_candidates_after_1to1": len(targ_recs),
            "n_raw_xic_tier1": n_xic_t1,
            "n_raw_xic_tier1_with_m2": n_t1_with_m2,
            "n_raw_xic_rejected_high_pep": n_xic_rej,
            "n_dropped_occupied_peak": n_occ_drop_tot,
            "n_dropped_xic_collision": n_col_drop_tot,
            "n_abstained_xic_components": n_abs_comp_tot,
            "n_verified_occupied_overlaps": n_overlap_check,
            "ms2_coordinate_overlaps": n_overlap_check,
            "prior_failed_ms2_recoveries": n_prior_failed_ms2_recoveries,
            "quantify_anchors": bool(quantify_anchors),
            "n_hard_anchors_quantified": int(np.sum(np.isfinite(Y_hard))),
            "c_scale_per_run": [round(float(x), 4) for x in c_scale],
            "classifier_meta": clf_meta,
            "calibration_audit_xic": {
                "n_target": int(nt_t1),
                "n_sym_cal_decoy": round(nd_c_t1, 1),
                "n_ortho_val_decoy": round(nd_v_t1, 1),
                "nominal_mean_pep": round(nom_t1, 5),
                "sym_cal_fdr": round(nd_c_t1 / max(nt_t1, 1.0), 5) if nt_t1 > 0 else 0.0,
                "ortho_val_fdr": round(nd_v_t1 / max(nt_t1, 1.0), 5) if nt_t1 > 0 else 0.0,
            },
            "masked_known_peak_audit": masked_audit,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
    }


# ---------------------------------------------------------------------------
# Optional Proteome Discoverer .msf MS1 Adapter (Cleanly Separated)
# ---------------------------------------------------------------------------

def _resolve_1to1_msf_claims(
    fid_claims: Dict[int, List[Tuple[float, int, str, int, float, str, float, float]]],
    delta_d2_margin: float = 2.0,
) -> Tuple[List[Tuple[int, float, float, int, float, float]], int, set[int], List[Tuple[int, float, float]]]:
    winners: List[Tuple[int, float, float, int, float, float]] = []
    n_dropped = 0
    abstained_fids: set[int] = set()
    abstained_coords: List[Tuple[int, float, float]] = []
    for fid, claims in fid_claims.items():
        if len(claims) == 1:
            d2, fid_i, _, i, l2a, _, fmz, frt = claims[0]
            winners.append((i, l2a, d2, fid_i, fmz, frt))
        else:
            claims.sort(key=lambda x: (x[0], x[1], x[2]))
            top_d2, top_fid, _, top_i, top_l2a, top_prot, top_mz, top_rt = claims[0]
            ambig_other = any(
                c_row[5] != top_prot and (c_row[0] - top_d2) <= delta_d2_margin
                for c_row in claims[1:]
            )
            if ambig_other:
                n_dropped += len(claims)
                abstained_fids.add(fid)
                abstained_coords.append((fid, top_mz, top_rt))
            else:
                n_dropped += len(claims) - 1
                winners.append((top_i, top_l2a, top_d2, top_fid, top_mz, top_rt))
    return winners, n_dropped, abstained_fids, abstained_coords


def transfer_msf_ms1(
    runs_subset: Sequence[Dict],
    ms2_linked_coords: Mapping[str, np.ndarray],
    *,
    ppm_tol: float = 4.0,
    shift_ppm: float = 35.0,
    shift_rt: float = 1.5,
    tier1_pep_max: float = 0.05,
    tier2_pep_max: float = 0.35,
    collision_margin_d2: float = 2.0,
    use_mc2_tier2: bool = True,
    n_calib_bins: int = 20,
    lowess_rt_frac: float = 0.02,
    lowess_ppm_frac: float = 0.06,
    n_grid: int = 400,
) -> Dict[str, Any]:
    """Optional Proteome Discoverer .msf MS1 transfer adapter (zero SciPy, S_N-invariant)."""
    t0 = time.perf_counter()
    N = len(runs_subset)

    prec_to_prot: Dict[str, str] = {}
    ambig: set[str] = set()
    for rd in runs_subset:
        for k, (prot, _, _, _) in rd["hard_prec"].items():
            prev = prec_to_prot.get(k)
            if prev is None:
                prec_to_prot[k] = prot
            elif prev != prot:
                ambig.add(k)
    for k in ambig:
        prec_to_prot.pop(k, None)

    precs = sorted(prec_to_prot.keys())
    prec_idx = {k: i for i, k in enumerate(precs)}
    M = len(precs)
    chg_arr = np.array([int(k.split("||")[1]) for k in precs], dtype=np.int32)
    pids = np.array([prec_to_prot[k] for k in precs], dtype=object)
    col_mixes = np.array([rd["mix"] for rd in runs_subset], dtype=object)
    run_names = np.array([rd["run_name"] for rd in runs_subset], dtype=object)

    Y_hard = np.full((M, N), np.nan, dtype=np.float64)
    MZ_mat = np.full((M, N), np.nan, dtype=np.float64)
    RT_mat = np.full((M, N), np.nan, dtype=np.float64)
    for s, rd in enumerate(runs_subset):
        for k, (_, l2a, mz, rt) in rd["hard_prec"].items():
            idx = prec_idx.get(k)
            if idx is not None:
                Y_hard[idx, s] = l2a
                MZ_mat[idx, s] = mz
                RT_mat[idx, s] = rt

    al = align_runs_lowess(
        RT_mat, MZ_mat,
        lowess_rt_frac=lowess_rt_frac,
        lowess_ppm_frac=lowess_ppm_frac,
        n_grid=n_grid,
    )
    ref_mz = al["ref_mz"]
    ref_rt = al["ref_rt"]
    rt_warps = al["rt_warps"]
    ppm_warps = al["ppm_warps"]
    ppm_shifts = al["ppm_shifts"]
    rt_mads = al["rt_mads"]
    ppm_mads = al["ppm_mads"]
    rt_tols = al["rt_tols"]
    MZ_al = al["MZ_al"]
    RT_al = al["RT_al"]

    def find_best_feature(
        feats_chg: Dict[int, np.ndarray],
        al_rt_chg: Dict[int, np.ndarray],
        ppm_corr_chg: Dict[int, np.ndarray],
        chg: int,
        tmz: float,
        trt: float,
        s: int,
        rt_tol_s: float,
    ) -> Optional[Tuple[float, float, int, float, float]]:
        arr = feats_chg.get(chg)
        if arr is None or arr.shape[0] == 0:
            return None
        mz_center = tmz * (1.0 + ppm_shifts[s] * 1e-6)
        tol_da_broad = mz_center * ((ppm_tol + 3.0) * 1e-6)
        i0 = int(np.searchsorted(arr[:, 0], mz_center - tol_da_broad, side="left"))
        i1 = int(np.searchsorted(arr[:, 0], mz_center + tol_da_broad, side="right"))
        if i1 <= i0:
            return None
        drt = al_rt_chg[chg][i0:i1] - trt
        ok_rt = np.abs(drt) <= rt_tol_s
        if not np.any(ok_rt):
            return None
        sub_ok = arr[i0:i1][ok_rt]
        ppm_c = ppm_corr_chg[chg][i0:i1][ok_rt]
        dppm_ok = 1e6 * (sub_ok[:, 0] - tmz) / tmz - ppm_c
        ok_ppm = np.abs(dppm_ok) <= ppm_tol
        if not np.any(ok_ppm):
            return None
        sub_ok = sub_ok[ok_ppm]
        dppm_ok = dppm_ok[ok_ppm]
        drt_ok = drt[ok_rt][ok_ppm]
        d2 = (dppm_ok / ppm_mads[s]) ** 2 + (drt_ok / rt_mads[s]) ** 2
        fids = sub_ok[:, 5].astype(np.int64)
        best = int(np.lexsort((fids, d2))[0])
        return float(sub_ok[best, 4]), float(d2[best]), int(fids[best]), float(sub_ok[best, 0]), float(sub_ok[best, 1])

    targ_winners_all: List[Tuple[int, int, float, float, int, float, float]] = []
    cal_dec_d2: List[float] = []
    val_dec_d2: List[float] = []
    dec_areas_run: List[List[float]] = [[] for _ in range(N)]
    mc2_candidates: List[Tuple[int, int, float, float, int, float, float]] = []

    n_targ_dropped = 0
    n_targ_abstained_fids = 0
    used_fids_per_run: List[set[int]] = [set() for _ in range(N)]
    blocked_fids_per_run: List[set[int]] = [set() for _ in range(N)]
    abstained_coords_per_run: List[List[Tuple[int, float, float]]] = [[] for _ in range(N)]

    cal_shifts = [(shift_ppm, shift_rt), (-shift_ppm, -shift_rt)]
    val_shifts = [(shift_ppm, -shift_rt), (-shift_ppm, shift_rt)]

    for s in range(N):
        rd = runs_subset[s]
        feats_chg = rd["feats_by_chg"]
        soft_psms = rd["soft_psms"]
        gx_r, gd_r = rt_warps[s]
        gx_p, gp_p = ppm_warps[s]
        rt_tol_s = float(rt_tols[s])

        al_rt_chg = {
            c_k: (a[:, 1] + np.interp(a[:, 1], gx_r, gd_r)) if a.shape[0] > 0 else np.empty(0, dtype=np.float64)
            for c_k, a in feats_chg.items()
        }
        ppm_corr_chg = {
            c_k: np.interp(a[:, 1], gx_p, gp_p) if a.shape[0] > 0 else np.empty(0, dtype=np.float64)
            for c_k, a in feats_chg.items()
        }

        t_claims: Dict[int, list] = {}
        c_claims: List[Dict[int, list]] = [{}, {}]
        v_claims: List[Dict[int, list]] = [{}, {}]

        for i in range(M):
            if np.isfinite(Y_hard[i, s]):
                continue
            c = int(chg_arr[i])
            mz_t = float(ref_mz[i])
            rt_t = float(ref_rt[i])
            pkey = precs[i]
            prot = prec_to_prot[pkey]

            th = find_best_feature(feats_chg, al_rt_chg, ppm_corr_chg, c, mz_t, rt_t, s, rt_tol_s)
            if th is not None:
                t_claims.setdefault(th[2], []).append((th[1], th[2], pkey, i, th[0], prot, th[3], th[4]))

            for q_idx, (sp_d, sr_d) in enumerate(cal_shifts):
                dh = find_best_feature(
                    feats_chg, al_rt_chg, ppm_corr_chg, c,
                    mz_t * (1.0 + sp_d * 1e-6), rt_t + sr_d, s, rt_tol_s,
                )
                if dh is not None:
                    c_claims[q_idx].setdefault(dh[2], []).append((dh[1], dh[2], pkey, i, dh[0], prot, dh[3], dh[4]))

            for q_idx, (sp_d, sr_d) in enumerate(val_shifts):
                vh = find_best_feature(
                    feats_chg, al_rt_chg, ppm_corr_chg, c,
                    mz_t * (1.0 + sp_d * 1e-6), rt_t + sr_d, s, rt_tol_s,
                )
                if vh is not None:
                    v_claims[q_idx].setdefault(vh[2], []).append((vh[1], vh[2], pkey, i, vh[0], prot, vh[3], vh[4]))

            if use_mc2_tier2 and pkey in soft_psms:
                pep_val, p_mz, p_rt = soft_psms[pkey]
                arr = feats_chg.get(c)
                if arr is not None and arr.shape[0] > 0:
                    tol_da = p_mz * 5.0e-6
                    i0 = int(np.searchsorted(arr[:, 0], p_mz - tol_da, side="left"))
                    i1 = int(np.searchsorted(arr[:, 0], p_mz + tol_da, side="right"))
                    if i1 > i0:
                        sub = arr[i0:i1]
                        in_w = (p_rt >= sub[:, 2] - 0.12) & (p_rt <= sub[:, 3] + 0.12)
                        if np.any(in_w):
                            sub_w = sub[in_w]
                            fids_w = sub_w[:, 5].astype(np.int64)
                            b_idx = int(np.lexsort((fids_w, -sub_w[:, 4]))[0])
                            mc2_candidates.append(
                                (i, s, float(sub_w[b_idx, 4]), float(pep_val), int(fids_w[b_idx]), float(sub_w[b_idx, 0]), float(sub_w[b_idx, 1]))
                            )

        t_win, t_drp, t_abs_fids, t_abs_coords = _resolve_1to1_msf_claims(t_claims, delta_d2_margin=collision_margin_d2)
        n_targ_dropped += t_drp
        n_targ_abstained_fids += len(t_abs_fids)
        blocked_fids_per_run[s].update(t_abs_fids)
        abstained_coords_per_run[s].extend(t_abs_coords)
        for i_w, l2a_w, d2_w, fid_w, fmz_w, frt_w in t_win:
            targ_winners_all.append((i_w, s, l2a_w, d2_w, fid_w, fmz_w, frt_w))

        for q_idx in range(2):
            d_win, _, _, _ = _resolve_1to1_msf_claims(c_claims[q_idx], delta_d2_margin=collision_margin_d2)
            for _, l2a_d, d2_d, _, _, _ in d_win:
                cal_dec_d2.append(d2_d)
                dec_areas_run[s].append(l2a_d)
            v_win, _, _, _ = _resolve_1to1_msf_claims(v_claims[q_idx], delta_d2_margin=collision_margin_d2)
            for _, _, d2_v, _, _, _ in v_win:
                val_dec_d2.append(d2_v)

    td_arr = np.array([x[3] for x in targ_winners_all], dtype=np.float64)
    cd_arr = np.array(cal_dec_d2, dtype=np.float64)
    vd_arr = np.array(val_dec_d2, dtype=np.float64)

    edges = (
        np.unique(np.quantile(td_arr, np.linspace(0.0, 1.0, n_calib_bins + 1)))
        if td_arr.size >= 40
        else np.array([0.0, 1e9])
    )
    if edges.size < 2:
        edges = np.array([0.0, 1e9], dtype=np.float64)
    edges[0] = -1e-6
    edges[-1] = 1e9
    nb = len(edges) - 1
    nt_bins = np.zeros(nb, dtype=np.float64)
    nd_cal_bins = np.zeros(nb, dtype=np.float64)
    nd_val_bins = np.zeros(nb, dtype=np.float64)
    for b in range(nb):
        nt_bins[b] = float(np.sum((td_arr > edges[b]) & (td_arr <= edges[b + 1])))
        nd_cal_bins[b] = 0.5 * float(np.sum((cd_arr > edges[b]) & (cd_arr <= edges[b + 1])))
        nd_val_bins[b] = 0.5 * float(np.sum((vd_arr > edges[b]) & (vd_arr <= edges[b + 1])))

    raw_pep = np.clip((nd_cal_bins + 0.5) / np.maximum(nt_bins + 0.5, 1.0), 0.001, 0.99)
    iso_pep = np.clip(pava_nondecreasing(raw_pep, np.maximum(nt_bins, 1.0)), 0.001, 0.99)

    Y_t1_only = Y_hard.copy()
    Y_tiered = Y_hard.copy()
    Q_tiered = np.zeros((M, N), dtype=np.float64)
    prov = np.where(np.isfinite(Y_hard), 1, 0).astype(np.int8)

    occupied_ms1_peaks: List[List[Tuple[int, float, float]]] = [[] for _ in range(N)]
    n_ms2_linked_total = 0
    for s in range(N):
        rn = str(runs_subset[s]["run_name"])
        ms2_arr = ms2_linked_coords[rn]
        n_ms2_linked_total += int(ms2_arr.shape[0])
        for row in ms2_arr:
            occupied_ms1_peaks[s].append((int(row[0]), float(row[1]), float(row[2])))
        for k, (_, _, mz_h, rt_h) in runs_subset[s]["hard_prec"].items():
            occupied_ms1_peaks[s].append((int(k.split("||")[1]), float(mz_h), float(rt_h)))
        for _, abs_mz, abs_rt in abstained_coords_per_run[s]:
            occupied_ms1_peaks[s].append((0, float(abs_mz), float(abs_rt)))

    n_t1 = n_t2_ms1 = n_t2_mc2 = n_rej = 0
    for i_w, s_w, l2a_w, d2_w, fid_w, fmz_w, frt_w in targ_winners_all:
        b = int(np.clip(np.searchsorted(edges[1:], d2_w), 0, nb - 1))
        pep_u = float(iso_pep[b])
        if pep_u <= tier1_pep_max:
            assert fid_w not in used_fids_per_run[s_w] and fid_w not in blocked_fids_per_run[s_w]
            used_fids_per_run[s_w].add(fid_w)
            Y_t1_only[i_w, s_w] = l2a_w
            Y_tiered[i_w, s_w] = l2a_w
            Q_tiered[i_w, s_w] = 0.0
            prov[i_w, s_w] = 2
            occupied_ms1_peaks[s_w].append((int(chg_arr[i_w]), fmz_w, frt_w))
            n_t1 += 1
        elif pep_u <= tier2_pep_max:
            assert fid_w not in used_fids_per_run[s_w] and fid_w not in blocked_fids_per_run[s_w]
            used_fids_per_run[s_w].add(fid_w)
            Y_tiered[i_w, s_w] = l2a_w
            Q_tiered[i_w, s_w] = pep_u
            prov[i_w, s_w] = 3
            n_t2_ms1 += 1
        else:
            n_rej += 1

    if use_mc2_tier2 and mc2_candidates:
        mc2_by_run_fid: Dict[Tuple[int, int], list] = {}
        for i_c, s_c, l2a_c, pep_c, fid_c, _, _ in mc2_candidates:
            if prov[i_c, s_c] != 0:
                continue
            if fid_c in used_fids_per_run[s_c] or fid_c in blocked_fids_per_run[s_c]:
                continue
            mc2_by_run_fid.setdefault((s_c, fid_c), []).append((pep_c, fid_c, precs[i_c], i_c, l2a_c))
        for (s_c, fid_c), clist in mc2_by_run_fid.items():
            clist.sort(key=lambda x: (x[0], x[1], x[2]))
            if len({prec_to_prot[c[2]] for c in clist}) > 1:
                blocked_fids_per_run[s_c].add(fid_c)
                continue
            pep_c, _, _, i_c, l2a_c = clist[0]
            if prov[i_c, s_c] == 0:
                assert fid_c not in used_fids_per_run[s_c] and fid_c not in blocked_fids_per_run[s_c]
                used_fids_per_run[s_c].add(fid_c)
                Y_tiered[i_c, s_c] = l2a_c
                Q_tiered[i_c, s_c] = pep_c
                prov[i_c, s_c] = 4
                n_t2_mc2 += 1

    all_dec = [v for lst in dec_areas_run for v in lst]
    g_dmu = float(np.median(all_dec)) if all_dec else 19.5
    g_dvar = max(float(np.var(all_dec)), 1.0) if all_dec else 2.0
    decoy_mu = np.array([float(np.median(lst)) if len(lst) >= 20 else g_dmu for lst in dec_areas_run], dtype=np.float64)
    decoy_var = np.array([max(float(np.var(lst)), 0.8) if len(lst) >= 20 else g_dvar for lst in dec_areas_run], dtype=np.float64)

    t1_mask = iso_pep <= tier1_pep_max
    t2_mask = (iso_pep > tier1_pep_max) & (iso_pep <= tier2_pep_max)

    def _tier_cal(mask: np.ndarray) -> Dict[str, float]:
        nt = float(np.sum(nt_bins[mask]))
        nd_c = float(np.sum(nd_cal_bins[mask]))
        nd_v = float(np.sum(nd_val_bins[mask]))
        nom = float(np.sum(nt_bins[mask] * iso_pep[mask]) / max(nt, 1.0)) if nt > 0 else 0.0
        return {
            "n_target": int(nt),
            "n_sym_cal_decoy": round(nd_c, 1),
            "n_ortho_val_decoy": round(nd_v, 1),
            "nominal_mean_pep": round(nom, 5),
            "sym_cal_fdr": round(nd_c / max(nt, 1.0), 5) if nt > 0 else 0.0,
            "ortho_val_fdr": round(nd_v / max(nt, 1.0), 5) if nt > 0 else 0.0,
        }

    return {
        "Y_hard": Y_hard,
        "Y_t1_only": Y_t1_only,
        "Y_tiered": Y_tiered,
        "Q_tiered": Q_tiered,
        "prov": prov,
        "decoy_mu": decoy_mu,
        "decoy_var": decoy_var,
        "pids": pids,
        "precs": np.array(precs, dtype=object),
        "chg_arr": chg_arr,
        "col_mixes": col_mixes,
        "run_names": run_names,
        "MZ_mat": MZ_mat,
        "RT_mat": RT_mat,
        "ref_mz": ref_mz,
        "ref_rt": ref_rt,
        "rt_warps": rt_warps,
        "ppm_warps": ppm_warps,
        "ppm_shifts": ppm_shifts,
        "rt_mads": rt_mads,
        "ppm_mads": ppm_mads,
        "rt_tols": rt_tols,
        "MZ_al": MZ_al,
        "RT_al": RT_al,
        "alignment": al,
        "occupied_ms1_peaks": occupied_ms1_peaks,
        "diag": {
            "n_precursors": M,
            "n_runs": N,
            "n_hard_obs": int(np.sum(prov == 1)),
            "n_tier1_ms1": n_t1,
            "n_tier2_ms1": n_t2_ms1,
            "n_tier2_mc2": n_t2_mc2,
            "n_rejected_high_pep": n_rej,
            "n_target_collisions_dropped": n_targ_dropped,
            "n_target_fids_abstained": n_targ_abstained_fids,
            "n_ms2_linked_features_reserved": n_ms2_linked_total,
            "med_rt_mad_min": round(float(np.median(rt_mads)), 4),
            "med_ppm_mad": round(float(np.median(ppm_mads)), 4),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "calibration_audit": {
                "tier1_le_005": _tier_cal(t1_mask),
                "tier2_005_to_035": _tier_cal(t2_mask),
            },
        },
    }
