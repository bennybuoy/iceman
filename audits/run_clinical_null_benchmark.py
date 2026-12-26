#!/usr/bin/env python3
"""Reproducible clinical negative-control FWER replay (ER+ breast cancer + CSF PXD043476).

Replays the exact clinical null-split protocol reported in docs/HEAD_TO_HEAD_BENCHMARKS.md:
  - ER+ tamoxifen-treated breast cancer cohort (statOmics/PDA `peptides9vs9.txt`,
    18 MaxQuant samples: 9 OR + 9 PD; 30 unordered 4v4 within-stratum splits, seed = 1506).
  - Human CSF cohort (PRIDE PXD043476, Demeulemeester et al., MCP 2024; 90 samples from
    `pCSF_evidence.txt` + `Experimental_Design.csv`, excluding 4 synthetic Sigma standards;
    20 balanced 8v8 splits, seed = 2026).

Run `--print-sources` for exact public provenance and SHA-256 digests, pass `--smoke` for a
zero-download 10-split synthetic null check, or supply `--erplus-peptides`, `--csf-dir`, or
`--csf-matrix` + `--csf-pids` to replay on downloaded public tables. SciPy is explicitly blocked.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
sys.modules["scipy"] = None

import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import iceman

EXCLUDED_CSF_SIGMA = {
    "Sigma_Phosphopeptide_1.10|SPTEYHEPVpYANPFYRPTpTPQR",
    "Sigma_Phosphopeptide_1.5|EVQAEQPSSpSSPR",
    "Sigma_Phosphopeptide_1.7|ADEPSpSEEpSDLEIDK",
    "Sigma_Phosphopeptide_1.9|ELSNpSPLRENSFGpSPLEFR",
}

SOURCES = {
    "erplus_breast_cancer": {
        "dataset": "statOmics/PDA ER+ breast cancer tamoxifen cohort (9 OR vs 9 PD, MaxQuant 1.4.1.2)",
        "source_url": "https://github.com/statOmics/PDA/tree/data/quantification/cancer",
        "required_files": {
            "peptides9vs9.txt": "65ded0e98c826af94085e55428010fc31e4d7dd5afc1f5d353678d88f8027713",
        },
        "protocol": "30 unordered 4v4 splits (15 within OR, 15 within PD), np.random.default_rng(1506).",
    },
    "csf_pxd043476": {
        "dataset": "PRIDE PXD043476 (Demeulemeester et al., MCP 2024, 90-patient human CSF)",
        "source_url": "https://www.ebi.ac.uk/pride/archive/projects/PXD043476",
        "required_raw_files": {
            "pCSF_evidence.txt": "3622a525ea8d2547622765219abc6e12138d8785da131d85a60387bf6c8ba6af",
            "Experimental_Design.csv": "da0c88580e70a53323e95301361471cf5ce8b15fd67d464d7e93ba763f9f74b0",
        },
        "preexported_optional_files": {
            "Y_90.tsv": "b81408011ef4c21b48e328963d690eb52cc68513f3180b2c787ab08ed068490e",
            "pids_90.tsv": "02d92113b4df1f60e669952c43d2c99eb4826dd8bb5ce7cd61d95cf0ed1befbb",
        },
        "excluded_synthetic_standards": sorted(EXCLUDED_CSF_SIGMA),
        "protocol": (
            "Exclude Reverse/Contaminant/4 Sigma standards, aggregate Modified.sequence|Charge intensities "
            "per Raw.file (sum -> log2), order 90 runs by (group=Condition[0], Subset, Condition), and draw "
            "20 balanced 8v8 splits via np.random.default_rng(2026)."
        ),
    },
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _all_unordered_4v4_from_9() -> list[list[int]]:
    seen = set()
    out = []
    for a in itertools.combinations(range(9), 4):
        rem = [i for i in range(9) if i not in a]
        for b in itertools.combinations(rem, 4):
            key = (min(a, b), max(a, b))
            if key not in seen:
                seen.add(key)
                out.append(list(a) + list(b))
    return out


def _score_null_split(Y: np.ndarray, pids: np.ndarray, grp: np.ndarray, **kwargs) -> dict:
    res, _ = iceman.de(Y, pids, grp=grp, **kwargs)
    q_bh = res["q_bh"].to_numpy()
    q_dcov = res["q_dcov"].to_numpy()
    n_proteins = int(len(res))
    n_tested_bh = int(np.isfinite(q_bh).sum())
    n_tested_dcov = int(np.isfinite(q_dcov).sum())
    if n_proteins == 0 or n_tested_bh < max(1, n_proteins // 2) or n_tested_dcov < max(1, n_proteins // 2):
        raise RuntimeError(
            f"Degenerate untestable null split: proteins={n_proteins}, "
            f"tested_bh={n_tested_bh}, tested_dcov={n_tested_dcov}"
        )
    return {
        "n_proteins": n_proteins,
        "n_tested_bh": n_tested_bh,
        "n_tested_dcov": n_tested_dcov,
        "bh_fp": int((np.isfinite(q_bh) & (q_bh <= 0.05)).sum()),
        "dcov_fp": int((np.isfinite(q_dcov) & (q_dcov <= 0.05)).sum()),
    }


def run_erplus(peptides_path: Path, verify_checksums: bool = True, n_per_stratum: int = 15) -> dict:
    if verify_checksums:
        got = _sha256(peptides_path)
        exp = SOURCES["erplus_breast_cancer"]["required_files"]["peptides9vs9.txt"]
        if got != exp:
            raise RuntimeError(f"SHA-256 mismatch for {peptides_path}: got {got}, expected {exp}")
    t0 = time.perf_counter()
    cols = pd.read_csv(peptides_path, sep="\t", nrows=0).columns
    rng = np.random.default_rng(1506)
    perms = _all_unordered_4v4_from_9()
    splits = []
    for arm in ("OR", "PD"):
        names = [c for c in cols if c.startswith("Intensity " + arm)]
        if len(names) != 9:
            raise RuntimeError(f"Expected 9 Intensity {arm}* columns in {peptides_path}, found {len(names)}")
        y, p, _, _, _ = iceman._engine_v8.load_maxquant_peptides_with_qc(str(peptides_path), names, lambda _: "NULL")
        for i, r_idx in enumerate(rng.choice(len(perms), n_per_stratum, replace=False)):
            j = perms[int(r_idx)]
            keep = np.isfinite(y[:, j]).any(axis=1)
            row = _score_null_split(y[keep][:, j], p[keep], np.repeat([1, 0], 4))
            row["split"] = f"ER{arm}{i:02d}"
            splits.append(row)
    return {
        "cohort": "ER+_breast_cancer",
        "splits_run": len(splits),
        "min_tested_bh": min(s["n_tested_bh"] for s in splits),
        "bh_splits_with_calls": sum(s["bh_fp"] > 0 for s in splits),
        "dcov_splits_with_calls": sum(s["dcov_fp"] > 0 for s in splits),
        "bh_total_fp": sum(s["bh_fp"] for s in splits),
        "dcov_total_fp": sum(s["dcov_fp"] for s in splits),
        "seconds": round(time.perf_counter() - t0, 2),
    }


def _load_csf_from_raw_dir(csf_dir: Path, verify_checksums: bool) -> tuple[np.ndarray, np.ndarray]:
    ev_path = csf_dir / "pCSF_evidence.txt"
    ed_path = csf_dir / "Experimental_Design.csv"
    if not ev_path.is_file() or not ed_path.is_file():
        raise FileNotFoundError(f"Expected pCSF_evidence.txt and Experimental_Design.csv in {csf_dir}")
    if verify_checksums:
        for fname, path in [("pCSF_evidence.txt", ev_path), ("Experimental_Design.csv", ed_path)]:
            got = _sha256(path)
            exp = SOURCES["csf_pxd043476"]["required_raw_files"][fname]
            if got != exp:
                raise RuntimeError(f"SHA-256 mismatch for {path}: got {got}, expected {exp}")

    ed = pd.read_csv(ed_path)
    ed["raw_stem"] = ed["File"].astype(str).str.removesuffix(".raw")
    ed["group"] = ed["Condition"].astype(str).str[0]
    ed = ed.sort_values(["group", "Subset", "Condition"], kind="mergesort")
    raw_order = ed["raw_stem"].tolist()
    if len(raw_order) != 90 or len(set(raw_order)) != 90:
        raise RuntimeError(f"Expected 90 unique runs in Experimental_Design.csv, found {len(raw_order)} ({len(set(raw_order))} unique)")

    ev = pd.read_csv(
        ev_path,
        usecols=[
            "Modified.sequence", "Charge", "Leading.razor.protein", "Raw.file",
            "Intensity", "Reverse", "Potential.contaminant",
        ],
        low_memory=False,
    )
    ev = ev[
        (ev["Reverse"].fillna("") != "+")
        & (ev["Potential.contaminant"].fillna("") != "+")
        & ev["Leading.razor.protein"].notna()
        & ev["Raw.file"].isin(set(raw_order))
        & ~ev["Leading.razor.protein"].astype(str).isin(EXCLUDED_CSF_SIGMA)
    ].copy()
    ev["Intensity"] = pd.to_numeric(ev["Intensity"], errors="coerce")
    ev = ev[ev["Intensity"].notna() & (ev["Intensity"] > 0.0)].copy()
    ev["feat_key"] = ev["Modified.sequence"].astype(str) + "|" + ev["Charge"].astype(str)
    agg = ev.groupby(["feat_key", "Leading.razor.protein", "Raw.file"], as_index=False)["Intensity"].sum()
    agg["log2_int"] = np.log2(agg["Intensity"].to_numpy(dtype=np.float64))
    feat_prot = agg.groupby("feat_key", sort=True)["Leading.razor.protein"].first()
    piv = agg.pivot_table(index="feat_key", columns="Raw.file", values="log2_int", aggfunc="median").reindex(
        index=feat_prot.index, columns=raw_order
    )
    Y = np.ascontiguousarray(piv.to_numpy(dtype=np.float64), dtype=np.float64)
    if not np.all(np.any(np.isfinite(Y), axis=0)):
        empty_cols = [raw_order[i] for i in range(Y.shape[1]) if not np.any(np.isfinite(Y[:, i]))]
        raise RuntimeError(f"Empty sample columns after pivoting PXD043476 evidence: {empty_cols[:5]}")
    pids = feat_prot.astype(str).to_numpy()
    keep = np.any(np.isfinite(Y), axis=1)
    return Y[keep], pids[keep]


def run_csf_arrays(y: np.ndarray, p: np.ndarray, allow_nonstandard_n: bool = False, n_splits: int = 20) -> dict:
    t0 = time.perf_counter()
    if y.shape[0] != len(p):
        raise RuntimeError(f"CSF matrix row mismatch: Y has {y.shape[0]} rows vs {len(p)} protein IDs")
    if (not allow_nonstandard_n) and y.shape[1] != 90:
        raise RuntimeError(
            f"PXD043476 protocol requires N=90 samples (got {y.shape[1]}); pass --allow-nonstandard-n to override."
        )
    if y.shape[1] < 16:
        raise RuntimeError(f"Need at least 16 columns for 8v8 splits, got {y.shape[1]}")
    rng = np.random.default_rng(2026)
    splits = []
    for i in range(n_splits):
        j = rng.choice(y.shape[1], 16, replace=False)
        keep = np.isfinite(y[:, j]).any(axis=1)
        row = _score_null_split(y[keep][:, j], p[keep], np.repeat([0, 1], 8))
        row["split"] = f"CSF{i:02d}"
        splits.append(row)
    return {
        "cohort": "CSF_PXD043476",
        "n_samples_pool": int(y.shape[1]),
        "splits_run": len(splits),
        "min_tested_bh": min(s["n_tested_bh"] for s in splits),
        "bh_splits_with_calls": sum(s["bh_fp"] > 0 for s in splits),
        "dcov_splits_with_calls": sum(s["dcov_fp"] > 0 for s in splits),
        "bh_total_fp": sum(s["bh_fp"] for s in splits),
        "dcov_total_fp": sum(s["dcov_fp"] for s in splits),
        "seconds": round(time.perf_counter() - t0, 2),
    }


def run_smoke(n_splits: int = 10) -> dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(202612)
    g, k, n = 400, 3, 24
    pids = np.repeat([f"P{i:04d}" for i in range(g)], k)
    base = rng.normal(18.0, 1.5, g)[np.repeat(np.arange(g), k), None] + rng.normal(0.0, 0.5, (g * k, n))
    base += rng.normal(0.0, 0.3, (g, n))[np.repeat(np.arange(g), k)]
    prob = 1.0 / (1.0 + np.exp(-1.2 * (base - 17.0)))
    base[rng.random(base.shape) > prob] = np.nan
    splits = []
    for i in range(n_splits):
        j = rng.choice(n, 16, replace=False)
        keep = np.isfinite(base[:, j]).any(axis=1)
        row = _score_null_split(base[keep][:, j], pids[keep], np.repeat([0, 1], 8))
        row["split"] = f"SMOKE{i:02d}"
        splits.append(row)
    return {
        "cohort": "synthetic_null_smoke",
        "splits_run": len(splits),
        "min_tested_bh": min(s["n_tested_bh"] for s in splits),
        "bh_splits_with_calls": sum(s["bh_fp"] > 0 for s in splits),
        "dcov_splits_with_calls": sum(s["dcov_fp"] > 0 for s in splits),
        "bh_total_fp": sum(s["bh_fp"] for s in splits),
        "dcov_total_fp": sum(s["dcov_fp"] for s in splits),
        "seconds": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Clinical negative-control FWER split replay.")
    parser.add_argument("--print-sources", action="store_true", help="Print public dataset accessions, URLs, and SHA-256s.")
    parser.add_argument("--erplus-peptides", type=Path, help="Path to statOmics/PDA MaxQuant peptides9vs9.txt.")
    parser.add_argument("--csf-dir", type=Path, help="Directory with raw PXD043476 pCSF_evidence.txt and Experimental_Design.csv.")
    parser.add_argument("--csf-matrix", type=Path, help="Path to pre-exported PXD043476 Y_90.tsv precursor matrix.")
    parser.add_argument("--csf-pids", type=Path, help="Path to pre-exported PXD043476 pids_90.tsv protein ID vector.")
    parser.add_argument("--skip-checksum", action="store_true", help="Skip SHA-256 checksum checks on external input files.")
    parser.add_argument("--allow-nonstandard-n", action="store_true", help="Allow CSF matrices with sample count != 90.")
    parser.add_argument("--smoke", action="store_true", help="Run zero-download 10-split synthetic null smoke check.")
    parser.add_argument("--out-json", type=Path, help="Optional JSON output path.")
    args = parser.parse_args()

    if args.print_sources:
        print(json.dumps(SOURCES, indent=2))
        return 0

    if not (args.erplus_peptides or args.csf_dir or args.csf_matrix or args.smoke):
        parser.error("Provide --erplus-peptides, --csf-dir, --csf-matrix + --csf-pids, --smoke, or --print-sources.")
    if args.csf_dir and (args.csf_matrix or args.csf_pids):
        parser.error("Pass either --csf-dir OR --csf-matrix + --csf-pids, not both.")

    out = {"iceman_version": iceman.__version__, "scipy_blocked": sys.modules.get("scipy") is None, "cohorts": []}
    if args.smoke:
        out["cohorts"].append(run_smoke())
    if args.erplus_peptides:
        out["cohorts"].append(run_erplus(args.erplus_peptides.resolve(), verify_checksums=not args.skip_checksum))
    if args.csf_dir:
        y, p = _load_csf_from_raw_dir(args.csf_dir.resolve(), verify_checksums=not args.skip_checksum)
        out["cohorts"].append(run_csf_arrays(y, p, allow_nonstandard_n=args.allow_nonstandard_n))
    elif args.csf_matrix:
        if not args.csf_pids:
            parser.error("--csf-matrix requires --csf-pids.")
        m_path = args.csf_matrix.resolve()
        p_path = args.csf_pids.resolve()
        if not args.skip_checksum:
            for fname, path in [("Y_90.tsv", m_path), ("pids_90.tsv", p_path)]:
                got = _sha256(path)
                exp = SOURCES["csf_pxd043476"]["preexported_optional_files"][fname]
                if got != exp:
                    raise RuntimeError(f"SHA-256 mismatch for {path}: got {got}, expected {exp}")
        p = np.loadtxt(p_path, dtype=str, skiprows=1)
        y = np.loadtxt(m_path)
        out["cohorts"].append(run_csf_arrays(y, p, allow_nonstandard_n=args.allow_nonstandard_n))

    text = json.dumps(out, indent=2) + "\n"
    print(text, end="")
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
