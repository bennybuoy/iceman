"""Command-line interface for ICEMAN (iceman-ms)."""
from __future__ import annotations

import argparse
import json
import sys
import numpy as np

from . import __version__


def _cmd_demo(args: argparse.Namespace) -> int:
    from .de import de

    rng = np.random.default_rng(42)
    n_prot, k_per_prot, n_runs = 240, 4, 6
    grp = np.array([0, 0, 0, 1, 1, 1], dtype=np.float64)
    rows = []
    pids = []
    truth = np.zeros(n_prot, dtype=bool)
    for g in range(n_prot):
        is_de = g < 30
        truth[g] = is_de
        base = 20.0 + rng.normal(0.0, 2.0)
        eff = 1.8 if is_de else 0.0
        for k in range(k_per_prot):
            mu = base + rng.normal(0.0, 0.5)
            vals = mu + eff * grp + rng.normal(0.0, 0.35, size=n_runs)
            rows.append(vals)
            pids.append(f"PROT_{g:04d}")
    Y = np.asarray(rows, dtype=np.float64)
    res, diag = de(Y, np.asarray(pids), grp=grp)
    sig = np.isfinite(res["q_dcov"]) & (res["q_dcov"] <= 0.05)
    p_idx = np.array([int(str(p).split("_")[1]) for p in res["protein_id"]])
    tp = int(np.sum(sig & truth[p_idx]))
    fp = int(np.sum(sig & (~truth[p_idx])))
    print(json.dumps({
        "version": __version__,
        "n_proteins": int(len(res)),
        "tp": tp,
        "fp": fp,
        "total_ms": diag.get("total_ms"),
        "scipy_loaded": "scipy" in sys.modules and sys.modules["scipy"] is not None,
    }, indent=2))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    from .receipts import verify_ice_protein_replay_v8

    try:
        with open(args.receipt) as f:
            rec = json.load(f)
        out = verify_ice_protein_replay_v8(rec)
    except (OSError, json.JSONDecodeError, KeyError, ValueError, TypeError) as exc:
        out = {"verified": False, "error": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(out, indent=2))
    return 0 if out.get("verified", False) else 1


_SAMPLE_COL_CANDIDATES = ("sample", "sample_id", "sampleid", "run", "file", "channel")


def _resolve_sample_col(columns: list[str], sample_col: str | None, meta_path: str) -> str:
    if sample_col is not None:
        if sample_col in columns:
            return sample_col
        raise ValueError(
            f"Specified --sample-col {sample_col!r} not found in metadata {meta_path!r} "
            f"(available columns: {columns})"
        )
    norm_map: dict[str, str] = {}
    for c in columns:
        k = str(c).strip().lower()
        if k not in norm_map:
            norm_map[k] = c
    for cand in _SAMPLE_COL_CANDIDATES:
        if cand in norm_map:
            return norm_map[cand]
    raise ValueError(
        f"No sample ID column found in metadata {meta_path!r} (columns: {columns}). "
        f"Pass --sample-col explicitly or name the column one of: {', '.join(_SAMPLE_COL_CANDIDATES)}."
    )


def _cmd_de(args: argparse.Namespace) -> int:
    from .de import de
    from .formula import parse_formula_design
    from .loaders import (
        load_diann,
        load_spectronaut,
        load_alphadia,
        load_fragpipe,
        load_maxquant,
        load_proteome_discoverer,
    )
    import pandas as pd

    loader_map = {
        "diann": load_diann,
        "spectronaut": load_spectronaut,
        "alphadia": load_alphadia,
        "fragpipe": load_fragpipe,
        "maxquant": load_maxquant,
        "pd": load_proteome_discoverer,
    }
    inp = args.input
    if isinstance(inp, list):
        if len(inp) == 1:
            inp = inp[0]
        elif args.engine != "pd":
            raise ValueError(f"Multiple --input paths are only supported for --engine pd, not {args.engine!r}")

    Y, pids, sample_names, ion_qc, ion_cs, cell_spec, meta = loader_map[args.engine](inp)

    meta_sep = "\t" if args.metadata.lower().endswith((".tsv", ".txt")) else ","
    hdr_cols = list(pd.read_csv(args.metadata, sep=meta_sep, nrows=0).columns)
    sample_col = _resolve_sample_col(hdr_cols, getattr(args, "sample_col", None), args.metadata)

    meta_df = pd.read_csv(args.metadata, sep=meta_sep, dtype={sample_col: str})
    if meta_df[sample_col].isna().any():
        raise ValueError(f"Metadata sample column {sample_col!r} in {args.metadata!r} contains missing values.")
    if meta_df[sample_col].duplicated().any():
        dups = meta_df.loc[meta_df[sample_col].duplicated(), sample_col].unique().tolist()
        raise ValueError(
            f"Metadata sample column {sample_col!r} in {args.metadata!r} contains duplicate sample IDs: {dups[:10]}"
        )
    meta_samples = set(meta_df[sample_col].tolist())
    missing_samples = [s for s in sample_names if s not in meta_samples]
    if missing_samples:
        raise ValueError(
            f"Metadata column {sample_col!r} in {args.metadata!r} is missing {len(missing_samples)} "
            f"loaded sample(s): {missing_samples[:10]}"
        )
    meta_df = meta_df.set_index(sample_col).loc[sample_names].reset_index()

    X_des, c_vec, _, _ = parse_formula_design(args.formula, meta_df, contrast=args.contrast)
    de_kwargs = {
        k: meta[k]
        for k in ("isolation_interference", "rt", "plex_codes")
        if k in meta and meta[k] is not None
    }
    res, diag = de(
        Y, pids, design_matrix=X_des, contrast=c_vec,
        ion_qc=ion_qc, ion_cscore=ion_cs, cell_spec_features=cell_spec,
        **de_kwargs,
    )
    out_sep = "\t" if args.output.lower().endswith((".tsv", ".txt")) else ","
    res.to_csv(args.output, sep=out_sep, index=False)
    print(json.dumps({"output": args.output, "n_proteins": int(len(res)), "diag_ms": diag.get("total_ms")}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="iceman", description="ICEMAN pure ISO C99 proteomics engine")
    ap.add_argument("--version", action="version", version=f"iceman {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="Run a zero-SciPy synthetic smoke test")
    p_demo.set_defaults(func=_cmd_demo)

    p_ver = sub.add_parser("verify", help="Verify a per-protein ICEMAN JSON receipt")
    p_ver.add_argument("receipt", help="Path to receipt JSON")
    p_ver.set_defaults(func=_cmd_verify)

    p_de = sub.add_parser("de", help="Run differential abundance on a supported proteomics report")
    p_de.add_argument("--engine", choices=["diann", "spectronaut", "alphadia", "fragpipe", "maxquant", "pd"], required=True)
    p_de.add_argument("--input", nargs="+", required=True)
    p_de.add_argument("--metadata", required=True)
    p_de.add_argument("--sample-col", default=None, help="Sample ID column in metadata (auto-detected if omitted)")
    p_de.add_argument("--formula", required=True)
    p_de.add_argument("--contrast", required=True)
    p_de.add_argument("--output", required=True)
    p_de.set_defaults(func=_cmd_de)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
