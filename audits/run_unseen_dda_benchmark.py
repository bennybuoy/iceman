#!/usr/bin/env python3
"""Reproducible unseen classic DDA benchmark runner (IonStar + MaxQuant 2.0.1.0).

Replays the exact Track A prospective unseen DDA evaluation reported in
docs/HEAD_TO_HEAD_BENCHMARKS.md and docs/FAFO_V010.md:
  - IonStar DDA (PRIDE PXD057758 / PXD003881, MetaMorpheus 1.0.7alpha + FlashLFQ 1.3alpha):
    4 E. coli spike-in contrasts (C-B 1.333x, B-A 1.5x, C-A 2.0x, E-A 3.0x).
  - MaxQuant 2.0.1.0 DDA on Q Exactive HF-X (PRIDE PXD028735, ProteoBench triple-proteome
    FGCZ workunit 313983): A-B contrast (human 1:1, yeast 2:1, E. coli 1:4), ingested
    directly via iceman.load_maxquant().

Zero hardcoded local paths; SciPy is explicitly blocked (sys.modules["scipy"] = None).
Supply downloaded public directories via --ionstar-dir and/or --maxquant-dir, or run
--print-sources to inspect exact public accessions, archive URLs, and SHA-256 digests.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
sys.modules["scipy"] = None

import argparse
import gzip
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

import iceman

SCRIPT_DIR = Path(__file__).resolve().parent

SOURCES = {
    "ionstar": {
        "source_project": "PRIDE PXD057758 (original experiment PXD003881)",
        "study_doi": "https://doi.org/10.1021/acs.jproteome.5c00065",
        "archive_url": (
            "https://ftp.pride.ebi.ac.uk/pride/data/archive/2025/10/PXD057758/"
            "IonStar_QuantResults-FlashLFQ_PIP_ECHO.zip"
        ),
        "archive_member": (
            "IonStar_QuantResults-FlashLFQ_PIP_ECHO/"
            "FlashLFQ_7772_Normed_Donor1_NoPip/QuantifiedPeaks.tsv"
        ),
        "required_files": {
            "QuantifiedPeaks.tsv": "405d2ffdaa00cbfcaef7ecd4208fd9935837b5b655a7f5d3e89fcd62e874e35a",
            "PXD003881_community_annotated.sdrf.tsv": "2d3bf3f14844e2d88d87e640eeb5524715215e6aa3fd2f841b1221d038df6777",
            "sdrf.tsv": "c6488aa72b85cdf7869f3a48438f0943fe0ae6965e7c3f271683e39e80f6e850",
        },
        "expected_rows": 798879,
    },
    "maxquant_qexactive": {
        "source_project": "PRIDE PXD028735 / ProteoBench quant_lfq_DDA_ion_QExactive",
        "study_doi": "https://doi.org/10.1038/s41597-022-01216-6",
        "archive_url": "https://zenodo.org/records/24418695",
        "workunit": "FGCZ B-Fabric workunit 313983 (MaxQuant 2.0.1.0, Q Exactive HF-X)",
        "required_files": {
            "peptides.txt": "7f7478aa0652ca5d6fbc352d0be2a3be415893813474aaed14bc6a2d2593d1f2",
            "proteinGroups.txt": "a97f61e473b66cc7915cfcd8ff2d4b6ec20e90aaf2d8274fb8aa2cbf65db91f8",
            "p34486_Proteobench_TripleProteome_20240614.fasta": (
                "78fe8f25c251ea82ac0cc94660a457c8449da0f1def4f4bee69b858086bdf7d1"
            ),
        },
    },
}

PUBLISHED_ICEMAN_REFERENCE = {
    "A1_CB": {"dCov_F1": 0.6826, "dCov_FDP": 0.0209, "BH_F1": 0.6122, "BH_FDP": 0.0068},
    "A1_BA": {"dCov_F1": 0.7097, "dCov_FDP": 0.0074, "BH_F1": 0.6275, "BH_FDP": 0.0088},
    "A1_CA": {"dCov_F1": 0.8560, "dCov_FDP": 0.0260, "BH_F1": 0.7952, "BH_FDP": 0.0280},
    "A1_EA": {"dCov_F1": 0.9009, "dCov_FDP": 0.0325, "BH_F1": 0.8735, "BH_FDP": 0.0252},
    "A2_AB": {"dCov_F1": 0.8207, "dCov_FDP": 0.0597, "BH_F1": 0.7818, "BH_FDP": 0.0403},
}


def sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_file(directory: Path, name: str, alternates: list[str] | None = None) -> Path:
    candidates = [name, name + ".gz"]
    for alt in alternates or []:
        candidates.extend([alt, alt + ".gz"])
    for cand in candidates:
        p = directory / cand
        if p.is_file():
            return p
    raise FileNotFoundError(f"Could not find {name} (or .gz) in {directory}")


def _save_frozen(out_dir: Path, name: str, w: pd.DataFrame, sp: pd.Series, groups: list[int]) -> None:
    w = w.dropna(how="all")
    if not w.index.is_unique or not np.isfinite(w.to_numpy()).any(axis=1).all():
        raise RuntimeError(f"Invalid frozen matrix constructed for {name}")
    ids = w.index.get_level_values(0).unique()
    t = sp.loc[ids].rename("species")
    if not t.index.is_unique or not t.notna().all():
        raise RuntimeError(f"Missing species truth for {name}")
    frozen = out_dir / "frozen"
    frozen.mkdir(parents=True, exist_ok=True)
    w.to_csv(frozen / f"{name}.csv", na_rep="NaN", index_label=["id", "feature"])
    t.to_csv(frozen / f"{name}.truth.csv", index_label="id")
    pd.DataFrame({"run": list(w.columns), "grp": groups}).to_csv(frozen / f"{name}.design.csv", index=False)


def prepare_ionstar(ionstar_dir: Path, out_dir: Path, verify_checksums: bool) -> list[str]:
    peaks = resolve_file(ionstar_dir, "QuantifiedPeaks.tsv")
    if verify_checksums:
        got = sha256_path(peaks)
        exp = SOURCES["ionstar"]["required_files"]["QuantifiedPeaks.tsv"]
        if got != exp:
            raise RuntimeError(f"SHA-256 mismatch for {peaks}: got {got}, expected {exp}")

    sdrf = None
    sdrf_key = None
    for cand in ("PXD003881_community_annotated.sdrf.tsv", "sdrf.tsv"):
        try:
            sdrf = resolve_file(ionstar_dir, cand)
            sdrf_key = cand
            break
        except FileNotFoundError:
            pass
    if sdrf is not None and verify_checksums:
        got = sha256_path(sdrf)
        exp = SOURCES["ionstar"]["required_files"][sdrf_key]
        if got != exp:
            raise RuntimeError(f"SHA-256 mismatch for {sdrf}: got {got}, expected {exp}")

    x = pd.read_csv(
        peaks,
        sep="\t",
        usecols=[0, 1, 2, 3, 4, 7, 9, 20, 21, 24, 25],
        low_memory=False,
    )
    x.columns = ["run", "base", "seq", "id", "species", "z", "intensity", "nbase", "nseq", "decoy", "random"]
    if verify_checksums and len(x) != SOURCES["ionstar"]["expected_rows"]:
        raise RuntimeError(f"Expected {SOURCES['ionstar']['expected_rows']} IonStar rows, got {len(x)}")

    levels: dict[str, list[str]] = {}
    if sdrf is not None:
        s = pd.read_csv(sdrf, sep="\t")
        cond_col = s.columns[-1]
        for fname, cond in zip(s["comment[data file]"], s[cond_col]):
            run = str(fname)
            if run.endswith(".raw"):
                run = run[:-4] + "-calib"
            lvl = run.split("_ecoli_")[1][0]
            m_mult = re.search(r"(\d+(?:\.\d+)?)x", str(cond))
            if m_mult is None:
                raise RuntimeError(f"Could not parse spike multiplier from SDRF condition: {cond}")
            expected_mult = 1.0 + 0.5 * "ABCDE".index(lvl)
            if abs(float(m_mult.group(1)) - expected_mult) > 1e-9:
                raise RuntimeError(f"Unexpected IonStar SDRF condition for {run}: {cond}")
            levels.setdefault(lvl, []).append(run)
    else:
        for run in sorted(x["run"].unique()):
            lvl = str(run).split("_ecoli_")[1][0]
            levels.setdefault(lvl, []).append(str(run))
    if not (set(levels) == set("ABCDE") and all(len(v) == 4 for v in levels.values())):
        raise RuntimeError(f"Expected 4 runs per IonStar condition A..E, got { {k: len(v) for k, v in levels.items()} }")
    x = x[~x.decoy & ~x.random]
    unique = x.groupby("base").id.transform("nunique") == 1
    x = x[unique & x.id.str.fullmatch("[A-Z0-9]+") & (x.nseq == 1) & (x.nbase == 1)]
    x = x[x.species.isin(["Homo sapiens", "Escherichia coli (strain K12)"]) & (x.intensity > 0)].copy()
    if x.groupby("id").species.nunique().max() != 1:
        raise RuntimeError("Ambiguous species label in IonStar protein group")
    sp = x.groupby("id").species.first().map(
        {"Homo sapiens": "Human", "Escherichia coli (strain K12)": "Ecoli"}
    )
    x["feature"] = x.seq + "@" + x.z.astype(str)
    w = x.pivot_table(index=["id", "feature"], columns="run", values="intensity", aggfunc="max")
    keys = []
    for hi, lo in [("B", "A"), ("C", "B"), ("C", "A"), ("E", "A")]:
        key = f"A1_{hi}{lo}"
        cols = sorted(levels[lo]) + sorted(levels[hi])
        _save_frozen(out_dir, key, np.log2(w[cols]), sp, [0] * 4 + [1] * 4)
        keys.append(key)
    return keys


def prepare_maxquant(mq_dir: Path, out_dir: Path, verify_checksums: bool) -> list[str]:
    peptides = resolve_file(mq_dir, "peptides.txt")
    pg_path = resolve_file(mq_dir, "proteinGroups.txt")
    fasta_path = resolve_file(mq_dir, "p34486_Proteobench_TripleProteome_20240614.fasta")
    if verify_checksums:
        for fname, path in [
            ("peptides.txt", peptides),
            ("proteinGroups.txt", pg_path),
            ("p34486_Proteobench_TripleProteome_20240614.fasta", fasta_path),
        ]:
            got = sha256_path(path)
            exp = SOURCES["maxquant_qexactive"]["required_files"][fname]
            if got != exp:
                raise RuntimeError(f"SHA-256 mismatch for {path}: got {got}, expected {exp}")

    # load_maxquant accepts plain paths; decompress temporarily if .gz
    with tempfile.TemporaryDirectory() as tmp:
        p_load = peptides
        if peptides.suffix == ".gz":
            p_load = Path(tmp) / "peptides.txt"
            with gzip.open(peptides, "rb") as src, open(p_load, "wb") as dst:
                shutil.copyfileobj(src, dst)
        Y, ids, runs, *_ = iceman.load_maxquant(str(p_load))
        tab = pd.read_csv(p_load, sep="\t", low_memory=False)

    raw = tab[["Intensity " + s for s in runs]]
    pcol_s = tab["Proteins"].astype(str)
    ok = (
        tab["Proteins"].notna()
        & (pcol_s.str.strip() != "")
        & (tab["Reverse"].astype(str) != "+")
        & (tab["Potential contaminant"].astype(str) != "+")
        & ~iceman.loaders._is_contam(tab["Proteins"])
        & ~iceman.loaders._is_decoy_id(tab["Proteins"])
        & (raw > 0).any(axis=1)
    )
    if not np.array_equal(ids, tab["Proteins"][ok].astype(str).to_numpy()):
        raise RuntimeError("iceman.load_maxquant protein ID alignment mismatch")
    np.testing.assert_allclose(Y, np.log2(raw[ok].where(raw[ok] > 0)), rtol=0, atol=1e-12)

    fasta_opener = gzip.open if fasta_path.suffix == ".gz" else open
    with fasta_opener(fasta_path, "rt") as fh:
        fasta = {line[1:].split()[0] for line in fh if line.startswith(">")}

    def species(k: str) -> str | None:
        if k in fasta and re.fullmatch(r"(sp|tr)\|[A-Z0-9]+\|[^|;]+_(HUMAN|YEAST|ECOLI)", k):
            return k.rsplit("_", 1)[1].capitalize()
        return None

    pg = pd.read_csv(pg_path, sep="\t", low_memory=False).set_index("id")

    def classify(s: str) -> str | None:
        vals = {species(tok) for tok in str(s).split(";")}
        return vals.pop() if len(vals) == 1 else None

    pgsp = pg["Protein IDs"].map(classify).where((pg["Reverse"] != "+") & (pg["Potential contaminant"] != "+"))
    t = tab.loc[ok].reset_index(drop=True)
    sp = t["Proteins"].map(species)
    g = pd.to_numeric(t["Protein group IDs"], errors="coerce").map(pgsp)
    keep = sp.notna() & (sp == g) & (t["Unique (Proteins)"] == "yes")
    w = pd.DataFrame(Y, columns=runs, index=pd.MultiIndex.from_arrays([ids, t["Sequence"]]))[keep.values]
    sp_series = pd.Series(sp[keep].values, index=ids[keep.values]).groupby(level=0).first()
    _save_frozen(out_dir, "A2_AB", w, sp_series, [int("_A_" in k) for k in runs])
    return ["A2_AB"]


def run_iceman(work_dir: Path, keys: list[str]) -> None:
    raw_dir = work_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for key in keys:
        x = pd.read_csv(work_dir / "frozen" / f"{key}.csv")
        d = pd.read_csv(work_dir / "frozen" / f"{key}.design.csv")
        Y = x.iloc[:, 2:].to_numpy(dtype=np.float64)
        if list(x.columns[2:]) != list(d["run"]):
            raise RuntimeError(f"Column order mismatch on {key}")
        t0 = time.perf_counter()
        res, _ = iceman.de(Y, x["id"].to_numpy(), grp=d["grp"].to_numpy())
        elapsed = time.perf_counter() - t0
        res["seconds"] = elapsed
        res.to_csv(raw_dir / f"{key}_ICEMAN.csv", index=False)


def score_all(work_dir: Path, keys: list[str], methods: list[str]) -> dict:
    scores = []
    accuracy = []
    exploratory_a2 = []
    for k in keys:
        t = pd.read_csv(work_dir / "frozen" / f"{k}.truth.csv").set_index("id")
        pos = t["species"] != "Human"
        target_map = {
            "Human": 0.0,
            "Yeast": 1.0,
            "Ecoli": -2.0 if k == "A2_AB" else float(np.log2({"A1_BA": 1.5, "A1_CB": 4 / 3, "A1_CA": 2.0, "A1_EA": 3.0}[k])),
        }
        target = t["species"].map(target_map)
        fits = {}
        for m in methods:
            csv_path = work_dir / "raw" / f"{k}_{m}.csv"
            if not csv_path.is_file():
                raise FileNotFoundError(f"Expected result CSV missing for contrast={k}, method={m}: {csv_path}")
            d = pd.read_csv(csv_path).rename(columns={"protein_id": "id", "delta": "fc"}).set_index("id")
            if not (d.index.is_unique and d.index.isin(t.index).all()):
                raise RuntimeError(f"Invalid IDs in {csv_path}")
            for col in (["q_bh", "q_dcov"] if m == "ICEMAN" else ["q"]):
                label = m if m != "ICEMAN" else "ICEMAN " + col[2:]
                z = d.reindex(t.index)
                q = z[col]
                tested = np.isfinite(q)
                called = q.le(0.05)
                right = np.sign(z["fc"]) == np.sign(target)
                nt = int(tested.sum())
                nc = int(called.sum())
                tp = int((called & pos & right).sum())
                fp = int((called & ~pos).sum())
                wrong = nc - tp - fp
                scores.append(
                    {
                        "contrast": k,
                        "method": label,
                        "tested": nt,
                        "calls": nc,
                        "TP": tp,
                        "FP": fp,
                        "wrong_sign": wrong,
                        "dir_FDP": (fp + wrong) / max(1, nc),
                        "recall": tp / int(pos.sum()),
                        "F1": (2.0 * tp) / (nc + int(pos.sum())),
                        "seconds": float(d["seconds"].iloc[0]),
                    }
                )
                fits[m] = z["fc"].where(tested & np.isfinite(z["fc"]))
        if k == "A2_AB" and "ICEMAN" in fits:
            ice = pd.read_csv(work_dir / "raw" / "A2_AB_ICEMAN.csv").set_index("protein_id").reindex(t.index)
            for observed in (False, True):
                mask = (ice["status"] == 0) & (ice["obs_estimable"] == observed)
                exploratory_a2.append(
                    {
                        "both_arms": observed,
                        "n": int(mask.sum()),
                        "bh_calls": int((ice["q_bh"][mask] <= 0.05).sum()),
                        "dcov_calls": int((ice["q_dcov"][mask] <= 0.05).sum()),
                        "MAE": float((ice["delta"][mask] - target[mask]).abs().mean()),
                    }
                )
            common = pd.DataFrame(fits).notna().all(axis=1)
            for m, fc in fits.items():
                for support, mask in [("own", fc.notna()), ("common", common)]:
                    accuracy.append(
                        {
                            "method": m,
                            "support": support,
                            "n": int(mask.sum()),
                            "MAE": float((fc[mask] - target[mask]).abs().mean()),
                        }
                    )
    return {
        "iceman_version": iceman.__version__,
        "scipy_blocked": sys.modules.get("scipy") is None,
        "contrasts": keys,
        "scores": scores,
        "a2_mae": accuracy,
        "a2_one_arm_vs_two_arm": exploratory_a2,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay unseen classic DDA benchmarks (IonStar + MaxQuant 2.0.1.0).")
    parser.add_argument("--print-sources", action="store_true", help="Print official public download metadata & SHA-256s.")
    parser.add_argument("--ionstar-dir", type=Path, help="Directory with IonStar QuantifiedPeaks.tsv and sdrf.tsv (.gz ok).")
    parser.add_argument("--maxquant-dir", type=Path, help="Directory with MaxQuant peptides.txt, proteinGroups.txt, and FASTA.")
    parser.add_argument("--work-dir", type=Path, help="Working directory for frozen matrices and raw outputs.")
    parser.add_argument("--skip-checksum", action="store_true", help="Skip SHA-256 verification of raw public files.")
    parser.add_argument("--with-r-competitors", action="store_true", help="Also run R competitors via unseen_dda_competitors.R.")
    parser.add_argument(
        "--r-methods",
        nargs="+",
        default=["limpa", "msqrob2", "MSstats", "DEqMS", "limma", "MinProb"],
        help="R competitor methods to run when --with-r-competitors is passed.",
    )
    parser.add_argument("--rscript", default="Rscript", help="Path to Rscript executable.")
    parser.add_argument("--r-libs", default=None, help="Optional R_LIBS path for R competitors.")
    parser.add_argument("--out-json", type=Path, help="Optional JSON summary output path.")
    args = parser.parse_args()

    if args.print_sources:
        print(json.dumps(SOURCES, indent=2))
        return 0

    if not args.ionstar_dir and not args.maxquant_dir:
        parser.error("Provide --ionstar-dir and/or --maxquant-dir (or --print-sources to see public URLs and SHA-256s).")

    cleanup_dir = None
    if args.work_dir:
        work_dir = args.work_dir.resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
    else:
        cleanup_dir = tempfile.TemporaryDirectory(prefix="iceman_unseen_dda_")
        work_dir = Path(cleanup_dir.name)

    try:
        keys: list[str] = []
        if args.ionstar_dir:
            keys.extend(prepare_ionstar(args.ionstar_dir.resolve(), work_dir, not args.skip_checksum))
        if args.maxquant_dir:
            keys.extend(prepare_maxquant(args.maxquant_dir.resolve(), work_dir, not args.skip_checksum))

        run_iceman(work_dir, keys)
        methods = ["ICEMAN"]
        if args.with_r_competitors:
            env = os.environ.copy()
            if args.r_libs:
                env["R_LIBS"] = args.r_libs
            for m in args.r_methods:
                cmd = [args.rscript, "--vanilla", str(SCRIPT_DIR / "unseen_dda_competitors.R"), str(work_dir), m, *keys]
                subprocess.run(cmd, check=True, env=env)
                methods.append(m)

        report = score_all(work_dir, keys, methods)
        # Require complete contrast x method score coverage (with > 0 tested proteins)
        # and verify ICEMAN reproduces the 4-decimal-place published v0.1.0 F1/FDP table
        # within exact 4-decimal rounding half-ULP (5e-5).
        expected_pairs = {
            (k, "ICEMAN bh" if col == "q_bh" else ("ICEMAN dcov" if col == "q_dcov" else m))
            for k in keys
            for m in methods
            for col in (["q_bh", "q_dcov"] if m == "ICEMAN" else ["q"])
        }
        observed_pairs = {(row["contrast"], row["method"]) for row in report["scores"]}
        missing_pairs = sorted(expected_pairs - observed_pairs)
        mismatches = []
        if missing_pairs:
            mismatches.append(("missing_pairs", missing_pairs))
        for row in report["scores"]:
            if row["tested"] <= 0:
                mismatches.append(("zero_tested", row["contrast"], row["method"]))
            k = row["contrast"]
            if k in PUBLISHED_ICEMAN_REFERENCE and row["method"] in ("ICEMAN dcov", "ICEMAN bh"):
                ref = PUBLISHED_ICEMAN_REFERENCE[k]
                prefix = "dCov" if row["method"] == "ICEMAN dcov" else "BH"
                if abs(row["F1"] - ref[f"{prefix}_F1"]) > 5e-5 or abs(row["dir_FDP"] - ref[f"{prefix}_FDP"]) > 5e-5:
                    mismatches.append((k, row["method"], row["F1"], row["dir_FDP"], ref))
        report["published_reference_match"] = len(mismatches) == 0 and len(observed_pairs) > 0
        report["reference_mismatches"] = mismatches

        print(pd.DataFrame(report["scores"]).to_string(index=False))
        if report["a2_one_arm_vs_two_arm"]:
            print("\nMaxQuant A2_AB one-arm vs two-arm MAE:")
            print(pd.DataFrame(report["a2_one_arm_vs_two_arm"]).to_string(index=False))
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(report, indent=2) + "\n")
        return 0 if report["published_reference_match"] else 1
    finally:
        if cleanup_dir is not None:
            cleanup_dir.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
