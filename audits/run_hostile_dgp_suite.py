#!/usr/bin/env python3
"""ICEMAN v0.1.0 Hostile Misspecified-DGP Benchmark Replay (35 matrices: 7 regimes x 5 seeds).

Deterministically generates the exact 35 hostile misspecified-DGP matrices (`seeds 200101..200705`)
from the pre-launch benchmark audit, verifies all 35 `Y.bin` SHA-256 digests against the frozen
pre-launch hash manifest, runs zero-SciPy `iceman.de(Y, protein_ids, grp=group)` with production
defaults, optionally runs the R competitor suite (`limpa`, `msqrob2`, `limma`, `MinProb`, plus
optional `limma_robust_trend`, `msqrob2_robustSummary`, and `msqrob2_precursor`) via
`--with-r-competitors`, and independently verifies every Python decision row and regime mean in
stock Base R (`recount_hostile_dgp.R`).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import tempfile
import time

sys.modules["scipy"] = None  # Strict zero-SciPy enforcement
import numpy as np
import iceman  # noqa: E402

THIS_DIR = pathlib.Path(__file__).resolve().parent
REGIMES = [
    "H1_hard_cliff",
    "H2_heavy_t3_outliers",
    "H3_heteroscedastic_unbalanced",
    "H3_null_unbal_het",
    "H4_pure_mcar_60",
    "H5_extreme_70pct_missing",
    "H6_global_null_load_batch",
]

# Frozen pre-launch Y.bin SHA-256 manifest from the Track B hostile-DGP benchmark audit
FROZEN_PRELAUNCH_SHA256 = {
    "H1_hard_cliff_s1": "8e9c2aec55fbb80545484a3e0962919bd484ce363815bb13c7bcd820762ef91d",
    "H1_hard_cliff_s2": "c7ea0db324f08b6e9b8076897a6961e54dc7baf472ed1454d110e52646b8006f",
    "H1_hard_cliff_s3": "8593216920fd5d429d7ddb4108989f04e87f6081460d34156a1faaa394fa5d0c",
    "H1_hard_cliff_s4": "5f4b8f911d323cf3eb5db94f368f7c449bbdb4623787fbd89cea226a7f35a636",
    "H1_hard_cliff_s5": "1a153e076a702e61ae95149ce31e9d741557ca7c540926d71101294d1a77f677",
    "H2_heavy_t3_outliers_s1": "31d5dc7804056c1abbcdec1e5b2d25d07c438fcd5dde5f6e191af20ea4b26014",
    "H2_heavy_t3_outliers_s2": "23f385e55b307928be5d144ffe5a79f864a92594b8f1565789b11f70ec10fb9d",
    "H2_heavy_t3_outliers_s3": "cb2467e8ac1e0210a565f9d6ec82d17eebd5c73be886e214d995c88e725ba0dd",
    "H2_heavy_t3_outliers_s4": "11350ddf12d32e4d1665ef12a0ee853cc69ff2654479df6a7eb53aa980600735",
    "H2_heavy_t3_outliers_s5": "f58b6f30e108d4abb3e62e4f4c1942fb437fa8050121aedaba613518322c7cca",
    "H3_heteroscedastic_unbalanced_s1": "2079f8c2b47cb2183ba89d41a775e81f6506791d0f34669fa88fe92cd22f500e",
    "H3_heteroscedastic_unbalanced_s2": "a1c15e2ebaedd74e32a4ad7aa29c9ecaef7d7a69ed72298e2710df1aed244e1e",
    "H3_heteroscedastic_unbalanced_s3": "f1fd939b16b80be73eb73a62f6352508ee106e27fe847f99a9c65f51931baf1d",
    "H3_heteroscedastic_unbalanced_s4": "d5c3524e7326f31a6853130f1d1424b9f31356e34cff707d1ce0a6fde85789dd",
    "H3_heteroscedastic_unbalanced_s5": "db1a7e0acf2ee1a7bfd532f5fb3351451eab50aa81fee0a53fe33c045054604f",
    "H3_null_unbal_het_s1": "b659ed698c4d9b4850fbd5b6ab441c54c2c20e7d57869fc5f588a7ae846dfb93",
    "H3_null_unbal_het_s2": "bb9a5fa01cf6f12fa43607ef2fafce44e9e861182e0aeaad5e15dc7cbc0761f1",
    "H3_null_unbal_het_s3": "eb090257c637cfc24e26a558b70c4baf0dbef96966de6560597c49925707fa56",
    "H3_null_unbal_het_s4": "db62c77e712707a2d98b09ead087f954cf9c9571356ef53df6c07ce28e836d94",
    "H3_null_unbal_het_s5": "77dc88e2a90d5e4e856c87632d3d8893b2f5b63d07fab993636f88412fa8283e",
    "H4_pure_mcar_60_s1": "800d46a779aba7c67a2d4a8d95cfd2328d60a4563490b46331018b045137a24a",
    "H4_pure_mcar_60_s2": "d1b3af136905872b608ba56e8417d8744d58b44a4719c759bbce6aaba95f8419",
    "H4_pure_mcar_60_s3": "96235fd78392b639f6475b0b8b6acc239b39f7bbfbd08119a427e007757feeb1",
    "H4_pure_mcar_60_s4": "97013b548e5a3119d047f99253e5e19c609b66f328a8e479111d47b3c101128e",
    "H4_pure_mcar_60_s5": "a3e2e14ce8d235f3c001dfa58c0448ae1c18033c888182a9368cb0f10ee721ac",
    "H5_extreme_70pct_missing_s1": "55a499205c9bebcf1969c458a7fc0d7484b0301af8bbb84202781f1b994bfe7a",
    "H5_extreme_70pct_missing_s2": "3c4d3db851cc462b221cd5c7cbb2f013f612755cbb6ec8e77acf8e83f4cda2e2",
    "H5_extreme_70pct_missing_s3": "7c33a1d638d05eee9a69c137def4e960e92d58e090bf8f36089fb277c2b096e3",
    "H5_extreme_70pct_missing_s4": "a712f11a9e0431d4872cb600364d8939abca1d1751a09a0ae6c0fd0ca3428b8b",
    "H5_extreme_70pct_missing_s5": "34e07d06dd409949b36ba660e853ce12ba8f96a0a7f4d3d31eda81884324b20f",
    "H6_global_null_load_batch_s1": "cf9e75eea9237b62604ceb6b381fe96427843d5684cdbed7e2dfe7e4152601f3",
    "H6_global_null_load_batch_s2": "4935dfa0785d25b8e366dbf382b07435e111cc55c6dbbf753310522524d34c69",
    "H6_global_null_load_batch_s3": "1135552d4614d138cdf572f3635e7df4ab021a8b6f17aaed9f18026969d203d9",
    "H6_global_null_load_batch_s4": "5ae171eb4846319c57e15f7f3de35c7d34935e60ee984b25f7f2a5349a601267",
    "H6_global_null_load_batch_s5": "08bc4af3b831d39f45a6fb489fb627df155add1ce41740ec9f7e67b87ad7cb08",
}


def _write_csv(path: pathlib.Path, header: list[str], rows) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def generate_frozen_matrices(root: pathlib.Path, verify_frozen_hashes: bool = True) -> list[dict]:
    frozen = root / "frozen"
    frozen.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    manifest_dicts = []
    hash_matches = 0
    for code, reg in enumerate(REGIMES):
        h = int(reg[1])
        for rep in range(1, 6):
            seed = 200000 + (code + 1) * 100 + rep
            rng = np.random.default_rng(seed)
            n0, n1 = {3: (6, 18), 5: (15, 15), 6: (16, 16)}.get(h, (12, 12))
            n = n0 + n1
            group = np.repeat([0, 1], [n0, n1])
            key = f"{reg}_s{rep}"
            dest = frozen / key
            dest.mkdir(parents=True, exist_ok=True)
            ids = [f"P{i:04d}" for i in range(1, 1001)]
            effect = np.zeros(1000)
            if "null" not in reg:
                effect[np.sort(rng.choice(1000, 100, replace=False))] = np.tile([0.75, -0.75], 50)
            mu = rng.normal(20, 1.5, (1000, 1))
            offset = rng.normal(0, 1 if h == 5 else 0.4, (3000, 1))

            def noise(m, sd):
                if h == 2:
                    return rng.standard_t(3, (m, n)) * (0.5 / np.sqrt(3))
                return rng.normal(0, sd, (m, n))

            bio = noise(1000, np.where(group, 0.75, 0.30) if h == 3 else 0.4)
            ion = noise(3000, 0.25)
            batch, load, shift = np.zeros(n, int), np.zeros(n), np.zeros(n)
            affected = np.zeros(1000, int)
            if h == 6:
                batch = np.tile(np.repeat(np.arange(1, 5), 4), 2)
                z = rng.normal(size=4)
                shift = (0.8 * (z - z.mean()) / z.std())[batch - 1]
                affected[rng.choice(1000, 250, replace=False)] = 1
                load = rng.permutation(np.repeat([-1.5, 1.5], 16))
            latent = mu + effect[:, None] * group + bio + affected[:, None] * shift + load
            Y = np.repeat(latent, 3, axis=0) + offset + ion
            spikes = np.zeros_like(Y)
            if h == 2:
                idx = rng.choice(Y.size, Y.size // 20, replace=False)
                spikes.flat[idx] = rng.choice([-4.0, 4.0], len(idx))
                Y += spikes
            cliff, rand_p = {1: (0.30, 0.05), 2: (0.25, 0.05), 3: (0, 0), 4: (0, 0.60), 5: (0.50, 0.40), 6: (0.30, 0.05 / 0.70)}[h]
            threshold = np.quantile(Y, cliff) if cliff else None
            lod = np.zeros_like(Y, dtype=bool)
            if cliff:
                lod = Y < threshold + (rng.normal(0, 0.05, Y.shape) if h == 1 else 0)
            mcar = (rng.random(Y.shape) < rand_p) & ~lod
            Y[lod | mcar] = np.nan
            y_path = dest / "Y.bin"
            Y.astype("<f8").tofile(y_path)
            sha = hashlib.sha256(y_path.read_bytes()).hexdigest()
            expected_sha = FROZEN_PRELAUNCH_SHA256[key]
            if sha == expected_sha:
                hash_matches += 1
            elif verify_frozen_hashes:
                raise RuntimeError(
                    f"Matrix SHA-256 mismatch on {key}: got {sha}, expected frozen pre-launch {expected_sha} "
                    f"(NumPy {np.__version__} RNG stream may differ from reference NumPy 2.x; pass --allow-rng-drift to proceed)"
                )
            _write_csv(dest / "truth.csv", ["protein_id", "log2FC", "affected"], zip(ids, effect, affected))
            _write_csv(dest / "samples.csv", ["sample", "group", "batch", "load", "shift"], zip(range(1, n + 1), group, batch, load, shift))
            _write_csv(dest / "ions.csv", ["protein_id"], zip(np.repeat(ids, 3)))
            row = [
                key, reg, rep, seed, n0, n1, int(np.count_nonzero(effect)),
                "" if threshold is None else repr(float(threshold)),
                int(lod.sum()), int(mcar.sum()), float(np.isnan(Y).mean()),
                int(np.count_nonzero(spikes)), int(np.count_nonzero(spikes[~np.isnan(Y)])), sha,
            ]
            manifest_rows.append(row)
            manifest_dicts.append({
                "key": key, "regime": reg, "replicate": rep, "seed": seed,
                "n0": n0, "n1": n1, "true_de": int(np.count_nonzero(effect)),
                "lod": int(lod.sum()), "mcar": int(mcar.sum()), "sha256": sha,
            })
    _write_csv(
        frozen / "manifest.csv",
        ["key", "regime", "replicate", "seed", "n0", "n1", "true_de", "threshold", "lod", "mcar", "missing", "spikes", "retained_spikes", "sha256"],
        manifest_rows,
    )
    print(f"Verified {hash_matches}/35 matrices bit-identical to frozen pre-launch Track B SHA-256 manifest.", flush=True)
    return manifest_dicts


def run_iceman_all(root: pathlib.Path, manifest: list[dict]) -> None:
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for job in manifest:
        key = job["key"]
        d = root / "frozen" / key
        with (d / "ions.csv").open() as f:
            protein_ids = np.array([r["protein_id"] for r in csv.DictReader(f)])
        with (d / "samples.csv").open() as f:
            group = np.array([float(r["group"]) for r in csv.DictReader(f)])
        assert hashlib.sha256((d / "Y.bin").read_bytes()).hexdigest() == job["sha256"]
        Y = np.fromfile(d / "Y.bin", "<f8").reshape(3000, len(group))
        t0 = time.perf_counter()
        res, _ = iceman.de(Y, protein_ids, grp=group)
        elapsed = time.perf_counter() - t0
        assert sys.modules["scipy"] is None
        ids = [str(x) for x in res["protein_id"]]
        lookup = {v: i for i, v in enumerate(ids)}
        dest = raw / key
        dest.mkdir(parents=True, exist_ok=True)
        cols = ("p_bh", "q_bh", "w_dcov", "p_dcov", "q_dcov_stage1", "null_budget_cap", "q_dcov")
        rows = []
        for pid in np.unique(protein_ids):
            vals = [float(res[k][lookup[pid]]) for k in cols] if pid in lookup else ["NA"] * len(cols)
            rows.append([pid, *vals, elapsed])
        _write_csv(dest / "iceman.csv", ["protein_id", *cols, "seconds"], rows)
        print(f"  [iceman] {key:35s} scored={len(ids):4d} time={elapsed:.2f}s", flush=True)


def summarize(root: pathlib.Path, manifest: list[dict], methods: list[str]) -> tuple[list[dict], list[dict]]:
    per_seed = []
    for job in manifest:
        key = job["key"]
        d = root / "frozen" / key
        with (d / "truth.csv").open() as f:
            truth_rows = list(csv.DictReader(f))
        truth = np.array([float(r["log2FC"]) != 0.0 for r in truth_rows])
        n_true = int(truth.sum())
        miss = float(job["lod"] + job["mcar"]) / float(3000 * (job["n0"] + job["n1"]))
        for m in methods:
            csv_path = root / "raw" / key / f"{m}.csv"
            if not csv_path.is_file():
                raise FileNotFoundError(f"Missing required result file: {csv_path}")
            with csv_path.open() as f:
                m_rows = list(csv.DictReader(f))
            if len(m_rows) != 1000:
                raise RuntimeError(f"Expected 1000 protein rows in {csv_path}, got {len(m_rows)}")
            secs = float(m_rows[0]["seconds"])
            cols = ("q_bh", "q_dcov") if m == "iceman" else ("adj.P.Val",)
            for col in cols:
                q = np.array([float("nan") if r[col] in ("NA", "", "nan", "NaN") else float(r[col]) for r in m_rows])
                hit = np.isfinite(q) & (q <= 0.05)
                tp = int(np.sum(hit & truth))
                fp = int(np.sum(hit & ~truth))
                fn = int(np.sum(~hit & truth))
                calls = int(np.sum(hit))
                per_seed.append({
                    "regime": job["regime"],
                    "rule": f"ICEMAN {col}" if m == "iceman" else m,
                    "replicate": job["replicate"],
                    "seed": job["seed"],
                    "true_DE": n_true,
                    "missing": miss,
                    "scored": int(np.sum(np.isfinite(q))),
                    "calls": calls,
                    "TP": tp,
                    "FP": fp,
                    "recall": (tp / (tp + fn)) if n_true else None,
                    "FDP": (fp / calls) if calls else 0.0,
                    "F1": (2.0 * tp / (2 * tp + fp + fn)) if n_true else None,
                    "seconds": secs,
                    "any_FP": int(fp > 0),
                })

    means = []
    seen = []
    for r in per_seed:
        k = (r["regime"], r["rule"])
        if k not in seen:
            seen.append(k)
    for reg, rule in seen:
        sub = [r for r in per_seed if r["regime"] == reg and r["rule"] == rule]
        if len(sub) != 5:
            raise RuntimeError(f"Expected 5 replicates for {(reg, rule)}, got {len(sub)}")

        def avg(field):
            vals = [x[field] for x in sub if x[field] is not None]
            return (sum(vals) / len(vals)) if vals else None

        means.append({
            "regime": reg, "rule": rule, "seeds": len(sub),
            "missing": avg("missing"), "scored": avg("scored"), "calls": avg("calls"),
            "TP": avg("TP"), "FP": avg("FP"), "recall": avg("recall"),
            "FDP": avg("FDP"), "F1": avg("F1"), "seconds": avg("seconds"),
            "total_FP": sum(x["FP"] for x in sub),
            "FWER": sum(x["any_FP"] for x in sub) / len(sub),
        })
    return per_seed, means


def _fmt(v):
    if v is None:
        return "NA"
    if isinstance(v, str):
        return v
    return repr(v)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Replay the 35-matrix ICEMAN hostile misspecified-DGP audit.")
    ap.add_argument("--out-dir", type=pathlib.Path, default=None, help="Directory to store frozen matrices and outputs (default: temp dir).")
    ap.add_argument("--with-r-competitors", action="store_true", help="Also run R competitors via hostile_dgp_competitors.R.")
    ap.add_argument(
        "--r-competitor-methods",
        nargs="+",
        default=["limpa", "msqrob2", "limma", "MinProb"],
        help="R competitor methods to run with --with-r-competitors (limpa, msqrob2, limma, MinProb, limma_robust_trend, msqrob2_robustSummary, msqrob2_precursor, 'all_fast', or 'all').",
    )
    ap.add_argument("--rscript", default=shutil.which("Rscript"), help="Path to Rscript binary.")
    ap.add_argument("--r-libs", default=os.environ.get("R_LIBS"), help="Optional R_LIBS path.")
    ap.add_argument("--skip-r-recount", action="store_true", help="Skip standalone Base-R recount verification.")
    ap.add_argument("--allow-rng-drift", action="store_true", help="Allow NumPy RNG stream differences from reference pre-launch SHA-256 hashes.")
    ap.add_argument("--out-json", type=pathlib.Path, default=None, help="Optional path to copy final JSON summary.")
    args = ap.parse_args(argv)

    if (not args.skip_r_recount) and not args.rscript:
        print("ERROR: Rscript not found for Base-R independent recount (pass --rscript or --skip-r-recount).", file=sys.stderr)
        return 2

    t0 = time.monotonic()
    ctx = tempfile.TemporaryDirectory(prefix="iceman_hostile_dgp_") if args.out_dir is None else None
    root = pathlib.Path(ctx.name) if ctx is not None else args.out_dir
    root.mkdir(parents=True, exist_ok=True)

    try:
        print("=== STEP 1: GENERATING 35 DETERMINISTIC HOSTILE DGP MATRICES ===", flush=True)
        manifest = generate_frozen_matrices(root, verify_frozen_hashes=not args.allow_rng_drift)
        print(f"Generated {len(manifest)} matrices across {len(REGIMES)} regimes.", flush=True)

        print("\n=== STEP 2: RUNNING ZERO-SCIPY ICEMAN v0.1.0 ON ALL 35 MATRICES ===", flush=True)
        run_iceman_all(root, manifest)

        methods = ["iceman"]
        if args.with_r_competitors:
            if not args.rscript:
                print("ERROR: --with-r-competitors requires Rscript.", file=sys.stderr)
                return 2
            req_methods = args.r_competitor_methods
            if req_methods == ["all"]:
                req_methods = ["limpa", "msqrob2", "limma", "MinProb", "limma_robust_trend", "msqrob2_robustSummary", "msqrob2_precursor"]
            elif req_methods == ["all_fast"]:
                req_methods = ["limpa", "msqrob2", "limma", "MinProb", "limma_robust_trend", "msqrob2_robustSummary"]
            print(f"\n=== STEP 3: RUNNING R COMPETITORS ({', '.join(req_methods)}) ===", flush=True)
            env = os.environ.copy()
            if args.r_libs:
                env["R_LIBS"] = args.r_libs
            for rep in range(1, 6):
                subprocess.run(
                    [args.rscript, "--vanilla", str(THIS_DIR / "hostile_dgp_competitors.R"), str(root), str(rep), *req_methods],
                    env=env, check=True,
                )
            methods.extend(req_methods)

        per_seed, means = summarize(root, manifest, methods)
        per_seed_cols = ["regime", "rule", "replicate", "seed", "true_DE", "missing", "scored", "calls", "TP", "FP", "recall", "FDP", "F1", "seconds", "any_FP"]
        means_cols = ["regime", "rule", "seeds", "missing", "scored", "calls", "TP", "FP", "recall", "FDP", "F1", "seconds", "total_FP", "FWER"]
        _write_csv(root / "per_seed.csv", per_seed_cols, ([_fmt(r[c]) for c in per_seed_cols] for r in per_seed))
        _write_csv(root / "means.csv", means_cols, ([_fmt(r[c]) for c in means_cols] for r in means))

        versions = {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "iceman": iceman.__version__,
            "scipy_blocked": sys.modules.get("scipy") is None,
        }
        payload = {"alpha": 0.05, "versions": versions, "per_seed": per_seed, "means": means}
        (root / "hostile_dgp_results.json").write_text(json.dumps(payload, indent=2))
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(payload, indent=2))

        print("\n=== HOSTILE DGP SUMMARY (mean across 5 seeds) ===")
        print(f"{'Regime':31s} {'Rule':15s} {'Recall':>7s} {'FDP':>7s} {'F1':>7s} {'totFP':>6s} {'FWER':>6s} {'Sec':>6s}")
        for m in means:
            rec = f"{100*m['recall']:6.1f}%" if m["recall"] is not None else "     --"
            f1 = f"{m['F1']:7.4f}" if m["F1"] is not None else "     --"
            print(f"{m['regime']:31s} {m['rule']:15s} {rec} {100*m['FDP']:6.2f}% {f1} {m['total_FP']:6d} {m['FWER']:6.2f} {m['seconds']:6.2f}")

        if not args.skip_r_recount:
            print("\n=== STEP 4: INDEPENDENT BASE-R RECOUNT & PYTHON-PARITY VERIFICATION ===", flush=True)
            env_r = {k: v for k, v in os.environ.items() if k not in ("R_LIBS", "R_LIBS_USER", "R_LIBS_SITE")}
            env_r["R_LIBS"] = ""
            env_r["R_LIBS_USER"] = ""
            env_r["R_LIBS_SITE"] = ""
            env_r["R_DEFAULT_PACKAGES"] = "utils,stats"
            subprocess.run(
                [args.rscript, "--vanilla", str(THIS_DIR / "recount_hostile_dgp.R"), str(root), ",".join(methods)],
                env=env_r, check=True,
            )

        # Verify against frozen pre-launch reference per-seed decisions when RNG hashes match
        ref_csv = THIS_DIR / "hostile_dgp_reference_per_seed.csv"
        ref_checked = 0
        if not args.allow_rng_drift:
            if not ref_csv.is_file():
                raise FileNotFoundError(
                    f"Missing frozen Track B reference file: {ref_csv} (pass --allow-rng-drift to skip reference verification)"
                )
            with ref_csv.open() as f:
                ref_map = {(r["regime"], r["rule"], int(r["seed"])): r for r in csv.DictReader(f)}
            for r in per_seed:
                if not r["rule"].startswith("ICEMAN"):
                    continue
                ref = ref_map[(r["regime"], r["rule"], int(r["seed"]))]
                for ic in ("true_DE", "scored", "calls", "TP", "FP", "any_FP"):
                    if int(r[ic]) != int(ref[ic]):
                        raise RuntimeError(
                            f"Frozen reference mismatch on {r['regime']} {r['rule']} seed={r['seed']} col={ic}: "
                            f"got {r[ic]} vs ref {ref[ic]}"
                        )
                for fc in ("missing", "recall", "FDP", "F1"):
                    rv = None if ref[fc] in ("", "NA") else float(ref[fc])
                    if (r[fc] is None) != (rv is None):
                        raise RuntimeError(f"Frozen reference NA mismatch on {r['regime']} {r['rule']} seed={r['seed']} col={fc}")
                    if rv is not None and abs(float(r[fc]) - rv) >= 1e-11:
                        raise RuntimeError(
                            f"Frozen reference float mismatch on {r['regime']} {r['rule']} seed={r['seed']} col={fc}: "
                            f"got {r[fc]} vs ref {rv}"
                        )
                ref_checked += 1
            if ref_checked != 70:
                raise RuntimeError(f"Expected 70 ICEMAN per-seed reference checks, verified {ref_checked}")
            print(f"Verified {ref_checked}/70 ICEMAN per-seed decision rows bit-exact against frozen Track B reference.", flush=True)

        # Verify both null safety AND non-degenerate alternative scoring/sensitivity
        ice_rows = [r for r in per_seed if r["rule"].startswith("ICEMAN")]
        min_scored = min(r["scored"] for r in ice_rows)
        null_fps = sum(m["total_FP"] for m in means if m["rule"].startswith("ICEMAN") and "null" in m["regime"])
        by_key = {(m["regime"], m["rule"]): m for m in means}
        h1_rec = by_key[("H1_hard_cliff", "ICEMAN q_dcov")]["recall"]
        h4_rec = by_key[("H4_pure_mcar_60", "ICEMAN q_dcov")]["recall"]
        h5_rec = by_key[("H5_extreme_70pct_missing", "ICEMAN q_dcov")]["recall"]
        gates_ok = (null_fps == 0) and (min_scored >= 800) and (h1_rec >= 0.50) and (h4_rec >= 0.50) and (h5_rec >= 0.40)

        elapsed = time.monotonic() - t0
        print(
            f"\nCompleted 35-matrix hostile DGP replay in {elapsed:.1f}s | "
            f"null_FPs={null_fps} | min_scored={min_scored} | H1={100*h1_rec:.1f}% H4={100*h4_rec:.1f}% H5={100*h5_rec:.1f}% | "
            f"OVERALL={'PASS' if gates_ok else 'FAIL'}"
        )
        return 0 if gates_ok else 1
    finally:
        if ctx is not None:
            ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
