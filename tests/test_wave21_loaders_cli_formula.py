"""Wave 21 regression tests for loaders, CLI, formula engine, and Bioconductor wrappers."""
from __future__ import annotations

import itertools
import os
import sqlite3
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

import iceman
from iceman import (
    cli,
    de,
    load_alphadia,
    load_diann,
    load_fragpipe,
    load_maxquant,
    load_proteome_discoverer,
    load_spectronaut,
    parse_formula_design,
)
import iceman.formula as formula_mod


requires_r = pytest.mark.skipif(
    "ICEMAN_RSCRIPT" not in os.environ,
    reason="requires installed R package via ICEMAN_RSCRIPT",
)


def _run_r(tmp_path, code: str, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        [os.environ["ICEMAN_RSCRIPT"], "--vanilla", "-e", "library(iceman)\n" + code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Rscript failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _write_synthetic_fragpipe(path, samples=("S1", "S2", "S3", "S4", "S5", "S6")):
    rng = np.random.default_rng(2101)
    grp = np.array([0, 0, 0, 1, 1, 1], dtype=np.float64)
    header = ["Peptide Sequence", "Protein", "Protein ID"] + [f"{s} Intensity" for s in samples]
    lines = ["\t".join(header)]
    for g in range(40):
        eff = 2.0 if g < 10 else 0.0
        base = 20.0 + rng.normal(0.0, 1.0)
        for k in range(3):
            vals = 2.0 ** (base + eff * grp + rng.normal(0.0, 0.25, size=len(samples)))
            lines.append(
                "\t".join([f"PEP{g}_{k}", f"sp|P{g:04d}|PROT", f"P{g:04d}"] + [f"{v:.6f}" for v in vals])
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI-01, CLI-02, CLI-03, CLI-04
# ---------------------------------------------------------------------------


def test_cli_01_forwards_tmt_metadata(tmp_path):
    rng = np.random.default_rng(2102)
    chans = ["Abundance 126", "Abundance 127N", "Abundance 127C", "Abundance 128N",
             "Abundance 128C", "Abundance 129N", "Abundance 129C", "Abundance 130N"]
    grp = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.float64)
    header = [
        "Master Protein Accessions", "Sequence",
        "Isolation Interference in Percent", "RT in min",
        "Percolator PEP", "Percolator SVMScore",
    ] + chans
    lines = ["\t".join(header)]
    for g in range(50):
        eff = 2.2 if g < 12 else 0.0
        base = 17.0 + rng.normal(0.0, 1.0)
        for k in range(4):
            iota = float(rng.uniform(5.0, 48.0))
            rt = float(rng.uniform(10.0, 90.0))
            # Simulate realistic ratio compression from co-isolated background
            true_lin = 2.0 ** (base + eff * grp + rng.normal(0.0, 0.2, size=8))
            bg_lin = 2.0 ** 18.0
            obs_lin = (1.0 - iota / 100.0) * true_lin + (iota / 100.0) * bg_lin
            lines.append("\t".join(
                [f"P{g:04d}", f"SEQ{g}_{k}", f"{iota:.3f}", f"{rt:.2f}", "0.001", "1.5"]
                + [f"{v:.4f}" for v in obs_lin]
            ))
    pd_path = tmp_path / "pd_tmt.tsv"
    pd_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    meta_path = tmp_path / "meta.csv"
    pd.DataFrame({"sample": chans, "group": ["A"] * 4 + ["B"] * 4}).to_csv(meta_path, index=False)
    out_path = tmp_path / "out.csv"

    rc = cli.main([
        "de", "--engine", "pd", "--input", str(pd_path),
        "--metadata", str(meta_path), "--formula", "~ group",
        "--contrast", "group[B] - group[A]", "--output", str(out_path),
    ])
    assert rc == 0
    cli_df = pd.read_csv(out_path)

    Y, pids, snames, iq, ic, cs, meta = load_proteome_discoverer(str(pd_path))
    assert ic is not None and np.allclose(ic, 1.5)
    assert "isolation_interference" in meta and "rt" in meta and "plex_codes" in meta
    mdf = pd.DataFrame({"sample": snames, "group": ["A"] * 4 + ["B"] * 4})
    X, c, _, _ = parse_formula_design("~ group", mdf, contrast="group[B] - group[A]")
    ref_tmt, _ = de(
        Y, pids, design_matrix=X, contrast=c, ion_qc=iq, ion_cscore=ic, cell_spec_features=cs,
        isolation_interference=meta["isolation_interference"], rt=meta["rt"], plex_codes=meta["plex_codes"],
    )
    ref_plain, _ = de(Y, pids, design_matrix=X, contrast=c, ion_qc=iq, ion_cscore=ic, cell_spec_features=cs)

    m_tmt = cli_df.merge(ref_tmt, on="protein_id", suffixes=("_cli", "_tmt"))
    m_plain = cli_df.merge(ref_plain, on="protein_id", suffixes=("_cli", "_plain"))
    assert np.nanmax(np.abs(m_tmt["delta_cli"] - m_tmt["delta_tmt"])) < 1e-12
    assert np.nanmax(np.abs(m_plain["delta_cli"] - m_plain["delta_plain"])) > 0.05


def test_cli_02_sample_col_autodetect_explicit_and_fail_closed(tmp_path):
    fp_path = tmp_path / "fragpipe.tsv"
    samples = ["S1", "S2", "S3", "S4", "S5", "S6"]
    _write_synthetic_fragpipe(fp_path, samples=samples)
    ref_meta = pd.DataFrame({"sample": samples, "group": ["A", "A", "A", "B", "B", "B"]})
    ref_meta_path = tmp_path / "ref_meta.csv"
    ref_meta.to_csv(ref_meta_path, index=False)
    ref_out = tmp_path / "ref_out.csv"
    assert cli.main([
        "de", "--engine", "fragpipe", "--input", str(fp_path),
        "--metadata", str(ref_meta_path), "--formula", "~ group",
        "--contrast", "group[B] - group[A]", "--output", str(ref_out),
    ]) == 0
    ref_df = pd.read_csv(ref_out)

    # Reversed rows with capitalized "Sample", "Run", "sample_id", "Channel" must align identically (no sign flip)
    reord = ref_meta.iloc[::-1].reset_index(drop=True)
    for col_name in ("Sample", "Run", "sample_id", "Channel"):
        mp = tmp_path / f"meta_{col_name}.csv"
        op = tmp_path / f"out_{col_name}.csv"
        reord.rename(columns={"sample": col_name}).to_csv(mp, index=False)
        assert cli.main([
            "de", "--engine", "fragpipe", "--input", str(fp_path),
            "--metadata", str(mp), "--formula", "~ group",
            "--contrast", "group[B] - group[A]", "--output", str(op),
        ]) == 0
        got = pd.read_csv(op).merge(ref_df, on="protein_id", suffixes=("_got", "_ref"))
        assert np.nanmax(np.abs(got["delta_got"] - got["delta_ref"])) < 1e-12

    # Custom column name works with --sample-col, fails closed without --sample-col
    mp_custom = tmp_path / "meta_custom.csv"
    op_custom = tmp_path / "out_custom.csv"
    reord.rename(columns={"sample": "bio_run"}).to_csv(mp_custom, index=False)
    with pytest.raises(ValueError, match="No sample ID column found"):
        cli.main([
            "de", "--engine", "fragpipe", "--input", str(fp_path),
            "--metadata", str(mp_custom), "--formula", "~ group",
            "--contrast", "group[B] - group[A]", "--output", str(op_custom),
        ])
    assert cli.main([
        "de", "--engine", "fragpipe", "--input", str(fp_path),
        "--metadata", str(mp_custom), "--sample-col", "bio_run",
        "--formula", "~ group", "--contrast", "group[B] - group[A]", "--output", str(op_custom),
    ]) == 0
    got_c = pd.read_csv(op_custom).merge(ref_df, on="protein_id", suffixes=("_got", "_ref"))
    assert np.nanmax(np.abs(got_c["delta_got"] - got_c["delta_ref"])) < 1e-12

    # Missing sample in metadata must fail closed
    mp_miss = tmp_path / "meta_miss.csv"
    ref_meta.iloc[:5].to_csv(mp_miss, index=False)
    with pytest.raises(ValueError, match="missing 1 loaded sample"):
        cli.main([
            "de", "--engine", "fragpipe", "--input", str(fp_path),
            "--metadata", str(mp_miss), "--formula", "~ group",
            "--contrast", "group[B] - group[A]", "--output", str(tmp_path / "out_miss.csv"),
        ])

    # Duplicate sample in metadata must fail closed
    mp_dup = tmp_path / "meta_dup.csv"
    pd.concat([ref_meta, ref_meta.iloc[[0]]], ignore_index=True).to_csv(mp_dup, index=False)
    with pytest.raises(ValueError, match="duplicate sample IDs"):
        cli.main([
            "de", "--engine", "fragpipe", "--input", str(fp_path),
            "--metadata", str(mp_dup), "--formula", "~ group",
            "--contrast", "group[B] - group[A]", "--output", str(tmp_path / "out_dup.csv"),
        ])

    # Extra unused sample row in metadata is cleanly ignored
    mp_extra = tmp_path / "meta_extra.csv"
    op_extra = tmp_path / "out_extra.csv"
    pd.concat([reord, pd.DataFrame({"sample": ["EXTRA_RUN"], "group": ["A"]})], ignore_index=True).to_csv(
        mp_extra, index=False
    )
    assert cli.main([
        "de", "--engine", "fragpipe", "--input", str(fp_path),
        "--metadata", str(mp_extra), "--formula", "~ group",
        "--contrast", "group[B] - group[A]", "--output", str(op_extra),
    ]) == 0
    got_e = pd.read_csv(op_extra).merge(ref_df, on="protein_id", suffixes=("_got", "_ref"))
    assert np.nanmax(np.abs(got_e["delta_got"] - got_e["delta_ref"])) < 1e-12


def test_cli_03_leading_zero_numeric_sample_names_and_cli_04_uppercase_tsv(tmp_path):
    rng = np.random.default_rng(2103)
    mq_path = tmp_path / "mq_num.tsv"
    lines = ["Sequence\tProteins\tIntensity 01\tIntensity 02\tIntensity 03\tIntensity 04\tIntensity 05\tIntensity 06"]
    grp = np.array([0, 0, 0, 1, 1, 1], dtype=np.float64)
    for g in range(35):
        eff = 1.8 if g < 8 else 0.0
        for k in range(3):
            vals = 2.0 ** (19.0 + eff * grp + rng.normal(0.0, 0.2, size=6))
            lines.append(f"SEQ{g}_{k}\tP{g:04d}\t" + "\t".join(f"{v:.4f}" for v in vals))
    mq_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Leading-zero sample IDs in CSV + uppercase .TSV metadata and output
    meta_csv = tmp_path / "meta_num.csv"
    meta_csv.write_text("Sample,group\n06,B\n05,B\n04,B\n03,A\n02,A\n01,A\n", encoding="utf-8")
    out_tsv = tmp_path / "OUT_NUM.TSV"
    assert cli.main([
        "de", "--engine", "maxquant", "--input", str(mq_path),
        "--metadata", str(meta_csv), "--formula", "~ group",
        "--contrast", "group[B] - group[A]", "--output", str(out_tsv),
    ]) == 0
    header_line = out_tsv.read_text(encoding="utf-8").splitlines()[0]
    assert "\t" in header_line
    df_csv = pd.read_csv(out_tsv, sep="\t")

    meta_tsv = tmp_path / "META_UPPER.TSV"
    meta_tsv.write_text("sample\tgroup\n01\tA\n02\tA\n03\tA\n04\tB\n05\tB\n06\tB\n", encoding="utf-8")
    out_csv = tmp_path / "out_num.csv"
    assert cli.main([
        "de", "--engine", "maxquant", "--input", str(mq_path),
        "--metadata", str(meta_tsv), "--formula", "~ group",
        "--contrast", "group[B] - group[A]", "--output", str(out_csv),
    ]) == 0
    df_tsv = pd.read_csv(out_csv)
    merged = df_csv.merge(df_tsv, on="protein_id", suffixes=("_a", "_b"))
    assert np.nanmax(np.abs(merged["delta_a"] - merged["delta_b"])) < 1e-12
    assert float(merged.loc[merged["protein_id"] == "P0000", "delta_a"].iloc[0]) > 1.0


# ---------------------------------------------------------------------------
# SPEC-01, SPEC-02, SPEC-03, LOAD-01, LOAD-02, PD-MSF-01, DIANN-01, MQ-01,
# ALPHA-01, PD-01, CONTAM-01, IOTA-01
# ---------------------------------------------------------------------------


def test_spec_01_fragment_charge_keys(tmp_path):
    # Same (PG, EG.ModifiedSequence, F.FrgIon) across distinct FG.Charge and F.Charge must NOT collide
    for sep_char, name in ((".", "dot.tsv"), ("_", "under.tsv")):
        c_r = f"R{sep_char}Condition"
        c_p = f"PG{sep_char}ProteinGroups"
        c_eg = f"EG{sep_char}ModifiedSequence"
        c_fgc = f"FG{sep_char}Charge"
        c_fi = f"F{sep_char}FrgIon"
        c_fc = f"F{sep_char}Charge"
        c_q = f"F{sep_char}PeakArea"
        p = tmp_path / name
        p.write_text(
            "\t".join([c_r, c_p, c_eg, c_fgc, c_fi, c_fc, c_q]) + "\n"
            + "\n".join([
                "C01\tP1\t_PEPTIDE_\t2\ty4\t1\t1024",
                "C01\tP1\t_PEPTIDE_\t2\ty4\t2\t2048",
                "C01\tP1\t_PEPTIDE_\t3\ty4\t1\t4096",
                "C02\tP1\t_PEPTIDE_\t2\ty4\t1\t512",
                "C02\tP1\t_PEPTIDE_\t2\ty4\t2\t1024",
                "C02\tP1\t_PEPTIDE_\t3\ty4\t1\t2048",
            ]) + "\n",
            encoding="utf-8",
        )
        with warnings.catch_warnings(record=True) as wrec:
            warnings.simplefilter("always")
            Y, pids, snames, _, _, _, meta = load_spectronaut(str(p))
        assert len(wrec) == 0
        assert Y.shape == (3, 2)
        assert meta["n_duplicate_rows_collapsed"] == 0
        assert meta["n_nonidentical_dup_groups"] == 0
        assert c_fgc in meta["row_keys"] and c_fc in meta["row_keys"]
        np.testing.assert_allclose(sorted(Y[:, 0].tolist()), [10.0, 11.0, 12.0])


def test_spec_02_and_spec_03_and_load_01_spectronaut(tmp_path):
    # SPEC-03: identical intensities with different QC values must aggregate min/max across all rows
    p_id = tmp_path / "spec_id.tsv"
    p_id.write_text(
        "\t".join([
            "R.FileName", "PG.ProteinGroups", "FG.Id", "FG.Quantity",
            "EG.Qvalue", "PG.Qvalue", "FG.SignalToNoise", "FG.PrecursorSignalToNoise",
            "FG.ShapeQualityScore", "FG.ShapeQualityScore (MS1)", "FG.ShapeQualityScore (MS2)",
            "EG.ApexRT", "FG.MS1Quantity", "FG.MS2Quantity",
        ]) + "\n"
        + "\t".join(["r1", "P1", "F1", "1024", "0.008", "0.005", "10", "5", "0.40", "0.60", "0.55", "12.0", "100", "200"]) + "\n"
        + "\t".join(["r1", "P1", "F1", "1024", "0.001", "0.002", "20", "9", "0.95", "0.88", "0.91", "12.5", "150", "250"]) + "\n"
        + "\t".join(["r2", "P1", "F1", "2048", "0.002", "0.003", "15", "7", "0.80", "0.75", "0.82", "13.0", "180", "260"]) + "\n",
        encoding="utf-8",
    )
    Y, pids, snames, iq, ic, cs, meta = load_spectronaut(str(p_id))
    assert Y.shape == (1, 2)
    assert len(cs) == 10
    assert "FG.ShapeQualityScore (MS1)" in cs and "FG.ShapeQualityScore (MS2)" in cs
    np.testing.assert_allclose(iq, [0.001], atol=1e-15)
    np.testing.assert_allclose(ic, [0.95], atol=1e-15)
    np.testing.assert_allclose(cs["EG.Qvalue"], [[0.001, 0.002]], atol=1e-15)
    np.testing.assert_allclose(cs["FG.ShapeQualityScore (MS1)"], [[0.88, 0.75]], atol=1e-15)
    np.testing.assert_allclose(cs["FG.ShapeQualityScore (MS2)"], [[0.91, 0.82]], atol=1e-15)

    # LOAD-01: dropped <Error> row with "Filtered" string must NOT cause lexicographic min on EG.Qvalue
    p_str = tmp_path / "spec_str.tsv"
    p_str.write_text(
        "R.FileName\tPG.ProteinGroups\tFG.Id\tFG.Quantity\tEG.Qvalue\tFG.ShapeQualityScore\n"
        "<Error>Bad\tP_ERR\tE1\t999\tFiltered\tN/A_text\n"
        "r1\tP1\tF1\t1024\t0.002\t0.70\n"
        "r1\tP1\tF1\t4096\t9e-05\t0.95\n"
        "r2\tP1\tF1\t2048\t0.005\t0.85\n",
        encoding="utf-8",
    )
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        _, _, _, iq2, ic2, _, _ = load_spectronaut(str(p_str))
    np.testing.assert_allclose(iq2, [9e-05], atol=1e-15)
    np.testing.assert_allclose(ic2, [0.95], atol=1e-15)


def test_load_01_diann_numeric_coercion_and_diann_01_filename_and_wide_decoy(tmp_path):
    # LOAD-01: dropped Decoy=1 row with "Filtered" string in PEP/CScore must NOT break numeric min/max
    p_dup = tmp_path / "diann_dup.tsv"
    p_dup.write_text(
        "Run\tProtein.Group\tPrecursor.Id\tPrecursor.Quantity\tQ.Value\tGlobal.PG.Q.Value\tPEP\tCScore\tDecoy\n"
        "r1\tP0\tDEC1\t5000\t0.001\t0.001\tFiltered\tBadText\t1\n"
        "r1\tP1\tPEP1\t1024\t0.001\t0.001\t0.002\t0.85\t0\n"
        "r1\tP1\tPEP1\t1024\t0.001\t0.001\t9e-05\t0.92\t0\n"
        "r2\tP1\tPEP1\t2048\t0.001\t0.001\t0.005\t0.90\t0\n"
        "r1\tREV__P9\tREV1\t4096\t0.001\t0.001\t0.001\t0.99\t0\n"
        "r1\tREV1\tLEGIT1\t4096\t0.001\t0.001\t0.001\t0.99\t0\n",
        encoding="utf-8",
    )
    Y, pids, snames, iq, ic, _, _ = load_diann(str(p_dup))
    assert pids.tolist() == ["P1", "REV1"]
    np.testing.assert_allclose(iq[0], 9e-05, atol=1e-15)
    np.testing.assert_allclose(ic[0], 0.92, atol=1e-15)

    # DIANN-01a: File.Name-keyed long report
    p_fn = tmp_path / "diann_fname.tsv"
    p_fn.write_text(
        "File.Name\tProtein.Group\tPrecursor.Id\tPrecursor.Quantity\tQ.Value\tGlobal.PG.Q.Value\n"
        "run_A\tP1\tPEP1_2\t1024\t0.001\t0.001\n"
        "run_B\tP1\tPEP1_2\t2048\t0.001\t0.001\n",
        encoding="utf-8",
    )
    Yf, pidsf, snamesf, *_, metaf = load_diann(str(p_fn))
    assert Yf.shape == (1, 2)
    assert pidsf.tolist() == ["P1"]
    assert snamesf == ["run_A", "run_B"]
    assert metaf["format"] == "long_report"

    # DIANN-01b: wide matrix containing Decoy column must not emit Decoy as a sample column
    p_wide = tmp_path / "diann_wide.tsv"
    p_wide.write_text(
        "Protein.Group\tPrecursor.Id\tDecoy\tQ.Value\tC:\\data\\01_ctrl.raw\tC:\\data\\Sample A-1.raw\n"
        "00042\tPEP1_2\t0\t0.001\t1024\t2048\n"
        "P2\tPEP2_2\t1\t0.001\t4096\t8192\n",
        encoding="utf-8",
    )
    Yw, pidsw, snamesw, *_ = load_diann(str(p_wide))
    assert Yw.shape == (1, 2)
    assert pidsw.tolist() == ["00042"]
    assert snamesw == ["01_ctrl.raw", "Sample A-1.raw"]


def test_load_02_pd_exclusive_abundance_family_and_pd_01_and_iota_01(tmp_path):
    p_multi = tmp_path / "pd_multi.tsv"
    p_multi.write_text(
        "\t".join([
            "Master Protein Accessions", "Sequence", "Percolator PEP", "Percolator SVMScore",
            "Isolation Interference",
            "Abundance: F1: A", "Abundance: F2: B",
            "Abundances (Normalized): F1: A", "Abundances (Normalized): F2: B",
            "Abundances (Scaled): F1: A", "Abundances (Scaled): F2: B",
            "Abundances (Grouped): A", "Abundances (Grouped): B",
        ]) + "\n"
        + "\t".join(["P1", "S1", "0.001", "2.4", "12,5%", "1024", "2048", "1100", "1900", "100", "200", "1024", "2048"]) + "\n"
        + "\t".join(["P2", "S2", "0.002", "1.8", "0.20", "4096", "8192", "4100", "8100", "100", "200", "4096", "8192"]) + "\n"
        + "\t".join(["REV__P3", "S3", "0.001", "2.0", "5%", "1024", "2048", "1100", "1900", "100", "200", "1024", "2048"]) + "\n",
        encoding="utf-8",
    )
    Y, pids, snames, iq, ic, _, meta = load_proteome_discoverer(str(p_multi))
    assert Y.shape == (2, 2)
    assert snames == ["Abundance: F1: A", "Abundance: F2: B"]
    assert pids.tolist() == ["P1", "P2"]
    np.testing.assert_allclose(ic, [2.4, 1.8])
    np.testing.assert_allclose(meta["isolation_interference"], [0.125, 0.20], atol=1e-12)

    # Without raw Abundance:, pick Normalized ONLY (not Scaled or Grouped)
    p_norm = tmp_path / "pd_norm.tsv"
    p_norm.write_text(
        "Master Protein Accessions\tAbundances (Normalized): F1\tAbundances (Normalized): F2\tAbundances (Grouped): A\tAbundances (Grouped): B\n"
        "P1\t1024\t2048\t500\t600\n",
        encoding="utf-8",
    )
    Yn, _, snamesn, *_ = load_proteome_discoverer(str(p_norm))
    assert Yn.shape == (1, 2)
    assert snamesn == ["Abundances (Normalized): F1", "Abundances (Normalized): F2"]


def test_pd_msf_01_classic_and_targetpsms_qc_and_cli_multi_msf(tmp_path):
    # Classic PD 1.x/2.x schema
    classic_paths = []
    for r in range(2):
        p = tmp_path / f"classic_{r}.msf"
        con = sqlite3.connect(p)
        con.execute("CREATE TABLE Peptides (PeptideID INT, Sequence TEXT, SpectrumID INT)")
        con.execute("CREATE TABLE Proteins (ProteinID INT, Description TEXT)")
        con.execute("CREATE TABLE PeptidesProteins (PeptideID INT, ProteinID INT)")
        con.execute("CREATE TABLE SpectrumHeaders (SpectrumID INT, TotalIntensity REAL)")
        con.execute("INSERT INTO Proteins VALUES (1, 'P12345')")
        con.execute("INSERT INTO Proteins VALUES (2, 'REV__DECOY')")
        con.execute("INSERT INTO Peptides VALUES (1, 'ACDEFGHIK', 10)")
        con.execute("INSERT INTO Peptides VALUES (2, 'ZZZZZZK', 11)")
        con.execute("INSERT INTO PeptidesProteins VALUES (1, 1)")
        con.execute("INSERT INTO PeptidesProteins VALUES (2, 2)")
        con.execute("INSERT INTO SpectrumHeaders VALUES (10, ?)", (1024.0 * (r + 1),))
        con.execute("INSERT INTO SpectrumHeaders VALUES (11, 2048.0)")
        con.commit()
        con.close()
        classic_paths.append(str(p))

    Yc, pidsc, snamesc, iqc, icc, _, _ = load_proteome_discoverer(classic_paths)
    assert Yc.shape == (1, 2)
    assert pidsc.tolist() == ["P12345"]
    np.testing.assert_allclose(Yc, [[10.0, 11.0]])
    assert iqc is None and icc is None

    # TargetPsms with PercolatorPEP & PercolatorSVMScore retained + CLI multi-file --input
    rng = np.random.default_rng(2104)
    msf_paths = []
    for r in range(6):
        p = tmp_path / f"run{r+1}.msf"
        con = sqlite3.connect(p)
        con.execute("""
            CREATE TABLE TargetPsms (
                WorkflowID INT, PeptideID INT, ModifiedSequence TEXT, Sequence TEXT,
                Charge INT, ParentProteinAccessions TEXT, PrecursorAbundance REAL,
                PercolatorPEP REAL, PercolatorSVMScore REAL, PercolatorqValue REAL
            )
        """)
        rows = []
        pid = 1
        grp = 0 if r < 3 else 1
        for g in range(30):
            eff = 2.0 if (g < 6 and grp == 1) else 0.0
            for k in range(3):
                val = 2.0 ** (19.0 + eff + rng.normal(0.0, 0.2))
                rows.append((1, pid, f"PEP{g}_{k}", f"PEP{g}_{k}", 2, f"P{g:04d}", val, 0.001 * (k + 1), 1.5 + 0.2 * k, 0.002))
                pid += 1
        con.executemany("INSERT INTO TargetPsms VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
        con.commit()
        con.close()
        msf_paths.append(str(p))

    Yt, pidst, snamest, iqt, ict, _, _ = load_proteome_discoverer(msf_paths)
    assert Yt.shape == (90, 6)
    assert iqt is not None and np.all(np.isfinite(iqt))
    assert ict is not None and np.all(np.isfinite(ict))
    np.testing.assert_allclose(np.min(iqt), 0.001)
    np.testing.assert_allclose(np.max(ict), 1.9)

    meta_p = tmp_path / "msf_meta.csv"
    pd.DataFrame({"sample": snamest, "group": ["A"] * 3 + ["B"] * 3}).to_csv(meta_p, index=False)
    out_p = tmp_path / "msf_out.csv"
    assert cli.main([
        "de", "--engine", "pd", "--input", *msf_paths,
        "--metadata", str(meta_p), "--formula", "~ group",
        "--contrast", "group[B] - group[A]", "--output", str(out_p),
    ]) == 0
    assert len(pd.read_csv(out_p)) == 30


def test_mq_01_evidence_and_proteingroups_and_contam_01(tmp_path):
    ev = tmp_path / "evidence.txt"
    ev.write_text(
        "Modified sequence\tCharge\tProteins\tExperiment\tIntensity\tPEP\tScore\tReverse\tPotential contaminant\n"
        "_PEPA_\t2\tP1\trun1\t1024\t0.002\t90\t\t\n"
        "_PEPA_\t2\tP1\trun1\t2048\t0.001\t110\t\t\n"
        "_PEPA_\t2\tP1\trun2\t4096\t0.003\t100\t\t\n"
        "_PEPA_\t3\tP1\trun1\t512\t0.004\t80\t\t\n"
        "_CON_\t2\tCON__KRT1\trun1\t8192\t0.001\t100\t\t\n"
        "_REV_\t2\tREV__P9\trun1\t8192\t0.001\t100\t\t\n"
        "_FLAG_\t2\tP2\trun1\t8192\t0.001\t100\t+\t\n",
        encoding="utf-8",
    )
    Ye, pidse, snamese, iqe, ice, _, metae = load_maxquant(str(ev))
    assert metae["format"] == "long_evidence"
    assert Ye.shape == (2, 2)
    assert pidse.tolist() == ["P1", "P1"]
    assert snamese == ["run1", "run2"]
    np.testing.assert_allclose(Ye[0], [11.0, 12.0])
    np.testing.assert_allclose(iqe, [0.001, 0.004])
    np.testing.assert_allclose(ice, [110.0, 80.0])

    pg = tmp_path / "proteinGroups.txt"
    pg.write_text(
        "Protein IDs\tLFQ intensity A1\tLFQ intensity B1\tScore\tReverse\tPotential contaminant\n"
        "P1\t1024\t2048\t120\t\t\n"
        "CON__KRT2\t4096\t4096\t50\t\t\n"
        "REV__P8\t4096\t4096\t50\t\t\n",
        encoding="utf-8",
    )
    Yp, pidsp, snamesp, _, icp, _, _ = load_maxquant(str(pg))
    assert Yp.shape == (1, 2)
    assert pidsp.tolist() == ["P1"]
    assert snamesp == ["A1", "B1"]
    np.testing.assert_allclose(Yp, [[10.0, 11.0]])
    np.testing.assert_allclose(icp, [120.0])


def test_alpha_01_secondary_matrix_and_clear_validation(tmp_path):
    pri = tmp_path / "input_file.tsv"
    pri.write_text(
        "mod_seq_charge_hash\tpg\trun\tintensity\tqval\tdecoy\tscore\n"
        "101\tP1\trunA\t1000\t0.001\t0\t50\n"
        "101\tP1\trunB\t2000\t0.001\t0\t60\n"
        "102\tCON__KRT\trunA\t5000\t0.001\t0\t70\n"
        "103\tREV__P9\trunA\t5000\t0.001\t0\t70\n",
        encoding="utf-8",
    )
    sec = tmp_path / "input_file_secondary.tsv"
    sec.write_text(
        "mod_seq_charge_hash\trunA\trunB\n"
        "101\t1024\t4096\n"
        "102\t2048\t2048\n"
        "103\t2048\t2048\n",
        encoding="utf-8",
    )
    # Auto-detect sibling input_file.tsv
    Ys, pidss, snamess, _, _, _, metas = load_alphadia(str(sec))
    assert Ys.shape == (1, 2)
    assert pidss.tolist() == ["P1"]
    assert snamess == ["runA", "runB"]
    assert metas["format"] == "secondary_matrix"
    np.testing.assert_allclose(Ys, [[10.0, 12.0]])

    # Primary with explicit secondary_path
    Yp, pidsp, snamesp, iqp, icp, _, metap = load_alphadia(str(pri), secondary_path=str(sec))
    assert Yp.shape == (1, 2)
    assert pidsp.tolist() == ["P1"]
    np.testing.assert_allclose(Yp, [[10.0, 12.0]])
    assert iqp is not None and icp is not None

    # Isolated secondary without primary file must raise clear ValueError (not KeyError)
    iso_dir = tmp_path / "isolated"
    iso_dir.mkdir()
    iso_sec = iso_dir / "input_file_secondary.tsv"
    iso_sec.write_text(sec.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match="primary_path"):
        load_alphadia(str(iso_sec))


# ---------------------------------------------------------------------------
# FML-01, FML-02, FML-03
# ---------------------------------------------------------------------------


    # Run-specific primary eligibility mask: secondary matrix must NOT restore
    # (hash, run) cells whose primary row failed qval_max!
    pri_q = tmp_path / "pri_qval.tsv"
    sec_q = tmp_path / "sec_qval.tsv"
    pri_q.write_text(
        "mod_seq_charge_hash\tpg\trun\tintensity\tdecoy\tqval\n"
        "H1\tP1\tR1\t1000\t0\t0.0005\n"
        "H1\tP1\tR2\t2000\t0\t0.05\n"
        "H2\tP2\tR1\t3000\t0\t0.0005\n"
        "H2\tP2\tR2\t4000\t0\t0.0005\n",
        encoding="utf-8",
    )
    sec_q.write_text(
        "mod_seq_charge_hash\tR1\tR2\n"
        "H1\t1100\t2200\n"
        "H2\t3300\t4400\n",
        encoding="utf-8",
    )
    Y_sq, pids_sq, sn_sq, _, _, _, _ = load_alphadia(str(sec_q), primary_path=str(pri_q), qval_max=0.001)
    idx_p1 = list(pids_sq).index("P1")
    idx_r2 = sn_sq.index("R2")
    assert np.isnan(Y_sq[idx_p1, idx_r2]), "Secondary loader restored qval-filtered (H1, R2) cell!"
    assert np.isfinite(Y_sq[idx_p1, sn_sq.index("R1")])
    Y_pq, pids_pq, sn_pq, _, _, _, _ = load_alphadia(str(pri_q), secondary_path=str(sec_q), qval_max=0.001)
    idx_p1b = list(pids_pq).index("P1")
    assert np.isnan(Y_pq[idx_p1b, sn_pq.index("R2")]), "Explicit secondary_path restored qval-filtered (H1, R2) cell!"
    assert np.isfinite(Y_pq[idx_p1b, sn_pq.index("R1")])


def test_fml_01_reference_contrasts_and_4way_star():
    df = pd.DataFrame({
        "group": ["A", "A", "A", "A", "B", "B", "B", "B", "C", "C", "C", "C"],
        "batch": ["B1", "B1", "B2", "B2", "B1", "B1", "B2", "B2", "B1", "B1", "B2", "B2"],
    })
    _, c_sum, cols, _ = parse_formula_design("~ group", df, contrast="group[A] + group[B]")
    assert cols == ["(Intercept)", "group[B]", "group[C]"]
    np.testing.assert_allclose(c_sum, [2.0, 1.0, 0.0])

    _, c_diff, _, _ = parse_formula_design("~ group", df, contrast="group[B] - group[A]")
    np.testing.assert_allclose(c_diff, [0.0, 1.0, 0.0])

    _, c_avg_diff, _, _ = parse_formula_design("~ group", df, contrast="0.5 * (group[B] + group[C]) - group[A]")
    np.testing.assert_allclose(c_avg_diff, [0.0, 0.5, 0.5])

    # Without reference level group[A], expressions operate on design coefficients (zero intercept)
    _, c_avg_only, _, _ = parse_formula_design("~ group", df, contrast="0.5 * (group[B] + group[C])")
    np.testing.assert_allclose(c_avg_only, [0.0, 0.5, 0.5])

    _, c_ref, _, _ = parse_formula_design("~ group", df, contrast="group[A]")
    np.testing.assert_allclose(c_ref, [1.0, 0.0, 0.0])

    # Parentheses, unary negation, and zero-weight/cancelling reference tokens must match exact column contrast
    _, c_single, _, _ = parse_formula_design("~ group", df, contrast="group[B]")
    _, c_paren, _, _ = parse_formula_design("~ group", df, contrast="(group[B])")
    _, c_neg, _, _ = parse_formula_design("~ group", df, contrast="-group[B]")
    _, c_zero_ref, _, _ = parse_formula_design("~ group", df, contrast="group[B] + 0 * group[A]")
    _, c_cancel_ref, _, _ = parse_formula_design("~ group", df, contrast="group[B] + (group[A] - group[A])")
    np.testing.assert_allclose(c_single, [0.0, 1.0, 0.0])
    np.testing.assert_allclose(c_paren, [0.0, 1.0, 0.0])
    np.testing.assert_allclose(c_neg, [0.0, -1.0, 0.0])
    np.testing.assert_allclose(c_zero_ref, [0.0, 1.0, 0.0])
    np.testing.assert_allclose(c_cancel_ref, [0.0, 1.0, 0.0])

    # 4-way star expansion must generate all 2^4 = 16 columns (including all four 3-way terms)
    df4 = pd.DataFrame(list(itertools.product(["0", "1"], repeat=4)), columns=["a", "b", "c", "d"])
    X4, c4, cols4, info4 = parse_formula_design("~ a * b * c * d", df4, contrast="a[1]")
    assert X4.shape == (16, 16)
    assert info4["rank"] == 16
    for tri in ("a[1]:b[1]:c[1]", "a[1]:b[1]:d[1]", "a[1]:c[1]:d[1]", "b[1]:c[1]:d[1]"):
        assert tri in cols4
    assert c4[cols4.index("a[1]")] == 1.0


def test_fml_02_no_intercept_coding_and_interaction_contrasts():
    df = pd.DataFrame({
        "group": ["A", "A", "A", "A", "B", "B", "B", "B", "C", "C", "C", "C"],
        "batch": ["B1", "B1", "B2", "B2", "B1", "B1", "B2", "B2", "B1", "B1", "B2", "B2"],
        "age": [22.0, 31.0, 45.0, 52.0, 25.0, 38.0, 48.0, 60.0, 28.0, 35.0, 41.0, 55.0],
    })
    # ~ 0 + group * batch -> full rank 6 columns matching R model.matrix
    X1, c1, cols1, info1 = parse_formula_design("~ 0 + group * batch", df, contrast="group[B] - group[A]")
    assert X1.shape == (12, 6) and info1["rank"] == 6
    assert cols1 == ["group[A]", "group[B]", "group[C]", "batch[B2]", "group[B]:batch[B2]", "group[C]:batch[B2]"]
    np.testing.assert_allclose(c1, [-1.0, 1.0, 0.0, 0.0, 0.0, 0.0])

    # ~ 0 + age + group -> keep all 3 levels of group
    X2, c2, cols2, info2 = parse_formula_design("~ 0 + age + group", df, contrast="group[B] - group[A]")
    assert X2.shape == (12, 4) and info2["rank"] == 4
    assert cols2 == ["age", "group[A]", "group[B]", "group[C]"]
    np.testing.assert_allclose(c2, [0.0, -1.0, 1.0, 0.0])

    # ~ 0 + age * group -> full rank 6 columns
    X3, _, cols3, info3 = parse_formula_design("~ 0 + age * group", df, contrast="group[B] - group[A]")
    assert X3.shape == (12, 6) and info3["rank"] == 6
    assert cols3 == ["age", "group[A]", "group[B]", "group[C]", "age:group[B]", "age:group[C]"]

    # Interaction linear-combination contrasts (without group[A], stays on design coefficients)
    _, c_int1, cols_int, _ = parse_formula_design(
        "~ group * batch", df, contrast="group[B] + 0.5 * group[B]:batch[B2]"
    )
    assert cols_int == ["(Intercept)", "group[B]", "group[C]", "batch[B2]", "group[B]:batch[B2]", "group[C]:batch[B2]"]
    np.testing.assert_allclose(c_int1, [0.0, 1.0, 0.0, 0.0, 0.5, 0.0])

    _, c_int2, _, _ = parse_formula_design(
        "~ group * batch", df, contrast="(group[B] - group[A]) + 0.5 * group[B]:batch[B2]"
    )
    np.testing.assert_allclose(c_int2, [0.0, 1.0, 0.0, 0.0, 0.5, 0.0])


def test_fml_03_invalid_contrast_value_error_and_no_dead_helper():
    assert not hasattr(formula_mod, "_split_top_level")
    df = pd.DataFrame({"group": ["A", "A", "B", "B"]})
    for bad in ("group=B", "group[B] +"):
        with pytest.raises(ValueError, match="Invalid contrast expression"):
            parse_formula_design("~ group", df, contrast=bad)


# ---------------------------------------------------------------------------
# Native R Parity & Bioconductor Wrapper Regressions (R-PARQ, R-QUOTE,
# SPEC-01/02/03, LOAD-02, PD-01, CONTAM-01, BIOC-01/02/03/04)
# ---------------------------------------------------------------------------


@requires_r
def test_r_loader_parity_spec_pd_mq_quote_parquet(tmp_path):
    # 1. Spectronaut 10/10 QC surfaces + fragment charge keys
    p_spec = tmp_path / "spec10.tsv"
    p_spec.write_text(
        "\t".join([
            "R_FileName", "PG_ProteinGroups", "EG_PrecursorId", "FG_Charge", "FG_MS2Quantity",
            "EG_Qvalue", "PG_Qvalue", "FG_SignalToNoise", "FG_PrecursorSignalToNoise",
            "FG_ShapeQualityScore", "FG_ShapeQualityScore_(MS1)", "FG_ShapeQualityScore_(MS2)",
            "EG_ApexRT", "FG_MS1Quantity",
        ]) + "\n"
        + "\t".join(["r1", "P1", "E1", "2", "1024", "0.001", "0.002", "12", "8", "0.9", "0.85", "0.92", "15.1", "500"]) + "\n"
        + "\t".join(["r2", "P1", "E1", "2", "2048", "0.002", "0.003", "14", "9", "0.8", "0.75", "0.81", "15.2", "600"]) + "\n",
        encoding="utf-8",
    )
    # 2. Fragment-level Spectronaut with FG.Charge & F.Charge
    p_frag = tmp_path / "spec_frag.tsv"
    p_frag.write_text(
        "R.Condition\tPG.ProteinGroups\tEG.ModifiedSequence\tFG.Charge\tF.FrgIon\tF.Charge\tF.PeakArea\n"
        "C01\tP1\t_PEP_\t2\ty4\t1\t1024\n"
        "C01\tP1\t_PEP_\t2\ty4\t2\t2048\n"
        "C01\tP1\t_PEP_\t3\ty4\t1\t4096\n",
        encoding="utf-8",
    )
    # 3. Embedded unescaped quote in TSV description + quoted PD TSV with Percolator SVMScore + multi-abundance
    p_q_unq = tmp_path / "mq_quote.tsv"
    p_q_unq.write_text(
        "Sequence\tProteins\tDescription\tIntensity A\tIntensity B\n"
        "ACDEFG\tP00001\t5'-nucleotidase 3\" UTR binding\t1024\t2048\n"
        "HIJKLM\tP00002\tNormal protein\t4096\t8192\n",
        encoding="utf-8",
    )
    p_pd_q = tmp_path / "pd_quoted.tsv"
    p_pd_q.write_text(
        "\"Master Protein Accessions\"\t\"Sequence\"\t\"Quan Info\"\t\"Percolator PEP\"\t\"Percolator SVMScore\"\t"
        "\"Isolation Interference\"\t\"Abundance: F1\"\t\"Abundance: F2\"\t\"Abundances (Normalized): F1\"\t\"Abundances (Normalized): F2\"\n"
        "\"P1\"\t\"SEQ1\"\t\"\"\t\"0.001\"\t\"2.25\"\t\"12,5%\"\t\"1024\"\t\"2048\"\t\"1100\"\t\"1900\"\n"
        "\"P2\"\t\"SEQ2\"\t\"Unique\"\t\"0.002\"\t\"1.75\"\t\"0.20\"\t\"4096\"\t\"8192\"\t\"4100\"\t\"8100\"\n"
        "\"REV__P3\"\t\"SEQ3\"\t\"\"\t\"0.001\"\t\"2.0\"\t\"5%\"\t\"1024\"\t\"2048\"\t\"1100\"\t\"1900\"\n",
        encoding="utf-8",
    )
    # 4. Parquet file for R-PARQ
    p_pq = tmp_path / "diann_mini.parquet"
    pd.DataFrame({
        "Run": ["r1", "r2"],
        "Protein.Group": ["P1", "P1"],
        "Precursor.Id": ["PEP1_2", "PEP1_2"],
        "Precursor.Quantity": [1024.0, 2048.0],
        "Q.Value": [0.001, 0.002],
        "Global.PG.Q.Value": [0.001, 0.001],
        "Decoy": [0, 0],
    }).to_parquet(p_pq, index=False)

    _run_r(
        tmp_path,
        """
        s10 <- iceman_read_spectronaut("spec10.tsv")
        stopifnot(length(s10$cell_spec_features) == 10L)
        stopifnot("FG.ShapeQualityScore.(MS1)" %in% names(s10$cell_spec_features))
        stopifnot("FG.ShapeQualityScore.(MS2)" %in% names(s10$cell_spec_features))

        sf <- iceman_read_spectronaut("spec_frag.tsv")
        stopifnot(nrow(sf$Y) == 3L, ncol(sf$Y) == 1L)

        mq <- iceman_read_maxquant("mq_quote.tsv")
        stopifnot(nrow(mq$Y) == 2L, ncol(mq$Y) == 2L, identical(mq$protein_ids, c("P00001", "P00002")))

        pdx <- iceman_read_pd_tmt("pd_quoted.tsv")
        stopifnot(nrow(pdx$Y) == 2L, ncol(pdx$Y) == 2L)
        stopifnot(identical(pdx$samples, c("Abundance: F1", "Abundance: F2")))
        stopifnot(identical(pdx$protein_ids, c("P1", "P2")))
        stopifnot(max(abs(pdx$ion_cscore - c(2.25, 1.75))) < 1e-12)
        stopifnot(max(abs(pdx$isolation_interference - c(0.125, 0.20))) < 1e-12)

        if (requireNamespace("arrow", quietly = TRUE)) {
            dp <- iceman_read_diann("diann_mini.parquet")
            stopifnot(nrow(dp$Y) == 1L, ncol(dp$Y) == 2L)
            stopifnot(max(abs(as.numeric(dp$Y) - c(10, 11))) < 1e-12)
        } else {
            err <- tryCatch({ iceman_read_diann("diann_mini.parquet"); "" }, error = conditionMessage)
            stopifnot(grepl("arrow", err, ignore.case = TRUE))
        }
        """,
    )


@requires_r
def test_r_bioc_wrappers_fixes(tmp_path):
    _run_r(
        tmp_path,
        """
        if (!requireNamespace("SummarizedExperiment", quietly = TRUE)) quit(status = 0)
        library(SummarizedExperiment)
        set.seed(21)
        M <- 120L; N <- 8L
        pids <- rep(sprintf("P%03d", 1:30), each = 4L)
        grp <- c(0, 0, 0, 0, 1, 1, 1, 1)
        batch <- factor(c("B1", "B1", "B2", "B2", "B1", "B1", "B2", "B2"))
        group_f <- factor(ifelse(grp == 0, "Ctrl", "Treat"), levels = c("Ctrl", "Treat"))
        Y <- matrix(20 + rnorm(M * N, 0, 0.3), M, N,
                    dimnames = list(sprintf("F%03d", 1:M), sprintf("S%02d", 1:N)))
        Y[1:20, 5:8] <- Y[1:20, 5:8] + 2.0
        Y_raw <- 2^Y
        se <- SummarizedExperiment(
            assays = SimpleList(log2 = Y, raw = Y_raw),
            rowData = DataFrame(protein_id = pids),
            colData = DataFrame(group = group_f, batch = batch, row.names = colnames(Y))
        )

        # BIOC-02: positional design formula binds colData identically to named design
        r_named <- iceman_de_se(se, "log2", "protein_id", design = ~ group + batch, contrast = "groupTreat")
        r_pos <- iceman_de_se(se, "log2", "protein_id", ~ group + batch, contrast = "groupTreat")
        stopifnot(identical(r_named, r_pos))

        # BIOC-01: linear intensities > 500 without iota and log2_transform=FALSE must fail clearly
        e_lin <- tryCatch({ iceman_de_se(se, assay_name = "raw", log2_transform = FALSE, group = grp); "" },
                          error = conditionMessage)
        stopifnot(grepl("log2_transform = TRUE", e_lin, fixed = TRUE))

        # BIOC-04: formula without contrast raises clear error
        e_con <- tryCatch({ iceman_de_se(se, "log2", "protein_id", design = ~ group); "" },
                          error = conditionMessage)
        stopifnot(grepl("contrast", e_con, ignore.case = TRUE))

        # BIOC-04: invalid iota / NA plex / missing assay give clear messages
        se_bad_io <- se; rowData(se_bad_io)$iota <- c(15.0, rep(0.1, M - 1L))
        e_io <- tryCatch({ iceman_from_se(se_bad_io); "" }, error = conditionMessage)
        stopifnot(grepl("fraction in [0, 1]", e_io, fixed = TRUE))

        e_as <- tryCatch({ iceman_from_se(se, assay_name = "nope"); "" }, error = conditionMessage)
        stopifnot(grepl("not found", e_as))

        if (requireNamespace("QFeatures", quietly = TRUE)) {
            library(QFeatures)
            qf <- QFeatures(list(peps = se), colData = colData(se))
            e_qf <- tryCatch({ iceman_de_qfeatures(qf, i = "missing_assay", group = grp); "" },
                             error = conditionMessage)
            stopifnot(grepl("Assay 'missing_assay' not found", e_qf, fixed = TRUE))
            r_qf_pos <- iceman_de_qfeatures(qf, i = "peps", protein_col = "protein_id", ~ group + batch, contrast = "groupTreat")
            stopifnot(identical(r_named, r_qf_pos))
        }
        """,
    )


def test_zero_scipy_still_not_loaded():
    assert "scipy" not in sys.modules or sys.modules["scipy"] is None
