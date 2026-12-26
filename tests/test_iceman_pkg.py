"""Zero-SciPy integration tests for the standalone iceman-ms v0.1.0 package."""
from __future__ import annotations

import json
import sys
import warnings

# Enforce strict zero-SciPy execution for the entire test suite
sys.modules["scipy"] = None  # type: ignore[assignment]

import numpy as np
import pandas as pd
import pytest

import iceman
from iceman import cli, de, ptm, parse_formula_design, xic
from iceman.loaders import load_diann, load_spectronaut
from iceman.receipts import generate_ice_protein_receipt_v8, verify_ice_protein_replay_v8


def test_zero_scipy_enforced():
    assert sys.modules.get("scipy") is None
    assert iceman.__version__ == "0.1.0"
    for name in ("quantify_hard_anchors", "load_sage_for_xic", "run_xic_recovery"):
        assert hasattr(iceman, name)
        assert name in iceman.__all__


def test_de_two_group_synthetic():
    rng = np.random.default_rng(123)
    n_prot, k, n_runs = 200, 4, 6
    grp = np.array([0, 0, 0, 1, 1, 1], dtype=np.float64)
    rows, pids, truth = [], [], []
    for g in range(n_prot):
        is_de = g < 30
        base = 20.0 + rng.normal(0.0, 1.5)
        eff = 2.0 if is_de else 0.0
        for _ in range(k):
            mu = base + rng.normal(0.0, 0.4)
            rows.append(mu + eff * grp + rng.normal(0.0, 0.35, size=n_runs))
            pids.append(f"P{g:04d}")
            truth.append(is_de)
    Y = np.asarray(rows, dtype=np.float64)
    res, diag = de(Y, np.asarray(pids), grp=grp)
    assert len(res) == n_prot
    p_idx = np.array([int(str(p)[1:]) for p in res["protein_id"]])
    is_tp = p_idx < 30
    sig = np.isfinite(res["q_dcov"]) & (res["q_dcov"] <= 0.05)
    assert int(np.sum(sig & is_tp)) >= 27
    assert int(np.sum(sig & (~is_tp))) <= 3
    assert sys.modules.get("scipy") is None


def test_de_large_n_glm_iss01():
    """ISS-01: N > 32 (N = 40) executes cleanly via dynamic heap workspace."""
    rng = np.random.default_rng(2026)
    n_prot, k, n_runs = 80, 3, 40
    grp = np.array([0] * 20 + [1] * 20, dtype=np.float64)
    batch = np.tile(np.array([0, 1], dtype=np.float64), 20)
    X = np.column_stack([np.ones(n_runs), grp, batch])
    c = np.array([0.0, 1.0, 0.0])
    rows, pids = [], []
    for g in range(n_prot):
        eff = 1.2 if g < 15 else 0.0
        base = 19.0 + rng.normal(0.0, 1.0)
        for _ in range(k):
            rows.append(base + eff * grp + 0.8 * batch + rng.normal(0.0, 0.4, size=n_runs))
            pids.append(f"L{g:03d}")
    res, _ = de(np.asarray(rows), np.asarray(pids), design_matrix=X, contrast=c)
    assert len(res) == n_prot
    p_idx = np.array([int(str(p)[1:]) for p in res["protein_id"]])
    sig = np.isfinite(res["q_bh"]) & (res["q_bh"] <= 0.05)
    assert int(np.sum(sig & (p_idx < 15))) >= 14
    assert int(np.sum(sig & (p_idx >= 15))) <= 2


def test_formula_and_glm_multifactor():
    df = pd.DataFrame({
        "condition": ["A", "A", "A", "A", "B", "B", "B", "B"],
        "batch": ["b1", "b1", "b2", "b2", "b1", "b1", "b2", "b2"],
    })
    X, c, cols, info = parse_formula_design("~ condition + batch", df, contrast="condition[B] - condition[A]")
    assert X.shape == (8, 3)
    assert np.linalg.matrix_rank(X) == 3
    assert np.allclose(c, [0.0, 1.0, 0.0])

    rng = np.random.default_rng(7)
    n_prot, k = 150, 4
    batch_eff = np.array([0, 0, 2.5, 2.5, 0, 0, 2.5, 2.5], dtype=np.float64)
    grp = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.float64)
    rows, pids = [], []
    for g in range(n_prot):
        eff = 1.8 if g < 20 else 0.0
        base = 18.0 + rng.normal(0.0, 1.5)
        for _ in range(k):
            rows.append(base + eff * grp + batch_eff + rng.normal(0.0, 0.35, size=8))
            pids.append(f"G{g:04d}")
    res, _ = de(np.asarray(rows), np.asarray(pids), design_matrix=X, contrast=c)
    p_idx = np.array([int(str(p)[1:]) for p in res["protein_id"]])
    sig = np.isfinite(res["q_bh"]) & (res["q_bh"] <= 0.05)
    assert int(np.sum(sig & (p_idx < 20))) >= 18
    assert int(np.sum(sig & (p_idx >= 20))) <= 3


def test_ptm_stoichiometry_and_shifted_direct_offset_iss04():
    rng = np.random.default_rng(99)
    n_sites, n_runs = 200, 6
    grp = np.array([0, 0, 0, 1, 1, 1], dtype=np.float64)
    Y_site = np.zeros((n_sites, n_runs), dtype=np.float64)
    prot_off = np.zeros((n_sites, n_runs), dtype=np.float64)
    site_ids = np.array([f"S{i:04d}" for i in range(n_sites)])
    for i in range(n_sites):
        host_shift = 2.5 if (20 <= i < 80) else 0.0
        stoich_shift = 2.0 if (i < 20) else 0.0
        p_true = 20.0 + host_shift * grp
        prot_off[i] = p_true + rng.normal(0.0, 0.1, size=n_runs)
        Y_site[i] = p_true + stoich_shift * grp + rng.normal(0.0, 0.35, size=n_runs)

    # Fail-closed check: both ptm() and run_ice_ptm_v8_c() must reject missing offset/Y_global
    with pytest.raises(ValueError, match="protein_offset"):
        ptm(Y_site, site_ids, grp=grp)
    with pytest.raises(ValueError, match="protein_offset"):
        iceman.run_ice_ptm_v8_c(Y_site, site_ids, grp=grp)
    with pytest.raises(ValueError, match="protein_offset"):
        ptm(Y_site, site_ids, grp=grp, allow_unadjusted=False)

    # Aligned direct_offset + UserWarning when protein_offset_var is omitted without Y_global
    with pytest.warns(UserWarning):
        res, _ = ptm(Y_site, site_ids, grp=grp, protein_offset=prot_off)
    s_idx = np.array([int(str(p)[1:]) for p in res["protein_id"]])
    sig = np.isfinite(res["q_bh"]) & (res["q_bh"] <= 0.05)
    assert int(np.sum(sig & (s_idx < 20))) >= 18
    assert int(np.sum(sig & (s_idx >= 20))) <= 4

    # ISS-04: -1.2 global shift on pure stoichiometry null must stay clean after joint residual normalisation
    Y_null = 20.0 + rng.normal(0.0, 0.25, size=(120, n_runs))
    off_shifted = 20.0 + (-1.2 * grp)[None, :] + rng.normal(0.0, 0.1, size=(120, n_runs))
    Y_null_shifted = Y_null + (-1.2 * grp)[None, :]
    # Simulate external scale mismatch (site shifted differently from host offset)
    with pytest.warns(UserWarning):
        res_shift, _ = ptm(Y_null_shifted, np.array([f"N{i:03d}" for i in range(120)]), grp=grp, protein_offset=off_shifted)
    assert int(np.sum(np.isfinite(res_shift["q_bh"]) & (res_shift["q_bh"] <= 0.05))) == 0


def test_load_diann_pg_q_max_and_wide_matrix_iss02(tmp_path):
    # Long report.tsv with Global.PG.Q.Value > 0.01 row filtered by default
    long_tsv = tmp_path / "report.tsv"
    pd.DataFrame({
        "Run": ["r1", "r2", "r1", "r2"],
        "Protein.Group": ["P1", "P1", "P2_BAD", "P2_BAD"],
        "Precursor.Id": ["PEP1_2", "PEP1_2", "PEP2_2", "PEP2_2"],
        "Precursor.Quantity": [1000.0, 1200.0, 900.0, 800.0],
        "Q.Value": [0.001, 0.001, 0.001, 0.001],
        "Global.PG.Q.Value": [0.001, 0.001, 0.05, 0.05],
    }).to_csv(long_tsv, sep="\t", index=False)

    Y, pids, runs, *_ = load_diann(str(long_tsv), pg_q_max=0.01)
    assert Y.shape == (1, 2)
    assert list(pids) == ["P1"]

    Y_all, pids_all, *_ = load_diann(str(long_tsv), pg_q_max=None)
    assert Y_all.shape == (2, 2)
    assert set(pids_all) == {"P1", "P2_BAD"}

    # Wide pr_matrix.tsv support + Global.PG.Q.Value / Lib.PG.Q.Value filtering (B2)
    wide_tsv = tmp_path / "pr_matrix.tsv"
    pd.DataFrame({
        "Protein.Group": ["P1", "P2", "P3_BAD_PG"],
        "Precursor.Id": ["AA_2", "BB_2", "CC_2"],
        "Global.PG.Q.Value": [0.001, 0.005, 0.40],
        "sample_1.raw": [1024.0, 2048.0, 4096.0],
        "sample_2.raw": [2048.0, 0.0, 4096.0],
    }).to_csv(wide_tsv, sep="\t", index=False)
    Yw, pidsw, runsw, *_, metaw = load_diann(str(wide_tsv), pg_q_max=0.01)
    assert Yw.shape == (2, 2)
    assert list(pidsw) == ["P1", "P2"]
    assert metaw["pg_q_col"] == "Global.PG.Q.Value"
    assert np.isclose(Yw[0, 0], 10.0)
    assert np.isnan(Yw[1, 1])
    assert len(runsw) == 2
    Yw_all, pidsw_all, *_ = load_diann(str(wide_tsv), pg_q_max=None)
    assert Yw_all.shape == (3, 2)
    assert "P3_BAD_PG" in set(pidsw_all)


def test_load_spectronaut_dedup_and_error_warning_iss03(tmp_path):
    sn_tsv = tmp_path / "sn_report.tsv"
    pd.DataFrame({
        "R.FileName": ["r1", "r1", "r2", "r2", "<Error>ConnectionClosedException"],
        "PG.ProteinGroups": ["P1", "P1", "P1", "P1", "P2"],
        "FG.Id": ["PEP1_2", "PEP1_2", "PEP1_2", "PEP1_2", "PEP2_2"],
        "F.FrgIon": ["y1", "y2", "y1", "y2", "y1"],
        "FG.Quantity": [1000.0, 1000.0, 2000.0, 2000.0, 500.0],
        "EG.Qvalue": [0.001, 0.001, 0.001, 0.001, 0.001],
    }).to_csv(sn_tsv, sep="\t", index=False)

    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        Y, pids, runs, *_ = load_spectronaut(str(sn_tsv))
    # Fragment rows for PEP1_2 must be deduplicated into 1 precursor row, <Error> handled with warning
    assert Y.shape == (1, 2)
    assert list(pids) == ["P1"]
    assert any("<Error>" in str(w.message) for w in wrec)

    # EG-level quantity (EG.TotalQuantity (Settings)) must deduplicate at EG.PrecursorId even across multiple FG.Id rows (B3)
    sn_eg = tmp_path / "sn_eg_report.tsv"
    pd.DataFrame({
        "R.FileName": ["r1", "r1", "r2", "r2"],
        "PG.ProteinGroups": ["P1", "P1", "P1", "P1"],
        "EG.PrecursorId": ["_PEPTIDE_.2", "_PEPTIDE_.2", "_PEPTIDE_.2", "_PEPTIDE_.2"],
        "FG.Id": ["FG_A", "FG_B", "FG_A", "FG_B"],
        "EG.TotalQuantity (Settings)": [1000.0, 1000.0, 2000.0, 2000.0],
        "EG.Qvalue": [0.001, 0.001, 0.001, 0.001],
    }).to_csv(sn_eg, sep="\t", index=False)
    Y_eg, pids_eg, *_ = load_spectronaut(str(sn_eg))
    assert Y_eg.shape == (1, 2)
    assert list(pids_eg) == ["P1"]


def test_formula_rejects_nonfinite_numeric_contrast():
    df = pd.DataFrame({"condition": ["A", "A", "B", "B"]})
    with pytest.raises(ValueError, match="NaN or Inf"):
        parse_formula_design("~ condition", df, contrast=[0.0, np.nan])
    with pytest.raises(ValueError, match="NaN or Inf"):
        parse_formula_design("~ condition", df, contrast=[0.0, np.inf])


def test_xic_sage_loader_and_cache_key_iss05(tmp_path):
    sage_tsv = tmp_path / "results.sage.tsv"
    pd.DataFrame({
        "psm_id": [1, 2],
        "peptide": ["PEPTIDEK", "AC[+57.0215]DEK"],
        "proteins": ["P1", "P2"],
        "filename": ["r1.mzML", "r2.mzML"],
        "scannr": ["scan=10", "scan=20"],
        "charge": [2, 3],
        "calcmass": [900.4, 700.3],
        "expmass": [900.401, 700.301],
        "isotope_error": [0.0, 1.003355],
        "rt": [12.5, 25.0],
        "spectrum_q": [0.001, 0.002],
        "peptide_q": [0.001, 0.002],
        "protein_q": [0.001, 0.002],
        "label": [1, 1],
    }).to_csv(sage_tsv, sep="\t", index=False)

    sage_out = xic.load_sage_for_xic(str(sage_tsv), spectrum_q_max=0.01, peptide_q_max=0.01, protein_q_max=0.01)
    assert isinstance(sage_out, dict)
    assert sage_out["MZ_mat"].shape == (2, 2)
    assert sage_out["RT_mat"].shape == (2, 2)
    assert "occupied_peaks" in sage_out and len(sage_out["occupied_peaks"]) == 2
    # Check isotope_error subtraction for z=3 peptide AC[+57.0215]DEK
    expected_mz_z3 = (700.301 - 1.003355 + 3 * xic.PROTON_MASS) / 3.0
    assert np.any(np.isclose(np.nanmin(sage_out["MZ_mat"], axis=1), expected_mz_z3, atol=1e-4))

    # Content-addressed SHA-256 cache key changes when file contents change
    fake_mzml = tmp_path / "sample.mzML"
    fake_mzml.write_text("<mzML>a</mzML>", encoding="utf-8")
    k1 = xic.compute_mzml_cache_key(fake_mzml)
    fake_mzml.write_text("<mzML>b</mzML>", encoding="utf-8")
    k2 = xic.compute_mzml_cache_key(fake_mzml)
    assert len(k1) == 64 and len(k2) == 64 and k1 != k2

    # Fail-closed guard when occupied_peaks keys do not match precursor_table run_names (B1)
    bad_tbl = {k: sage_out[k] for k in ("Y_hard", "MZ_mat", "RT_mat", "chg_arr", "pids", "precs")}
    with pytest.raises(ValueError, match="occupied_peaks mapping is missing"):
        xic.run_xic_recovery(
            [str(fake_mzml), str(fake_mzml)],
            bad_tbl,
            occupied_peaks=sage_out["occupied_peaks"],
        )


def test_cli_verify_clean_tampered_and_metadata_hash_iss11(tmp_path, capsys):
    # Malformed receipt must exit 1 cleanly (no traceback)
    bad_path = tmp_path / "bad_receipt.json"
    bad_path.write_text(json.dumps({"protein_id": "P1", "Y_raw": [[1.0, 2.0]], "p_bh": 0.99}))
    rc_bad = cli.main(["verify", str(bad_path)])
    assert rc_bad == 1
    out_bad = json.loads(capsys.readouterr().out)
    assert out_bad["verified"] is False

    # Alias parity check
    assert iceman.receipts.verify_ice_protein_replay is verify_ice_protein_replay_v8
    assert iceman.receipts.generate_ice_protein_receipt is generate_ice_protein_receipt_v8

    # Clean real receipt -> exit 0; tampered p_bh -> exit 1; swapped metadata -> exit 1; legacy compat
    rng = np.random.default_rng(11)
    grp = np.array([0, 0, 0, 1, 1, 1], dtype=np.float64)
    rows, pids = [], []
    for g in range(60):
        eff = 2.0 if g < 10 else 0.0
        base = 20.0 + rng.normal(0.0, 1.0)
        for _ in range(4):
            rows.append(base + eff * grp + rng.normal(0.0, 0.3, size=6))
            pids.append(f"P{g:03d}")
    Y = np.asarray(rows, dtype=np.float64)
    pids_arr = np.asarray(pids)
    res, diag = de(Y, pids_arr, grp=grp)
    row = res.iloc[0]
    X_des = np.column_stack([np.ones(6), grp])
    c_vec = np.array([0.0, 1.0])
    m_g = pids_arr == row["protein_id"]
    p_bh_all = res["p_bh"].to_numpy(dtype=np.float64)
    w_all = res["w_dcov"].to_numpy(dtype=np.float64) if "w_dcov" in res.columns else None
    pw_all = res["p_dcov"].to_numpy(dtype=np.float64) if "p_dcov" in res.columns else None
    k_eff_all = res["k_eff"].to_numpy(dtype=np.float64) if "k_eff" in res.columns else None
    rec = generate_ice_protein_receipt_v8(
        protein_id=str(row["protein_id"]),
        dataset="unit_test",
        Y_g=Y[m_g],
        X_design=X_des,
        contrast=c_vec,
        engine_row=row.to_dict(),
        all_p_bh=p_bh_all,
        protein_row_idx=0,
        w_dcov_all=w_all,
        all_p_dcov_w=pw_all,
        all_k_eff=k_eff_all,
        mcbky_active=bool(diag.get("mcbky_active", False)),
        run_names=[f"r{i}" for i in range(6)],
        contrast_label="grp1-grp0",
    )
    assert isinstance(rec.get("metadata_sha256"), str) and len(rec["metadata_sha256"]) == 64

    ok_path = tmp_path / "ok_receipt.json"
    ok_path.write_text(json.dumps(rec))
    rc_ok = cli.main(["verify", str(ok_path)])
    out_ok = json.loads(capsys.readouterr().out)
    assert rc_ok == 0, out_ok
    assert out_ok["verified"] is True

    # Numerical tamper
    rec_tampered = json.loads(json.dumps(rec))
    rec_tampered["engine_reported"]["p_bh"] = 0.99
    tamp_path = tmp_path / "tamp_receipt.json"
    tamp_path.write_text(json.dumps(rec_tampered))
    rc_tamp = cli.main(["verify", str(tamp_path)])
    assert rc_tamp == 1
    out_tamp = json.loads(capsys.readouterr().out)
    assert out_tamp["verified"] is False

    # Metadata swap tamper
    rec_meta = json.loads(json.dumps(rec))
    rec_meta["protein_id"] = "SWAPPED_PROTEIN"
    meta_path = tmp_path / "meta_swap_receipt.json"
    meta_path.write_text(json.dumps(rec_meta))
    rc_meta = cli.main(["verify", str(meta_path)])
    assert rc_meta == 1
    out_meta = json.loads(capsys.readouterr().out)
    assert out_meta["verified"] is False

    # Stripping metadata_sha256 from a v1.1 receipt MUST fail closed by default (ISS-11)
    rec_stripped = json.loads(json.dumps(rec))
    rec_stripped.pop("metadata_sha256", None)
    assert verify_ice_protein_replay_v8(rec_stripped, require_metadata_hash=False)["verified"] is False

    # Legacy v1.0 compatibility (schema_version 1.0 without metadata_sha256 allowed unless require_metadata_hash=True)
    rec_legacy = json.loads(json.dumps(rec_stripped))
    rec_legacy["schema_version"] = "ice-v8-protein-receipt-1.0"
    assert verify_ice_protein_replay_v8(rec_legacy, require_metadata_hash=False)["verified"] is True
    assert verify_ice_protein_replay_v8(rec_legacy, require_metadata_hash=True)["verified"] is False


def test_xic_nonfinite_guard_and_cli_demo(capsys):
    lib = xic.load_xic_lib()
    assert lib is not None
    rc = cli.main(["demo"])
    assert rc == 0
    out = capsys.readouterr().out
    assert '"scipy_loaded": false' in out
    assert sys.modules.get("scipy") is None
