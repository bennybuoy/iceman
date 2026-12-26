#!/usr/bin/env python3
"""
Zero-SciPy Universal 6-Engine Proteomics Loaders for ICEMAN v1.1.

Every loader returns a unified 7-tuple:
    (Y, protein_ids, sample_names, ion_qc, ion_cscore, cell_spec_features, meta)

where:
    Y                  : (M, N) float64 log2 intensities (<= 0 -> NaN; all-NaN rows dropped)
    protein_ids        : (M,) str protein group identifiers
    sample_names       : list[str] length N
    ion_qc             : (M,) float64 or None (lower = better, e.g. PEP / Q-value)
    ion_cscore         : (M,) float64 or None (higher = better, e.g. CScore / Score)
    cell_spec_features : dict[str, (M, N) float64] label-blind spectroscopic cell QC surfaces
    meta               : dict with engine, source_path, shapes, feature keys, filtering stats
                         and optional isolation_interference, rt and plex_codes for de()

For TMT tables, pass the available isolation_interference, rt and plex_codes
entries from meta as keyword arguments to iceman.de. Interference is a fraction.

Supported engines:
  1. load_diann                (report.parquet / report.tsv)
  2. load_spectronaut          (Report.tsv / spectronaut.parquet / Bruderer15 long-format)
  3. load_alphadia             (input_file.tsv / precursors.tsv + optional secondary matrix)
  4. load_fragpipe             (combined_ion.tsv / combined_peptide.tsv)
  5. load_maxquant             (peptides.txt)
  6. load_proteome_discoverer  (.msf SQLite or PeptideGroups.txt, preserving background proteins)

Strict zero-SciPy: pure Python + NumPy + pandas + stdlib sqlite3 only.
"""
from __future__ import annotations

import os
import re
import sqlite3
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

LoaderTuple = Tuple[
    np.ndarray,
    np.ndarray,
    List[str],
    Optional[np.ndarray],
    Optional[np.ndarray],
    Dict[str, np.ndarray],
    Dict[str, Any],
]

ALPHADIA_12_QC_COLS = [
    "pg_qval",
    "i_0",
    "i_1",
    "i_2",
    "i_3",
    "weighted_ms1_intensity",
    "sum_ms1_intensity",
    "sum_y_ion_intensity",
    "mean_overlapping_intensity",
    "n_overlapping",
    "isotope_intensity_correlation",
    "score",
]

DIANN_SPEC_COLS = [
    "Q.Value",
    "CScore",
    "PG.Q.Value",
    "PEP",
    "Ms1.Profile.Corr",
    "Quantity.Quality",
    "Empirical.Quality",
    "FWHM",
    "Evidence",
    "Mass.Evidence",
    "Ms1.Area",
    "Ms1.Apex.Mz.Delta",
    "Normalisation.Noise",
]

SPECTRONAUT_SPEC_COLS = [
    ("EG_Qvalue", "EG.Qvalue"),
    ("PG_Qvalue", "PG.Qvalue"),
    ("FG_SignalToNoise", "FG.SignalToNoise"),
    ("FG_PrecursorSignalToNoise", "FG.PrecursorSignalToNoise"),
    ("FG_ShapeQualityScore", "FG.ShapeQualityScore"),
    ("FG_ShapeQualityScore_(MS1)", "FG.ShapeQualityScore (MS1)", "FG.ShapeQualityScore.(MS1)"),
    ("FG_ShapeQualityScore_(MS2)", "FG.ShapeQualityScore (MS2)", "FG.ShapeQualityScore.(MS2)"),
    ("EG_ApexRT", "EG.ApexRT"),
    ("FG_MS1Quantity", "FG.MS1Quantity"),
    ("FG_MS2Quantity", "FG.MS2Quantity"),
]


_PLEX_FIELDS = {"plex", "plex id", "plex_id", "mixture", "tmt plex"}
_TEXT_FIELDS = {
    "Protein.Group", "Protein.Ids", "Protein ID", "Protein", "Protein Accession",
    "Proteins", "Leading razor protein", "Protein IDs", "Majority protein IDs",
    "Master Protein Accessions", "Protein Accessions", "Precursor.Id", "Run", "File.Name",
    "Stripped.Sequence", "Modified.Sequence", "Modified sequence", "Modified Sequence",
    "Peptide Sequence", "Sequence", "Peptide", "Annotated Sequence", "pg", "proteins",
    "mod_seq_charge_hash", "sequence", "run", "Experiment", "Raw file", "Charge",
}
for _key in ("PG.ProteinGroups", "PG.ProteinAccessions", "EG.ProteinId", "EG.PrecursorId",
             "EG.ModifiedSequence", "FG.Id", "FG.Charge", "PEP.StrippedSequence", "PEP.GroupingKey",
             "F.FrgIon", "F.Charge", "R.FileName", "R.Condition"):
    _TEXT_FIELDS.update((_key, _key.replace(".", "_")))


def _check_names(names, field="sample names"):
    if (any(not isinstance(x, str) or not x.strip() for x in names)
            or len(set(names)) != len(names)):
        raise ValueError(f"Expected distinct, non-missing {field}")


def _read_table(path: str, usecols: Optional[Sequence[str]] = None) -> pd.DataFrame:
    lp = os.fspath(path).lower()
    if lp.endswith(".parquet") or lp.endswith(".pq"):
        df = pd.read_parquet(path, columns=list(usecols) if usecols else None)
        _check_names(df.columns, "source columns")
        return df
    # Check the original header before pandas suffixes duplicate names.
    sep = "," if lp.endswith((".csv", ".csv.gz")) else "\t"
    header = pd.read_csv(path, sep=sep, header=None, nrows=1, dtype=str, na_filter=False).iloc[0]
    _check_names(header, "source columns")
    text = {c: str for c in header if c in _TEXT_FIELDS or c.strip().casefold() in _PLEX_FIELDS}
    return pd.read_csv(path, sep=sep, usecols=usecols, low_memory=False, dtype=text)


def _is_contam(series: pd.Series) -> np.ndarray:
    s = series.astype(str)
    return (
        s.str.contains(r"(?:^|[;|])(?:CON__|Cont_|contam_)", regex=True, case=False, na=False)
        .to_numpy(dtype=bool)
    )


def _is_decoy_id(series: pd.Series) -> np.ndarray:
    s = series.astype(str)
    return (
        s.str.contains(r"(?:^|[;|])(?:REV__|rev_)", regex=True, case=False, na=False)
        .to_numpy(dtype=bool)
    )


def _pivot_matrix(
    df: pd.DataFrame,
    row_keys: List[str],
    col_key: str,
    val_col: str,
    sample_names: List[str],
    aggfunc: str = "max",
) -> Tuple[pd.DataFrame, np.ndarray]:
    _check_names(sample_names)
    piv = df.pivot_table(index=row_keys, columns=col_key, values=val_col, aggfunc=aggfunc)
    piv = piv.reindex(columns=sample_names)
    return piv, piv.to_numpy(dtype=np.float64)


def _pivot_numeric(
    df: pd.DataFrame,
    row_keys: List[str],
    col_key: str,
    val_col: str,
    idx_ok: pd.Index,
    sample_names: List[str],
    aggfunc: str = "min",
) -> np.ndarray:
    tmp = df[row_keys + [col_key]].copy()
    tmp["_val"] = pd.to_numeric(df[val_col], errors="coerce")
    tmp = tmp[np.isfinite(tmp["_val"].to_numpy(dtype=np.float64))]
    if tmp.empty:
        return np.full((len(idx_ok), len(sample_names)), np.nan, dtype=np.float64)
    piv = tmp.pivot_table(index=row_keys, columns=col_key, values="_val", aggfunc=aggfunc)
    return piv.reindex(index=idx_ok, columns=sample_names).to_numpy(dtype=np.float64)


def _nan_row_reduce(mat: np.ndarray, fn) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return fn(mat, axis=1)


DIANN_WIDE_META_COLS = {
    "Protein.Group",
    "Protein.Ids",
    "Protein.Names",
    "Genes",
    "First.Protein.Description",
    "Proteotypic",
    "Stripped.Sequence",
    "Modified.Sequence",
    "Precursor.Charge",
    "Precursor.Id",
    "Precursor.Mz",
    "RT",
    "IM",
    "Predicted.RT",
    "Predicted.IM",
    "Lib.Q.Value",
    "Lib.PG.Q.Value",
    "Global.Q.Value",
    "Global.PG.Q.Value",
    "Decoy",
    *DIANN_SPEC_COLS,
}


def load_diann(
    path: str,
    *,
    sample_names: Optional[Sequence[str]] = None,
    qval_max: float = 0.01,
    pg_q_max: Optional[float] = 0.01,
    pg_qval_max: Optional[float] = None,
    use_normalised: bool = False,
    quant_col: str = "Precursor.Quantity",
    drop_decoys: bool = True,
    drop_contaminants: bool = True,
) -> LoaderTuple:
    """Load DIA-NN report.parquet / report.tsv (long) or pr_matrix.tsv (wide) with label-blind QC surfaces."""
    df = _read_table(path)
    n_raw = len(df)
    pcol = "Protein.Group" if "Protein.Group" in df.columns else "Protein.Ids"
    if pcol not in df.columns:
        raise ValueError(f"Unrecognized DIA-NN schema in {path}; missing protein group column")

    # Auto-detect wide-format pr_matrix.tsv / report.pr_matrix.tsv (no Run or File.Name column)
    rcol = "Run" if "Run" in df.columns else ("File.Name" if "File.Name" in df.columns else None)
    is_wide = (rcol is None) and (
        "Precursor.Id" in df.columns or "Stripped.Sequence" in df.columns
    )
    if is_wide:
        if drop_decoys and "Decoy" in df.columns:
            df = df[pd.to_numeric(df["Decoy"], errors="coerce").fillna(0) == 0]
        if qval_max is not None and "Q.Value" in df.columns:
            df = df[pd.to_numeric(df["Q.Value"], errors="coerce") <= qval_max]
        pg_q_col_w: Optional[str] = None
        if pg_q_max is not None:
            if "Global.PG.Q.Value" in df.columns:
                pg_q_col_w = "Global.PG.Q.Value"
                df = df[pd.to_numeric(df["Global.PG.Q.Value"], errors="coerce") <= pg_q_max]
            elif "Lib.PG.Q.Value" in df.columns:
                pg_q_col_w = "Lib.PG.Q.Value"
                df = df[pd.to_numeric(df["Lib.PG.Q.Value"], errors="coerce") <= pg_q_max]
        if pg_qval_max is not None and "PG.Q.Value" in df.columns:
            df = df[pd.to_numeric(df["PG.Q.Value"], errors="coerce") <= pg_qval_max]
        df = df[df[pcol].notna() & (df[pcol].astype(str).str.strip() != "")]
        if drop_contaminants:
            df = df[~_is_contam(df[pcol])]
        if drop_decoys:
            df = df[~_is_decoy_id(df[pcol])]
        scols = [c for c in df.columns if c not in DIANN_WIDE_META_COLS]
        if not scols:
            raise ValueError(f"No sample intensity columns found in wide DIA-NN matrix {path}")
        if sample_names is not None:
            if len(sample_names) != len(scols):
                raise ValueError(f"sample_names length {len(sample_names)} != {len(scols)} wide columns")
            snames = list(sample_names)
        else:
            snames = [os.path.basename(str(c).replace("\\", "/")) for c in scols]
        _check_names(snames)
        Y = df[scols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        Y = np.where(Y > 0.0, np.log2(np.where(Y > 0.0, Y, 1.0)), np.nan)
        ok = np.any(np.isfinite(Y), axis=1)
        Y = Y[ok]
        pids = df.loc[ok, pcol].astype(str).to_numpy()
        meta = {
            "engine": "diann",
            "format": "wide_pr_matrix",
            "source_path": path,
            "n_rows_raw": n_raw,
            "n_rows_filtered": int(np.sum(ok)),
            "n_features": int(Y.shape[0]),
            "n_samples": int(Y.shape[1]),
            "n_proteins": int(len(set(pids.tolist()))),
            "sample_cols": scols,
            "pg_q_col": pg_q_col_w,
            "pg_q_max": pg_q_max,
            "quant_col": "wide_matrix",
            "use_normalised": bool(use_normalised),
            "cell_spec_keys": [],
        }
        return Y, pids, snames, None, None, {}, meta

    if rcol is None:
        raise ValueError(f"Unrecognized DIA-NN schema in {path}; missing Run/File.Name and precursor key columns")

    if drop_decoys and "Decoy" in df.columns:
        df = df[pd.to_numeric(df["Decoy"], errors="coerce").fillna(0) == 0]
    if "Q.Value" in df.columns and qval_max is not None:
        df = df[pd.to_numeric(df["Q.Value"], errors="coerce") <= qval_max]

    # Global/Library PG q-value gate (ISS-02: prevents false-discovery leakage on low-abundance proteins)
    pg_q_col: Optional[str] = None
    if pg_q_max is not None:
        if "Global.PG.Q.Value" in df.columns:
            pg_q_col = "Global.PG.Q.Value"
            df = df[pd.to_numeric(df[pg_q_col], errors="coerce") <= pg_q_max]
        elif "Lib.PG.Q.Value" in df.columns:
            pg_q_col = "Lib.PG.Q.Value"
            df = df[pd.to_numeric(df[pg_q_col], errors="coerce") <= pg_q_max]
    if "PG.Q.Value" in df.columns and pg_qval_max is not None:
        df = df[pd.to_numeric(df["PG.Q.Value"], errors="coerce") <= pg_qval_max]

    # Quantity column selection (use_normalised toggle)
    qcol_eff = quant_col
    if use_normalised and quant_col == "Precursor.Quantity" and "Precursor.Normalised" in df.columns:
        qcol_eff = "Precursor.Normalised"

    df = df[df[pcol].notna() & (df[pcol].astype(str).str.strip() != "")]
    if drop_contaminants:
        df = df[~_is_contam(df[pcol])]
    if drop_decoys:
        df = df[~_is_decoy_id(df[pcol])]
    fcol = "Precursor.Id" if "Precursor.Id" in df.columns else "Stripped.Sequence"
    qvals = pd.to_numeric(df[qcol_eff], errors="coerce")
    df = df[np.isfinite(qvals) & (qvals > 0.0)].copy()
    df["_log2_q"] = np.log2(pd.to_numeric(df[qcol_eff], errors="coerce").to_numpy(dtype=np.float64))

    df = df.dropna(subset=[rcol])
    df[rcol] = df[rcol].astype(str)
    snames = list(sample_names) if sample_names is not None else sorted(df[rcol].unique().tolist())
    piv, Y = _pivot_matrix(df, [pcol, fcol], rcol, "_log2_q", snames, aggfunc="max")
    ok = np.any(np.isfinite(Y), axis=1)
    Y = Y[ok]
    idx_ok = piv.index[ok]
    pids = idx_ok.get_level_values(0).to_numpy().astype(str)

    # Ion-level QC & CScore (coerce numeric BEFORE pivoting so non-numeric strings never trigger ASCII min/max)
    ion_qc: Optional[np.ndarray] = None
    if "PEP" in df.columns:
        m_pep = _pivot_numeric(df, [pcol, fcol], rcol, "PEP", idx_ok, snames, aggfunc="min")
        ion_qc = _nan_row_reduce(m_pep, np.nanmin)
    elif "Q.Value" in df.columns:
        m_qv = _pivot_numeric(df, [pcol, fcol], rcol, "Q.Value", idx_ok, snames, aggfunc="min")
        ion_qc = _nan_row_reduce(m_qv, np.nanmin)

    ion_cscore: Optional[np.ndarray] = None
    if "CScore" in df.columns:
        m_cs = _pivot_numeric(df, [pcol, fcol], rcol, "CScore", idx_ok, snames, aggfunc="max")
        ion_cscore = _nan_row_reduce(m_cs, np.nanmax)

    # Cell-level label-blind spectroscopic features
    cell_spec: Dict[str, np.ndarray] = {}
    for col in DIANN_SPEC_COLS:
        if col in df.columns:
            agg = "min" if ("Q.Value" in col or col == "PEP") else "max"
            cell_spec[col] = _pivot_numeric(df, [pcol, fcol], rcol, col, idx_ok, snames, aggfunc=agg)

    meta = {
        "engine": "diann",
        "format": "long_report",
        "source_path": path,
        "n_rows_raw": n_raw,
        "n_rows_filtered": len(df),
        "n_features": int(Y.shape[0]),
        "n_samples": int(Y.shape[1]),
        "n_proteins": int(len(set(pids.tolist()))),
        "quant_col": qcol_eff,
        "use_normalised": bool(use_normalised),
        "pg_q_col": pg_q_col,
        "pg_q_max": pg_q_max,
        "cell_spec_keys": list(cell_spec.keys()),
    }
    return Y, pids, snames, ion_qc, ion_cscore, cell_spec, meta


def load_spectronaut(
    path: str,
    *,
    sample_names: Optional[Sequence[str]] = None,
    qval_max: float = 0.01,
    drop_decoys: bool = True,
    drop_contaminants: bool = True,
) -> LoaderTuple:
    """Load Spectronaut parquet/TSV reports safely without fragment-row replication (ISS-03)."""
    df = _read_table(path)
    n_raw = len(df)
    cols = set(df.columns)

    # Support both underscore (parquet export) and dot (Report.tsv export)
    def _pick(*cands: str) -> Optional[str]:
        for c in cands:
            if c in cols:
                return c
        return None

    rcol = _pick("R_FileName", "R.FileName", "R_Condition", "R.Condition")
    pcol = _pick(
        "PG_ProteinGroups", "PG.ProteinGroups",
        "PG_ProteinAccessions", "PG.ProteinAccessions",
        "EG_ProteinId", "EG.ProteinId",
    )
    qvcol = _pick("EG_Qvalue", "EG.Qvalue", "FG_Qvalue", "FG.Qvalue")
    dcol = _pick("EG_IsDecoy", "EG.IsDecoy")

    # Strict quantity priority so precursor/peptide quantities are NEVER replicated across fragment rows:
    # 1. FG.Quantity (precursor) -> 2. EG.TotalQuantity (Settings) (precursor) -> 3. EG.TotalQuantity (precursor)
    # -> 4. FG.MS2Quantity / FG.MS1Quantity (precursor fallback) -> 5. PEP.Quantity (peptide) -> 6. F.PeakArea (fragment)
    q_candidates = [
        ("FG_Quantity", "precursor"),
        ("FG.Quantity", "precursor"),
        ("EG_TotalQuantity_(Settings)", "precursor"),
        ("EG.TotalQuantity (Settings)", "precursor"),
        ("EG_TotalQuantity", "precursor"),
        ("EG.TotalQuantity", "precursor"),
        ("FG_MS2Quantity", "precursor"),
        ("FG.MS2Quantity", "precursor"),
        ("FG_MS1Quantity", "precursor"),
        ("FG.MS1Quantity", "precursor"),
        ("FG_TotalPeakArea", "precursor"),
        ("FG.TotalPeakArea", "precursor"),
        ("PEP_Quantity", "peptide"),
        ("PEP.Quantity", "peptide"),
        ("F_PeakArea", "fragment"),
        ("F.PeakArea", "fragment"),
    ]
    qcol: Optional[str] = None
    quant_level: str = "precursor"
    for cand, lvl in q_candidates:
        if cand in cols:
            qcol = cand
            quant_level = lvl
            break

    # Build feature key strictly matched to quant_level
    row_keys: List[str]
    fg_id_col = _pick("FG_Id", "FG.Id")
    eg_prec_col = _pick("EG_PrecursorId", "EG.PrecursorId", "EG_ModifiedSequence", "EG.ModifiedSequence")
    fg_chg_col = _pick("FG_Charge", "FG.Charge")
    pep_seq_col = _pick("PEP_StrippedSequence", "PEP.StrippedSequence", "PEP_GroupingKey", "PEP.GroupingKey")
    frg_col = _pick("F_FrgIon", "F.FrgIon")
    frg_chg_col = _pick("F_Charge", "F.Charge")

    if rcol is None or pcol is None or qcol is None:
        raise ValueError(f"Unrecognized Spectronaut schema in {path}; columns={sorted(cols)[:20]}")

    if quant_level == "precursor":
        is_eg_quant = qcol.startswith(("EG.", "EG_"))
        if is_eg_quant and eg_prec_col is not None:
            # EG-level quantities (e.g. EG.TotalQuantity (Settings)) must deduplicate at EG level,
            # never splitting across multiple FG.Id charge/sub-group rows.
            row_keys = [pcol, eg_prec_col]
        elif fg_id_col is not None:
            row_keys = [pcol, fg_id_col]
        elif eg_prec_col is not None:
            row_keys = [pcol, eg_prec_col]
            if fg_chg_col is not None:
                row_keys.append(fg_chg_col)
        else:
            raise ValueError(f"Missing precursor key column in Spectronaut file {path}")
    elif quant_level == "peptide":
        if pep_seq_col is not None:
            row_keys = [pcol, pep_seq_col]
        elif eg_prec_col is not None:
            row_keys = [pcol, eg_prec_col]
        else:
            raise ValueError(f"Missing peptide key column in Spectronaut file {path}")
    else:  # fragment level: include FG.Charge, F.FrgIon, and F.Charge to avoid charge-state collisions
        if eg_prec_col is None:
            raise ValueError(f"Missing EG.PrecursorId column for fragment-level Spectronaut file {path}")
        row_keys = [pcol, eg_prec_col]
        if fg_chg_col is not None:
            row_keys.append(fg_chg_col)
        if frg_col is not None:
            row_keys.append(frg_col)
        if frg_chg_col is not None:
            row_keys.append(frg_chg_col)

    # Filter malformed XML <Error> rows (e.g., truncated HTTP downloads in R.FileName / PG.ProteinGroups)
    err_mask = (
        df[rcol].astype(str).str.contains(r"<error>|connectionclosedexception", case=False, regex=True, na=False)
        | df[pcol].astype(str).str.contains(r"<error>|connectionclosedexception", case=False, regex=True, na=False)
    )
    n_err = int(err_mask.sum())
    if n_err > 0:
        warnings.warn(
            f"Filtered {n_err} malformed <Error> row(s) in Spectronaut file {path}",
            UserWarning,
            stacklevel=2,
        )
        df = df[~err_mask]

    if drop_decoys and dcol is not None:
        df = df[~df[dcol].astype(str).str.lower().isin(["true", "1", "yes"])]
    if qval_max is not None and qvcol is not None:
        df = df[pd.to_numeric(df[qvcol], errors="coerce") <= qval_max]
    df = df[df[pcol].notna() & (df[pcol].astype(str).str.strip() != "")]
    if drop_contaminants:
        df = df[~_is_contam(df[pcol])]
    if drop_decoys:
        df = df[~_is_decoy_id(df[pcol])]

    qv_num = pd.to_numeric(df[qcol], errors="coerce")
    df = df[np.isfinite(qv_num) & (qv_num > 0.0)].copy()
    df["_log2_q"] = np.log2(pd.to_numeric(df[qcol], errors="coerce").to_numpy(dtype=np.float64))
    df = df.dropna(subset=row_keys + [rcol])
    df[rcol] = df[rcol].astype(str)
    for rk in row_keys:
        df[rk] = df[rk].astype(str)

    # Deduplicate (row_keys, rcol) for Y only; preserve full df for min/max QC aggregation across duplicates
    key_cols = row_keys + [rcol]
    n_before_dedup = len(df)
    dup_mask = df.duplicated(subset=key_cols, keep=False)
    n_dup_collapsed = 0
    n_nonid_groups = 0
    agg_quant = "median"
    df_q = df
    if dup_mask.any():
        dup_sub = df.loc[dup_mask, key_cols + ["_log2_q"]]
        g_span = dup_sub.groupby(key_cols, observed=True)["_log2_q"].agg(["min", "max"])
        n_nonid_groups = int(((g_span["max"] - g_span["min"]) > 1e-9).sum())
        if n_nonid_groups > 0:
            warnings.warn(
                f"Spectronaut file {path}: {n_nonid_groups} (feature, run) group(s) had non-identical "
                f"duplicate {qcol} values; aggregating with median.",
                UserWarning,
                stacklevel=2,
            )
            agg_quant = "median"
        else:
            df_q = df.drop_duplicates(subset=key_cols, keep="first")
            agg_quant = "first"
        n_dup_collapsed = int(n_before_dedup - len(df_q))

    snames = list(sample_names) if sample_names is not None else sorted(df_q[rcol].unique().tolist())
    piv, Y = _pivot_matrix(df_q, row_keys, rcol, "_log2_q", snames, aggfunc=agg_quant)
    ok = np.any(np.isfinite(Y), axis=1)
    Y = Y[ok]
    idx_ok = piv.index[ok]
    pids = idx_ok.get_level_values(0).to_numpy().astype(str)

    ion_qc: Optional[np.ndarray] = None
    if qvcol is not None:
        m_qv = _pivot_numeric(df, row_keys, rcol, qvcol, idx_ok, snames, aggfunc="min")
        ion_qc = _nan_row_reduce(m_qv, np.nanmin)

    ion_cscore: Optional[np.ndarray] = None
    sh_col = _pick("FG_ShapeQualityScore", "FG.ShapeQualityScore")
    if sh_col is not None:
        m_sh = _pivot_numeric(df, row_keys, rcol, sh_col, idx_ok, snames, aggfunc="max")
        ion_cscore = _nan_row_reduce(m_sh, np.nanmax)

    cell_spec: Dict[str, np.ndarray] = {}
    for cands in SPECTRONAUT_SPEC_COLS:
        cname = _pick(*cands)
        if cname is not None:
            agg = "min" if "qvalue" in cname.lower() else "max"
            cell_spec[cname] = _pivot_numeric(df, row_keys, rcol, cname, idx_ok, snames, aggfunc=agg)

    meta = {
        "engine": "spectronaut",
        "source_path": path,
        "n_rows_raw": n_raw,
        "n_rows_filtered": len(df_q),
        "n_error_rows_dropped": n_err,
        "n_duplicate_rows_collapsed": n_dup_collapsed,
        "n_nonidentical_dup_groups": n_nonid_groups,
        "n_features": int(Y.shape[0]),
        "n_samples": int(Y.shape[1]),
        "n_proteins": int(len(set(pids.tolist()))),
        "quant_col": qcol,
        "quant_level": quant_level,
        "row_keys": list(row_keys),
        "cell_spec_keys": list(cell_spec.keys()),
    }
    return Y, pids, snames, ion_qc, ion_cscore, cell_spec, meta


def _resolve_alphadia_primary(secondary_path: str, primary_path: Optional[str]) -> Optional[str]:
    if primary_path is not None:
        if not os.path.exists(primary_path):
            raise ValueError(f"AlphaDIA primary_path does not exist: {primary_path!r}")
        return primary_path
    d = os.path.dirname(secondary_path)
    base = os.path.basename(secondary_path)
    cands = []
    if "_secondary." in base:
        cands.append(os.path.join(d, base.replace("_secondary.", ".")))
    cands.extend([os.path.join(d, "input_file.tsv"), os.path.join(d, "precursors.tsv")])
    for c in cands:
        if os.path.abspath(c) != os.path.abspath(secondary_path) and os.path.exists(c):
            return c
    return None


def load_alphadia(
    path: str,
    *,
    sample_names: Optional[Sequence[str]] = None,
    qval_max: float = 0.01,
    drop_decoys: bool = True,
    drop_contaminants: bool = True,
    primary_path: Optional[str] = None,
    secondary_path: Optional[str] = None,
) -> LoaderTuple:
    """Load AlphaDIA input_file.tsv / precursors.tsv (or secondary wide matrix) with label-blind QC features."""
    df = _read_table(path)
    n_raw = len(df)
    has_pg = ("pg" in df.columns) or ("proteins" in df.columns)

    # Secondary wide matrix (mod_seq_charge_hash x sample runs, no protein column of its own)
    if (not has_pg) and ("mod_seq_charge_hash" in df.columns) and ("run" not in df.columns):
        resolved_pri = _resolve_alphadia_primary(path, primary_path)
        if resolved_pri is None:
            raise ValueError(
                f"AlphaDIA secondary matrix {path!r} contains 'mod_seq_charge_hash' without a protein column "
                f"('pg'/'proteins'); pass primary_path=<input_file.tsv/precursors.tsv> (or place it alongside "
                f"the secondary matrix) to map precursors to protein groups."
            )
        pri_lp = os.fspath(resolved_pri).lower()
        if pri_lp.endswith((".parquet", ".pq")):
            pri_hdr = list(pd.read_parquet(resolved_pri).columns)
        else:
            pri_sep = "," if pri_lp.endswith((".csv", ".csv.gz")) else "\t"
            pri_hdr = list(pd.read_csv(resolved_pri, sep=pri_sep, nrows=0).columns)
        pri_pcol = "pg" if "pg" in pri_hdr else ("proteins" if "proteins" in pri_hdr else None)
        if pri_pcol is None or "mod_seq_charge_hash" not in pri_hdr:
            raise ValueError(
                f"AlphaDIA primary file {resolved_pri!r} is missing 'mod_seq_charge_hash' or 'pg'/'proteins'."
            )
        usecols = ["mod_seq_charge_hash", pri_pcol]
        for extra in ("run", "decoy", "qval"):
            if extra in pri_hdr:
                usecols.append(extra)
        pri = _read_table(resolved_pri, usecols=usecols)
        if drop_decoys and "decoy" in pri.columns:
            pri = pri[pd.to_numeric(pri["decoy"], errors="coerce").fillna(0) == 0]
        if qval_max is not None and "qval" in pri.columns:
            pri = pri[pd.to_numeric(pri["qval"], errors="coerce") <= qval_max]
        pri = pri[pri[pri_pcol].notna() & (pri[pri_pcol].astype(str).str.strip() != "")]
        if drop_contaminants:
            pri = pri[~_is_contam(pri[pri_pcol])]
        if drop_decoys:
            pri = pri[~_is_decoy_id(pri[pri_pcol])]
        hash_map = (
            pri.drop_duplicates(subset=["mod_seq_charge_hash"], keep="first")
            .set_index("mod_seq_charge_hash")[pri_pcol]
            .astype(str)
        )
        scols = [c for c in df.columns if c != "mod_seq_charge_hash"]
        if not scols:
            raise ValueError(f"No sample intensity columns found in AlphaDIA secondary matrix {path!r}")
        if sample_names is not None:
            if len(sample_names) != len(scols):
                raise ValueError(f"sample_names length {len(sample_names)} != {len(scols)} secondary columns")
            snames = list(sample_names)
        else:
            snames = list(scols)
        _check_names(snames)
        mapped_pg = df["mod_seq_charge_hash"].astype(str).map(hash_map)
        keep_map = mapped_pg.notna()
        df_m = df.loc[keep_map]
        Y = df_m[scols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        Y = np.where(Y > 0.0, np.log2(np.where(Y > 0.0, Y, 1.0)), np.nan)
        # Apply run-specific primary eligibility mask when primary has a 'run' column
        # so qval/decoy-filtered (hash, run) cells are never restored from the wide matrix.
        if "run" in pri.columns:
            pri_runs = pri["run"].dropna().astype(str)
            pri_mask_df = pd.DataFrame({
                "mod_seq_charge_hash": pri.loc[pri_runs.index, "mod_seq_charge_hash"].astype(str),
                "run": pri_runs,
                "_ok": 1.0,
            }).drop_duplicates(subset=["mod_seq_charge_hash", "run"], keep="first")
            allow_piv = pri_mask_df.pivot(index="mod_seq_charge_hash", columns="run", values="_ok")
            allow_mat = allow_piv.reindex(
                index=df_m["mod_seq_charge_hash"].astype(str), columns=scols
            ).to_numpy(dtype=np.float64)
            Y = np.where(np.isfinite(allow_mat), Y, np.nan)
        ok = np.any(np.isfinite(Y), axis=1)
        Y = Y[ok]
        pids = mapped_pg.loc[keep_map].to_numpy(dtype=str)[ok]
        meta = {
            "engine": "alphadia",
            "format": "secondary_matrix",
            "source_path": path,
            "primary_path": resolved_pri,
            "n_rows_raw": n_raw,
            "n_rows_filtered": int(Y.shape[0]),
            "n_features": int(Y.shape[0]),
            "n_samples": int(Y.shape[1]),
            "n_proteins": int(len(set(pids.tolist()))),
            "sample_cols": scols,
            "cell_spec_keys": [],
        }
        return Y, pids, snames, None, None, {}, meta

    if not has_pg:
        raise ValueError(f"Unrecognized AlphaDIA schema in {path!r}; missing 'pg'/'proteins' column")
    if "run" not in df.columns or "intensity" not in df.columns:
        raise ValueError(f"Unrecognized AlphaDIA schema in {path!r}; missing 'run' or 'intensity' column")

    if drop_decoys and "decoy" in df.columns:
        df = df[pd.to_numeric(df["decoy"], errors="coerce").fillna(0) == 0]
    if qval_max is not None and "qval" in df.columns:
        df = df[pd.to_numeric(df["qval"], errors="coerce") <= qval_max]
    pcol = "pg" if "pg" in df.columns else "proteins"
    fcol = "mod_seq_charge_hash" if "mod_seq_charge_hash" in df.columns else "sequence"
    rcol = "run"
    df = df[df[pcol].notna() & (df[pcol].astype(str).str.strip() != "")]
    if drop_contaminants:
        df = df[~_is_contam(df[pcol])]
    if drop_decoys:
        df = df[~_is_decoy_id(df[pcol])]
    iv = pd.to_numeric(df["intensity"], errors="coerce")
    df = df[np.isfinite(iv) & (iv > 0.0)].copy()
    df["_log2_q"] = np.log2(pd.to_numeric(df["intensity"], errors="coerce").to_numpy(dtype=np.float64))
    df = df.dropna(subset=[rcol])
    df[rcol] = df[rcol].astype(str)
    # Keep max-intensity row per (precursor, run) for clean QC alignment
    df = df.sort_values("_log2_q", ascending=False).drop_duplicates(subset=[pcol, fcol, rcol], keep="first").copy()

    snames = list(sample_names) if sample_names is not None else sorted(df[rcol].unique().tolist())
    piv, Y = _pivot_matrix(df, [pcol, fcol], rcol, "_log2_q", snames, aggfunc="first")
    ok = np.any(np.isfinite(Y), axis=1)
    Y = Y[ok]
    idx_ok = piv.index[ok]
    pids = idx_ok.get_level_values(0).to_numpy().astype(str)

    if secondary_path is not None and fcol == "mod_seq_charge_hash":
        sec = _read_table(secondary_path)
        if "mod_seq_charge_hash" not in sec.columns:
            raise ValueError(f"AlphaDIA secondary_path {secondary_path!r} is missing 'mod_seq_charge_hash'")
        missing_runs = [s for s in snames if s not in sec.columns]
        if missing_runs:
            raise ValueError(f"AlphaDIA secondary_path {secondary_path!r} is missing run columns: {missing_runs[:10]}")
        sec_idx = sec.drop_duplicates(subset=["mod_seq_charge_hash"], keep="first").set_index("mod_seq_charge_hash")
        hashes = idx_ok.get_level_values(1).astype(str)
        Y_sec = sec_idx.reindex(index=hashes, columns=snames).apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        Y_sec = np.where(np.isfinite(Y) & (Y_sec > 0.0), np.log2(np.where(Y_sec > 0.0, Y_sec, 1.0)), np.nan)
        ok_sec = np.any(np.isfinite(Y_sec), axis=1)
        Y = Y_sec[ok_sec]
        idx_ok = idx_ok[ok_sec]
        pids = idx_ok.get_level_values(0).to_numpy().astype(str)

    ion_qc: Optional[np.ndarray] = None
    if "qval" in df.columns:
        m_qv = _pivot_numeric(df, [pcol, fcol], rcol, "qval", idx_ok, snames, aggfunc="first")
        ion_qc = _nan_row_reduce(m_qv, np.nanmin)

    ion_cscore: Optional[np.ndarray] = None
    if "score" in df.columns:
        m_sc = _pivot_numeric(df, [pcol, fcol], rcol, "score", idx_ok, snames, aggfunc="first")
        ion_cscore = _nan_row_reduce(m_sc, np.nanmax)

    cell_spec: Dict[str, np.ndarray] = {}
    for col in ALPHADIA_12_QC_COLS:
        if col in df.columns:
            cell_spec[col] = _pivot_numeric(df, [pcol, fcol], rcol, col, idx_ok, snames, aggfunc="first")

    meta = {
        "engine": "alphadia",
        "format": "primary_with_secondary" if secondary_path is not None else "long_primary",
        "source_path": path,
        "secondary_path": secondary_path,
        "n_rows_raw": n_raw,
        "n_rows_filtered": len(df),
        "n_features": int(Y.shape[0]),
        "n_samples": int(Y.shape[1]),
        "n_proteins": int(len(set(pids.tolist()))),
        "cell_spec_keys": list(cell_spec.keys()),
    }
    return Y, pids, snames, ion_qc, ion_cscore, cell_spec, meta


def _tmt_metadata(df, ok, cols, *, pd_tmt=False):
    """Return aligned optional DE arguments without changing the loader tuple."""
    names = {str(c).strip().casefold(): c for c in df}
    out = {}
    for name in ("isolation interference [%]", "isolation interference in percent",
                 "isolation interference (%)", "isolation.interference", "isolation interference", "pif", "purity"):
        if name in names:
            raw = df.loc[ok, names[name]].astype(str).str.strip()
            percent = raw.str.endswith("%", na=False).to_numpy(dtype=bool)
            values = raw.str.rstrip("%").str.replace(",", ".", regex=False)
            x = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
            finite = np.isfinite(x)
            if "%" in name or "percent" in name:
                x = x / 100
            elif np.any(finite & percent):
                if np.all(percent[finite]):
                    x = x / 100
                else:
                    scale_mask = finite & (percent | (x > 1))
                    x = np.where(scale_mask, x / 100, x)
            elif np.any(finite & (x > 1)):
                x = x / 100
            if name in ("pif", "purity"):
                x = 1 - x
            out["isolation_interference"] = np.where(finite, np.clip(x, 0, 1), 0.)
            break
    for name in ("rt", "rt in min", "rt [min]", "retention time", "retention time [min]"):
        if name in names:
            out["rt"] = pd.to_numeric(df.loc[ok, names[name]], errors="coerce").to_numpy(dtype=float)
            break
    labels = []
    for col in cols:
        match = re.search(r"\b(?:plex|mixture)[ _-]*([a-z0-9]+)", col, flags=re.I)
        if not match:
            match = re.search(r"^Reporter intensity(?: corrected)? \d+ (.+)$", col, flags=re.I)
        labels.append(match.group(1) if match else "")
    if pd_tmt or all(labels) or "isolation_interference" in out:
        out["plex_codes"] = pd.factorize(np.asarray(labels))[0].astype(np.int32)
    return out


def _expand_plexes(df, cols, y, ok, meta, samples):
    """Separate repeated reporter channels when a row identifies the plex."""
    _check_names(samples)
    if len(samples) != len(cols):
        raise ValueError("Expected one sample name per intensity column")
    field = next((c for c in df if c.strip().casefold() in _PLEX_FIELDS), None)
    if field is None or len(set(meta.get("plex_codes", ()))) > 1:
        return y, samples
    labels = df.loc[ok, field].astype("string").str.strip()
    missing = labels.isna() | labels.eq("")
    if missing.all():
        return y, samples
    if missing.any():
        raise ValueError("Incomplete row-level Plex labels for repeated channels")
    codes, levels = pd.factorize(labels)
    if len(levels) <= 1:
        return y, samples
    samples = [f"{level}:{s}" for level in levels for s in samples]
    _check_names(samples)
    meta["plex_codes"] = np.repeat(np.arange(len(levels), dtype=np.int32), len(cols))
    expanded = np.full((len(y), len(cols)*len(levels)), np.nan)
    expanded.reshape(len(y), len(levels), len(cols))[np.arange(len(y)), codes] = y
    return expanded, samples


def _fragpipe_abundance_cols(df):
    # TMT-Integrator accepts arbitrary labels. Only infer a wholly numeric panel.
    metadata = {
        "protein", "protein id", "protein accession", "protein group", "gene", "gene name",
        "description", "protein length", "organism", "length", "charge", "peptides",
        "unique peptides", "total peptides", "index", "protein existence", "peptide",
        "sequence", "modified sequence", "indistinguishable proteins", "protein description",
        "rt", "rt in min", "rt [min]", "retention time", "retention time [min]", "mass",
        "observed mass", "calculated mass", "m/z", "im", "1/k0", "pep", "purity", "pif",
        "isolation interference", "isolation interference [%]", "isolation interference (%)",
        "isolation interference in percent", "average reporter sn", "average reporter s/n",
    } | _PLEX_FIELDS
    cols = []
    for col in df:
        key = re.sub(r"[._ ]+", " ", col.strip().casefold())
        if key in metadata or re.search(r"(?:^| )(?:spectral count|score|probability)$", key):
            continue
        x = pd.to_numeric(df[col], errors="coerce")
        if not np.isfinite(x).any() or not (df[col].isna() | np.isfinite(x)).all():
            raise ValueError("Ambiguous FragPipe abundance table, specify sample_cols")
        cols.append(col)
    return cols


def load_fragpipe(
    path: str,
    *,
    sample_cols: Optional[Sequence[str]] = None,
    prefer_maxlfq: bool = False,
    drop_contaminants: bool = True,
) -> LoaderTuple:
    """Load FragPipe/MSFragger combined_ion.tsv or combined_peptide.tsv."""
    df = _read_table(path)
    n_raw = len(df)
    pcol = next((c for c in ("Protein ID", "Protein", "Protein.Group", "Protein Accession") if c in df), None)
    if pcol not in df.columns:
        raise ValueError("FragPipe requires a 'Protein ID' or 'Protein' column")
    df = df[df[pcol].notna() & (df[pcol].astype(str).str.strip() != "")]
    if drop_contaminants:
        df = df[~_is_contam(df[pcol]) & ~_is_decoy_id(df[pcol])]
        if "Protein" in df.columns:
            df = df[~_is_contam(df["Protein"]) & ~_is_decoy_id(df["Protein"])]

    if sample_cols is not None:
        scols = list(sample_cols)
    else:
        maxlfq_cols = [c for c in df.columns if c.endswith(" MaxLFQ Intensity")]
        int_cols = [c for c in df.columns if c.endswith(" Intensity") and not c.endswith("MaxLFQ Intensity")]
        scols = maxlfq_cols if (prefer_maxlfq and maxlfq_cols) else (int_cols or maxlfq_cols)
        if not scols:
            scols = ([c for c in df if re.match(r"^Reporter intensity corrected \d+", c, re.I)]
                     or [c for c in df if re.match(r"^(?:Reporter intensity \d+|Abundance[: ])", c, re.I)])
        if not scols:
            scols = [c for c in df if re.match(r"^(?:TMT[-_ ]?)?1[23]\d[NC]?(?:$|[ _-])", c)]
        if not scols and os.path.basename(path).casefold().startswith("abundance_"):
            scols = _fragpipe_abundance_cols(df)
    if not scols:
        raise ValueError("No FragPipe intensity columns found, specify sample_cols")

    _check_names(scols, "source columns")
    Y = df[scols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    Y = np.where(Y > 0.0, np.log2(np.where(Y > 0.0, Y, 1.0)), np.nan)
    ok = np.any(np.isfinite(Y), axis=1)
    Y = Y[ok]
    pids = df.loc[ok, pcol].astype(str).to_numpy()
    snames = [re.sub(r"(?: MaxLFQ)? Intensity$", "", c) for c in scols]

    tmt = _tmt_metadata(df, ok, scols)
    Y, snames = _expand_plexes(df, scols, Y, ok, tmt, snames)

    # Attach spectral count cell feature when present
    cell_spec: Dict[str, np.ndarray] = {}
    sp_cols = [f"{sn} Spectral Count" for sn in snames]
    if all(c in df.columns for c in sp_cols):
        cell_spec["spectral_count"] = df.loc[ok, sp_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)

    meta = {
        **tmt,
        "engine": "fragpipe",
        "source_path": path,
        "n_rows_raw": n_raw,
        "n_features": int(Y.shape[0]),
        "n_samples": int(Y.shape[1]),
        "n_proteins": int(len(set(pids.tolist()))),
        "sample_cols": scols,
        "cell_spec_keys": list(cell_spec.keys()),
    }
    return Y, pids, snames, None, None, cell_spec, meta


def _pick_pd_abundance_cols(columns: Sequence[str]) -> List[str]:
    """Select one exclusive Proteome Discoverer abundance column family by priority."""
    cols = list(columns)
    families = [
        lambda c: c.startswith("Abundance:"),
        lambda c: bool(re.match(r"^Abundance\s+(?:F\d+|\d+[NC]?)\b", c)),
        lambda c: bool(re.match(r"^Abundances\s*\(Normalized\)", c, flags=re.I)),
        lambda c: bool(re.match(r"^Abundances\s*\(Scaled\)", c, flags=re.I)),
        lambda c: bool(re.match(r"^Abundances\s*\(Grouped\)", c, flags=re.I)),
    ]
    for pred in families:
        matched = [c for c in cols if pred(str(c))]
        if matched:
            return matched
    # Fallback: first single parenthesized Abundances (...) family only
    first_tag: Optional[str] = None
    matched_other: List[str] = []
    for c in cols:
        m = re.match(r"^(Abundances\s*\([^)]+\))", str(c), flags=re.I)
        if m:
            tag = m.group(1).casefold()
            if first_tag is None:
                first_tag = tag
            if tag == first_tag:
                matched_other.append(c)
    return matched_other


def load_maxquant(
    path: str,
    *,
    sample_cols: Optional[Sequence[str]] = None,
    drop_contaminants: bool = True,
) -> LoaderTuple:
    """Load MaxQuant peptides.txt, evidence.txt (long), or proteinGroups.txt extracting intensities, PEP, and Score."""
    df = _read_table(path)
    n_raw = len(df)
    pcol = next(
        (c for c in ("Proteins", "Leading razor protein", "Protein IDs", "Majority protein IDs") if c in df.columns),
        None,
    )
    if pcol is None:
        raise ValueError(
            "MaxQuant requires one of 'Proteins', 'Leading razor protein', 'Protein IDs', or 'Majority protein IDs'"
        )
    df = df[df[pcol].notna() & (df[pcol].astype(str).str.strip() != "")]
    if drop_contaminants:
        for col in ("Reverse", "Potential contaminant", "Contaminant"):
            if col in df.columns:
                df = df[df[col].astype(str) != "+"]
        df = df[~_is_contam(df[pcol]) & ~_is_decoy_id(df[pcol])]

    if sample_cols is not None:
        scols = list(sample_cols)
    else:
        scols = [c for c in df.columns if c.startswith("Intensity ") and c != "Intensity"]
        if not scols:
            scols = (
                [c for c in df if re.match(r"^Reporter intensity corrected \d+", c, re.I)]
                or [c for c in df if re.match(r"^(?:Reporter intensity \d+|Abundance[: ])", c, re.I)]
            )
        if not scols:
            scols = [c for c in df.columns if c.startswith("LFQ intensity ")]
        if not scols and "Intensity" in df.columns:
            # Long-format evidence.txt
            seq_col = next((c for c in ("Modified sequence", "Sequence") if c in df.columns), None)
            rcol = next((c for c in ("Experiment", "Raw file") if c in df.columns), None)
            if seq_col is None or rcol is None:
                raise ValueError(
                    f"MaxQuant long-format file {path} requires sequence ('Modified sequence'/'Sequence') "
                    f"and run ('Experiment'/'Raw file') columns"
                )
            row_keys = [pcol, seq_col] + (["Charge"] if "Charge" in df.columns else [])
            iv = pd.to_numeric(df["Intensity"], errors="coerce")
            df = df[np.isfinite(iv) & (iv > 0.0)].copy()
            df["_log2_q"] = np.log2(pd.to_numeric(df["Intensity"], errors="coerce").to_numpy(dtype=np.float64))
            df = df.dropna(subset=row_keys + [rcol])
            df[rcol] = df[rcol].astype(str)
            for rk in row_keys:
                df[rk] = df[rk].astype(str)
            snames = sorted(df[rcol].unique().tolist())
            piv, Y = _pivot_matrix(df, row_keys, rcol, "_log2_q", snames, aggfunc="max")
            ok = np.any(np.isfinite(Y), axis=1)
            Y = Y[ok]
            idx_ok = piv.index[ok]
            pids = idx_ok.get_level_values(0).to_numpy().astype(str)
            ion_qc_l: Optional[np.ndarray] = None
            if "PEP" in df.columns:
                m_pep = _pivot_numeric(df, row_keys, rcol, "PEP", idx_ok, snames, aggfunc="min")
                ion_qc_l = _nan_row_reduce(m_pep, np.nanmin)
            ion_cs_l: Optional[np.ndarray] = None
            if "Score" in df.columns:
                m_sc = _pivot_numeric(df, row_keys, rcol, "Score", idx_ok, snames, aggfunc="max")
                ion_cs_l = _nan_row_reduce(m_sc, np.nanmax)
            meta_l = {
                "engine": "maxquant",
                "format": "long_evidence",
                "source_path": path,
                "n_rows_raw": n_raw,
                "n_rows_filtered": len(df),
                "n_features": int(Y.shape[0]),
                "n_samples": int(Y.shape[1]),
                "n_proteins": int(len(set(pids.tolist()))),
                "row_keys": list(row_keys),
                "cell_spec_keys": [],
            }
            return Y, pids, snames, ion_qc_l, ion_cs_l, {}, meta_l

    if not scols:
        raise ValueError(f"No sample 'Intensity ...' or 'LFQ intensity ...' columns found in MaxQuant file {path}")

    _check_names(scols, "source columns")
    Y = df[scols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    Y = np.where(Y > 0.0, np.log2(np.where(Y > 0.0, Y, 1.0)), np.nan)
    ok = np.any(np.isfinite(Y), axis=1)
    Y = Y[ok]
    pids = df.loc[ok, pcol].astype(str).to_numpy()
    snames = [re.sub(r"^(?:Intensity |LFQ intensity )", "", c) for c in scols]

    ion_qc: Optional[np.ndarray] = None
    if "PEP" in df.columns:
        ion_qc = pd.to_numeric(df.loc[ok, "PEP"], errors="coerce").to_numpy(dtype=np.float64)
    ion_cscore: Optional[np.ndarray] = None
    if "Score" in df.columns:
        ion_cscore = pd.to_numeric(df.loc[ok, "Score"], errors="coerce").to_numpy(dtype=np.float64)

    tmt = _tmt_metadata(df, ok, scols)
    Y, snames = _expand_plexes(df, scols, Y, ok, tmt, snames)
    meta = {
        **tmt,
        "engine": "maxquant",
        "source_path": path,
        "n_rows_raw": n_raw,
        "n_features": int(Y.shape[0]),
        "n_samples": int(Y.shape[1]),
        "n_proteins": int(len(set(pids.tolist()))),
        "sample_cols": scols,
        "cell_spec_keys": [],
    }
    return Y, pids, snames, ion_qc, ion_cscore, {}, meta


def load_proteome_discoverer(
    paths: str | Sequence[str],
    *,
    sample_names: Optional[Sequence[str]] = None,
    drop_contaminants: bool = True,
) -> LoaderTuple:
    """
    Load Proteome Discoverer output:
      - PeptideGroups.txt / PSMs.txt (TSV exported from PD)
      - OR list/path of SQLite .msf files (preserves all background proteins!)
    """
    if isinstance(paths, str):
        path_list = [paths]
    else:
        path_list = list(paths)
    if not path_list:
        raise ValueError("paths must be non-empty.")

    # Case 1: PeptideGroups.txt / PSMs.txt TSV
    if len(path_list) == 1 and not path_list[0].lower().endswith(".msf"):
        p = path_list[0]
        df = _read_table(p)
        n_raw = len(df)
        pcol = next((c for c in ("Master Protein Accessions", "Protein Accessions", "Proteins") if c in df.columns), None)
        if pcol is None:
            raise ValueError(f"No protein column found in PD PeptideGroups file {p}")
        df = df[df[pcol].notna() & (df[pcol].astype(str).str.strip() != "")]
        if drop_contaminants:
            if "Contaminant" in df.columns:
                df = df[~df["Contaminant"].astype(str).str.lower().isin(["true", "1", "+"])]
            df = df[~_is_contam(df[pcol]) & ~_is_decoy_id(df[pcol])]
        ab_cols = _pick_pd_abundance_cols(df.columns)
        if not ab_cols:
            raise ValueError(f"No 'Abundance:' / 'Abundance F*' columns found in PD file {p}")
        Y = df[ab_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        Y = np.where(Y > 0.0, np.log2(np.where(Y > 0.0, Y, 1.0)), np.nan)
        ok = np.any(np.isfinite(Y), axis=1)
        Y = Y[ok]
        pids = df.loc[ok, pcol].astype(str).to_numpy()
        snames = list(sample_names) if sample_names is not None else ab_cols
        qc_col = next(
            (c for c in ("Percolator PEP", "Qvality PEP", "PEP by Search Engine A CHIMERYS", "PEP") if c in df.columns),
            None,
        )
        ion_qc = pd.to_numeric(df.loc[ok, qc_col], errors="coerce").to_numpy(dtype=np.float64) if qc_col else None
        cs_col = next(
            (c for c in ("Percolator SVMScore", "SVMScore", "SVMScore by Search Engine A CHIMERYS") if c in df.columns),
            None,
        )
        ion_cscore = pd.to_numeric(df.loc[ok, cs_col], errors="coerce").to_numpy(dtype=np.float64) if cs_col else None
        tmt = _tmt_metadata(df, ok, ab_cols, pd_tmt=True)
        Y, snames = _expand_plexes(df, ab_cols, Y, ok, tmt, snames)
        return Y, pids, snames, ion_qc, ion_cscore, {}, {
            **tmt,
            "engine": "proteome_discoverer_tsv",
            "source_path": p,
            "n_rows_raw": n_raw,
            "n_features": int(Y.shape[0]),
            "n_samples": int(Y.shape[1]),
            "n_proteins": int(len(set(pids.tolist()))),
            "sample_cols": ab_cols,
            "ion_qc_col": qc_col,
            "ion_cscore_col": cs_col,
            "cell_spec_keys": [],
        }

    # Case 2: One or more Proteome Discoverer .msf SQLite databases
    records = []
    snames = list(sample_names) if sample_names is not None else [os.path.splitext(os.path.basename(p))[0] for p in path_list]
    _check_names(path_list, "source paths")
    _check_names(snames)
    if len(snames) != len(path_list):
        raise ValueError("Expected one sample name per input file")
    tables_seen: List[str] = []
    for p, sn in zip(path_list, snames):
        con = sqlite3.connect(p)
        try:
            tabs = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if not tables_seen:
                tables_seen = sorted(tabs)
            if "TargetPsms" in tabs:
                # PD 2.5 / 3.x SQLite schema (preserves all background proteins)
                tcols = {r[1] for r in con.execute("PRAGMA table_info(TargetPsms)").fetchall()}
                int_col = "PrecursorAbundance" if "PrecursorAbundance" in tcols else "Intensity"
                seq_col = "ModifiedSequence" if "ModifiedSequence" in tcols else "Sequence"
                pep_col = ", ps.PercolatorPEP AS PEP" if "PercolatorPEP" in tcols else ""
                svm_col = ", ps.PercolatorSVMScore AS Score" if "PercolatorSVMScore" in tcols else ""
                q_col = " WHERE ps.PercolatorqValue <= 0.01" if "PercolatorqValue" in tcols else ""
                has_parent_acc = False
                if "ParentProteinAccessions" in tcols:
                    nn = con.execute("SELECT COUNT(*) FROM TargetPsms WHERE ParentProteinAccessions IS NOT NULL AND ParentProteinAccessions != ''").fetchone()[0]
                    has_parent_acc = nn > 0
                if has_parent_acc:
                    q = (
                        f"SELECT ps.{seq_col} || '_z' || CAST(ps.Charge AS TEXT) AS Sequence, "
                        f"ps.ParentProteinAccessions AS Protein, ps.{int_col} AS Intensity{pep_col}{svm_col} "
                        f"FROM TargetPsms ps{q_col}"
                    )
                else:
                    q = (
                        f"SELECT ps.{seq_col} || '_z' || CAST(ps.Charge AS TEXT) AS Sequence, "
                        f"pr.Accession AS Protein, ps.{int_col} AS Intensity{pep_col}{svm_col} "
                        f"FROM TargetPsms ps "
                        f"JOIN TargetProteinsTargetPsms lk ON ps.WorkflowID = lk.TargetPsmsWorkflowID AND ps.PeptideID = lk.TargetPsmsPeptideID "
                        f"JOIN TargetProteins pr ON lk.TargetProteinsUniqueSequenceID = pr.UniqueSequenceID{q_col}"
                    )
                sub = pd.read_sql_query(q, con)
            elif "Peptides" in tabs and "Proteins" in tabs and "PeptidesProteins" in tabs:
                # Classic PD 1.x/2.x schema
                q = """
                SELECT pe.Sequence, pe.PeptideID, pr.Description AS Protein,
                       COALESCE(sh.TotalIntensity, 0.0) AS Intensity
                FROM Peptides pe
                JOIN PeptidesProteins pp ON pe.PeptideID = pp.PeptideID
                JOIN Proteins pr ON pp.ProteinID = pr.ProteinID
                LEFT JOIN SpectrumHeaders sh ON pe.SpectrumID = sh.SpectrumID
                """
                sub = pd.read_sql_query(q, con)
            elif "TargetPeptideGroups" in tabs and "TargetProteins" in tabs:
                # Modern PD 2.4/3.x SQLite schema (preserves all background proteins)
                pg_cols = {r[1] for r in con.execute("PRAGMA table_info(TargetPeptideGroups)").fetchall()}
                pr_cols = {r[1] for r in con.execute("PRAGMA table_info(TargetProteins)").fetchall()}
                seq_col = "Sequence" if "Sequence" in pg_cols else "ModifiedSequence"
                int_col = "Area" if "Area" in pg_cols else ("Abundance" if "Abundance" in pg_cols else ("Intensity" if "Intensity" in pg_cols else None))
                acc_col = "Accession" if "Accession" in pr_cols else ("ProteinAccession" if "ProteinAccession" in pr_cols else None)
                link_tab = "TargetPeptideGroupsTargetProteins" if "TargetPeptideGroupsTargetProteins" in tabs else None
                if int_col is not None and acc_col is not None and link_tab is not None:
                    q = f"""
                    SELECT pg.{seq_col} AS Sequence, pr.{acc_col} AS Protein, pg.{int_col} AS Intensity
                    FROM TargetPeptideGroups pg
                    JOIN {link_tab} lk ON pg.PeptideGroupID = lk.TargetPeptideGroupsPeptideGroupID
                    JOIN TargetProteins pr ON lk.TargetProteinsUniqueSequenceID = pr.UniqueSequenceID
                    """
                    sub = pd.read_sql_query(q, con)
                else:
                    # Fallback: read TargetPeptideGroups directly keeping MasterProteinAccessions (preserves background!)
                    mp_col = next((c for c in ("MasterProteinAccessions", "ProteinAccessions", "ParentProteinAccessions") if c in pg_cols), None)
                    if mp_col is None:
                        raise ValueError(f"Unsupported TargetPeptideGroups columns in {p}: {sorted(pg_cols)}")
                    if int_col is None:
                        # Try PeakArea / PrecursorAbundance
                        int_col = next((c for c in sorted(pg_cols) if any(k in c.lower() for k in ("area", "abund", "intens"))), None)
                    if int_col is None:
                        raise ValueError(f"No intensity/area column found in TargetPeptideGroups of {p}: {sorted(pg_cols)}")
                    sub = pd.read_sql_query(f"SELECT {seq_col} AS Sequence, {mp_col} AS Protein, {int_col} AS Intensity FROM TargetPeptideGroups", con)
            else:
                raise ValueError(f"Unrecognized PD .msf schema in {p}; sample tables={sorted(tabs)[:20]}")
        finally:
            con.close()

        sub["run"] = sn
        records.append(sub)

    df_all = pd.concat(records, ignore_index=True)
    df_all = df_all[df_all["Protein"].notna() & (df_all["Protein"].astype(str).str.strip() != "")]
    if drop_contaminants:
        df_all = df_all[~_is_contam(df_all["Protein"]) & ~_is_decoy_id(df_all["Protein"])]
    iv = pd.to_numeric(df_all["Intensity"], errors="coerce")
    df_all = df_all[np.isfinite(iv) & (iv > 0.0)].copy()
    df_all["_log2_q"] = np.log2(pd.to_numeric(df_all["Intensity"], errors="coerce").to_numpy(dtype=np.float64))

    piv, Y = _pivot_matrix(df_all, ["Protein", "Sequence"], "run", "_log2_q", snames, aggfunc="max")
    ok = np.any(np.isfinite(Y), axis=1)
    Y = Y[ok]
    idx_ok = piv.index[ok]
    pids = idx_ok.get_level_values(0).to_numpy().astype(str)

    ion_qc_msf: Optional[np.ndarray] = None
    if "PEP" in df_all.columns:
        m_pep = _pivot_numeric(df_all, ["Protein", "Sequence"], "run", "PEP", idx_ok, snames, aggfunc="min")
        if np.any(np.isfinite(m_pep)):
            ion_qc_msf = _nan_row_reduce(m_pep, np.nanmin)

    ion_cs_msf: Optional[np.ndarray] = None
    if "Score" in df_all.columns:
        m_sc = _pivot_numeric(df_all, ["Protein", "Sequence"], "run", "Score", idx_ok, snames, aggfunc="max")
        if np.any(np.isfinite(m_sc)):
            ion_cs_msf = _nan_row_reduce(m_sc, np.nanmax)

    meta = {
        "engine": "proteome_discoverer_msf",
        "source_paths": path_list,
        "n_files": len(path_list),
        "n_features": int(Y.shape[0]),
        "n_samples": int(Y.shape[1]),
        "n_proteins": int(len(set(pids.tolist()))),
        "cell_spec_keys": [],
    }
    return Y, pids, snames, ion_qc_msf, ion_cs_msf, {}, meta
