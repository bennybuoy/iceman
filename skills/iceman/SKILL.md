---
name: iceman
description: Analyse mass spectrometry proteomics with ICEMAN in Python or native R. Use for censored LFQ or DIA intensities, negative controls, repeated visits, survival screens, TMT reporters, matched modification sites, MS1 recovery or Base R replay.
---

# ICEMAN for proteomics

Start with the biological question and the unit of replication. A precursor measures a protein. A visit belongs to a patient. A pooled reference connects plexes. None of these creates another independent patient.

## Setup, CLI, and examples

Install from a checkout with `python -m pip install .` (Python 3.10+, NumPy, pandas; PyArrow for Parquet; zero SciPy) or `R CMD INSTALL r` (native C library). Import as `import iceman as ice` in Python and `library(iceman)` in R. Record package version via `ice.__version__` (Python) or `as.character(packageVersion("iceman"))` / `iceman_version()` (R).

CLI for standard vendor-report DE (auto-detects or takes `--sample-col` for metadata alignment, and forwards loader QC surfaces and TMT `isolation_interference`/`rt`/`plex_codes` automatically):

```sh
iceman de --engine <diann|spectronaut|alphadia|fragpipe|maxquant|pd> \
  --input report.tsv --metadata meta.tsv --formula "~ group" \
  --contrast "group[B] - group[A]" --output de_out.tsv
```

In a source checkout, run self-contained examples from the repository root (`python examples/01_de_and_base_r_receipts.py` or `Rscript --vanilla examples/01_de_and_base_r_receipts.R`):

| Question | Python | Native R |
|---|---|---|
| Which proteins change? | [01](../../examples/01_de_and_base_r_receipts.py) | [01](../../examples/01_de_and_base_r_receipts.R) |
| Could adjustment remove signal? How do trajectories differ? | [02](../../examples/02_anchored_csva_and_longitudinal.py) | [02](../../examples/02_anchored_csva_and_longitudinal.R) |
| Is baseline abundance associated with time to an event? | [03](../../examples/03_firth_aft_survival.py) | [03](../../examples/03_firth_aft_survival.R) |
| How do I import files, pool reporters or adjust for a host? | [04](../../examples/04_tmt_ptm_and_loaders.py) | [04](../../examples/04_tmt_ptm_and_loaders.R) |

## Check the inputs

1. Record patients per arm, samples per patient, plate and plex balance, missing fractions by arm, and retained protein counts. Align sample columns to metadata explicitly; reject duplicate run names and missing IDs.
2. Supply precursor rows `Y` with one protein ID per row (`protein_ids` / `protein_id`), or protein summary rows `Y` for protein-level engines. Columns are samples in design order. Use log2 intensities with `NaN` (Python) or `NA` (R) for missing cells; raw linear intensities (`> 500`) are rejected by `de()`. Keep TMT PSM reporters linear only for `rollup_tmt_psms`. Avoid double normalisation and zero-filling weak signals.
3. For plain pre-normalised log2 TSV/CSV matrices, load `(Y, ids)` directly as a float matrix (`na.strings = c("", "NA")` in R so blank cells become `NA`, then `as.matrix(...)`).
4. Give `X` (or `design_matrix`) one row per sample, include the intercept, and verify full rank. State which arm is coded `1`: for `[1, arm]`, contrast `[0, 1]` / `c(0, 1)` estimates arm `1` minus arm `0`. Use independent rows in `L` (`k x p`) for joint tests, and re-check rank among observed samples for sparse features.
5. For longitudinal splines, `ns_basis(visit, knots=...)` / `iceman_ns_basis(visit, knots=...)` returns `length(knots) + 1` columns (e.g. 2 interior knots give 3 columns, excluding intercept). Build the arm-by-trajectory design and interaction selector `L` explicitly:
   - Python: `B = ice.ns_basis(visit, knots=[1, 2])`; `X = np.column_stack((np.ones(N), arm, B, arm[:, None] * B))`; `L = np.eye(X.shape[1])[-B.shape[1]:]`
   - R: `B <- iceman_ns_basis(visit, knots=c(1, 2))`; `X <- cbind(1, arm, B, arm * B)`; `L <- diag(ncol(X))[(ncol(X) - ncol(B) + 1):ncol(X), , drop=FALSE]`

## Choose a model

All calls below use exact formal argument names so positional and named calls both work verbatim. Use `import iceman as ice` in Python and `library(iceman)` in R.

| Analysis | Python | Native R |
|---|---|---|
| Precursor DE (baseline) | `ice.de(Y, protein_ids, grp=group, csva="off")` | `iceman_de(Y, protein_id, group=group, csva="off")` |
| Precursor DE (GLM / QC / TMT) | `ice.de(Y, protein_ids, design_matrix=X, contrast=v, ion_qc=ion_qc, ion_cscore=ion_cscore, cell_spec_features=cell_spec_features, isolation_interference=iso, plex_codes=plex)` | `iceman_de(Y, protein_id, design_matrix=X, contrast=v, ion_qc=ion_qc, ion_cscore=ion_cscore, cell_spec_features=cell_spec_features, isolation_interference=iso, plex_codes=plex)` |
| Blind censored surrogate variable analysis (cSVA) | `ice.csva(Y, design_matrix, contrast, mode="auto")` | `iceman_csva(Y, design_matrix, contrast, mode="auto")` |
| Anchored cSVA (negative controls) | `ice.csva(Y, design_matrix, contrast, control_mask=mask, anchor_factors=True)` | `iceman_csva(Y, design_matrix, contrast, control_mask=mask, anchor_factors=TRUE)` |
| Natural spline columns (`x` = visit) | `B = ice.ns_basis(x, knots=[1, 2])` | `B <- iceman_ns_basis(x, knots=c(1, 2))` |
| Crossed longitudinal (patient x plate) | `ice.fit_unified(Y, X, patient, plate, contrast=L, limit=lod, noise=sd, k_max=0)` | `iceman_fit_unified(Y, X, patient, plate, contrast=L, limit=lod, noise=sd, k_max=0)` |
| Firth-AFT survival | `ice.survival(Y, time, status, X, beta0=a, beta1=b, ceiling=h)` | `iceman_survival(Y, time, status, X, beta0=a, beta1=b, ceiling=h)` |
| Single protein random intercept | `ice.lmm(Y[0], design, cluster_id, limit=lod)` | `iceman_lmm(Y[1, ], design, cluster_id, limit=lod)` |
| Censored mixed model (proteins) | `ice.glmm(Y, design_matrix, contrast, cluster_id, limit=lod)` | `iceman_glmm(Y, design_matrix, contrast, cluster_id, limit=lod)` |
| Normalised precursors, 1 cluster factor | `ice.glmm_precursor(Y, protein_ids, design, contrast, cluster_ids)` | `iceman_glmm_precursor(Y, protein_ids, design, contrast, cluster_ids)` |
| Joint F test (independent samples) | `ice.omnibus(Y, design, contrast_matrix)` | `iceman_omnibus(Y, design, contrast_matrix)` |
| Joint PTM stoichiometry (matched global assay) | `ice.ptm(Y_site, site_ids, grp=group, Y_global=H, global_protein_ids=hosts, host_protein_ids=mapping, joint=True)` | `iceman_ptm(Y_site, site_ids, group=group, Y_global=H, global_protein_ids=hosts, host_protein_ids=mapping, joint=TRUE)` |
| IsoPure TMT PSM rollup | `Y, ids, iso = ice.rollup_tmt_psms(reporters, protein_ids, feature_ids, isolation_interference, plex_codes=plex)` | `tmt <- iceman_rollup_tmt_psms(reporters, protein_ids, feature_ids, isolation_interference, plex_codes=plex)` |
| Bridge TMT (2 clinical arms + pool) | `ice.bridge_tmt(Y, design_matrix, contrast, plex_codes, is_bridge)` | `iceman_bridge_tmt(Y, design_matrix, contrast, plex_codes, is_bridge)` |

## Return shapes and key columns

| Engine | Python return | Native R return | Key columns / fields |
|---|---|---|---|
| `de` | `(DataFrame, diag_dict)` | `data.frame` + `attr(fit, "diag")` | `protein_id` (one row per unique protein aggregated from precursor rows), `delta`, `se`, `lrt`, `df_use`, `p_bh` (raw LRT p; no plain `p` in Python), `q_bh`, `p_dcov`, `q_dcov`, `obs_estimable`, `status`; `diag`: `engine`, `load_shock_warning`, `load_shock_active`, `load_shock_c`, `load_shock_mp_ratio`, `receipt_state` |
| `csva` | `(DataFrame, diag_dict)` | `list($df, $diag)` | `df`: `protein_id`, `delta`, `se`, `df`, `t_stat`, `p_bh` (raw p), `q_bh` (no `q_dcov`), `n_obs`, `status`; `diag`: `k_hat`, `joint_r2`, `absorption_risk`, `signal_attenuation_ratio`, `warning` |
| `survival` | `SurvivalResult` object | Flat named `list` (no `$df` table!) | `.beta`/`$beta`, `.se`/`$se`, `.lrt`/`$lrt`, `.df`/`$df` (degrees-of-freedom vector, not a data.frame), `.p`/`$p`, `.q_bh`/`$q_bh` (no `q_dcov`), `.d_obs`/`$d_obs`, `.d_eff`/`$d_eff`, `.status`/`$status`, `.family`/`$family` |
| `fit_unified` | `UnifiedResult` object | Named `list` | `.beta`/`$beta`, `.se`/`$se`, `.stat`/`$stat`, `.df_test`/`$df_test` (denominator df of joint F test; numerator df is `rank(L)`), `.p`/`$p`, `.q_bh`/`$q_bh` (no `q_dcov`), `.k_used`/`$k_used`, `.status`/`$status`, `.joint_r2`/`$joint_r2`, `.absorption_risk`/`$absorption_risk` |
| `ptm` | `(DataFrame, diag_dict)` | `data.frame` + `attr(res, "diag")` | `protein_id` (site IDs), `host_protein_id`, `delta`, `se`, `df_use`, `lrt`, `p_bh`, `q_bh`, `p_dcov`, `q_dcov`, `obs_estimable`, `status` |
| `rollup_tmt_psms` | 3-tuple `(Y_log2, protein_ids, iso_dict)` | `list($Y, $protein_id, $plex_codes, $isolation_interference)` | Note singular `$protein_id` in R. Pass `iso_dict` / `tmt$isolation_interference` and `plex_codes` into `de()` |
| `lmm` / `glmm` / `glmm_precursor` / `omnibus` / `bridge_tmt` | `lmm`: `dict(theta, contrasts, order)`; `glmm` & `bridge_tmt`: `(DataFrame, diag)`; `glmm_precursor`: `GlmmResult(.table, .diagnostics)`; `omnibus`: `OmnibusResult` (`.to_frame()`) | `lmm`: `list($theta, $contrasts, $order)`; `glmm`: `list($df, $diag)`; `glmm_precursor`: `list($table, $diagnostics)`; `omnibus` & `bridge_tmt`: `data.frame` + `attr` | `glmm`: `p_bh`, `q_bh`; `glmm_precursor`: `beta`, `p_value`, `q_value`; `omnibus`: `F_stat`, `df1`, `df2`, `p_value`, `q_bh`, `q_dcov`, `valid`; `bridge_tmt`: `delta`, `p_bh`, `q_bh`, `q_dcov`, `status` |

## Interpret the fit

- **Differential abundance and `load_shock_guard`.** Keep `csva="off"` and `load_shock_guard="off"` as the default baseline (protects bulk sensitivity, biobank speed, and Base-R receipts). Accepted guard values are `"off"`, `"auto"`, and `"on"`. For `6 <= N <= 256` with multi-precursor proteins, ICEMAN still computes `load_shock_warning` automatically (with triple coherence `load_shock_c`, Marchenko-Pastur spike ratio `load_shock_mp_ratio`, and `load_shock_active`): a `True` warning with `load_shock_active=False` is diagnostic only. For variable-load single-cell or sub-nanogram DIA runs, opt into `load_shock_guard="auto"` (or `"on"` for confirmed severe load shocks), ideally paired with per-precursor `rt`, `im`, and `charge` vectors. Active post-fit adjustment (`load_shock_active=True`) disables single-protein Base-R DE receipts. For one-arm-only proteins (`obs_estimable` false), interpret direction and significance rather than exact `delta` magnitude. Compare `q_bh` with `q_dcov` (directional nonparametric local FDR weighted column) and preselect one reporting threshold; never pick the smaller q-value per protein.
- **Controls and cSVA.** Preselect known nulls independently of the contrast. Passing `control_mask` alone enables `anchor_align`; adding `anchor_factors=True`/`TRUE` restricts factor learning to controls too (needs at least 50 screened controls). Match mask order to protein rows (or sorted retained proteins for `de(..., csva=...)`). Controls receive `p_bh = 1` only when `control_mask` is supplied (in blind `mode="auto"`, controls are tested normally). In cSVA, `status == 1` covers both masked controls and untestable sparse rows (both receive `p_bh = 1`). Inspect `k_hat`, `joint_r2`, `absorption_risk` (`True` when `joint_r2 >= 0.10`), and `signal_attenuation_ratio` (fraction of RMS signal removed; `NaN` means insufficient baseline signal). Compare against `k_max=0` and disclose any shift in calls.
- **Visits, splines, and mixed models.** Build spline columns from visit times via `ns_basis` / `iceman_ns_basis`. For censored `fit_unified`, supply calibrated `limit` and `noise` (SD); check per-protein `df_test` (denominator df; numerator df is `rank(L)`). `fit_unified` status `0` = converged, `1` = looser convergence, negative = masked (`p = 1`). For `lmm`, `design` must have 3 columns in exact order `[intercept, treatment, time]`. For fixed-threshold `lmm` or `glmm`, encode measurements at or below `limit` as `NaN`/`NA` before fitting.
- **Survival.** Supply one baseline column per patient, positive follow-up `time`, and binary `status` (`1` = observed event). Cohorts with fewer than `max(40, 8 * ncol(X))` events stop with an `AF_EVENTS` error. Missing abundances require calibrated detection parameters `ceiling * logistic(beta0 + beta1 * abundance)` on the fitted scale. Check `family`, `status`, `d_obs`, and `d_eff`. Status `0` = success; status `5` excludes rows with `d_obs < 15`, `d_eff < 20`, or `d_eff <= ncol(X)` from BH. Positive `beta` means longer log time. Treat separated markers as exploratory even when estimates are finite.
- **Sites (PTM).** Align global assay columns identically to site columns and map each site to its host (`host_protein_ids`). Interpret `delta` as stoichiometry change relative to host abundance. Kinase attribution remains out of scope: a site change alone cannot identify the responsible kinase.
- **TMT.** For `rollup_tmt_psms`, pass linear reporter intensities (`<= 2^500`), one interference fraction in `[0, 1]` per PSM, and `plex_codes`; the caller must set channels outside a PSM's acquired plex to `NaN`/`NA` (acquisition masks are not inferred). Pass the returned interference profile and `plex_codes` into `de()` / `iceman_de()`. For `bridge_tmt`, supply log2 protein summaries, `plex_codes`, binary `is_bridge`, and a `contrast` equal to the difference between the two clinical design rows.

## Load vendor exports and recover MS1 XIC

All vendor loaders automatically log2-transform positive intensities, set `<= 0` to `NaN`/`NA`, drop all-missing rows, and filter contaminants/decoys by default. Exception: for TMT PSM rollup, `iceman_read_pd_tmt` in R also exposes linear `$reporters` (and `$rollup_args` for `do.call(iceman_rollup_tmt_psms, pd$rollup_args)`).

| Source | Python | Native R |
|---|---|---|
| DIA-NN | `ice.load_diann(path)` | `iceman_read_diann(path)` |
| MaxQuant | `ice.load_maxquant(path)` | `iceman_read_maxquant(path)` |
| FragPipe | `ice.load_fragpipe(path)` | `iceman_read_fragpipe(path)` |
| Spectronaut | `ice.load_spectronaut(path)` | `iceman_read_spectronaut(path)` |
| Proteome Discoverer | `ice.load_proteome_discoverer(path)` | `iceman_read_pd_tmt(path)` |
| AlphaDIA | `ice.load_alphadia(path)` | Load prepared log2 matrix and pass to `iceman_de` |

- **Python** returns a 7-tuple `(Y, protein_ids, sample_names, ion_qc, ion_cscore, cell_spec_features, meta)`: `ion_qc` (lower = better, e.g. PEP/Q-value), `ion_cscore` (higher = better, e.g. CScore/Score), `cell_spec_features` (dict of `(M, N)` QC matrices, `{}` if absent), and `meta` (filtering stats plus optional `isolation_interference`, `rt`, `plex_codes`). Pass them straight into `ice.de(Y, protein_ids, grp=group, ion_qc=ion_qc, ion_cscore=ion_cscore, cell_spec_features=cell_spec_features)`.
- **Native R** returns a list with `$Y`, `$protein_ids`, `$samples`, `$ion_qc`, `$ion_cscore`, `$cell_spec_features`, `$rt`, `$im`, `$charge` (plus `$isolation_interference` and `$plex_codes` on wide/TMT tables). For log2 Bioconductor assays use `iceman_de_se(se, protein_col="protein_id", group=group)` or `iceman_de_qfeatures(qf, i=1L, protein_col="protein_id", group=group)`.
- **MS1 XIC recovery (Python interface to native C99 `libiceman_xic`; not in the R package).** Match mzML files to Sage run names and preserve occupied peaks:

```python
sage = ice.load_sage_for_xic(path)
xic = ice.run_xic_recovery(files, sage, occupied_peaks=sage["occupied_peaks"], quantify_anchors=True)
```

`load_sage_for_xic` provides the anchor matrix `"Y_hard"`, `"occupied_peaks"`, `"pids"`, and `"run_names"`. `run_xic_recovery` returns a `dict` with keys `"Y_recovered"` (full recovered log2 matrix, also aliased as `"Y_t1_plus_raw_xic"`), `"prov"` (per-cell provenance code matrix, also `"prov_xic"`), `"pids"`, `"run_names"`, `"c_scale"`, `"alignment"`, and `"diag_xic"`. For native R, pass `xic["Y_recovered"]`, `xic["pids"]`, and aligned `xic["run_names"]` to `iceman_de`. Compare `xic["Y_recovered"]` against `sage["Y_hard"]` and report recovered cell counts from `xic["diag_xic"]`.

## Verify a result (Base-R receipts)

All 11 ICEMAN engines export self-contained vanilla Base-R receipts via `ice.export_r_receipt(engine, ..., path="receipt.R")` (Python) and `iceman_export_r_receipt(engine, ..., file="receipt.R")` (R):

- **Core engines (`"de"`, `"csva"`, `"fit_unified"`, `"survival"`):** run the fit with `return_receipt_state=True` (Python) or `return_receipt_state=TRUE` (R), then pass the **full return value** `(engine, fit, feature_id)` (in Python, pass the full `(df, diag)` tuple for `de`/`csva`, not just the DataFrame). Core receipts embed SHA-256 tamper verification and print a per-quantity table plus `ICEMAN_REPLAY status=PASS|FAIL max_abs=... checks=N`. For `"de"`, `feature_id` is a tested `protein_id` string (requires `csva="off"` and no active post-fit adjustment). For bare-matrix `"csva"`, `"fit_unified"`, or `"survival"` without row names / DataFrame index, `feature_id` is the 0-based positional string `"0".."G-1"` (or the row name if present).
- **Companion engines (`"lmm"`, `"glmm"`, `"glmm_precursor"`, `"omnibus"`, `"ptm"`, `"tmt"`, `"bridge_tmt"`):** pass the engine's inputs directly plus `idx` (0-based `idx=0` in Python; **1-based `idx=1L` in R**). Companion receipts embed a numeric input checksum seal and print `PASS <engine> max_abs_diff=...`. For `"tmt"`, `idx` selects a sorted unique protein and verifies IsoPure rollup math only (export a `"de"` receipt to verify TMT DE statistics). For `"ptm"`, receipts verify the default `joint=True`/`TRUE` fit (`joint=False`/`FALSE` is unsupported).

```python
fit = ice.de(Y, ids, grp=group, csva="off", return_receipt_state=True)
ice.export_r_receipt("de", fit, "P000", path="receipt_P000.R")
check = ice.verify_r_receipt("receipt_P000.R")
assert check["passed"], check["log"]
# Companion example (0-based idx; ptm verifies joint=True):
ice.export_r_receipt("ptm", S, sites, group, Y_global=H, global_protein_ids=hosts,
                     host_protein_ids=mapping, joint=True, idx=0, path="receipt_ptm.R")
```

```r
fit <- iceman_de(Y, ids, group=group, csva="off", return_receipt_state=TRUE)
iceman_export_r_receipt("de", fit, "P000", file="receipt_P000.R")
check <- iceman_verify_r_receipt("receipt_P000.R")
stopifnot(check$passed)
# Companion example (1-based idx; ptm verifies joint=TRUE):
iceman_export_r_receipt("ptm", S, sites, group, Y_global=H, global_protein_ids=hosts,
                        host_protein_ids=mapping, joint=TRUE, idx=1L, file="receipt_ptm.R")
```

- **Return keys and trust boundary.** `verify_r_receipt` / `iceman_verify_r_receipt` returns `passed`, `max_abs`, `checks` (integer check count), `status`, and `log` (core replay FAILs preserve `max_abs` and `checks`; core SHA-256/byte-sum tamper errors or companion failures return `None`/`NA` and `0`; `log` holds the full output). It executes R directly and is **not a sandbox**: inspect untrusted scripts before running them, and keep receipts private because they contain individual measurements and cohort p-values.
- **Standalone replay and checkout gates:**

```sh
R_LIBS="" R_LIBS_USER="" R_LIBS_SITE="" R_DEFAULT_PACKAGES="stats" Rscript --vanilla receipt_P000.R
python docs/verify_proofs.py      # checkout math proofs (require 100%)
python audits/verify_all_receipts.py  # full 11-engine Python + R gate
```

Record `iceman` version, engine, `feature_id`/`idx`, adjustment method, replay `max_abs`, and exit status. Stop on any mismatch, inspect `log` for the failing metric, and retain original inputs and fit for investigation.
