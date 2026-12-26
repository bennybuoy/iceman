# Standalone Base-R verification receipts

Every statistical engine in ICEMAN v0.1.0 can export a self-contained vanilla R script (`receipt.R`) that independently replays a selected feature's calculation using only stock R (`base` and `stats`). A reviewer or collaborator needs neither Python nor the `iceman` R package to audit the result.

## Quick start

### Four core fit-state engines (`de`, `csva`, `fit_unified`, `survival`)

Fit with `return_receipt_state=True` (Python) or `return_receipt_state=TRUE` (R). Capture is opt-in because receipt state retains individual measurements, fitted nuisance parameters and cohort p-values. Review disclosure risk before sharing a receipt, particularly for patient follow-up times and event indicators.

```python
import iceman

fit = iceman.de(Y, protein_ids, grp=group, csva="off", return_receipt_state=True)
script = iceman.export_r_receipt("de", fit, protein_ids[0], path="hit.R")
check = iceman.verify_r_receipt("hit.R")
print(check["log"])
assert check["passed"]
```

```r
library(iceman)

fit <- iceman_de(Y, protein_ids, group = group, csva = "off", return_receipt_state = TRUE)
script <- iceman_export_r_receipt("de", fit, protein_ids[1], file = "hit.R")
check <- iceman_verify_r_receipt("hit.R")
cat(check$log)
stopifnot(check$passed)
```

Use a unique protein ID for `de` or `csva`. Unlabelled matrices in `csva`, `fit_unified` and `survival` use zero-based string or integer IDs (`0` for the first row). Pass either the full fit object or its saved `receipt_state`. Only successfully tested features can be exported.

### Seven companion engines (`lmm`, `glmm`, `glmm_precursor`, `omnibus`, `ptm`, `tmt`, `bridge_tmt`)

Pass the engine name and its model inputs directly to the same unified exporter (`export_r_receipt` in Python, `iceman_export_r_receipt` in R), or call the named renderer (`render_glmm_r_receipt`, `render_ptm_r_receipt`, etc.). Select a tested output row with zero-based `idx` in Python or one-based `idx` in R (`tmt` indexes distinct proteins in sorted order).

```python
script = iceman.export_r_receipt("glmm", Y, X, contrast, cluster_id, idx=0, path="glmm_hit.R")
check = iceman.verify_r_receipt("glmm_hit.R")
assert check["passed"]
```

```r
script <- iceman_export_r_receipt("glmm", Y, X, contrast, cluster_id, idx = 1L, file = "glmm_hit.R")
check <- iceman_verify_r_receipt("glmm_hit.R")
stopifnot(check$passed)
```

## Replaying without ICEMAN installed

Execute any receipt with stock R and all external package paths cleared:

```sh
R_LIBS="" R_LIBS_USER="" R_LIBS_SITE="" R_DEFAULT_PACKAGES="stats" Rscript --vanilla hit.R
```

To run the full 11-engine verification gate across both Python and native R (including tamper checks on every engine):

```sh
python audits/verify_all_receipts.py
```

Keep the exact file bytes and line endings when sharing a receipt. Only execute scripts from trusted sources: `verify_r_receipt` and `iceman_verify_r_receipt` launch a fresh R process in a temporary directory, which isolates libraries and working files but is not an OS security sandbox.

## Integrity checks and tamper rejection

- **Core engines (`de`, `csva`, `fit_unified`, `survival`):** each script embeds a byte sum and a SHA-256 digest over all bytes after the first newline, covering the measurements, cohort p-values, replay model code and claimed outputs. Any edit fails the checksum before model replay, and a forged script with recalculated checksums fails the numerical assertions (`ICEMAN_REPLAY status=PASS` requires exit status 0 and every check within absolute tolerance: `1e-10` for `de` and `csva`, `1e-9` for the `de` likelihood ratio, `fit_unified` and `survival`).
- **Companion engines (`lmm`, `glmm`, `glmm_precursor`, `omnibus`, `ptm`, `tmt`, `bridge_tmt`):** each script embeds an IEEE-754 little-endian byte checksum (`seal`) over all input arrays and claims and checks recomputed values against claimed outputs (`1e-9` for `glmm` and `glmm_precursor`, `1e-10` for the remaining five engines), exiting non-zero on any mismatch or tampering.

An embedded digest detects modifications relative to the recorded digest. To authenticate provenance independently of the file itself, store the receipt SHA-256 digest separately in your study archive.

## What each receipt verifies (and what stays fixed)

All 11 receipts perform a conditional feature-level audit: cohort-wide nuisance learning (such as normalisation, global detection-curve estimation, latent factors or empirical-Bayes hyperpriors) and the p-values of other features are recorded as inputs. Each inferential receipt recomputes the selected feature's likelihood, uncertainty, degrees of freedom and p-value from scratch in Base R, substitutes that recomputed p-value into the cohort testing family, and verifies the Benjamini-Hochberg (`q_bh`) adjustment.

| Engine | Replayed in vanilla Base R | Scope boundary |
|---|---|---|
| `de` | Censored multi-precursor likelihood (16-node Gauss-Hermite, beta-binomial dropout where active), Newton full and null fits, HC2 variance and likelihood-ratio scaling, denominator df, F tail, BH and directional weighted testing (`q_dcov`). | Direct v2 hard-intensity fits; excludes soft-decoy, host-offset, legacy and nested-factor modes. |
| `csva` | Logistic-normal moment grid, augmented design fit, Fisher covariance, prior moderation, alignment uncertainty, selective measured-cell variance floor when protein thinning (`retention < 1`) is active, `joint_r2`, `signal_attenuation_ratio`, two-sided t tail and BH. | Latent factors, detection curves and alignment weights are cohort inputs. |
| `fit_unified` | Eight damped crossed-random-effect variance updates (patient and plate), censored Laplace iterations, Cholesky-whitened vs joint fixed-effect covariance, alignment propagation, measured cluster support, single t or joint F tail and BH. | Cohort pilot and latent factors are fixed; dense R solves can be memory-heavy on very large designs. |
| `survival` | Canonical patient order, exposure refit for incomplete biomarkers, working expected-Fisher information (15-node Gauss-Hermite or split 61-node Gauss-Legendre when selected), Firth-penalised profile LRT, effective events, signed root, F tail and BH. | Cohort null, detection parameters and refinement flag are inputs; upstream 121-node audit stays outside replay; status 5 rows stay excluded. |
| `lmm` | Penalised left-censored Gaussian random-intercept ML (32- or 64-node adaptive quadrature), local Satterthwaite df via observed-information differencing, two-sided t test and BH across responses. | Single random intercept with intercept, treatment and time design. |
| `glmm` | Pilot quadratic-approximation fit, adaptive-quadrature final single-group censored GLMM (logistic detection or hard limit), complete-score covariance, variance-derivative correction, t test and BH. | Single random coefficient (constant or one-column `Z`); masked rows excluded. |
| `glmm_precursor` | Precursor centring, Huber weighting, Schur solve, partial-detection polishing, sibling detection dependence and single-random-coefficient GLMM replay. | Retained, unpooled precursors; single random coefficient. |
| `omnibus` | Natural cubic spline basis reconstruction (when `spline_df` is supplied), null-space projection, censored full and restricted profile fits, moderated posterior variance, F test and BH. | Protein-level omnibus fits; discovery-weighted adjustment stays outside replay. |
| `ptm` | Joint site-and-host likelihood with shared covariance, conditional missingness, moderated variances, full and restricted profile fits, LRT, standard error, moderated df, F tail and BH. | Matched per-run site and host summaries; upstream assay summarisation stays an input. |
| `tmt` | Squared purity weighting, interference cap (`0.88`), log2 feature rollup, background, contamination fraction, effective scale, plus conditional protein total, fixed-mean mixture Jacobian and diagonal soup covariance diagnostics. | Verifies all features of one sorted protein; downstream DE fit stays outside rollup. |
| `bridge_tmt` | Panel variance-component estimation, two-arm plus pooled-reference Woodbury inverse, missing-plex handling, conditional plex-shift alignment diagnostic, contrast, normal z test and BH. | Two-arm bridge design with shared pooled reference channels. |
