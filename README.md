<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/bennybuoy/iceman/main/docs/assets/iceman_lockup_dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/bennybuoy/iceman/main/docs/assets/iceman_lockup_light.png" />
    <img alt="ICEMAN — Ion-level Censored Empirical-Bayes proteomics and MS1 XIC recovery" src="https://raw.githubusercontent.com/bennybuoy/iceman/main/docs/assets/iceman_lockup_light.png" width="760" />
  </picture>
</p>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.25655889"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25655889.svg" alt="Zenodo DOI 10.5281/zenodo.25655889" /></a>
  <a href="https://pypi.org/project/iceman-ms/"><img src="https://img.shields.io/pypi/v/iceman-ms.svg?label=PyPI&color=0f4c81" alt="PyPI iceman-ms" /></a>
  <a href="https://github.com/bennybuoy/iceman/actions/workflows/ci.yml"><img src="https://github.com/bennybuoy/iceman/actions/workflows/ci.yml/badge.svg" alt="ICEMAN CI" /></a>
  <a href="https://github.com/bennybuoy/iceman/blob/main/LICENSE"><img src="https://img.shields.io/badge/Licence-MIT-2a9d8f.svg" alt="Licence: MIT" /></a>
  <a href="https://github.com/bennybuoy/iceman#installation"><img src="https://img.shields.io/badge/SciPy-Zero%20Dependency-0f766e.svg" alt="Zero SciPy" /></a>
</p>

# ICEMAN v0.1.0

ICEMAN estimates protein abundance changes from mass spectrometry data. Its Ion-level Censored Empirical-Bayes (ICE) model uses both measured intensities and the probability of missing a peak. Python (`iceman-ms`, no SciPy) and native R (`iceman`, no Python) share 20 byte-identical ISO C99 files. OpenMP is optional. This is the initial `0.x` public research release: APIs and default statistical engines may evolve across minor releases as new methods are validated.

## Key capabilities and benchmark summary

**Standalone vanilla Base-R verification receipts across all 11 engines.** Every statistical engine in ICEMAN (`de`, `csva`, `fit_unified`, `survival`, `lmm`, `glmm`, `glmm_precursor`, `omnibus`, `ptm`, `tmt` and `bridge_tmt`) exports a self-contained `.R` replay script through `export_r_receipt` / `verify_r_receipt` (Python) and `iceman_export_r_receipt` / `iceman_verify_r_receipt` (R). A reviewer runs the script under stock `Rscript --vanilla` with all external library paths cleared (`R_LIBS="" R_LIBS_USER="" R_LIBS_SITE=""`) to replay a protein's estimation, standard error, degrees of freedom, p-value and Benjamini-Hochberg (`q_bh`) / `q_dcov` adjustment directly in Base R from the frozen preprocessed state exported by the fit (this verifies the single-feature statistical inference calculation rather than upstream vendor-file ingestion or cohort-wide nuisance estimation). Running `python audits/verify_all_receipts.py` replays all 11 engines across both Python and native R (22 live receipts when both packages are installed, max absolute difference `<= 7.91e-11`; pass `--require-native-r` to enforce both) and confirms SHA-256 tamper rejection on every engine. See the [Base-R receipts guide](https://github.com/bennybuoy/iceman/blob/main/docs/BASE_R_RECEIPTS.md).

**Prospective unseen DDA and hostile misspecified-DGP benchmarks.** On two classic DDA spike-in workflows not touched during development (`IonStar` MetaMorpheus + FlashLFQ `1.333x` to `3.0x` and `MaxQuant 2.0.1.0` Q-Exactive triple-proteome, replayable from public PRIDE/ProteoBench tables via [audits/run_unseen_dda_benchmark.py](https://github.com/bennybuoy/iceman/blob/main/audits/run_unseen_dda_benchmark.py)), pre-release locked ICEMAN `dCov` (5-fold cross-fitted directional nonparametric local-FDR covariate weighting by missingness, precursor count and intensity, reported in `q_dcov`) led all six R competitors (`limpa 1.7.0`, `msqrob2 1.14.1`, `MSstats 4.14.2`, `DEqMS 1.24.0`, `limma 4.1.5`, `MinProb + limma`) on directional F1 across **5/5 contrasts**, running `11x` to `27x` faster than `limpa` and `msqrob2` and `135x` to `268x` faster than `MSstats`. On a zero-download **35-matrix hostile misspecified-DGP suite** ([audits/run_hostile_dgp_suite.py](https://github.com/bennybuoy/iceman/blob/main/audits/run_hostile_dgp_suite.py)), ICEMAN made `0/10` false calls across both hostile global nulls (including unbalanced `±1.5 log2` sample loading shocks where `limpa` made `578` false positives and `msqrob2` made `200`) and led every workflow under extreme `70%` mixed sparsity (`52.8%` recall vs `limpa` `42.2%`, `limma` `12.4%`), while trailing `limpa` on moderate-MCAR/hard-cliff recall and losing recall under `t_3` heavy tails + `5%` gross `±4 log2` cell spikes. On `50` clinical negative-control splits from previously studied cohorts (`30` ER+ breast cancer plasma, `20` cerebrospinal fluid; replayable via [audits/run_clinical_null_benchmark.py](https://github.com/bennybuoy/iceman/blob/main/audits/run_clinical_null_benchmark.py)), ICEMAN achieved **`0/50` (`0.00%` FWER)** (tied with `proDA` and `MSstats`, ahead of `limpa` `3/50` and `msqrob2` `6/50`).

**Biobank scale.** On four simulated single-precursor cohorts of 5,000 proteins by 50,000 runs (250 million cells each), ICEMAN recovered all 500 planted changes in every cohort at `1.58%` to `4.40%` `dCov` false discovery proportion (vs `87.12%` to `88.33%` for `limma` BH), finishing in `26.38` to `34.69` seconds (ahead of `limma` on three of four paired runs). On five-precursor panels of 5,000 proteins by 10,000 runs (250 million cells), ICEMAN recovered `500/500` planted changes at `4.76%` `dCov` FDP in `124.20` seconds (`Scale2000`: `499/500` TP at `4.04%` FDP in `21.86` seconds fit time, `31.35` seconds full process; deterministic `Scale200` / `Scale2000` replay in [audits/run_biobank_and_csva_benchmark.py](https://github.com/bennybuoy/iceman/blob/main/audits/run_biobank_and_csva_benchmark.py)).

**Latent confounding, repeated visits and survival.** Censored surrogate variable analysis (`csva`) with selective Theorem 4 variance flooring achieved `0/20` null cohorts and `0.83%` FDP (mean `F1 = 0.6705`, pooled `0.6710`, ahead of `MinProb + sva + limma` at `0.6377` / `4.68%` FDP) across `40` confounded `45.7%`-MNAR simulations, `0/40` blind Alzheimer's CSF shuffles (`PXD016278`), and `100.0%` dense-module recall (`2.95%` mean FDP) when anchored on known negative controls (`control_mask`, `anchor_factors=True`), with the synthetic confounded, anchored and separated-AFT suites replayable deterministically via [audits/run_biobank_and_csva_benchmark.py](https://github.com/bennybuoy/iceman/blob/main/audits/run_biobank_and_csva_benchmark.py). Unified crossed-random-effect models (`fit_unified`) handle patients crossed with plates and natural cubic splines (`ns_basis`). Working expected-Fisher Firth accelerated failure time (`survival`) recovered finite direct estimates across `128/128` separated cases and retained `PBLD` and `ARRB1` in CPTAC-PDAC (`1/20` PDAC and `0/20` GBM outcome shuffles).

[v0.1.0 release FAFO report](https://github.com/bennybuoy/iceman/blob/main/docs/FAFO_V010.md) · [Head-to-head benchmarks](https://github.com/bennybuoy/iceman/blob/main/docs/HEAD_TO_HEAD_BENCHMARKS.md) · [Reproducible audit and benchmark scripts](https://github.com/bennybuoy/iceman/blob/main/audits/README.md) · [Base-R receipts guide](https://github.com/bennybuoy/iceman/blob/main/docs/BASE_R_RECEIPTS.md) · [Mathematical proofs](https://github.com/bennybuoy/iceman/blob/main/docs/MATHEMATICAL_PROOFS.md) · [Methods](https://github.com/bennybuoy/iceman/blob/main/docs/METHODS_AND_BENCHMARKS.md) · [CPTAC clinical re-audit](https://github.com/bennybuoy/iceman/blob/main/docs/CPTAC_CLINICAL_REAUDIT.md) · [Agent skill](https://github.com/bennybuoy/iceman/blob/main/skills/iceman/SKILL.md)

## Installation

Install the prebuilt Python package from PyPI (Python 3.10+, NumPy and pandas; zero SciPy):

```bash
pip install iceman-ms
```

Or build from source with a C99 compiler (native R is tested across R 4.4, R 4.5 and R 4.6 using the public R C API, zero `DATAPTR`):

```bash
python -m pip install .
R CMD INSTALL r/
```

Runnable paired Python and native R walkthroughs sit in [examples/](https://github.com/bennybuoy/iceman/tree/main/examples) (`01_de_and_base_r_receipts`, `02_anchored_csva_and_longitudinal`, `03_firth_aft_survival`, `04_tmt_ptm_and_loaders`). See [audits/README.md](https://github.com/bennybuoy/iceman/blob/main/audits/README.md) for all replayable verification and benchmark scripts: `python docs/verify_proofs.py` (`336` standalone checks: `187` compiled-C99, `8` shipped-runtime and `141` numerical lemma/counterexample witnesses), `python audits/verify_all_receipts.py` (all-11-engine vanilla Base-R receipts), `python audits/run_adversarial_fuzzer.py` (`282` isolated Python and native R adversarial tests), `python audits/run_parity_and_omp_audit.py` (`30` Python-R wrapper/ABI parity + `15` OpenMP determinism checks), `python audits/run_hostile_dgp_suite.py` (`35` hostile misspecified-DGP matrices), `python audits/run_biobank_and_csva_benchmark.py` (deterministic biobank, cSVA, anchored cSVA and separated AFT replays), `python audits/run_unseen_dda_benchmark.py` (`IonStar` + `MaxQuant 2.0.1.0` replay), and `python audits/run_clinical_null_benchmark.py` (clinical negative-control splits + zero-download `--smoke`).

## Quick start

These examples simulate three separate experiments. Rows are precursors for differential abundance and proteins for the other two models. Columns follow the order of the run, visit or patient metadata. The spline contrast jointly tests the time terms. The survival example uses one column per patient and an intercept-only baseline.

### Python

```python
import numpy as np
import iceman

rng = np.random.default_rng(71)

# Two groups of independent runs, three precursor rows per protein
ions = rng.normal(18, 1, (300, 16))
protein = np.repeat(np.arange(100), 3)
fit = iceman.de(ions, protein, np.repeat([0, 1], 8), return_receipt_state=True)
de, diagnostics = fit
print(de[["delta", "q_bh", "q_dcov"]].head())

# Export and verify a standalone zero-package vanilla Base-R receipt
iceman.export_r_receipt("de", fit, de.protein_id.iloc[0], path="hit.R")
print(iceman.verify_r_receipt("hit.R")["passed"])

# Repeated visits, with plates shared across patients
patient = np.repeat(np.arange(20), 4)
visit = np.tile(np.arange(4), 20)
plate = rng.permutation(np.arange(80) % 5)
X = np.column_stack([np.ones(80), iceman.ns_basis(visit, knots=[1, 2])])
Y = rng.normal(size=(32, 80))
uni = iceman.fit_unified(Y, X, patient, plate, contrast=np.eye(4)[1:])
print(uni.k_used, uni.df_test[:5], uni.q_bh[:5])

# Positive follow-up times, 1 for an event and 0 for right censoring
abundance = rng.normal(size=(10, 100))
time = rng.lognormal(size=100)
event = np.arange(100) < 65
aft = iceman.survival(abundance, time, event)
print(aft.family, aft.beta[:5], aft.q_bh[:5])
```

### Native R

```r
library(iceman)
set.seed(71)

ions <- matrix(rnorm(300 * 16, 18, 1), 300)
protein <- rep(seq_len(100), each = 3)
de <- iceman_de(ions, protein, group = rep(0:1, each = 8), return_receipt_state = TRUE)
head(de[c("delta", "q_bh", "q_dcov")])

# Export and verify a standalone zero-package vanilla Base-R receipt
invisible(iceman_export_r_receipt("de", de, de$protein_id[1], file = "hit.R"))
print(iceman_verify_r_receipt("hit.R")$passed)

patient <- rep(seq_len(20), each = 4)
visit <- rep(0:3, 20)
plate <- sample(rep(1:5, 16))
X <- cbind(1, iceman_ns_basis(visit, knots = c(1, 2)))
Y <- matrix(rnorm(32 * 80), 32)
fit <- iceman_fit_unified(Y, X, patient, plate, contrast = diag(4)[-1, ])
print(fit$k_used)
head(cbind(fit$df_test, fit$q_bh))

abundance <- matrix(rnorm(10 * 100), 10)
time <- rlnorm(100)
event <- seq_len(100) <= 65
aft <- iceman_survival(abundance, time, event)
print(aft$family)
head(cbind(aft$beta, aft$q_bh))
```

## Before fitting real data (and known statistical boundaries)

- **Scale and missing values:** Use log2 intensities for differential abundance and keep undetected values as `NaN` (Python) or `NA` (R). Avoid pre-imputing weak peaks with zeros. For longitudinal fits use residual standard deviation units, supply `limit` for censored values and set `noise` to the detection noise standard deviation. For incomplete survival data supply both logistic detection parameters, `beta0` and `beta1`.
- **One-arm-only hits (`obs_estimable` false):** When a protein is observed in only one arm and completely absent in the other, ICEMAN's censored point estimate `delta` extrapolates from the detection model (MAE `5.565` on one-arm proteins vs `0.178` to `0.210` on two-arm proteins in our unseen MaxQuant DDA audit). Interpret one-arm-only hits by direction and adjusted p-value rather than exact `delta` magnitude.
- **Gross cell outliers and heavy tails:** In hostile stress tests with Student-t(3) noise plus 5% gross `±4 log2` cell spikes, ICEMAN protected FDR (`0.00%` FP) at the cost of low sensitivity (`5.6%` recall) because its protein likelihood is Gaussian rather than cell-winsorised. On clean small-n Gaussian panels with moderate MCAR or mild hard-cliff loss, `limpa` can achieve higher recall (`~7` to `11` percentage points) at `35x` to `43x` longer runtime.
- **Variable column-load single-cell experiments:** Set `load_shock_guard="auto"` (reducing single-cell mean `dCov` FDP from `12.02%` to `4.48%` without coordinates, and `2.88%` with ion coordinates).
- **Keep `csva="off"` as default for differential abundance:** Broad biological pathways spanning many principal components can be absorbed by blind factor adjustment. Model known centre or batch effects explicitly, or supply pre-specified negative controls (`control_mask`, `anchor_factors=True`) and compare with `k_max=0`. Kinase attribution remains outside `v0.1.0` (see [Proposition 9](https://github.com/bennybuoy/iceman/blob/main/docs/MATHEMATICAL_PROOFS.md#proposition-9-the-pareto-bound-for-marginal-linear-kinase-contrasts) and [FAFO_V010.md](https://github.com/bennybuoy/iceman/blob/main/docs/FAFO_V010.md)).

ICEMAN also supports precursor mixed models (`glmm_precursor`), joint contrasts (`omnibus`), multiplexed TMT experiments (`rollup_tmt_psms`, `bridge_tmt`), matched site-vs-host PTM analysis (`ptm`) and raw MS1 extracted ion chromatograms (`run_xic_recovery`, Python). Both languages read DIA-NN, FragPipe, MaxQuant, Spectronaut and Proteome Discoverer TMT exports, and R includes optional Bioconductor (`SummarizedExperiment` and `QFeatures`) adapters.

## Development & AI orchestration provenance

Ben Kamholtz conceived, directed and takes full responsibility for ICEMAN v0.1.0, setting all statistical requirements, failure gates and release decisions. The C99 engine, Python and native R wrappers, mathematical proofs and audit suites were built and stress-tested under his direction through a multi-model AI orchestration workflow across Google Gemini (Carbon, Neon and Helium), OpenAI Codex (`gpt-6.3-astra`, read-only mathematical and code review) and Mistral 5 (`mistral-5-0-flash`, adversarial fuzzing, blind skill testing and pre-release audit).

Verification in this repository is automated and reproducible from source (`336` proof checks in `docs/verify_proofs.py`: `187` compiled-C99, `8` shipped-runtime and `141` numerical lemma/counterexample witnesses; standalone vanilla Base-R receipts across all 11 engines; `30`-case Python-R wrapper/ABI parity checks across the shared C99 sources; `15`-case OpenMP determinism checks; `282` isolated adversarial fuzzer runs; `13` native C ASan/UBSan/LSan sanitizer suites; and runnable benchmark replay scripts in `audits/`). All benchmarks and verification scripts were authored and run by the project team; independent third-party evaluation on new external cohorts remains welcome.

## Author

Ben Kamholtz, B Biomedical Science (Advanced Medical Research), Master of Teaching (Secondary) — [www.whetstone.com.au](https://www.whetstone.com.au).

## Licence

[MIT Licence](https://github.com/bennybuoy/iceman/blob/main/LICENSE).
