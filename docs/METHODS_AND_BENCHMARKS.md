# ICEMAN v0.1.0 methods and benchmarks

## Shared C99 implementation

The Python package uses `ctypes` and R uses `.Call`. We compared SHA-256 hashes for the files below in [native](../native/) and [r/src](../r/src/). All **20/20** pairs matched byte for byte. The Python MS1 chromatogram library (`iceman_xic.c`) and R interface (`iceman_r_bridge.c`) are separate. Memory figures use decimal SI units (1 MB = 10^6 bytes and 1 GB = 10^9 bytes).

| Shared file | Role |
|---|---|
| `iceman_ice.c` | Ion profiles, detection curves, empirical Bayes moderation and censored likelihood |
| `iceman_moments_v41.h` | Centred observed summaries and Chebyshev integration weights |
| `iceman_profile_v41.h` | Profiled Huber scores and semismooth Newton steps |
| `iceman_v4.c` | Unified and survival entry points, support checks and output assembly |
| `iceman_v4.h` | C interface declarations for the v4 models |
| `iceman_ortho_norm_v4.h` | Orthogonal run shifts, dispersion and sparse calibration |
| `iceman_ortho_score_v4.h` | Run influence, leverage and sandwich variance |
| `iceman_unified_v4.h` | Random-effect whitening, crossed fits and factor alignment |
| `iceman_aft_v4.h` | Censored-exposure survival likelihood, Firth profile and numerical integration |
| `iceman_inference_v2.h` | Variance moderation, covariate weights and multiple testing |
| `iceman_csva_v3.h` | Censored factor scores, loadings and measured-design variance floor |
| `iceman_woodbury_v2.h` | Factorised generalised least squares |
| `iceman_lmm_v2.h` | Random-intercept linear mixed models |
| `iceman_glmm_v3.h` | Censored mixed models for protein profiles |
| `iceman_glmm_precursor_v31.h` | Precursor-level censored mixed models |
| `iceman_omnibus_v31.h` | Joint contrast tests |
| `iceman_isopure_v2.h` | TMT co-isolation covariance |
| `iceman_bridge_tmt_v3.h` | Reference channels and plex effects |
| `iceman_joint_ptm_v2.h` | Site contrasts conditional on host abundance |
| `iceman_wposs_v2.h` | Variable-load protection |

## Orthogonal-ICE v4

**Normalisation.** Above 128 runs, the default large-sample path forms preliminary protein profiles and a consensus run shift `s`. For ordinary label-free inputs, relative centring removes the observed run medians before profile construction. In `ice_ortho_norm`, let `Q` span the design in canonical run order, starting with the constant vector. Keep the component `s_perp = s − Q Qᵀs`. Estimate the other, non-constant components from how the proteins vary along each design direction. This separates variation outside the design from shifts that could mimic a group difference.

For each eligible protein, regress its measured profile minus `s_perp` on the corresponding rows of `Q`. Require at least half the runs, more observations than coefficients, full measured rank and residual variation. If any protein has multiple precursors, require at least two per contributing protein. An all-singleton table can use all otherwise eligible profiles. With fewer than three usable profiles, or an incompatible design space, retain the incoming shift. The allocation checks the entire workspace against the maximum addressable number of doubles.

The shortest half of the coefficient sample gives a starting mode for each direction. Gaussian kernel updates use a bandwidth at least 1.35 times the protein’s standard error, followed by shrinkage towards zero using the estimated mode variance. Add the modal components to `s_perp`. A broad directional biological response can move that mode.

**Dispersion.** For unweighted unit two-arm contrasts without an offset and at least five runs per arm, estimate truncation from each observed arm mean μ. With probit intercept a, slope b and preliminary variance s², set `c = b²s²`, `z = −(a + bμ)/√(1+c)` and `r = φ(z)/Φ(−z)`. Divide the variance by the observed-run mean of `max(0.55, 1 − c r(r−z)/(1+c))` before moderation. This approximates selection on a protein summary.

**Run scores.** Above 28 runs and 25 residual degrees of freedom ν, the last row of inverse information projects each run’s score onto the contrast, giving influence u. Local curvature gives leverage h by a trace against the same inverse. The shared ascertainment term contributes to the score. For model variance V, use

```text
S = sum over runs of u² / max(1e-8, 1 − max(0, h))
V_new = V + (ν − 25)/(ν + 25) × max(0, S − V)
LR_new = LR × V/V_new
```

This step can only increase variance. The separate sparse adjustment can move it in either direction.

**Missingness and weighting.** At 500 or more proteins and 100 or more runs, dCov estimates the central null scale in thirds of the missing fraction. Fewer than 30 training values in a bin trigger a pooled estimate. Both training and lookup map non-finite fractions to bin zero and clamp finite inputs to [0, 1] before integer conversion.

For two-arm fits the sparse rule uses five folds. When the training tail above absolute likelihood root 3 is directionally imbalanced, it estimates scale from the opposite sign among proteins missing at least two thirds of values. The absolute imbalance must exceed `√(2 log(G) × tail count)` for G proteins, with at least 100 eligible training observations of the selected sign. The second moment is capped at 9, corrected for the normal expectation and shrunk towards unit scale with weight equivalent to 200 observations. The held-out standard error is multiplied by the scale and the squared root divided by its square. These are empirical choices developed on the smaller Scale panels.

## Large two-group studies

[Theorem 7](MATHEMATICAL_PROOFS.md#theorem-7-centred-sufficient-statistics-and-chebyshev-quadrature-for-large-cohorts) separates two operations that have different error properties.

**Measured runs.** With one ion and constant variance, each arm needs only its count n, mean and centred sum of squares S. At trial mean μ, the residual sum of squares is `S + n(mean − μ)²`. These are Welford’s centred statistics. We compute them in two passes with extended precision. The same summary serves the observed part of the leverage-adjusted sandwich variance (HC2). With multiple ions, we centre the Woodbury quadratic at the pilot intercept and cache its coefficients. Conditional means on partly observed runs are affine in the trial mean. These runs still require individual work.

**Missing runs.** We accumulate Chebyshev moments by arm and transform them once into integration weights. Each trial uses 16 nodes for the missing log likelihood and 31 for HC2, since squaring a degree-15 polynomial can give degree 30. The interpolation needs a supported two-column design, more than 128 active runs with none excluded, a shared detection slope and floor, and constant variance within each ion. The intercept range must be at most 0.60 for one ion or 0.50 for multiple ions. Unsafe domains, detected changes of curvature sign, leverage clamps and failed fits retain direct evaluation. We dropped the extra replay that reproduced historical summation order near zero likelihood ratios. The node checks can miss a crossing between nodes. The [paired differences](HEAD_TO_HEAD_BENCHMARKS.md#large-two-group-panels) measure the effect on fitted results.

**Huber fit.** For a connected component of Kc ions we solve the scalar clipped score for each run. Eliminating these run effects leaves a Kc × Kc Schur system for a semismooth Newton step. Clipped residuals contribute to the gradient with zero local curvature outside the quadratic region. We check objective decrease or a directional bound before accepting a step. Singular systems and rejected steps can fall back to iteratively reweighted least squares. The packed solver targets components with at most 16 ions and more than 128 connected runs.

## Control-anchored cSVA

[Theorem 8](MATHEMATICAL_PROOFS.md) explains why a factor that overlaps the treatment contrast can be impossible to distinguish from a coordinated biological response. In Python and R, `control_mask` selects proteins assumed to have zero direct effect. By default these controls identify the alignment after pooled factor extraction. Setting `anchor_factors` to true also restricts extraction to controls. Both choices require controls that span the technical directions. With factors present the known-null profile estimator requires a positive, full-rank corrected control Gram matrix. It propagates first-order control uncertainty at fixed factors.

In the separate robust control mode (`ruv`), retain eigenvalues above the largest eigenvalue times m⁻¹ᐟ⁴ for m usable controls. Under Corollary 8.1 a leading technical eigenvalue of order m places the cutoff at order m³ᐟ⁴, above noise fluctuations of order √m. Blind alignment retains the m⁻¹ᐟ² relative cutoff. These rates do not guarantee that a small control set separates the two sources.

Read `joint_r2` as the contrast overlap with the aligned factor space. At 0.10 or higher we flag `absorption_risk`. The `signal_attenuation_ratio` estimates the fraction of root-mean-square signal removed after correcting for measurement noise. Either quantity can reflect technical variation. See the [control guide](ANCHORED_CSVA.md) for screening, masking and warnings.

## Unified longitudinal model

`fit_unified` and `iceman_fit_unified` take a protein-by-visit matrix in residual standard deviation units. The fixed design X includes any intercept, group, spline and interaction terms. Use `ns_basis` or `iceman_ns_basis` for natural cubic splines. Patient design Z has one to three columns. Each patient has correlated Gaussian random coefficients and each plate has a random intercept shared across patients. Detection occurs when abundance plus Gaussian noise reaches the specified limit.

1. Estimate a pilot covariance from censored scores. Whiten the scores using patient and plate effects and project out protected fixed and plate directions. Block Lanczos estimates the leading roots. Compare them with the maximum leading root in 39 Gaussian simulations. The default factor cap is four. Setting `k_max=0` disables extraction.
2. Append the retained factors to X and fit the crossed censored model. The Laplace iteration eliminates patient blocks before solving for plate effects. Eight variance updates precede the final fit. Patient and plate labels are encoded separately in sorted order. Factors use their labels, unused levels drop out and visits retain their order within patients. Supply nonmissing strings or whole numbers of magnitude below 2^53.
3. Estimate the part of each contrast associated with factor loadings across proteins. For contrast estimate d, loading vector γ, loading covariance C and loading-to-contrast covariance c, the corrected Huber step solves `Σ w(γγᵀ − C) α = Σ w(γd − c)` on the supported subspace. Weights combine inverse variance with Huber clipping at 1.345 standardised residuals. In `c1_irls`, backtracking halves the proposed update until the maximum absolute fixed-point residual decreases. The undamped residual must fall below 10⁻¹² within 60 iterations. A stalled corrected fit retries ordinary Huber regression from zero. A second failure returns an error. Zero supported rank closes the gate. Both interfaces expose `irls_fallback` for each contrast.
4. Report `d − ωγᵀα`. The gate ω stays closed unless at least 55% of usable residuals lie within 2.5 standard errors and the alignment statistic exceeds the 99th percentile of the reference chi-square distribution. The covariance includes the joint coefficient and loading block and a sandwich term for estimated alignment, including correlations across contrast rows. It conditions on the selected factors, gates and fitted variance components.

A single contrast gives a signed t statistic. Independent contrast rows give a joint F statistic. For each protein, `df_test = min(J_obs − P − k, B_obs − 1)`, where J and B count distinct patients and plates with a measured visit, P is fixed rank and k is the retained factor count. Non-positive support masks the row with p = 1. The reported `df` is the complete-design ceiling. This conservative cap is a working approximation. Alignment relies on enough proteins having little true effect or effects unrelated to loadings. Check a no-factor fit when broad pathways could violate that assumption.

## Sparse cSVA precision

`iceman_csva_v3.h` fits the measured design `M = [Q, Z]`, where Z here denotes surrogate factors. For measured rows with variances v, the information is `O = M_obsᵀ diag(1/v) M_obs`. The Cholesky check requires the remaining squared pivot to exceed `10⁻¹⁰ max(original diagonal, 1)` before the existing inverse is used. The orthogonal normaliser applies the same relative test and retains its square-root pivot threshold of 10⁻⁷. A rank-deficient profile cannot identify the adjusted contrast.

When automatic curve balancing falls back to protein-specific dropout thinning (`retention[g] < 1`, automatic curves only) and factors are retained, we bound the adjusted variance below using the measured cells alone. Unthinned rows (`retention[g] == 1`), successful common balancing, externally supplied detection curves, and complete rows retain full censored Fisher information. Take the contrast and loading blocks C from each full inverse after accounting for nuisance coefficients. With `a = (1, −ωα)` and alignment covariance `Vα`, apply the same moderation to both estimates.

```text
V(C) = aᵀCa + ω² [γᵀVα γ + tr(Vα Cγγ)]
SE² = max(V(C_Fisher), V(C_measured))   if k > 0, n_obs < N, retention[g] < 1
SE² = V(C_Fisher)                       otherwise
```

This measured-cell information floor on variance differs from inverting the observed Jacobian of the full censored likelihood. It changes the reported uncertainty while retaining the fitted effect. It does not address removal of broad biological signals by the factors themselves.

## Firth-anchored accelerated failure time model

`survival` and `iceman_survival` model log time as `Xθ + βy + σε` for protein abundance y. The covariate-only likelihood selects a lognormal or Weibull family unless specified. Events contribute a density and right-censored records a survival probability. For missing y, integrate the time contribution against the Gaussian exposure model and the non-detection probability `1 − ceiling × logistic(beta0 + beta1 y)`. The supplied detection curve is fixed.

The null model anchors log scale with precision equal to the profiled null scale information times `10/d_obs`. At each β, maximise the anchored likelihood over nuisance parameters η. The observed Hessian determines the nuisance fit and its tangent. The global working expected-Fisher penalty applies to separated and ordinary fits alike. It uses a separate matrix F with expected location–scale blocks for events and rank-one Gauss–Newton curvature for survivors. For missing exposure, average the complete blocks over its conditional distribution given non-detection and the time record. Include the scale anchor in F and add `½ log I` with `I = Fββ − Fβη Fηη⁻¹ Fηβ` to the profile. This is a working information penalty. Exact observed-data Fisher information would require a censoring model. Twice the difference from the penalised null gives LR. Use the ordinary signed root `r_F = sign(β̂) √max(0, LR)` and the upper `F(1, d_eff − P)` tail of its square.

- Require at least 40 cohort events and eight per design column including the intercept. Otherwise return `AF_EVENTS`. Per protein, `d_obs` counts events with measured exposure. Effective events are half the measured null scale curvature, bounded below by `d_obs` and above by the measured count. Require `d_obs ≥ 15`, `d_eff ≥ 20` and `d_eff > P`. Sparse rows (status 5) leave the BH family. Other failures stay at p = 1.
- Complete rows use analytic contributions. Incomplete rows start with a 15-node Gauss-Hermite pilot. Promising or steep fits and selected retries use composite 61-node Gauss-Legendre integration, checked against 121 nodes at the same fitted parameters. The BH loop forces refinement of remaining incomplete discoveries at 5% and repeats adjustment as needed. The 10⁻¹⁰ check covers integral and summed log-likelihood differences. Numerical quadrature is approximate. Pilot-only rows have no such check.
- Both original pancreatic cancer hits were fully measured. The [clinical shuffles and synthetic recovery experiments](HEAD_TO_HEAD_BENCHMARKS.md#censored-survival-with-enough-events) test research screening under specific designs. They do not validate prognosis for an individual.

## Python and native R verification

In Dev Wave 7 we compared **500/500 cases** in Python and R, each with one and four OpenMP threads. We ran 100 differential abundance cases, 100 pooled cSVA cases, 100 anchored cSVA cases, 100 unified fits and 100 survival cases. The largest absolute difference among compared finite values was zero across languages and thread counts. No 5% decisions changed. The [v0.1.0 FAFO report](FAFO_V010.md) records the pre-release verification and operational hardening sweep.

The Dev Wave 6 paired fuzzer and post-guard replay each passed **500/500 cases** across 250 differential abundance, 125 longitudinal and 125 survival cases. The 719 paired calls include subsidiary fits, transformed inputs and 25 planned `AF_EVENTS` refusals. The maximum absolute difference over 866,477 finite comparisons was **2.863487225113204 × 10⁻¹²** (about 2.86e-12), in `df_use`. No BH or dCov decisions flipped at 5%. Repeating 30 cases (48 jobs) with one versus four OpenMP threads gave a maximum difference of **0.0** in each language. Both wrappers share the C implementation, so agreement alone cannot establish statistical calibration.

## Earlier methods and benchmark record

The results below summarise development milestones through Dev Wave 5. See the [head-to-head and pre-launch audit benchmarks](HEAD_TO_HEAD_BENCHMARKS.md) for the revised normalisation, crossed models and survival screens.

## Core Statistical Methods (Dev Waves 3–5)

### 1. End-to-End `O(G * N)` Biobank Streaming and `0.0`-Parity Speedup
Dev Wave 3 removed all seven outer `O(G * N^2)` and `O(N^3)` walls and the `46,340` sample cap (`size_t` 64-bit indexing verified to `N = 60,000`). Dev Wave 5 adds exact `0.0`-parity Schur-only factor streaming, native workspace reuse, and vectorised `fit_ovc_eb` / GH-7 / GH-16 inner loops, cutting `fit_ovc_eb` `28.4x` (`27.28 s -> 0.96 s` in standalone profiling), accelerating `Scale200` `1.69x` (`26.13 s -> 15.49 s`) and `Scale500` `1.49x` (`45.56 s -> 30.56 s`, up to `3.04x` standalone), eliminating temporary factor disk spills on `Scale500` and `Scale2000` (`0` temp files vs `5.44 GB` prior spill; temp files still activate above `80M` Schur-only or `8M` full-layout doubles), and enforcing strict OOM status verification during positive-PC replay (`0` leaks under fault injection).

### 2. `IsoPure-ICE v3` (TMT Co-Isolation Deconvolution)
Upgrades `IsoPure-ICE v2` with four verified label-blind improvements (excluding median background substitution and redescending Cauchy precursor weighting, which were falsified in ablation):
1. **Unshrunk `1.0 * W_coiso` separation:** Decouples co-isolation soup covariance `W_coiso` from dispersion-adjusted Fisher variance so empirical-Bayes variance scaling (`gamma * c_sub`) never shrinks co-isolation uncertainty (applied consistently to both multi-precursor and all-singleton tables, with prepared covariance PSD validation).
2. **Cross-plex leading-mode coupling (`rho`):** Estimates coherent within-protein share correlation across plexes and models `Omega = blockdiag(D_m) + u u^T` in `O(B * C_m^2)` block-Woodbury form.
3. **Unobserved interference floor and purity-weighted PSM rollup (`iceman.rollup_tmt_psms` / `iceman_rollup_tmt_psms`):** Estimates residual baseline co-isolation from `iota == 0` sibling discordance and aggregates PSMs with `(1 - kappa_hat * iota)^2` weights.
4. **Heterogeneous effective source count (`m_eff`):** Replaces the fixed `2.5` constant with per-precursor/plex effective PSM count `m_eff = (sum w)^2 / sum(w^2)`.

### 3. `Bridge-TMT v3` (`iceman.bridge_tmt` / `iceman_bridge_tmt`)
Models clinical channels `S_m` and `r_m in {0, 1, 2}` pooled reference channels `B_m` jointly with an empirical-Bayes-moderated plex offset `b_{g,m} ~ N(0, tau_plex^2)`. Analytical block-Woodbury marginalisation yields equicorrelated bridge shot-noise covariance `tau_plex^2 * sigma_br^2 / (tau_plex^2 + sigma_br^2)` when a bridge is observed and smoothly reduces to `tau_plex^2` when a bridge drops out, retaining `100%` of clinical samples for within-plex contrasts. A two-level DPC fits an MS1 plex-trigger curve on whole-plex absence `A_{u,m} = 0` (contributing one pooled MS1 dropout factor instead of `16` channel factors) and a reporter-channel curve strictly inside active plexes (`A_{u,m} = 1`).

### 4. `OrthoMulti-NP-ICE v2.2` (`ortho_multi="auto"`, upgraded in Dev Wave 5)
When a study contains `>= 3` conditions (`r_aux >= 1`), `OrthoMulti` borrows orthogonal off-target variation inside 5-fold `NP-lfdr-BH`:
- For `>= 4` conditions (`r_disj >= 1`), auxiliary contrasts are restricted strictly to target-disjoint runs (`|u_{c,r}| <= 1e-8`).
- For `3`-condition designs (`r_disj == 0, r_aux == 1`), dimensionless, scale-invariant DPC third-cumulant Heckman debiasing (`kappa_1, kappa_2, kappa_3`) and moderated off-target replicate studentisation attenuate MNAR skewness coupling (`0.0` diff under consistent intensity/variance/DPC rescaling).
- Within each training fold, `(chi_g, u_dir)` is Gram-Schmidt de-collinearised and `np_regress` enforces sample-scaled ridge `max(4.0, 0.015 * n)` with Armijo backtracking and secular Newton projection onto the L2 ball `||beta_{-0}||_2 <= 2.5`.
- **Upgraded in Dev Wave 5:** When auxiliary weights are fitted (`U != NULL`), the adaptive Storey null budget counts the unweighted upper tail `1 + count(p > 0.5)` (`unweighted_storey = TRUE`), bringing all three Evosep `1.20x/1.25x/1.50x` contrasts below `5.0%` FDP (`0.88%`, `4.90%`, `4.93%`) with zero loss on `HYE124` and `Astral`. Both logarithmic covariates (`log(tech_var)` and `log1p(aux_energy)`) are computed in shared C99 so Python and R match to exact `0.0` across all `10` columns on `Evosep 1.20/1.25/1.50`. On 2-group designs, `ortho_multi="auto"` remains an exact `0.0`-ULP no-op.

### 5. `Censored-SVA / Censored-RUV` (`iceman.csva` / `iceman_csva`)
Avoids limit-of-detection imputation under `30%` to `60%` MNAR censoring by forming the zero-bias, unit-variance Bartlett-standardised censored score `U_{g,r} / sqrt(I_tot_{g,r})` projected onto `S_perp = col(X)^perp`, extracting top `k_hat` latent factors via matrix-free block Lanczos (`O(G * N * k)`), and solving alternating Fisher-scoring censored IRLS inside `col(X)^perp` with exact WLS initialisation (`1.94e-15` multigroup WLS error). Automatic DPC calibration solves three inverse-probability moment equations (`E[R / p(Y)] = 1` weighted by powers of leave-one-out detection fraction) via Newton iteration, adds `sqrt(2 log G)`-thresholded excess protein-specific dropout attenuation (zero batch labels), and uses a safeguarded bracketed/bimodal cell MLE solver with separation masking (cutting all four real clinical cohort null splits to `0 / 20`). De-biased inference propagates the exact joint `(delta, gamma)` inverse Fisher covariance plus slope and cross-product variance:
`SE_final^2 = v_alpha^T Sigma_{(delta,gamma),g} v_alpha + omega_alpha^2 * (gamma_g^T V_alpha gamma_g + tr(V_alpha V_{gamma,g}))`.
Ships with a default minimum residual degrees-of-freedom guard `d_perp = N - P >= 20`, fail-closed validation in `"ruv"` mode when usable controls `< k_hat + 2`, and `csva="off"` default inside `iceman.de()` and `iceman_de()`.

### 6. `ICE-GLMM` (`iceman.glmm` / `iceman_glmm`) and Precursor-Level `iceman.glmm_precursor` / `iceman_glmm_precursor`
Fits arbitrary full-rank fixed designs `X (N x P)` in orthonormal `GL(P)`-invariant QR coordinates (`<= 6.66e-16` diff under column rescaling and invertible basis transforms), correlated cluster random slopes `Z (N x q, 1 <= q <= 3)`, nested `(1 | site / patient)`, and crossed `(1 + ... | patient) + (1 | batch)` topologies under logistic DPC or hard-threshold Tobit censoring. `iceman.glmm_precursor()` extends single-grouping models (`1 <= q <= 3`) directly to precursor-level matrices by retaining Huber-Schur precision, filtering rejected `keep_ion == 0` siblings, centring nuisance offsets cleanly (shift-invariant up to `+1e6`), and folding sibling DPC dropout evidence into the GLMM likelihood (`+75.7%` total TPs, `+45.9%` sparse 1–3 ion TPs over protein collapse; `5,000` proteins x `25,000` precursors x `1,000` visits in `34.54 s`, 12 threads sequential).

### 7. Calibrated Multi-df Omnibus Contrast `F`-Test (`iceman.omnibus` / `iceman_omnibus`) & Pure-C99 Natural Cubic Splines (`ns_basis` / `iceman_ns_basis`, upgraded in Dev Wave 5)
Tests arbitrary multi-row contrasts `L beta = 0` (`q_L >= 1`) using pivoted, twice-orthogonalised equilibrated QR factorisation invariant under `GL(P)`, `GL(q_L)`, and sample/precursor permutations (`<= 4.44e-15` vs base-R OLS; `<= 2.50e-15` across `13,720` upper-tail `pf()` grid points). In Dev Wave 5, multi-row precursor omnibus calibrates dispersion and eligibility strictly against the full design complement (`0.0` drift when varying the deprecated legacy 1D `calibration_contrast` parameter, down from `0.02575` in Dev Wave 4; `2.76%` BH / `3.19%` dCovBH on `PXD036134` DIA, `0/18` perms). `iceman.ns_basis()` / `iceman_ns_basis()` constructs a pure-C99 natural cubic spline basis for continuous trajectories (zero `splines` or SciPy dependency; `0.0` Python-R diff across `58/58` fuzzer cases, `<= 2.05e-15` projection parity vs `splines::ns`, `<= 1.06e-14` up to `df = 31`).

### 8. Universal Proteomics Text Loaders and Optional Bioconductor Bridges
Both Python (`iceman/loaders.py`) and zero-Python R (`r/R/loaders.R`) ship hardened symmetric readers for **DIA-NN**, **FragPipe**, **MaxQuant**, **Spectronaut**, and **Proteome Discoverer TMT** (`iceman_read_diann`, `iceman_read_fragpipe`, `iceman_read_maxquant`, `iceman_read_spectronaut`, `iceman_read_pd_tmt`), preserving string protein/precursor IDs (including leading zeroes), enforcing distinct sample names, excluding numeric metadata columns from sample auto-detection, rejecting incomplete row-level TMT plex assignments, parsing `%` interference units before stripping, and emitting matching `plex_codes` (`45/45` fuzzer parity pass, `0.0` max numeric diff). Optional R adapters (`iceman_from_se`, `iceman_from_qfeatures`, `iceman_de_se`, `iceman_de_qfeatures`) bridge `SummarizedExperiment` and `QFeatures` under `Suggests:` only, leaving core R installation 100% free of mandatory Bioconductor dependencies.

---

## Verified Benchmark Summary (`q <= 0.05`)

### 1. Biobank Streaming and Large-Scale Throughput (Dev Waves 3–5)

| Workload | Dev Wave 2 | `ICEMAN` Wall Time | Peak RSS (SI) | Finite / Spill / Parity |
| :--- | :--- | ---: | ---: | :--- |
| **DE `5,000` prot x `200` runs (`Scale200`, Wave 5)** | N/A | **`15.49 s`** (4 thr; Wave 4: `26.13 s`) | **`550 MB`** | `0.0` diff, `-40.4%` CPU |
| **DE `5,000` prot x `500` runs (`Scale500`, Wave 5)** | OOM | **`30.56 s`** (4 thr; Wave 4: `45.56 s`; `22.60 s` standalone) | **`470 MB`** | **`0` temp spill**, `-38.2%` CPU |
| **DE `5,000` prot x `2,000` runs (`Scale2000`, Wave 5)** | OOM | **`151.39 s`** (4 thr; Wave 4: `163.62 s`) | **`1.29 GB`** | **`0` temp spill** (was `5.44 GB`), `-18.7%` CPU |
| **DE `15,000` prot (`75k` prec) x `2,000` runs (`K_max=400`, Wave 3)** | `1.8 TB` OOM | **`677.6 s`** (`-21.1%` CPU in `16B`) | **`3.30 GB`** | `15,000/15,000` finite |
| **DE `1,000` prot (`4k` prec) x `5,000` runs (Wave 3)** | OOM | **`78.01 s`** (4 thr) | **`604 MB`** | `1,000/1,000` finite |
| **DE `N = 60,000` UK-Biobank smoke (`> 46,340` cap)** | Hard error | Pass (`64-bit size_t`) | Bounded | `10/10` finite |
| **Joint-PTM `10,000` sites x `500` runs** | `60 GB` OOM | **`19.22 s`** (4 thr) | **`501 MB`** | `10,000/10,000` finite |
| **`Bridge-TMT` `100`-plex CPTAC (`10,000 x 1,600`)** | N/A | **`0.59 s`** (4 thr) | Compact | `0` null hits |
| **`Censored-SVA` `15,000 x 2,000` (`k_max=10`, Wave 4)** | N/A | **`5.50 s`** (idle host) | **`100.5 MB` extra** | Sample-order permutation invariant (`0.0`-ULP) |
| **`ICE-GLMM` `10,000 x 5,000` (`P=8, q=2`, `20.7M` miss)** | N/A | **`39.53 s`** (8 thr) | **`550 MB`** | `10,000/10,000`, `0.0`-ULP perm invariant |
| **`ICE-GLMM` Crossed `1,000 x 480` (`30` plates, `q=2`)** | N/A | **`1.68 s`** (8 thr) | **`144.5 MB`** | `1,000/1,000`, `0` masked proteins |

### 2. Core Spike-In, Multi-Condition (`OrthoMulti v2.2`), and TMT (`IsoPure v3`) Benchmarks

*Cells report `TP / FP (FDP)` at `q_dcov <= 0.05`. `PXD014750` rows show isolated `IsoPure-ICE v3` (`ortho_multi="off"`); Dev Wave 5 upgrades Evosep `OrthoMulti` to unweighted Storey (`B_unw`), bringing all `14 / 14` non-`9x`-TMT spike-in contrasts below `5.0%` FDP.*

| Benchmark (`q_dcov <= 0.05`) | Dev Wave 1 | Dev Wave 2 | Dev Waves 3–4 | Dev Wave 5 / Note |
| :--- | :--- | :--- | :--- | :--- |
| **`HYE124` 64-var DIA (`3v3`)** | `2,331 / 73` (`3.04%`) | `2,350 / 83` (`3.41%`) | `2,350 / 83` (`3.41%`) | **`2,350 / 83` (`3.41%`, `0.0`-ULP)** |
| **`PXD046444` Astral DIA `1.5x` (`3v3`)** | `4,881 / 96` (`1.93%`) | `4,966 / 132` (`2.59%`) | `4,966 / 132` (`2.59%`) | **`4,966 / 132` (`2.59%`, `0.0`-ULP)** |
| **`PXD046444` Astral DIA `4.0x` (`3v3`)** | `6,031 / 252` (`4.01%`) | `6,083 / 305` (`4.77%`) | `6,083 / 305` (`4.77%`) | **`6,083 / 305` (`4.77%`, `0.0`-ULP)** |
| **`PXD036134` DIA-NN `1.20x` (`3`-cond)** | `510 / 2` (`0.39%`) | `610 / 7` (`1.13%`) | `694 / 7` (`1.00%`) | **`678 / 6` (`0.88%` FDP, `+68` vs `off`, `0.0` Py-R)** |
| **`PXD036134` DIA-NN `1.25x` (`3`-cond)** | `593 / 15` (`2.47%`) | `691 / 35` (`4.82%`) | `753 / 45` (`5.64%`) | **`738 / 38` (`4.90%` FDP, `+47` vs `off`, `< 5%`)** |
| **`PXD036134` DIA-NN `1.50x` (`3`-cond)** | `991 / 69` (`6.51%`) | `1,001 / 56` (`5.30%`) | `1,005 / 53` (`5.01%`) | **`1,002 / 52` (`4.93%` FDP, `< 5%`)** |
| **`PXD014750` TMTpro16 MS2 `S2 vs S1` (`1.75x`)** | `70 / 1` (`1.41%`) | `92 / 2` (`2.13%`) | **`106 / 1` (`0.93%`)** | `99 / 2` (`1.98%`) with `ortho_multi="auto"` |
| **`PXD014750` TMTpro16 MS2 `S5 vs S1` (`9.0x`)** | `404 / 361` (`47.19%`) | `398 / 164` (`29.18%`) | **`381 / 75` (`16.45%`)** | `-286` FPs vs Wave 1 (`limpa`: `71.8%`, `MSstatsTMT`: `76.5%`) |
| **`PXD014750` TMTpro16 MS3 `S2 vs S1` (`1.75x`)** | `117 / 1` (`0.85%`) | `125 / 0` (`0.00%`) | **`122 / 0` (`0.00%`)** | `132 / 2` (`1.49%`) with `ortho_multi="auto"`; `0/40` nulls |
| **`PXD014750` TMTpro16 MS3 `S5 vs S1` (`9.0x`)** | `260 / 87` (`25.07%`) | `259 / 55` (`17.52%`) | **`254 / 38` (`13.01%`)** | `limpa`: `80.1%`, `MSstatsTMT`: `84.0%` |
| **`spikeinTMT` `1 vs 0.125` and balanced null** | N/A | `30 / 6` (`0` null) | **`30 / 5` (`F1 0.909`, `0` null)** | `msstatstmt_full`: `0.0`-ULP absent-`iota` no-op |
| **`PXD054343` 2x single-cell load (`WPOSS v2`)** | `9.56%–21.59%` | `1.19%–4.31%` | **`1.19%–4.31%`** | `0/36 S2 vs S3` perms |
| **`PXD014525` DIA Phospho and `MSV000088971` KGG** | `218/4`; `26` null FPs | `261/3`; `0` null FPs | **`261/3`; `0` null FPs** | Streaming `10k x 500` in `19.2 s` |

### 3. Clinical, Multi-Plex CPTAC, Precursor GLMM, Omnibus, and Engine Verification

*KPI definitions: **FWER** = fraction of null trials/splits with `>= 1` discovery at `q <= 0.05`; **FDP** = mean false discovery proportion in mixed trials; **recall** = fraction of true targets detected; **sign concordance** = agreement in effect direction across independent cohorts.*

| Engine & Cohort | Scale and Structure | Key Verified Result | Baseline / Comparator |
| :--- | :--- | :--- | :--- |
| **`iceman.de` (`PXD039875` Sepsis)** | `N = 1,361` SRS visits (`91.6%` miss) | **`17.42 s`, `518.1 MB` RSS**, `310` hits; `81` replicated `GAinS_disc -> vali` at **`96.3%` sign concordance** | End-to-end streaming DE |
| **`iceman.glmm` Crossed (`PXD039875`)** | `902` (`681` pat, `28` plates) -> `459` (`335` pat, `0` shared) | **`12.71 s` / `6.44 s`**, **`31/31` (`100.0%`) sign concordance**, **`1/20` (`5.0%` FWER)** | Models repeated visits + `28` plates |
| **`iceman.csva` (Wave 4–5 clinical calib)** | `4` real cohorts: Charité (`687`), Sepsis (`1,598`), CSF (`197`), held-out Innsbruck (`135`); `40` confounded cohorts | **`0/20` null FWER on all four clinical cohorts** (Charité `eta^2 = 0.739`, Sepsis `0.651`, CSF `0.655`, `200/200` recall); synthetic auto-DPC `+120.6%` vs MinProb (`4/100`, `4.17%` FDP); paired `40`-cohort fresh-proc **`F1 0.670`, `0.83%` FDP, `0/20` nulls (`63.8 s`)** | `MinProb + sva + limma` (`F1 0.638`, `4.68%` FDP, `253.1 s`); Wave 3 `cSVA` (`F1 0.565`) |
| **`iceman.bridge_tmt` (`PDC000127` + 20-plex)** | `23`-plex CPTAC ccRCC (`110` pat, `11,355` genes); `20` x 16-plex synthetic (`3` dropped bridges) | CPTAC **`0/20` FWER** on confirmed tumour-only splits (`194/194` samples retained on 3-plex mask, `r = 0.99998`); synthetic **`0/20` FWER, `300/300` retained, `-61.5%` MSE vs subtraction** | Naive channel MNAR (`20/20` FWER); bridge subtraction drops `45` patients |
| **`iceman.glmm_precursor` (Wave 4)** | Synthetic correlated slopes (`50` null + `50` mixed); `PXD025752` Innsbruck (`439.7k` rows) & Charité (`3.37M` rows); `5k x 25k x 1k` | **`1/50` FWER, `2.87%` FDP, `+75.7%` total TPs (`1,599` vs `910`), `+45.9%` sparse 1–3 ion TPs (`442` vs `303`)**; clinical `2/20` vs `3/20` nulls, `123/200` vs `111/200` (Innsbruck), `174/200` vs `156/200` (Charité); `5k x 25k x 1k` in **`34.54 s`** (12 thr seq) | Protein-collapsed `iceman.glmm` |
| **`iceman.omnibus` + `ns_basis` (Wave 5)** | Multi-dose synthetic (`100` null + `100` mixed); `PXD036134` DIA; CPTAC `PDC000127` Stage I–IV; `10k x 2k` | Synthetic **`0/100` FWER, `2.19%` BH / `3.01%` dCovBH FDP, `+45.18%` / `+34.30%` relative recall gain**; anchor-free DIA **`2.76%` BH (`847/24`) & `3.19%` dCovBH (`879/29`), `0/18` perms, `0.0` anchor drift**; CPTAC **`172` BH / `223` dCovBH (`1/20` perms)**; `10k x 2k` in **`0.90 s / 168 MB`**; `ns_basis` **`58/58` (`0.0` Py-R, `<= 2.05e-15` vs `splines::ns`)** | Bonferroni-min pairwise; Wave 4 `calibration_contrast` drift (`0.02575`) |
| **Loaders & Bioconductor (Wave 5)** | `5` text formats + live `SummarizedExperiment 1.36.0` & `QFeatures 1.16.0` | **`45/45` fuzzer parity pass (`44` text + `1` Bioconductor, `0.0` numeric diff)**, exact `0.0` SE/QFeatures round-trip vs direct R, zero mandatory Bioconductor import | Python `iceman/loaders.py` vs native R `r/R/loaders.R` |

---

## Scope, Falsified Hypotheses, and Physical Boundaries

- **Earlier falsifications and holds (excluded from `v0.1.0`):**
  - *Exact parametric censored-exposure `AFT` survival (unpenalised prototype, superseded by the event-guarded Firth AFT model in Dev Wave 6):* Excluded (`KILL`). Worked on well-powered `N = 250, d = 150` synthetic panels (`2/100` null FWER, `4.58%` FDP, `+195%` to `+495%` low-abund TP gain at `sigma = 1.8`), but on real CPTAC `PDC000127` (`105` patients, `12` deaths, `11,355` proteins), escalating from `GH-15` (`19/20` shuffles) to exact adaptive `61/121`-node Gauss-Legendre (`<= 4.84e-14`) still left **`4 / 20` shuffled families with `8` calibrated calls** (only `3–5` observed deaths per hit), failing the `> 2/20` hard stop.
  - *`Razor-ICE` shared-peptide scout:* Excluded (`KILL`). Under common ICEMAN normalisation on real cross-species shared-peptide panels, it lost to unique-only peptides on all three panels (`Evosep 1.50x` F1 `0.678 -> 0.671`, `Astral 1.5x` `0.894 -> 0.863` [`7.46%` FDP], `Astral 4.0x` `0.924 -> 0.789` [`24.05%` FDP]) because true baseline molar shares `w_{u,g}` are unidentifiable from shared sequences alone.
  - *`CSF` variance/dropout bundle and continuous `cSVA` (Dev Wave 5 trials):* Excluded (`KILL`). Left `2/20` CSF splits while losing `7` net `HYE124` TPs (`2,350 -> 2,343`; `-8` in the second stage vs the first) and `3` net `Astral 4x` TPs (`6,083 -> 6,080`; `-2` in the first stage); continuous `cSVA` dipped confounded F1 `0.6705 -> 0.6668`.
  - *Crossed-plate `glmm_precursor` (Dev Wave 5 prototype):* Held (`HOLD`). Controlled synthetic crossed nulls (`0/50`) and fixed plate df (`28 -> 10.55`), but achieved only `+5.87%` sparse gain (below `+40%` gate) and lacked patient-level clinical multi-plate truth.
  - *Closed-form 1-ion probit replacement:* Excluded (`7.50e-5` error vs GH-16).
- **Previously falsified and excluded (Dev Waves 3–4):** Censored-exposure Cox survival (`20/20` CPTAC shuffles + Jensen bias), precursor `Bridge-TMT` (`6.45%` FDP + single-plex `|t| <= sqrt(12)` bound), raw-spectra DDA post-acceptance deletion filters (`A -> null`, `0` extra TPs), `Fragment-ICE v2` (`39.9%` vs `44.1%` transition discordance, `-18%` to `-39%` TP loss), `Proteoform-ICE` (`63.4%` FDP on `HYE124`), and `IsoPure` Step 4 (median background / Cauchy weights).
- **Conditional zero-spill boundary (Dev Wave 5):** The Dev Wave 5 streaming factor layout eliminates temporary factor disk spills on `Scale500` and `Scale2000` (`0` temp files vs `5.44 GB` prior spill). Python `iceman.de()` still spills temporary files above `80M` Schur-only doubles or `8M` full-layout doubles (and positive-PC replay reverts to the full-layout threshold, e.g. `1` tempfile on `Scale200` and `~4.08 GB` on `15,000 x 2,000` `K_max = 400`).
- **Precursor `ICE-GLMM` & `cSVA` scope:** `iceman.glmm_precursor()` supports single-grouping models (`1 <= q <= 3`); nested and crossed batch topologies remain in protein-level `iceman.glmm()`. `iceman.csva()` enforces a default `d_perp = N - P >= 20` guard and `iceman.de()` / `iceman_de()` default to `csva="off"`.
- **Extreme `9.0x` TMT co-isolation floor:** `IsoPure-ICE v3` cuts MS2 `9.0x` FPs from `361` (Dev Wave 1) -> `75` (`16.45%` FDP) and MS3 from `87` -> `38` (`13.01%` FDP); the later raw MS2/MS3 subtraction trial increased FDP in both modes. The source of the remaining interference is unresolved.

## Author

Ben Kamholtz, B Biomedical Science (Advanced Medical Research), Master of Teaching (Secondary). Contact: `ben@whetstone.com.au`.
