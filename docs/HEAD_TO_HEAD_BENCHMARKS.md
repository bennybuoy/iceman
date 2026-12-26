# ICEMAN v0.1.0 head-to-head benchmarks

## How to read the results

Across all comparisons we use a discovery threshold of `q ≤ 0.05`. BH means Benjamini-Hochberg adjustment and `ICEMAN dCov` uses ICEMAN's 5-fold cross-fitted directional nonparametric local-FDR covariate-weighted adjustment (weighting tests by missingness, precursor count and intensity, reported in the retained `q_dcov` column; see [Methods](METHODS_AND_BENCHMARKS.md)). Where the truth is known, **TP/FP** counts true and false positive protein groups (directionally verified on unseen DDA mixtures). The false discovery proportion (FDP) is FP divided by all calls, with zero for an empty set. In null experiments we count **splits with any call**. Reusing the same patients or channels limits what split counts tell us about independent studies.

## Pre-launch benchmark audit (v0.1.0)

Before tagging the first public `v0.1.0` release, we froze the pre-release binary SHA-256 upfront and ran three verification tracks with production defaults (`iceman.de(Y, protein_ids, grp=group)`), checking every summary count with standalone Base-R recount scripts: (1) two prospective unseen classic DDA spike-in workflows not touched during development, (2) a 35-matrix hostile misspecified-DGP torture suite, and (3) a single-binary regression re-sweep across the 105 historical development matrices (which caught and triggered a post-sweep `cSVA` selective-floor fix).

### 1. Prospective unseen classic DDA benchmarks (IonStar and MaxQuant 2.0.1.0)

Both DDA datasets came from search engines and workflows not used during development: **IonStar DDA** (`PXD003881` / `PXD057758`, MetaMorpheus 1.0.7alpha + FlashLFQ 1.3alpha, five *E. coli* levels in a human background across 20 runs) and **MaxQuant 2.0.1.0 DDA on Q Exactive HF-X** (`PXD028735`, ProteoBench triple-proteome: human `1:1`, yeast `2:1`, *E. coli* `1:4`, ingested directly by `iceman.load_maxquant()`). Every competitor ran on the exact same frozen precursor matrices (replayable from public PRIDE/ProteoBench downloads via [audits/run_unseen_dda_benchmark.py](../audits/run_unseen_dda_benchmark.py)). **ICEMAN `dCov` ranked first on directional F1 in all 5/5 contrasts**, running `11x` to `27x` faster than `limpa 1.7.0` and `msqrob2 1.14.1` and `135x` to `268x` faster than `MSstats 4.14.2`.

| Unseen DDA contrast | ICEMAN dCov F1 (Dir. FDP, s) | ICEMAN BH F1 (Dir. FDP) | limpa 1.7.0 F1 (Dir. FDP, s) | msqrob2 1.14.1 F1 (Dir. FDP) | MSstats 4.14.2 F1 (Dir. FDP) | DEqMS 1.24.0 F1 | limma 4.1.5 F1 | MinProb + limma F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IonStar C–B (`1.333x`) | **0.6826** (`2.09%`, `1.8 s`) | 0.6122 (`0.68%`) | 0.4488 (`0.70%`, `32.0 s`) | 0.5937 (`4.30%`) | 0.3750 (`7.23%`) | 0.0000 | 0.0000 | 0.0000 |
| IonStar B–A (`1.5x`) | **0.7097** (`0.74%`, `2.6 s`) | 0.6275 (`0.88%`) | 0.5668 (`1.27%`, `28.4 s`) | 0.6357 (`4.52%`) | 0.5147 (`8.85%`) | 0.1855 | 0.2002 | 0.1213 |
| IonStar C–A (`2.0x`) | **0.8560** (`2.60%`, `2.5 s`) | 0.7952 (`2.80%`) | 0.8000 (`6.17%`, `37.3 s`) | 0.7981 (`5.95%`) | 0.6821 (`25.78%`) | 0.6528 | 0.6533 | 0.6369 |
| IonStar E–A (`3.0x`) | **0.9009** (`3.25%`, `2.5 s`) | 0.8735 (`2.52%`) | 0.8653 (`6.06%`, `46.5 s`) | 0.8553 (`5.96%`) | 0.5711 (`55.38%`, 1,006 FP) | 0.8209 | 0.8184 | 0.8360 |
| MaxQuant QExactive A–B | **0.8207** (`5.97%`, `1.9 s`) | 0.7818 (`4.03%`) | 0.7917 (`4.02%`, `44.6 s`) | 0.7654 (`4.51%`) | 0.6732 (`13.51%`) | 0.6390 | 0.6090 | 0.5631 |

*Honest caveats and comparator configurations from the unseen DDA audit:*
- Comparator notes: Track A ran `limma 4.1.5` (Bioconductor devel, whereas the earlier biobank and historical pre-release tables below used Bioconductor release `limma 3.62.1`), `msqrob2 1.14.1` via two-stage `MsCoreUtils::robustSummary + msqrob` (protein-level robust regression rather than precursor mixed-model `msqrobAggregate` / `msqrobHurdle`), and `MSstats 4.14.2` scored on returned `adj.pvalue <= 0.05` (on IonStar `E–A`, only 30 of `MSstats`'s 1,006 FPs are `oneConditionMissing` rows; the other 976 FPs are conventional tests, so FDP exceeds 54% either way). Re-running `limma` with `eBayes(..., robust = TRUE, trend = TRUE)` via `audits/run_unseen_dda_benchmark.py --with-r-competitors --r-methods limma_robust_trend` gives directional F1 `0.0000` (`C–B`), `0.1952` (`B–A`), `0.6496` (`C–A`), `0.8228` (`E–A`), and `0.6309` (`5.97%` FDP on MaxQuant `A–B`), leaving the ranking unchanged across all 5 contrasts.
- On `ICEMAN BH` alone (without `dCov`), `msqrob2` scored slightly higher on IonStar `1.5x` (`0.6357` vs `0.6275`), `limpa` and `msqrob2` scored slightly higher on `2.0x` (both above 5% FDP), and `limpa` scored slightly higher on MaxQuant (`0.7917` vs `0.7818`). On MaxQuant, `dCov`'s extra sensitivity came with `5.97%` directional FDP (`86` human calls + `9` sign errors) vs `4.03%` for BH.
- On MaxQuant fold-change accuracy across the `5,189` common proteins scored by all seven workflows, **ICEMAN had the lowest mean absolute error (`0.178` log2)** vs `limpa` (`0.191`), `msqrob2` (`0.203`), `MSstats` (`0.227`), `DEqMS`/`limma` (`0.272`) and `MinProb + limma` (`0.283`). Across ICEMAN's own `292` one-arm-only proteins (`obs_estimable=False`, 100% missing in one arm), extrapolated point-estimate MAE was `5.565` (vs `0.210` on the `5,693` two-arm proteins). Users should interpret one-arm-only hits by direction and adjusted p-value rather than raw `delta` magnitude.

### 2. Hostile misspecified DGP torture suite (35 frozen matrices)

To verify that ICEMAN's accuracy is not an artefact of simulating from its own smooth logistic-probit dropout model, we ran locked defaults against four R workflows across seven non-ICEMAN adversarial regimes (`G = 1,000` proteins, `K = 3` precursors, `5` independent seeds each):

| Regime | ICEMAN BH / dCov Recall (FDP, F1) | limpa 1.7.0 Recall (FDP, F1) | msqrob2 1.14.1 Recall (FDP, F1) | limma 4.1.5 Recall (FDP, F1) | MinProb + limma Recall (FDP, F1) |
|---|---|---|---|---|---|
| `H1` Hard cliff (`33.5%` miss, jitter `0.05`) | `65.2%` (`3.84%`, `0.7755`) / `65.8%` (`4.84%`, `0.7762`) | **`76.0%`** (`4.21%`, `0.8471`) | `51.4%` (`7.43%`, `0.6574`) | `48.4%` (`3.87%`, `0.6406`) | `55.0%` (`3.48%`, `0.6989`) |
| `H2` Heavy `t_3` + 5% gross `±4 log2` spikes | `5.6%` (`0.00%`, `0.0965`) | `19.6%` (`6.36%`, `0.3200`) | **`36.4%`** (`9.81%`, `0.5176`) | `24.4%` (`11.75%`, `0.3804`) | `22.2%` (`1.77%`, `0.3604`) |
| `H3` Unbalanced `6 vs 18` (`2.5x` SD ratio) | `1.2%` (`0.00%`, `0.0233`) | `1.2%` (`0.00%`, `0.0232`) | **`6.2%`** (`0.00%`, `0.1115`) | `1.6%` (`0.00%`, `0.0310`) | `1.6%` (`0.00%`, `0.0310`) |
| `H3_null` Unbalanced `6 vs 18` global null | **`0/5`** (`0` FP) | **`0/5`** (`0` FP) | **`0/5`** (`0` FP) | **`0/5`** (`0` FP) | **`0/5`** (`0` FP) |
| `H4` Pure `60%` MCAR (zero MNAR) | `65.6%` (`3.49%`, `0.7797`) | **`72.4%`** (`4.11%`, `0.8229`) | `59.6%` (`7.24%`, `0.7245`) | `51.6%` (`6.34%`, `0.6639`) | `0.0%` (`0.00%`, `0.0000`) |
| `H5` Extreme `70%` mixed MNAR + MCAR | **`52.8%`** (`5.65%`, **`0.6742`**) | `42.2%` (`5.63%`, `0.5793`) | `15.8%` (`14.89%`, `0.2642`) | `12.4%` (`11.77%`, `0.2153`) | `5.4%` (`6.86%`, `0.1019`) |
| `H6` Global null + `±1.5` load shocks + 4 batches | **`0/5`** (`0` FP) | `1/5` (`578` FP) | `1/5` (`200` FP) | `1/5` (`46` FP) | `1/5` (`105` FP) |

- **Null and severe-sparsity protection:** ICEMAN produced `0/10` false calls across both hostile global nulls (while an unbalanced high-load allocation in `H6` Seed 2 triggered `578` false positives in `limpa` and `200` in `msqrob2`) and led every workflow under `70%` missingness (`13x` faster than `limpa`).
- **Clear trade-offs:** Under small-n Gaussian noise with moderate MCAR or jittered hard-cliff loss (`H1`, `H4`), `limpa` gained `~7` to `11` percentage points in recall at `35x` to `43x` longer runtime. Under 5% gross `±4 log2` cell spikes plus `t_3` tails (`H2`), ICEMAN preserved `0.00%` FP at the cost of `5.6%` recall (`25.5 s`).
- **Track B comparator notes and sensitivity configurations:** All four primary R comparators median-centred precursors per sample ([audits/hostile_dgp_competitors.R](../audits/hostile_dgp_competitors.R)); `msqrob2 1.14.1` ran two-stage `colMedians + msqrob` protein-level robust regression (emitting one-step IRLS warnings on outlier-heavy rows); and on complete `H3` matrices (`0%` missing), `limpa::dpcDE` rank-failed on 4/10 matrices due to constant log-SE trend predictors, so complete matrices were routed to `limpa::voomaLmFitWithImputation` (matching `dpcDE` calls identically on the 6 matrices where `dpcDE` succeeded).
- **Sensitivity re-runs (`limma_robust_trend` and `msqrob2_robustSummary`):** Re-running the same 35 matrices via `python audits/run_hostile_dgp_suite.py --with-r-competitors --r-competitor-methods limma_robust_trend msqrob2_robustSummary` (verified identically in Base R) showed: (a) `limma` with `eBayes(..., robust = TRUE, trend = TRUE)` reached F1 `0.6891` (`H1`, `3.84%` FDP), `0.3780` (`H2`, `11.29%` FDP), `0.0310` (`H3`), `0/5` (`H3_null`), `0.6605` (`H4`, `6.38%` FDP), `0.2141` (`H5`, `6.06%` FDP), and `1/5` (`15` FPs on `H6`); (b) `QFeatures::aggregateFeatures(..., fun = MsCoreUtils::robustSummary) + msqrob(~group, robust = TRUE)` improved over `colMedians + msqrob` on `H1` (`58.4%`, `5.32%` FDP, F1 `0.7205`), `H2` (`46.4%`, `9.41%` FDP, F1 `0.6136`), `H3` (`8.4%`, `0.00%` FDP, F1 `0.1507`), `H4` (`67.4%`, `4.74%` FDP, F1 `0.7875`, slightly above ICEMAN's `0.7797`), and `H5` (`43.4%`, `10.00%` FDP, F1 `0.5824`, still behind ICEMAN's `0.6742` at `5.65%` FDP), while returning `0/5` on `H3_null` and **`244` FPs (`1/5`) on `H6`**. Both sensitivity modes plus precursor mixed-model `msqrob2_precursor` remain available in [audits/hostile_dgp_competitors.R](../audits/hostile_dgp_competitors.R).

### 3. Single-binary regression re-sweep of all 105 historical development matrices (and cSVA regression fix)

Re-running the pre-release binary across all `105` frozen matrices from the historical 9-workflow development suite (which had been inspected during earlier Dev Waves 1–8; this track served as a single-binary regression check rather than a prospective holdout) confirmed:
- **Clinical negative controls (`50/50` real splits; replayable via [audits/run_clinical_null_benchmark.py](../audits/run_clinical_null_benchmark.py)):** **`0/30` ER+ and `0/20` CSF (`0.00%` FWER total)** under both BH and `dCov`, clearing the earlier `3/20` CSF splits while all three proteins remained testable (tying `proDA` and `MSstats` at `0/50`, ahead of `limpa` `3/50`, `msqrob2` `6/50`, `limma` `3/50`, `DEqMS` `1/50` and `MinProb + limma` `9/50`).
- **All `16` known mixtures (`HYE124`, Astral, Evosep, TMT MS2/MS3, single-cell):** `16/16` F1 wins over the best of all eight competitors with matched annotations (`15/16` with matrix-only defaults; on variable-load single-cell contrasts, `load_shock_guard="auto"` cuts mean `dCov` FDP from `12.02%` to `4.48%` without coordinates and `2.88%` with coordinates).
- **Biobank `Scale2000` (`5,000` proteins × `25,000` precursors; replayable zero-download via [audits/run_biobank_and_csva_benchmark.py](../audits/run_biobank_and_csva_benchmark.py)):** improved from `496 TP / 117 FP (19.09% FDP)` in earlier builds to **`499 TP / 21 FP (4.04% FDP)`**.
- **Confounded `45.7%`-MNAR cSVA (`40` cohorts; replayable zero-download via [audits/run_biobank_and_csva_benchmark.py](../audits/run_biobank_and_csva_benchmark.py)):** The regression re-sweep caught an accidental regression introduced when an unconditional measured-cell variance floor replaced Theorem 4's selective floor (`retention < 1`), which had dropped low-abundance recall from `446/2,400` to `15/2,400` (mean `F1 0.6705 -> 0.5674`). Restoring Theorem 4's exact selective floor (`retention && retention[g] < 1`) in `v0.1.0` (a post-sweep code fix outside the locked binary run, with zero effect on `de()` results in Tracks 1–2) recovered **all `446/2,400` low-abundance TPs (`2,028/4,000` total, `101.40` TP / `0.85` FP, `0.83%` pooled FDP, mean `F1 = 0.6705`, pooled `F1 = 0.6710`, `0/20` nulls, ahead of `MinProb + sva + limma` at mean `0.6377` / `4.68%` FDP)** while holding `0/20` blind Discovery and `0/20` blind Berlin shuffles on `PXD016278` and `15,000/15,000` (`100.0%`) anchored dense-module recall at `2.95%` mean FDP.

---

## Core v0.1.0 engine benchmarks (biobank, anchored cSVA and survival)

The tables below record the dedicated biobank scaling, control-anchored cSVA and clinical survival validation benchmarks carried into `v0.1.0`. [Methods](METHODS_AND_BENCHMARKS.md) describes the shipped calculations. The [earlier comparison](#historical-pre-release-comparison-dev-waves-35) retains its historical development snapshots for traceability.

### Large two-group panels

Each simulation used 5,000 proteins, two equal arms, 500 planted increases of 0.24 log2 units and 40% missing cells selected by a noisy intensity threshold. We used five precursors per protein at 2,000 and 10,000 runs and one at 50,000. The change in precursor count makes the last row of the original series a different computational problem.

| Runs | Seed | ICE seconds | limma seconds | ICE BH TP/FP | ICE dCov TP/FP (FDP) | limma BH TP/FP (FDP) |
|---:|---:|---:|---:|---:|---:|---:|
| 2,000 | 2514 | 21.856 | 2.682 | 499/19 | 499/21 (4.04%) | 499/125 (20.03%) |
| 10,000 | 10514 | 124.195 | 13.147 | 500/27 | 500/25 (4.76%) | 500/1,095 (68.65%) |
| 50,000 | 50514 | 26.382 | 32.574 | 500/20 | 500/23 (4.40%) | 500/3,786 (88.33%) |
| 50,000 | 60514 | 29.357 | 33.290 | 500/21 | 500/15 (2.91%) | 500/3,383 (87.12%) |
| 50,000 | 70514 | 34.687 | 33.551 | 500/22 | 500/8 (1.58%) | 500/3,461 (87.38%) |
| 50,000 | 80514 | 30.054 | 34.695 | 500/24 | 500/16 (3.10%) | 500/3,761 (88.27%) |

The four-thread comparison used one Intel Xeon W-2133 host, single-threaded BLAS and the same sealed matrix for each pair. We timed one process per method from launch to table output, excluding simulation and scoring. We used limma 3.62.1 with run centring, protein roll-up and robust trend moderation. The 50,000-run rows use the development build with the moment path selected for Dev Wave 7. Seeds 60514, 70514 and 80514 were generated after the first comparison. ICEMAN was faster in three of the four pairs. The fourth took 1.14 seconds longer. These are individual observations on a shared host.

The installed Dev Wave 7 wheel repeated seed 50514 in **27.18 s** with the same calls. Against the prior Dev Wave 6 baseline, maximum absolute differences in effect and standard error were 7.69 × 10⁻¹⁵ and 4.54 × 10⁻¹³ (4.53 × 10⁻¹³ for the development build). Neither adjustment flipped a call. The largest BH q difference was 5.92 × 10⁻⁷, above the earlier numerical target. Summing in the old order cost time even when the decisions agreed.

At 10,000 runs the semismooth Newton Huber stage took **20.732 s** in a separate instrumented run. Of 737 fits at the old sweep limit, 97 had no test result. All 97 became testable. Against the Dev Wave 6 baseline (which scored 490/24 dCov on this matrix; the earlier development table below records 490/22), dCov moved from 490/24 to 500/25 (4.76% FDP) and BH reached 5.12% FDP. Some early-stopping coefficient differences also exceeded the old 10⁻⁹ tolerance. The method targets the Huber objective and checks stationarity. It can produce a different estimate.

### Control-anchored cSVA

The dense module shared a factor across 300 affected proteins. Each of 50 seeds per condition used 120 simulated samples, a balanced binary design, 1,000 proteins and 50 known null controls. All methods kept the controls at p = 1 for scoring. We limited extraction to eight factors. The null columns count panels with any BH call. The last column averages FDP over panels, counting empty lists as zero.

| Method | Clean null | Confounded null | Dense TP/15,000 | Dense FP | Recall | Mean FDP |
|---|---:|---:|---:|---:|---:|---:|
| Blind auto | 0/50 | 2/50 | 1,501 | 50 | 10.01% | 1.32% |
| Parallel analysis with shrinkage (`pa_eb`) | 0/50 | 2/50 | 1,501 | 50 | 10.01% | 1.32% |
| Control factors and alignment | 0/50 | 2/50 | 15,000 | 457 | 100.00% | 2.95% |

Because the simulated dense disease module rises well above the null spectrum, both blind auto and parallel analysis with James-Stein shrinkage (`pa_eb`, which selects factor count by parallel analysis and shrinks alignment) retain the same factors and absorb the module identically.

**Clinical re-audit 1, PXD016278.** We replayed the retained protein profiles under the shipped Theorem 4 selective measured-cell floor (`retention < 1`). Discovery used 98 people from Sweden and Magdeburg (55 Alzheimer’s cases, 43 controls), adjusting for centre. Berlin had 83 people (33 cases, 50 controls). We retained the 1,495 groups with at least ten discovery measurements in both testing families, assigning p = 1 to unavailable results. Replication required BH q ≤ 0.05 and the same direction in both cohorts.

| Profile fit | Discovery calls | Berlin calls | Replicated |
|---|---:|---:|---:|
| Zero factors | 452 | 17 | 15 |
| Strict orthogonal, cap 8 | 468 | 16 | 14 |
| Blind auto, cap 10 | 0 | 3 | 0 |
| Control factors, cap 8 | 17 | 4 | 3 |

| Control fit | Discovery log2 change | Discovery q | Berlin log2 change | Berlin q |
|---|---:|---:|---:|---:|
| MAPT | 1.093 | 0.03741 | 1.036 | 0.00084 |
| YWHAG | 0.570 | 0.00620 | 0.560 | 0.00084 |
| SMOC1 | 0.449 | 0.01931 | 0.489 | 0.04154 |

The expanded panel included 106 groups, adding albumin, keratins and immunoglobulin chains to the housekeeping set. Of these, 100 passed screening in discovery and 98 in Berlin. Both fits retained two factors. Blind auto gave 0/20 discovery shuffles and 0/20 Berlin shuffles; control-anchored factors gave 1/20 discovery shuffles and 0/20 Berlin shuffles (an earlier internal build with an unconditional floor gave 16 discovery calls and the same 3 Berlin replications). Several proposed controls themselves showed disease associations without adjustment. These data cannot establish their neutrality. The [control guide](ANCHORED_CSVA.md) explains how to check sensitivity.

### Working expected-Fisher AFT and CPTAC

The direct solver comparison crossed 15 to 30 events with two families, two exposure signs and two exposure patterns, each with 30 survivors. The new penalty applies to every profile. The public cohort and row filters still apply.

| Paired comparison | Earlier fit | Updated fit |
|---|---:|---:|
| Finite direct estimates of expected sign | 0/128 | 128/128 |
| Successful protein fits with event filters | 0/128 | 100/128 |
| Excluded sparse rows | 28/128 | 28/128 |
| Planted calls, 100 people | 1,931/10,000 | 1,769/10,000 |
| Planted calls, 250 people | 8,068/10,000 | 8,009/10,000 |

At each size, 100 mixed panels of 2,000 proteins contained 100 planted changes each. False calls fell from 44 to 29 and from 293 to 266 respectively. Both builds called at least one protein in 1/100 null panels at 100 people and 0/100 at 250 people.

| Cohort | Eligible patients | Deaths | Gene rows | Updated hits | Shuffles with hits |
|---|---:|---:|---:|---|---:|
| CPTAC-PDAC | 97 | 71 | 11,404 | PBLD and ARRB1, both q = 0.02088 | 1/20 |
| CPTAC-GBM | 90 | 64 | 12,100 | None | 0/20 |
| PDC000127 | 105 | 12 | 11,355 | Refused by cohort event guard | No fit |

**Clinical re-audit 2.** The [five-method comparison](CPTAC_CLINICAL_REAUDIT.md) used Dev Wave 6 and the same stratified survival permutations. Complete-case survreg produced calls in 19/20 PDAC and 18/20 GBM shuffles. The updated Firth fit retained the original hit sets. The shuffled PDAC hit was a different gene. In 44 matched PDAC tumour and normal pairs, mean tumour minus normal log2 abundance was −1.020 for PBLD and −0.178 for ARRB1. Forty patients also contributed to the survival analysis. These paired data support a tissue difference, with no independent test of prognosis.

## Historical Dev Wave 6 results

The following development runs retain their original versions, comparisons and sample filters.

## Biobank calibration as √N grows

A small shift in a null contrast can become large relative to its standard error as the number of runs grows. On Scale200, Scale500 and Scale2000, mean null t for Dev Wave 5 was −0.395, −0.630 and −1.242. Dividing by √N gives −0.02793, −0.02820 and −0.02776. These three points illustrate the calibration problem. They cannot establish an exact scaling law.

Each row is **one synthetic cohort per scenario**, with 5,000 proteins, equal numbers of runs per arm and 40% missing cells. N counts runs. Each protein has five precursors except at N = 50,000, where it has one. Scale shifts 500 proteins by +0.24. Strong shifts 1,000 by +0.35. T3 puts Student t noise with three degrees of freedom in the detection score and removes 15% of cells at random before further censoring. Its 500 effects are ±0.24 in T3sym and +0.24 in T3asym. The two T3 conditions share draws at each N.

**Development and blind tests.** We used Scale200, Scale500 and Scale2000 during development. Scale10000, Scale50000, Strong and T3 were blind to the initial method selection. After seeing the singleton failure we revised the normaliser and reran Scale50000. That row is a paired follow-up on the same seed. It needs fresh confirmation.

### Orthogonal-ICE v4

The table uses the four-thread large-scale v4 runs except for the revised Scale50000 row. Null t is the estimated effect divided by its standard error for unchanged proteins with usable results. SD is the sample standard deviation. FDP appears in brackets.

| Input | BH TP/FP (FDP) | dCov TP/FP (FDP) | Null mean t | Null SD |
|---|---:|---:|---:|---:|
| Scale200 | 400/14 (3.382%) | 424/17 (3.855%) | -0.020902 | 1.000927 |
| Scale500 | 492/17 (3.340%) | 493/20 (3.899%) | 0.006302 | 0.989589 |
| Scale2000 | 497/19 (3.682%) | 497/23 (4.423%) | -0.000272 | 0.983045 |
| Scale10000 | 490/30 (5.769%) | 490/22 (4.297%) | 0.000021 | 0.994314 |
| Scale50000 | 500/20 (3.846%) | 500/23 (4.398%) | -0.147019 | 0.978854 |
| Strong2000 | 996/43 (4.139%) | 996/38 (3.675%) | -0.017395 | 0.983304 |
| Strong10000 | 990/44 (4.255%) | 990/40 (3.883%) | -0.005521 | 0.982427 |
| T3sym2000 | 498/25 (4.780%) | 498/26 (4.962%) | 0.008332 | 0.980063 |
| T3sym10000 | 493/23 (4.457%) | 493/23 (4.457%) | -0.007607 | 1.011093 |
| T3asym2000 | 497/22 (4.239%) | 497/23 (4.423%) | 0.005696 | 0.975121 |
| T3asym10000 | 495/24 (4.624%) | 495/22 (4.255%) | -0.013689 | 1.010659 |

At 50,000 runs the initial four-thread large-scale fit returned 500/3,972 (88.819%) with BH and 500/3,988 (88.859%) with dCov. The immediate pre-fix control returned 500/3,975 and 500/3,991. Allowing single-precursor profiles into the modal fit when every protein is a singleton reduced those false counts to 20 and 23. The residual null mean was −0.147019. At 10,000 runs Scale still exceeded 5% FDP with BH. The large-scale runs also missed their wall-time targets at 2,000, 10,000 and 50,000 runs. The table covers the 11 non-null scenarios. The separate large global-null series was incomplete at the time of review.

### Same inputs, reference workflows

MinProb means run-wise low-tail imputation followed by limma. The two Dev Wave 5 columns use one fit. All cells with scores show TP/FP (FDP).

| Input | Dev Wave 5 BH | Dev Wave 5 dCov | limma | MinProb + limma |
|---|---:|---:|---:|---:|
| Scale200 | 351/24 (6.400%) | 392/11 (2.730%) | 369/19 (4.897%) | 311/12 (3.715%) |
| Scale500 | 489/70 (12.522%) | 490/14 (2.778%) | 488/39 (7.400%) | 465/41 (8.103%) |
| Scale2000 | 496/410 (45.254%) | 496/117 (19.086%) | 499/125 (20.032%) | 490/83 (14.485%) |
| Scale10000 | timeout | timeout | 500/1,095 (68.652%) | 489/632 (56.378%) |
| Scale50000 | timeout | timeout | 500/3,786 (88.334%) | 486/881 (64.448%) |
| Strong2000 | 999/3,652 (78.521%) | 999/3,717 (78.817%) | 999/2,778 (73.550%) | 984/2,011 (67.145%) |
| Strong10000 | timeout | timeout | 1,000/3,953 (79.810%) | 987/3,816 (79.450%) |
| T3sym2000 | 499/33 (6.203%) | 499/42 (7.763%) | 497/23 (4.423%) | 484/27 (5.284%) |
| T3sym10000 | timeout | timeout | 500/41 (7.579%) | 499/46 (8.440%) |
| T3asym2000 | 499/226 (31.172%) | 499/55 (9.928%) | 498/169 (25.337%) | 486/116 (19.269%) |
| T3asym10000 | timeout | timeout | 500/1,814 (78.392%) | 500/1,296 (72.160%) |

| Input | msqrob2 | limpa | proDA | MSstats |
|---|---:|---:|---:|---:|
| Scale200 | timeout | timeout | 308/19 (5.810%) | timeout |
| Scale500 | timeout | timeout | timeout | timeout |
| Scale2000 | timeout | timeout | timeout | timeout |
| Scale10000 | timeout | probe | probe | probe |
| Scale50000 | n/a | n/a | n/a | n/a |
| Strong2000 | timeout | n/a | n/a | n/a |
| Strong10000 | timeout | n/a | n/a | n/a |
| T3sym2000 | timeout | n/a | n/a | n/a |
| T3sym10000 | timeout | n/a | n/a | n/a |
| T3asym2000 | timeout | n/a | n/a | n/a |
| T3asym10000 | timeout | n/a | n/a | n/a |

The main reference runs had a 600 s limit. A probe stopped at 90 s before input preparation was confirmed complete. “n/a” means unscheduled. Neither a timeout nor a probe gives an accuracy result. Earlier msqrob2 runs on the same Scale200, Scale500 and Scale2000 inputs did finish, with 275/29 (9.539%), 463/38 (7.585%) and 499/122 (19.646%). The historical timing table below describes those separate runs. We make no speed comparison across different machine loads or time budgets.

## Clinical negative controls and known mixtures

The two precursor analyses used both BH and dCov. At 16 runs in PXD043476 the dispersion correction applied. The sandwich variance adjustment requires more runs. The separate PXD016278 analysis used BH on cSVA profiles.

| Input | Sampling unit | Earlier splits with calls | Revised splits with calls |
|---|---|---:|---:|
| CSF, PXD043476 | 8 + 8 columns drawn from 90 | 3/20 | 0/20 |
| ER+ plasma | 4 + 4 within response stratum, 15 draws per stratum | 0/30 | 0/30 |
| Alzheimer’s CSF, PXD016278 | Within-centre patient label shuffles | 10/80 | 0/80 |

The 80 shuffles comprise discovery (1/20 to 0/20), original Berlin (6/20 to 0/20) and two further Berlin series (1/20 and 2/20 to 0/20 each). **Only the last Berlin series was prospective for the final variance rule.** Across all four sets, 12 calls disappeared with unchanged estimates, factor counts, degrees of freedom and fit status. A lower nominal call rate also warrants checking sensitivity.

We compared true-positive IDs individually against the preceding fit and the archived baseline. HYE124 used three runs per arm and non-human positives. Evosep used three groups of three, excluded mixed IDs and counted yeast as positive.

| Contrast | Protein groups | BH TP | dCov TP | TP IDs lost under either adjustment |
|---|---:|---:|---:|---:|
| HYE124 B minus A | 6,046 | 2,170 | 2,350 | 0 |
| Evosep 1.20× | 6,378 | 517 | 678 | 0 |
| Evosep 1.25× | 6,378 | 591 | 738 | 0 |
| Evosep 1.50× | 6,378 | 912 | 1,002 | 0 |

## Longitudinal confounding with crossed patient and plate effects

Each synthetic cohort had 128 proteins, 120 patients (60 per group), four visits per patient and 20 plates. We censored 45% of measurements and supplied the detection threshold. Two hidden factors correlated with disease in the confounded cohorts. The joint test covered disease and its three spline interactions. Each column for null results counts cohorts with any BH call. Mixed results cover 50 cohorts with 25 planted effects each.

| Analysis | Clean null | Confounded null | Mixed TP/FP | Mean FDP | Recall |
|---|---:|---:|---:|---:|---:|
| Crossed model alone | 4/50 | 50/50 | 1,180/2,741 | 69.78% | 94.40% |
| Sequential cSVA then crossed model | 3/50 | 50/50 | 1,192/2,950 | 71.11% | 95.36% |
| Unified pilot, patient degrees of freedom | 5/50 | 50/50 | 1,192/2,929 | 70.97% | 95.36% |
| Unified pilot with plate cap alone | 0/50 | 50/50 | 1,192/2,566 | 68.10% | 95.36% |
| Corrected Huber alignment, patient degrees of freedom | 4/50 | 7/50 | 1,192/60 | 4.66% | 95.36% |
| Corrected alignment and plate cap | 0/50 | 0/50 | 1,192/18 | 1.43% | 95.36% |

Mean FDP gives each cohort equal weight. Pooled FDP was 18/1,210 (1.49%). All 58 missed signals were masked and counted as misses. We chose the cap after examining the pilot. A further **0/50 unseen confounded null cohorts** had calls after freezing the rule. Restricting support to observed patients and plates in the released model changed no decisions on the original simulation series.

In the PXD039875 sepsis pilot, discovery had 902 visits from 681 patients and validation had 459 visits from 335 other patients. The 196 proteins met a coverage filter in both splits. The pilot used patient degrees of freedom and shuffled complete label histories within visit schedules. Across both tests, **0/20 permutations** produced any discovery. All five discovery effects had the same sign in validation, with zero passing validation-wide BH. Plates were shared between splits and patients stayed on one plate. This checks a narrower design than the crossed simulation.

## Censored survival with enough events

We used one tumour column per eligible patient. CPTAC pancreatic ductal adenocarcinoma (PDAC) had 97 patients and 71 deaths. Glioblastoma (GBM) had 90 patients and 64 deaths. We shuffled time and event together within sex and age bands, also matching stage for PDAC. Each shuffled entry gives **families with any BH call out of 20**, followed by total calls in brackets.

| Method | PDAC original | PDAC shuffled | GBM original | GBM shuffled |
|---|---:|---:|---:|---:|
| Firth AFT, default | 2 | 1/20 (1) | 0 | 0/20 (0) |
| Complete-case survreg | 46 | 19/20 (223) | 13 | 18/20 (106) |
| Complete-case Cox | 7 | 9/20 (16) | 1 | 2/20 (3) |
| MinProb + Cox | 2 | 0/20 (0) | 0 | 0/20 (0) |

These shuffles informed the choice of test statistic. Both original PDAC hits were fully measured. MinProb + Cox matched the original counts and had no shuffled calls. PDC000127 had 12 deaths among 105 positive-time records and five design columns. The cohort failed the event requirement (`AF_EVENTS`) before screening. These comparisons do not establish clinical utility.

**Synthetic recovery.** Each design used 100 null and 100 mixed panels of 2,000 proteins, with 50 low-abundance signals per mixed panel. The detection curves were supplied and the effect magnitude was fixed. At N = 250 patients and d = 150 deaths, the 3,210 low-abundance true positives represent gains of 162.9% over MinProb + survreg, 307.4% over survreg and 429.7% over Cox (about 163% to 430%).

| Method | Null panels with calls | Mean mixed FDP | Mixed TP/FP | Low-abundance TP out of 5,000 |
|---|---:|---:|---:|---:|
| Firth AFT | 0/100 | 3.45% | 8,068/293 | 3,210 |
| MinProb + survreg | 6/100 | 4.75% | 5,683/290 | 1,221 |
| Complete-case survreg | 7/100 | 6.61% | 4,752/345 | 788 |
| Complete-case Cox | 6/100 | 5.54% | 4,113/245 | 606 |

At N = 100 and d = 65, the default recovered only 159/5,000 low-abundance signals versus 144 for MinProb + survreg (+10.4%). The smaller design had 1/100 null panels with a Firth call.

## Alzheimer’s CSF across four centres (PXD016278)

[Bader et al. (2020), doi:10.15252/msb.20199356](https://link.springer.com/article/10.15252/msb.20199356) . The study grouped four centres into three cohorts. The 197 patients each contributed one sample. Counts below use the biochemical grouping, including Kiel controls without the classification measurements.

| Centre | Alzheimer’s disease | Controls |
|---|---:|---:|
| Sweden | 29 | 31 |
| Magdeburg | 26 | 12 |
| Kiel | 0 | 16 |
| Berlin | 33 | 50 |

**Workbook reproduction.** Removing the duplicate from 210 runs and requiring 25 observations across the remaining 209 in EV1 reproduced all 1,484 EV3 groups. We then used the 197 retained patients. On EV3 log10 intensities, unpaired equal-variance tests gave 43 groups with nominal p < 0.05 in all three cohorts. Exactly 40 agreed in direction (35 higher, five lower), matching EV4 and EV7. This reproduces membership using the published workbooks. The separate local export yielded 47 groups, with 38 in common.

**Pooling controls.** In Magdeburg plus Kiel, MinProb + limma added 70 BH calls absent from unfilled limma. **0/70** had same-direction nominal support in both Sweden and Berlin. This shows sensitivity to filling. Individual calls could still be genuine. In the matched protein model, automatic cSVA took pooled BH calls from 191 to zero, including all 18 initially significant groups among the 23 supported in the three within-centre tests.

**Internal replication.** We excluded Kiel and required at least ten positive measurements among 98 discovery patients from Sweden and Magdeburg (55 cases, 43 controls). We tested the same 1,495 groups in Berlin (33 cases, 50 controls). Replication required matching signs and BH q ≤ 0.05 in each split, with unavailable tests assigned p = 1. The shared upstream library and processing limit independence.

| Workflow | Discovery BH | Berlin BH | Replicated |
|---|---:|---:|---:|
| Automatic cSVA | 0 | 3 | 0 |
| Same profile test, zero factors | 452 | 17 | 15 |
| Precursor ICE, cSVA off | 522 | 22 | 20 |
| Unfilled limma | 394 | 21 | 19 |
| MinProb + limma | 492 | 21 | 17 |
| Gaussian downshift + limma | 478 | 21 | 19 |
| limpa | 815 | 26 | 25 |
| proDA | 372 | 21 | 19 |

Precursor ICE and the zero-factor profile fit were secondary checks. Turning off cSVA also switches the final test. The zero-factor profile row isolates the factor change. Although limpa replicated 25 groups, a single Berlin null shuffle produced 198 false calls. No shuffled call replicated across splits.

The measured-design variance floor addresses sparse, high-leverage profiles in the shuffle experiment above. It leaves fitted effects unchanged. It cannot recover a broad disease response absorbed by surrogate factors. Compare explicit centre adjustment and a no-factor fit before interpreting an empty discovery list.

## Historical pre-release comparison (Dev Waves 3–5)

This section records the paired 9-workflow head-to-head evaluation comparing **ICEMAN** against eight widely used proteomics differential abundance workflows (`limpa 1.7.0`, `msqrob2 1.14.1`, `proDA 1.20.0`, `limma 3.62.1`, `MSstats 4.14.2`, `MSstatsTMT 2.14.2`, `DEqMS 1.24.0`, and `MinProb + limma`, plus `MinProb + sva 3.54.0 + limma` under latent confounding) across `105` frozen input matrices (`839` scheduled runs: `790` completed with usable results, `8` hit the `600 s` scaling cap, `41` exited without a usable count trend, `0` outstanding). All `938` scored rows (covering alternative multiple-testing adjustments from those `790` fits) were independently recounted by a separate base-R verification script.

Primary cross-workflow tables evaluate frozen Dev Wave 3 alongside explicit paired Dev Wave 4 matrix-only ablation and fresh-process `cSVA` rows, plus paired `ICEMAN Wave 5` Evosep calibration and sequential biobank scaling benchmarks on the exact same frozen inputs. Memory values use decimal SI units (`1 MB = 10^6 bytes`, `1 GB = 10^9 bytes`).

Every workflow read the exact same precursor/protein matrix, ordered identifiers, group/plex design, and contrast specification from disk. Every protein present in the shared input matrix remained in the F1 denominator even if a workflow failed to test it (`q <= 0.05` throughout; Benjamini-Hochberg `BH` for all R workflows and `ICEMAN BH` rows; distance-covariate-weighted `q_dcov` for `ICEMAN dCov` rows).

---

### Earlier results at a glance

- **Known-mixture accuracy (`16 / 16` F1 wins across all 9 workflows):** Under its default `dCov` adjustment, `ICEMAN` achieved the highest F1 score on **all `16` of `16`** spike-in contrasts across DIA (`HYE124`, Astral `1.5x`/`4.0x`, Evosep `1.20x`/`1.25x`/`1.50x`), TMTpro16 (`MS2` and `MS3`, `1.75x` and `9.0x`), and variable-load single-cell DIA (`SC300` and `SC600`, `6` contrasts). Even **matrix-only Dev Wave 4 `dCov`** (zero auxiliary `iota`, coordinate, or QC annotations) was unbeaten on F1 across every known mixture where it was run. Under unweighted `BH` alone, `MSstatsTMT` beat `ICEMAN BH` on the two small `1.75x` TMT contrasts (`MS2` and `MS3 S2-S1`), `DEqMS` beat `ICEMAN BH` on `MS3 S2-S1`, and `MinProb + limma` beat Dev Wave 3 `BH` on `SC300_S1-S2`.
- **Calibration boundary closed in Dev Wave 5 (`14 / 14` non-`9x`-TMT contrasts `< 5.0%` FDP):** In Dev Wave 3, `ICEMAN` exceeded `5%` observed FDP on Evosep `1.25x` (`5.64%`), Evosep `1.50x` (`5.01%`), and the extreme `9.0x` TMT contrasts (`MS2` `23.35%`, `MS3` `15.64%`, where competitors hit `59.1%` to `84.1%` FDP). Switching `OrthoMulti` to the unweighted Storey tail count in Dev Wave 5 brought all three Evosep contrasts below `5%` (`1.20x`: `0.88%`, `1.25x`: `4.90%`, `1.50x`: `4.93%`) while retaining `16 / 16` F1 wins and `0` TP loss on `HYE124` and `Astral`.
- **Fold-change sanity audit (`MSstats` & `MSstatsTMT`):** Independent checks verified `MSstats` `log2` fold changes against refitted `limma` (`r = 0.9903` overall, `0.9911` pooled spikes) and `limpa` (`r = 0.9784` overall, `0.9820` pooled spikes) on `HYE124`, and `MSstatsTMT` against `limma` across all four TMT contrasts (`r = 0.9375` to `0.9954`), confirming both packages ran faithfully on the shared matrices.
- **Clinical negative controls (`50` splits):** On `ER+` breast cancer clinical plasma (`30` random `4v4` splits across `OR` and `PD` strata), `ICEMAN` (Dev Wave 3 and Dev Wave 4 matrix-only), `proDA`, `DEqMS`, and `MSstats` all achieved **`0 / 30` (`0.00%` FWER)** (vs `limma` `1/30`, `limpa` `3/30`, `msqrob2` `3/30`, `MinProb + limma` `9/30` with `14` FPs), with `ICEMAN` finishing `54x` faster than `MSstats` (`282.5 s` vs `15,326.9 s`), `35x` faster than `proDA` (`9,874.6 s`), and `61x` faster than `msqrob2` (`17,169.3 s`). On `CSF` (`PXD043476`, `20` balanced `8v8` splits), **`limpa`, `proDA`, `MSstats`, and `MinProb + limma` (`0 / 20`) and `DEqMS` (`1 / 20`) beat Dev Wave 3 `ICEMAN` (`3 / 20`)** and `msqrob2` (`3 / 20`), a gap closed to `0 / 20` (`0 / 50` overall) in Dev Wave 6 / `v0.1.0`.
- **Latent confounding (`45.7%` MNAR, `40` cohorts, all fresh processes):** Fresh-process Dev Wave 4 `cSVA` achieved **`0 / 20` null FWER** and **`101.40` TP / `0.85` FP (`0.83%` FDP, `F1 0.670`) in `63.8 s` total (`3.0 s` median)**, beating `MinProb + sva + limma` (`95.90` TP / `4.75` FP, `4.68%` FDP, `F1 0.638`, `253.1 s` total, **`4.0x` slower**). Unadjusted `limma` (`18/20` nulls), `MinProb + limma` (`20/20` nulls, `223` FPs), and `limpa` (`20/20` nulls, `1,172` FPs) collapsed under confounding; `DEqMS` exited on all `40 / 40` protein-level cohorts because feature count was constant (`1` row per protein).
- **Biobank scaling (`5,000` proteins, `25,000` precursors, `40%` missing, `600 s` cap):** `limma` (`17.7 s` at `N = 2,000`) and `MinProb + limma` (`66.5 s`) were fastest because neither fits an MNAR censoring likelihood (`MinProb + limma` reached `F1 0.913` at `14.49%` FDP on `Scale2000`, beating frozen `ICEMAN` `F1 0.891` at `19.09%` FDP). Among precursor/censoring workflows, **`MSstats` timed out on all three sizes (`0 / 3`, reaching `27.45 GB` RSS at `N = 2,000`)**, **`limpa` timed out on all three (`0 / 3`, `3.88 GB` RSS)**, **`proDA` timed out at `N = 500` and `2,000` (`2.47 GB` RSS)**, and **`DEqMS` returned only `18 / 5,000` finite tests at `N = 200`, `6 / 5,000` at `N = 500`, and exited at `N = 2,000`**. In paired 4-thread sequential checks on the exact same inputs, **`ICEMAN Wave 5` cut wall time to `15.5 s` (`N = 200`, `1.69x` faster than `Dev Wave 4`), `30.6 s` (`N = 500`, `1.49x` faster, `0` temp files), and `151.4 s` (`N = 2,000`, `-18.7%` CPU, `1.29 GB` RSS, `0` temp disk spill)**, running `2.5x` faster than `msqrob2` (`385.0 s`, `2.37 GB` RSS).

---

### 1. Label-Free DIA: `HYE124` and `PXD046444` (Astral 2 Th)

*Shared inputs: `HYE124` (`6` runs, `34,868` precursors, `6,046` proteins: `3,009` changed / `3,037` background); `Astral 1.5x` (`6` runs, `248,841` precursors, `15,508` proteins: `6,295` / `9,213`); `Astral 4.0x` (`6` runs, `251,018` precursors, `15,521` proteins: `6,301` / `9,220`).*

| Contrast | Method | Tested | TP | FP | FDP | F1 | Elapsed (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `HYE124` | **`ICEMAN dCov`** | `5,598` | **`2,350`** | **`83`** | **`3.41%`** | **`0.864`** | **`5.8`** |
| `HYE124` | `ICEMAN BH` | `5,598` | `2,170` | `88` | `3.90%` | `0.824` | |
| `HYE124` | `limpa` | `6,046` | `2,070` | `328` | `13.68%` | `0.766` | `120.5` |
| `HYE124` | `MinProb + limma` | `6,046` | `1,944` | `212` | `9.83%` | `0.753` | `8.1` |
| `HYE124` | `proDA` | `6,046` | `1,688` | `121` | `6.69%` | `0.701` | `1,169.9` |
| `HYE124` | `msqrob2` | `4,721` | `1,727` | `220` | `11.30%` | `0.697` | `1,354.3` |
| `HYE124` | `limma` | `4,888` | `1,700` | `262` | `13.35%` | `0.684` | `37.4` |
| `HYE124` | `MSstats` | `4,780` | `1,587` | `162` | `9.26%` | `0.667` | `2,976.9` |
| `HYE124` | `DEqMS` | `4,888` | `1,576` | `236` | `13.02%` | `0.654` | `22.8` |
| `Astral 1.5x` | **`ICEMAN dCov`** | `15,427` | **`4,966`** | **`132`** | **`2.59%`** | **`0.872`** | `71.8` |
| `Astral 1.5x` | `ICEMAN BH` | `15,427` | `4,889` | `218` | `4.27%` | `0.858` | |
| `Astral 1.5x` | `proDA` | `15,508` | `3,971` | `284` | `6.67%` | `0.753` | `497.0` |
| `Astral 1.5x` | `msqrob2` | `15,211` | `4,523` | `1,582` | `25.91%` | `0.730` | `1,297.5` |
| `Astral 1.5x` | `limpa` | `15,508` | `4,697` | `2,134` | `31.24%` | `0.716` | `137.8` |
| `Astral 1.5x` | `limma` | `15,293` | `4,417` | `1,783` | `28.76%` | `0.707` | `8.5` |
| `Astral 1.5x` | `MinProb + limma` | `15,508` | `4,392` | `1,793` | `28.99%` | `0.704` | `61.4` |
| `Astral 1.5x` | `DEqMS` | `15,293` | `4,314` | `1,891` | `30.48%` | `0.690` | `104.9` |
| `Astral 1.5x` | `MSstats` | `15,237` | `4,060` | `1,751` | `30.13%` | `0.671` | `7,404.4` |
| `Astral 4.0x` | **`ICEMAN dCov`** | `15,474` | **`6,083`** | **`305`** | **`4.77%`** | **`0.959`** | `51.6` |
| `Astral 4.0x` | `ICEMAN BH` | `15,474` | `5,965` | `277` | `4.44%` | `0.951` | |
| `Astral 4.0x` | `proDA` | `15,521` | `5,637` | `737` | `11.56%` | `0.889` | `419.7` |
| `Astral 4.0x` | `MinProb + limma` | `15,521` | `5,919` | `6,487` | `52.29%` | `0.633` | `81.6` |
| `Astral 4.0x` | `limpa` | `15,521` | `6,028` | `7,049` | `53.90%` | `0.622` | `130.0` |
| `Astral 4.0x` | `MSstats` | `14,982` | `5,659` | `6,453` | `53.28%` | `0.615` | `7,444.7` |
| `Astral 4.0x` | `limma` | `15,046` | `5,686` | `6,562` | `53.58%` | `0.613` | `8.4` |
| `Astral 4.0x` | `DEqMS` | `15,046` | `5,620` | `6,494` | `53.61%` | `0.610` | `108.6` |
| `Astral 4.0x` | `msqrob2` | `14,980` | `5,705` | `6,927` | `54.84%` | `0.603` | `1,294.8` |

---

### 2. Multi-Condition Small-Effect DIA: `PXD036134` (Evosep)

*Shared input: `9` runs (`3` conditions x `3` replicates), `55,294` precursors, `6,378` proteins (`1,235` yeast changed / `5,143` human background). `ICEMAN Wave 5` applies unweighted Storey null-budget estimation when `OrthoMulti` auxiliary weights are fitted (`10.4 s` sequential 4-thread wall time across all three contrasts; `91.5 s` in the `Dev Wave 3` concurrent batch).*

| Contrast | Method | Tested | TP | FP | FDP | F1 | Elapsed (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Evosep 1.20x` | **`ICEMAN Wave 5 dCov`** | `6,377` | **`678`** | `6` | **`0.88%`** | **`0.707`** | `10.4` *(seq)* |
| `Evosep 1.20x` | `ICEMAN Wave 3 dCov` | `6,377` | `694` | `7` | `1.00%` | `0.717` | `91.5` |
| `Evosep 1.20x` | `ICEMAN ortho off dCov` | `6,377` | `610` | `7` | `1.13%` | `0.659` | `74.8` |
| `Evosep 1.20x` | `ICEMAN BH` | `6,377` | `517` | `4` | `0.77%` | `0.589` | |
| `Evosep 1.20x` | `msqrob2` | `6,374` | `283` | `14` | `4.71%` | `0.369` | `985.8` |
| `Evosep 1.20x` | `limma` | `6,374` | `266` | `10` | `3.62%` | `0.352` | `9.3` |
| `Evosep 1.20x` | `MinProb + limma` | `6,378` | `262` | `10` | `3.68%` | `0.348` | `14.7` |
| `Evosep 1.20x` | `limpa` | `6,378` | `260` | `7` | `2.62%` | `0.346` | `152.6` |
| `Evosep 1.20x` | `DEqMS` | `6,374` | `249` | `16` | `6.04%` | `0.332` | `30.4` |
| `Evosep 1.20x` | `MSstats` | `6,373` | `162` | `14` | `7.95%` | `0.230` | `4,160.9` |
| `Evosep 1.20x` | `proDA` | `6,378` | `127` | **`3`** | `2.31%` | `0.186` | `602.5` |
| `Evosep 1.25x` | **`ICEMAN Wave 5 dCov`** | `6,376` | **`738`** | `38` | **`4.90%`** | **`0.734`** | |
| `Evosep 1.25x` | `ICEMAN Wave 3 dCov` | `6,376` | `753` | `45` | `5.64%` | `0.741` | |
| `Evosep 1.25x` | `ICEMAN ortho off dCov` | `6,376` | `691` | `35` | `4.82%` | `0.705` | |
| `Evosep 1.25x` | `ICEMAN BH` | `6,376` | `591` | `18` | `2.96%` | `0.641` | |
| `Evosep 1.25x` | `msqrob2` | `6,373` | `438` | `29` | `6.21%` | `0.515` | |
| `Evosep 1.25x` | `limma` | `6,373` | `423` | `48` | `10.19%` | `0.496` | |
| `Evosep 1.25x` | `MinProb + limma` | `6,378` | `411` | `46` | `10.07%` | `0.486` | |
| `Evosep 1.25x` | `DEqMS` | `6,373` | `410` | `47` | `10.28%` | `0.485` | |
| `Evosep 1.25x` | `proDA` | `6,378` | `356` | **`8`** | **`2.20%`** | `0.445` | |
| `Evosep 1.25x` | `limpa` | `6,378` | `339` | `44` | `11.49%` | `0.419` | |
| `Evosep 1.25x` | `MSstats` | `6,372` | `312` | `71` | `18.54%` | `0.386` | |
| `Evosep 1.50x` | **`ICEMAN Wave 5 dCov`** | `6,375` | **`1,002`** | `52` | **`4.93%`** | **`0.875`** | |
| `Evosep 1.50x` | `ICEMAN Wave 3 dCov` | `6,375` | `1,005` | `53` | `5.01%` | `0.877` | |
| `Evosep 1.50x` | `ICEMAN ortho off dCov` | `6,375` | `1,001` | `56` | `5.30%` | `0.873` | |
| `Evosep 1.50x` | `ICEMAN BH` | `6,375` | `912` | `46` | `4.80%` | `0.832` | |
| `Evosep 1.50x` | `proDA` | `6,378` | `758` | **`36`** | **`4.53%`** | `0.747` | |
| `Evosep 1.50x` | `limpa` | `6,378` | `851` | `291` | `25.48%` | `0.716` | |
| `Evosep 1.50x` | `msqrob2` | `6,374` | `826` | `286` | `25.72%` | `0.704` | |
| `Evosep 1.50x` | `limma` | `6,374` | `830` | `372` | `30.95%` | `0.681` | |
| `Evosep 1.50x` | `DEqMS` | `6,374` | `822` | `386` | `31.95%` | `0.673` | |
| `Evosep 1.50x` | `MinProb + limma` | `6,378` | `805` | `374` | `31.72%` | `0.667` | |
| `Evosep 1.50x` | `MSstats` | `6,374` | `742` | `378` | `33.75%` | `0.630` | |

---

### 3. Multiplexed TMTpro16: `PXD014750` (MS2 and MS3)

*Shared inputs: `30` channels (`2` plexes x `5` conditions x `3` replicates); `MS2` (`36,279` features, `4,596` proteins: `488` changed / `4,108` background); `MS3` (`19,822` features, `3,048` proteins: `287` / `2,761`). `ICEMAN IsoPure` (`Dev Wave 3`) uses stored isolation interference (`iota`) plus plex codes; `ICEMAN Wave 4 matrix` uses only the shared intensity matrix and plex codes (no `iota`).*

| Contrast | Method | Tested | TP | FP | FDP | F1 | Elapsed (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `MS2 1.75x (S2-S1)` | **`ICEMAN IsoPure dCov`** | `4,579` | **`99`** | **`2`** | **`1.98%`** | **`0.336`** | `128.9` |
| `MS2 1.75x (S2-S1)` | `msqrob2` | `4,042` | `94` | `12` | `11.32%` | `0.316` | `430.8` |
| `MS2 1.75x (S2-S1)` | `ICEMAN 3.1 matrix dCov` | `4,579` | `90` | `2` | `2.17%` | `0.310` | `209.7` |
| `MS2 1.75x (S2-S1)` | `MSstatsTMT` | `4,564` | `74` | `4` | `5.13%` | `0.261` | `4,175.8` |
| `MS2 1.75x (S2-S1)` | `limpa` | `4,596` | `72` | `3` | `4.00%` | `0.256` | `106.4` |
| `MS2 1.75x (S2-S1)` | `ICEMAN IsoPure BH` | `4,579` | `69` | `3` | `4.17%` | `0.246` | |
| `MS2 1.75x (S2-S1)` | `ICEMAN 3.1 matrix BH` | `4,579` | `64` | `2` | `3.03%` | `0.231` | |
| `MS2 1.75x (S2-S1)` | `limma` | `4,563` | `63` | `8` | `11.27%` | `0.225` | `4.3` |
| `MS2 1.75x (S2-S1)` | `proDA` | `4,596` | `61` | `8` | `11.59%` | `0.219` | `1,325.5` |
| `MS2 1.75x (S2-S1)` | `MinProb + limma` | `4,596` | `58` | `3` | `4.92%` | `0.211` | `17.8` |
| `MS2 1.75x (S2-S1)` | `DEqMS` | `4,563` | `49` | `4` | `7.55%` | `0.181` | `17.6` |
| `MS2 9.0x (S5-S1)` | **`ICEMAN IsoPure dCov`** | `4,580` | `394` | **`120`** | **`23.35%`** | **`0.786`** | |
| `MS2 9.0x (S5-S1)` | `ICEMAN IsoPure BH` | `4,580` | `378` | `119` | `23.94%` | `0.768` | |
| `MS2 9.0x (S5-S1)` | `ICEMAN 3.1 matrix dCov` | `4,580` | `420` | `316` | `42.93%` | `0.686` | |
| `MS2 9.0x (S5-S1)` | `ICEMAN 3.1 matrix BH` | `4,580` | `401` | `307` | `43.36%` | `0.671` | |
| `MS2 9.0x (S5-S1)` | `proDA` | `4,596` | `410` | `713` | `63.49%` | `0.509` | |
| `MS2 9.0x (S5-S1)` | `DEqMS` | `4,569` | `416` | `881` | `67.93%` | `0.466` | |
| `MS2 9.0x (S5-S1)` | `limma` | `4,569` | `417` | `924` | `68.90%` | `0.456` | |
| `MS2 9.0x (S5-S1)` | `MinProb + limma` | `4,596` | `384` | `816` | `68.00%` | `0.455` | |
| `MS2 9.0x (S5-S1)` | `limpa` | `4,596` | `408` | `1,039` | `71.80%` | `0.422` | |
| `MS2 9.0x (S5-S1)` | `msqrob2` | `4,046` | `373` | `1,129` | `75.17%` | `0.375` | |
| `MS2 9.0x (S5-S1)` | `MSstatsTMT` | `4,569` | `421` | `1,368` | `76.47%` | `0.370` | |
| `MS3 1.75x (S2-S1)` | **`ICEMAN 3.1 matrix dCov`** | `3,041` | **`137`** | **`2`** | **`1.44%`** | **`0.643`** | `99.0` |
| `MS3 1.75x (S2-S1)` | `ICEMAN IsoPure dCov` | `3,041` | `132` | `2` | `1.49%` | `0.627` | `57.6` |
| `MS3 1.75x (S2-S1)` | `msqrob2` | `2,581` | `129` | `11` | `7.86%` | `0.604` | `540.8` |
| `MS3 1.75x (S2-S1)` | `limma` | `3,030` | `124` | `6` | `4.62%` | `0.595` | `6.1` |
| `MS3 1.75x (S2-S1)` | `MSstatsTMT` | `3,030` | `125` | `9` | `6.72%` | `0.594` | `3,618.0` |
| `MS3 1.75x (S2-S1)` | `proDA` | `3,048` | `123` | `6` | `4.65%` | `0.591` | `1,098.3` |
| `MS3 1.75x (S2-S1)` | `limpa` | `3,048` | `122` | `7` | `5.43%` | `0.587` | `189.2` |
| `MS3 1.75x (S2-S1)` | `DEqMS` | `3,030` | `119` | `4` | `3.25%` | `0.580` | `20.5` |
| `MS3 1.75x (S2-S1)` | `ICEMAN 3.1 matrix BH` | `3,041` | `108` | `1` | `0.92%` | `0.545` | |
| `MS3 1.75x (S2-S1)` | `ICEMAN IsoPure BH` | `3,041` | `107` | `1` | `0.93%` | `0.542` | |
| `MS3 1.75x (S2-S1)` | `MinProb + limma` | `3,048` | `105` | `3` | `2.78%` | `0.532` | `7.9` |
| `MS3 9.0x (S5-S1)` | **`ICEMAN IsoPure dCov`** | `3,040` | `259` | **`48`** | **`15.64%`** | **`0.872`** | |
| `MS3 9.0x (S5-S1)` | `ICEMAN IsoPure BH` | `3,040` | `248` | `37` | `12.98%` | `0.867` | |
| `MS3 9.0x (S5-S1)` | `ICEMAN 3.1 matrix dCov` | `3,040` | `262` | `73` | `21.79%` | `0.842` | |
| `MS3 9.0x (S5-S1)` | `ICEMAN 3.1 matrix BH` | `3,040` | `257` | `67` | `20.68%` | `0.841` | |
| `MS3 9.0x (S5-S1)` | `proDA` | `3,048` | `260` | `376` | `59.12%` | `0.563` | |
| `MS3 9.0x (S5-S1)` | `MinProb + limma` | `3,048` | `259` | `989` | `79.25%` | `0.337` | |
| `MS3 9.0x (S5-S1)` | `DEqMS` | `3,031` | `264` | `1,056` | `80.00%` | `0.329` | |
| `MS3 9.0x (S5-S1)` | `limpa` | `3,048` | `268` | `1,080` | `80.12%` | `0.328` | |
| `MS3 9.0x (S5-S1)` | `limma` | `3,031` | `264` | `1,112` | `80.81%` | `0.317` | |
| `MS3 9.0x (S5-S1)` | `MSstatsTMT` | `3,031` | `264` | `1,387` | `84.01%` | `0.272` | |
| `MS3 9.0x (S5-S1)` | `msqrob2` | `2,582` | `228` | `1,202` | `84.06%` | `0.266` | |

---

### 4. Variable Column-Load Single-Cell DIA: `PXD054343` (`6` Contrasts)

*Shared inputs: `8` runs (`4v4`) per contrast across `SC300` and `SC600` load series (`2,571–2,611` proteins; `580–617` E. coli changed / `1,991–1,994` human background). `ICEMAN Wave 3` (`WPOSS v2`) uses stored run coordinates with `load_shock_guard="auto"`; `ICEMAN Wave 4 matrix` uses only the intensity matrix with `load_shock_guard="auto"` (no external run coordinates).*

| Method | Completed | TP Range | FDP Range | F1 Range | Total Elapsed (s) |
| :--- | :---: | :---: | :---: | :---: | ---: |
| **`ICEMAN Wave 3 dCov` (`WPOSS v2`)** | `6 / 6` | `425–584` | **`1.19%–4.31%`** | **`0.821–0.966`** | `78.8` |
| `ICEMAN 3.1 matrix dCov` | `6 / 6` | `400–603` | `1.02%–10.00%` | `0.793–0.965` | `95.4` |
| `ICEMAN Wave 3 BH` | `6 / 6` | `363–555` | `1.60%–2.65%` | `0.752–0.940` | |
| `proDA` | `6 / 6` | `245–549` | `5.77%–29.64%` | `0.573–0.881` | `703.5` |
| `MinProb + limma` | `6 / 6` | `432–607` | `9.24%–43.00%` | `0.709–0.818` | `42.8` |
| `limpa` | `6 / 6` | `440–583` | `16.98%–51.94%` | `0.625–0.793` | `99.5` |
| `msqrob2` | `6 / 6` | `234–550` | `16.43%–63.56%` | `0.395–0.720` | `1,314.5` |
| `limma` | `6 / 6` | `235–554` | `10.86%–63.27%` | `0.397–0.718` | `10.5` |
| `DEqMS` | `6 / 6` | `214–553` | `10.83%–63.60%` | `0.391–0.709` | `153.0` |
| `MSstats` | `6 / 6` | `207–520` | `10.39%–57.12%` | `0.424–0.709` | `6,717.3` |

---

### 5. Real Clinical Negative Controls (`50` Random Splits)

*Empirical FWER is the proportion of random splits producing `>= 1` call at `q <= 0.05`. `ER+`: `30` disjoint-arm `4v4` random splits (`15` within objective-response `OR` and `15` within progressive-disease `PD` clinical plasma strata, `4,198–4,308` proteins). `CSF` (`PXD043476`): `20` balanced `8v8` splits from `90` runs (`424–503` proteins).*

| Cohort | Method | Completed | Splits With Calls | Empirical FWER | Total False Calls | Total Elapsed (s) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: |
| `ER+` | **`ICEMAN Wave 3`** | `30 / 30` | **`0`** | **`0.00%`** | **`0`** | `282.5` |
| `ER+` | **`ICEMAN Wave 4 matrix`** | `30 / 30` | **`0`** | **`0.00%`** | **`0`** | `303.5` |
| `ER+` | **`DEqMS`** | `30 / 30` | **`0`** | **`0.00%`** | **`0`** | `1,428.8` |
| `ER+` | **`proDA`** | `30 / 30` | **`0`** | **`0.00%`** | **`0`** | `9,874.6` |
| `ER+` | **`MSstats`** | `30 / 30` | **`0`** | **`0.00%`** | **`0`** | `15,326.9` |
| `ER+` | `limma` | `30 / 30` | `1` | `3.33%` | `1` | `121.9` |
| `ER+` | `limpa` | `30 / 30` | `3` | `10.00%` | `3` | `1,566.4` |
| `ER+` | `msqrob2` | `30 / 30` | `3` | `10.00%` | `3` | `17,169.3` |
| `ER+` | `MinProb + limma` | `30 / 30` | `9` | `30.00%` | `14` | `659.4` |
| `CSF` | **`MinProb + limma`** | `20 / 20` | **`0`** | **`0.00%`** | **`0`** | `74.5` |
| `CSF` | **`limpa`** | `20 / 20` | **`0`** | **`0.00%`** | **`0`** | `357.2` |
| `CSF` | **`proDA`** | `20 / 20` | **`0`** | **`0.00%`** | **`0`** | `1,117.2` |
| `CSF` | **`MSstats`** | `20 / 20` | **`0`** | **`0.00%`** | **`0`** | `1,663.3` |
| `CSF` | `DEqMS` | `20 / 20` | `1` | `5.00%` | `1` | `375.3` |
| `CSF` | `limma` | `20 / 20` | `2` | `10.00%` | `2` | `24.2` |
| `CSF` | `ICEMAN Wave 3` | `20 / 20` | `3` | `15.00%` | `3` | `55.4` |
| `CSF` | `msqrob2` | `20 / 20` | `3` | `15.00%` | `3` | `1,155.8` |

---

### 6. Confounded `45.7%`-MNAR Simulation (`40` Cohorts, Fresh Processes)

*Shared inputs: `20` null + `20` mixed protein-level cohorts (`N = 80`, `G = 4,000`, `k = 3` latent factors, `|r| = 0.45` with group, `45.70%` MNAR, `200` true effects per mixed cohort). Every timing below measures fresh interpreter processes including startup and disk I/O (Dev Wave 4 `cSVA` re-run fresh-process in the paired 9-workflow benchmark). `DEqMS` completed `0 / 40` fits because protein-level cohorts carry a constant feature count (`1` row per protein), preventing loess count-variance estimation.*

| Method | Null FWER (`20`) | Mixed Mean TP | Mixed Mean FP | Mixed Mean FDP | Mixed Mean F1 | Total Mixed Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`ICEMAN Wave 4 cSVA`** | **`0 / 20 (0.00%)`** | **`101.40`** | **`0.85`** | **`0.83%`** | **`0.670`** | **`63.8`** *(fresh proc)* |
| `MinProb + sva + limma` (R) | `0 / 20 (0.00%)` | `95.90` | `4.75` | `4.68%` | `0.638` | `253.1` *(fresh proc)* |
| `MinProb + limma` (R, no SVA) | `20 / 20 (100.00%)` | `106.10` | `64.65` | `37.66%` | `0.572` | `39.4` *(fresh proc)* |
| `ICEMAN Wave 3 cSVA` | `0 / 20 (0.00%)` | `78.85` | `0.10` | `0.13%` | `0.565` | `56.6` *(fresh proc)* |
| Unadjusted `limma` (R) | `18 / 20 (90.00%)` | `104.25` | `68.40` | `39.27%` | `0.559` | `29.2` *(fresh proc)* |
| Unadjusted `limpa` (R) | `20 / 20 (100.00%)` | `117.65` | `126.05` | `51.56%` | `0.530` | `866.0` *(fresh proc)* |
| `DEqMS` (R) | `EXIT (0 / 20)` | `EXIT (0 / 20)` | | | | |

---

### 7. Biobank Wall-Time, Peak RAM, and Accuracy Scaling (`5,000` Proteins, `25,000` Precursors, `40%` Missing)

*Sequential single-process measurements (including interpreter startup and I/O), `4` OpenMP threads, `1` BLAS thread, `600 s` hard wall-time limit. Decimal SI RAM (`1 MB = 10^6 bytes`, `1 GB = 10^9 bytes`). `ICEMAN Wave 5` was benchmarked sequentially against Dev Wave 4 on the exact same frozen `Scale200/500/2000` binaries (`0.0` score difference, identical TP/FP/F1, `0` temporary spill files at `N = 500` and `2,000`).*

| Samples (`N`) | `ICEMAN Wave 5` | `ICEMAN Wave 3` (earlier scaling run) | `MSstats 4.14.2` | `limpa 1.7.0` | `msqrob2 1.14.1` | `proDA 1.20.0` | `DEqMS 1.24.0` | `MinProb + limma` | `limma` *(no MNAR)* |
| ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`200`** | **`15.5 s` / `550 MB`** (`F1 0.868`, `2.73%` FDP; Wave 4: `26.1 s`) | `17.5 s` / `553 MB` (`F1 0.868`) | **TIMEOUT (`>600 s`, `2.92 GB`)** | **TIMEOUT (`>600 s`, `440 MB`)** | `264.8 s` / `1.06 GB` (`F1 0.684`) | `424.6 s` / `1.05 GB` (`F1 0.745`) | `4.8 s` / `254 MB` *(only `18/5,000` tested)* | `3.4 s` / `281 MB` (`F1 0.756`, `3.72%`) | `3.5 s` / `269 MB` (`F1 0.831`, `4.90%`) |
| **`500`** | **`30.6 s` / `470 MB`** (`0` spill, `F1 0.976`, `2.78%` FDP; Wave 4: `45.6 s`) | `38.4 s` / `446 MB` (`F1 0.976`) | **TIMEOUT (`>600 s`, `6.14 GB`)** | **TIMEOUT (`>600 s`, `986 MB`)** | `328.8 s` / `1.18 GB` (`F1 0.925`) | **TIMEOUT (`>600 s`, `1.41 GB`)** | `11.8 s` / `456 MB` *(only `6/5,000` tested)* | `10.2 s` / `463 MB` (`F1 0.924`, `8.10%`) | `6.3 s` / `444 MB` (`F1 0.950`, `7.40%`) |
| **`2,000`** | **`151.4 s` / `1.29 GB`** (`0` spill, `-18.7%` CPU vs Wave 4 `163.6 s`, `F1 0.891`) | `158.2 s` / `1.18 GB` (`F1 0.891`) | **TIMEOUT (`>600 s`, `27.45 GB`)** | **TIMEOUT (`>600 s`, `3.88 GB`)** | `385.0 s` / `2.37 GB` (`F1 0.890`) | **TIMEOUT (`>600 s`, `2.47 GB`)** | **EXIT (`68.2 s`, `1.56 GB`)** | `66.5 s` / `1.56 GB` (`F1 0.913`, `14.49%`) | `17.7 s` / `1.47 GB` (`F1 0.888`, `20.03%`) |

---

### Scope of the earlier comparison

- **Where competitors matched or beat `ICEMAN`:**
  1. On `CSF` clinical splits (`20`), `MSstats`, `MinProb + limma`, `limpa`, and `proDA` (`0 / 20`) and `DEqMS` (`1 / 20`) beat `ICEMAN` (`3 / 20`) and `msqrob2` (`3 / 20`).
  2. Under unweighted `BH` alone (without `dCov`), `MSstatsTMT` beat `ICEMAN BH` on F1 for `MS2` and `MS3 S2-S1`, `DEqMS` beat `ICEMAN BH` on `MS3 S2-S1`, and `MinProb + limma` beat Dev Wave 3 `BH` on `SC300_S1-S2`. Default `ICEMAN dCov` (both full and matrix-only) won F1 on all `16 / 16` known mixtures.
  3. On `Scale2000`, `MinProb + limma` achieved higher F1 (`0.913`, `14.49%` FDP) than `ICEMAN dCov` (`0.891`, `19.09%` FDP) and `ICEMAN BH` (`0.706`, `45.25%` FDP); every workflow that completed `Scale2000` exceeded `14%` observed FDP on that synthetic panel.
  4. `proDA` achieved lower FDP on Evosep `1.25x` (`2.20%` vs Wave 5 `4.90%`) and `1.50x` (`4.53%` vs `4.93%`) at a steep recall penalty (`356` vs `738` TPs and `758` vs `1,002` TPs). `limma` and `MinProb + limma` were fastest at large `N` because neither models precursor-level MNAR likelihoods.
- **Matrix-only ablation caveat:** Comparing Dev Wave 3 (with stored `iota`, `WPOSS` coordinates, and `ER+` QC annotations) against `ICEMAN Dev Wave 4 matrix` (matrix and plex codes only) changes both release version and annotations; on `SC600_S2-S3`, omitting run coordinates pushed `ICEMAN Wave 4 matrix` FDP to `10.00%` (`F1 0.937` vs `2.50%` / `0.961` with `WPOSS`), so this comparison cannot isolate the effect of run-load annotations.
- **Timing caveat:** Accuracy fits ran concurrently on a shared host; the earlier scaling rows and the paired Dev Wave 4 vs Dev Wave 5 scaling check ran sequentially one benchmark process at a time (`loadavg` at end of the `Dev Wave 4`/`Dev Wave 5` run was `9.6`, so exact wall times reflect paired same-host relative ratios alongside standalone Dev Wave 5 profiling measurements).
