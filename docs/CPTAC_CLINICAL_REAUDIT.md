# Which CPTAC survival signals held up?

**Clinical re-audit 2 | Human tumour proteomics | Dev Wave 6 baseline & Dev Wave 7 (`v0.1.0`) replay**

The five-method comparison below used the original survival penalty. The [Dev Wave 7 replay](HEAD_TO_HEAD_BENCHMARKS.md#working-expected-fisher-aft-and-cptac) used the same patients and shuffles. The two original PDAC hits remained, with BH q changing from 0.01482 to 0.02088 for both.

PBLD and ARRB1 were the two pancreatic cancer survival hits shared by ICEMAN and MinProb plus Cox. Higher tumour abundance was associated with longer survival. Both proteins also had lower average abundance in tumour than in matched normal tissue. These comparisons answer different questions, and 40 of the 44 paired patients contributed to both.

The complete-case accelerated failure time (AFT) screen made frequent calls after we shuffled outcomes. Few deaths and a sharp fall in the fitted scale accompanied many of its strongest hits. The rank calculation below shows how far those rows affected other genes. The data do not establish that every extra call is false.

## A. Five methods on the same patients and outcomes

We matched tumour columns to unique case IDs in the Clinical Proteomic Tumor Analysis Consortium (CPTAC) tables. We required positive overall survival time in days and an event indicator of 0 or 1. Each patient contributed one tumour. Deaths are events. Every gene row entered the screen before method-specific eligibility checks.

| Cohort | Tumours | Eligible patients | Deaths | Gene rows | Missing values in eligible tumours | Selected AFT family |
|---|---:|---:|---:|---:|---:|---|
| Pancreatic ductal adenocarcinoma (PDAC) | 105 | 97 | 71 | 11,404 | 242,531 / 1,106,188 | Weibull |
| Glioblastoma (GBM) | 99 | 90 | 64 | 12,100 | 158,474 / 1,089,000 | Lognormal |

We used Benjamini-Hochberg (BH) q ≤ 0.05 within each method, cohort and draw. Each shuffle moved survival time and the death indicator together within strata defined by sex, age below 65 or at least 65, and stage in PDAC. The column labelled any counts shuffles with at least one call. The last counts all gene calls across shuffles, including repeats.

| Method | PDAC original | PDAC any | PDAC shuffled calls | GBM original | GBM any | GBM shuffled calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ICEMAN Firth AFT (min 15/20 deaths) | 2 | 1/20 | 1 | 0 | 0/20 | 0 |
| Complete-case survreg | 46 | 19/20 | 223 | 13 | 18/20 | 106 |
| MinProb plus survreg | 14 | 1/20 | 1 | 0 | 0/20 | 0 |
| Complete-case Cox | 7 | 9/20 | 16 | 1 | 2/20 | 3 |
| MinProb plus Cox | 2 | 0/20 | 0 | 0 | 0/20 | 0 |

The only shuffled Firth call was ENSG00000114904.13 in PDAC draw 20 (q = 0.0394553). MinProb plus Cox made no shuffled calls and found the same two original PDAC genes. These are empirical false-positive counts under the shuffle control. Twenty draws give limited precision, continuous age still varies within bands and the earlier method development used these draws. This is a repeat stress test. It cannot establish a population error rate, immunity to missingness or clinical benefit.

### What the survival fits used

* We adjusted for age in decades centred at 60 and sex, adding stage in PDAC with stage II as reference. The two missing stage entries formed an explicit category. There were 16 PDAC strata and four GBM strata. We recreated the 20 permutations with NumPy seed 170300 plus the raw number of tumours. Matrices, curves, identifiers and permutation indices matched the saved Dev Wave 6 survival validation inputs exactly.
* We fitted `iceman.survival` with the cohort family selected from covariate-only likelihoods. We reproduced the prior detection curves and subtracted 20 from abundances with the corresponding intercept adjustment. The signed Firth root squared uses an F tail with 1 and effective deaths minus design width degrees of freedom. Rows with fewer than 15 observed deaths or 20 effective deaths were excluded. Other failed fits stayed at p = 1. Original BH families contained 9,784 PDAC rows (8,958 successful fits) and 11,056 GBM rows (11,049 successful).
* We used the same R survival package settings for `survreg` and Cox fitting as in the Dev Wave 6 validation. We tested the added abundance term with a one-degree-of-freedom likelihood ratio, using the same patients in each null and alternative. Complete-case fits required more than design width plus one measurements and at least three deaths, dropping dependent covariate columns by QR decomposition. Skipped or non-finite tests and flagged failures contributed p = 1 to the full family. Cox used Efron ties.
* For MinProb we filled each missing value once with a normal draw centred at that patient's first abundance percentile. The standard deviation was the median gene standard deviation among rows observed in over half the patients. We reused that matrix across draws and methods (R seed 170317 plus eligible patient count). All 42 sets of likelihood ratios for the three existing comparators matched the saved binaries exactly. We added MinProb plus survreg using the same family and fitting settings.

## B. Where the apparent evidence came from

### Missingness travelled in groups

We joined all 44 PDAC normal columns to tumours by exact case ID, then aligned the 11,404 versioned gene IDs. Of **501,776 patient-gene pairs**, 391,987 had both measurements, **109,553 lacked both**, 67 lacked tumour alone and 169 lacked normal alone. Among the 109,789 pairs missing either value, 99.785% lacked both. Counting individual values, 219,106 of 219,342 missing values belonged to double gaps.

For each tumour column we recorded which genes were present. We grouped columns with fewer than 100 disagreements, a cut inside a wide empty interval. The largest within-group distance and smallest between-group distance were 26 and 1,256 for PDAC, and 22 and 1,154 for GBM. This gave 24 PDAC and 11 GBM groups. Every hit's binary presence pattern covered whole groups. Group numbers follow the first column in the source file.

As a further check, the median number of discrepancies between a tumour and a normal column was three for the 44 true pairs, three for 50 different-patient comparisons within a group and 1,616 for 1,842 comparisons across groups. These ordered comparisons reuse patients. This supports a shared technical pattern consistent with tandem mass tag (TMT) plex dropout. The gene tables lack channel maps, plex identifiers and precursor acquisition records. They cannot establish TMT11 membership or distinguish a missed trigger from later processing.

### Exact hit masks

**GBM** had five distinct masks among 13 hits. Six genes shared the same eight of 99 tumour columns (IGHV3-53, IGHV1-69D, ABHD14A, TSPOAP1, SLC52A3 and SRRM4). Seven of those patients qualified, six with deaths. Four genes shared another nine columns (TMEM235, PCDHGA3, HOXA5 and DNAJB7), yielding eight eligible patients and six deaths. CCDC3 covered a different single group, GAL3ST3 two groups and CNTN6 four. Twelve hits failed the event guard. CNTN6 had 33 observations, 26 deaths, residual df 28 and scale 0.6001. Its Firth q was 0.9700. A uniform explanation of all 13 as collapsed fits would overstate the evidence.

**PDAC** had 24 distinct masks among 46 hits. Twenty-two genes were observed in all 105 columns. ITK and JOSD1 shared a ten-column mask. The remaining 22 masks each occurred once among hits. Of the 20 hits excluded by the event guard, five covered two groups, 12 covered three, two covered four and MAP3K1 covered five. Only 12 of those 20 appeared in the first 25 ranks.

### The fitted log-time scale

The first four PDAC genes differ in raw p-value but share the smallest BH q (0.0005591753). The table compares the covariate-only scale with the scale after adding abundance on exactly the same cases. Residual degrees of freedom (df) equal measured patients minus the fitted covariate rank, one abundance coefficient and one scale parameter.

| Gene | Patients | Deaths | Null scale | Full scale | Residual df |
| --- | ---: | ---: | ---: | ---: | ---: |
| PDAC ALPK2 | 12 | 8 | 0.41281 | 0.06153 | 5 |
| PDAC ITK | 10 | 7 | 0.25001 | 0.03742 | 3 |
| PDAC NUFIP1 | 10 | 6 | 0.28852 | 0.03364 | 2 |
| PDAC NSUN3 | 10 | 8 | 0.16657 | 0.03484 | 1 |
| PDAC ARRB1 | 97 | 71 | 0.61505 | 0.52613 | 88 |
| PDAC PBLD | 97 | 71 | 0.61505 | 0.53171 | 88 |
| PDAC LIPF | 10 | 7 | 0.41162 | 0.18593 | 3 |
| GBM TMEM235 | 8 | 6 | 0.56825 | 0.05740 | 3 |
| GBM IGHV3-53 | 7 | 6 | 0.30009 | 0.02963 | 2 |
| GBM CNTN6 | 33 | 26 | 0.78482 | 0.60008 | 28 |

A narrow fitted distribution can give a large likelihood gain when only a few observations constrain the fit. The scale comparison is descriptive. The audit tables include the rank, scale, iteration count, solver flag and public-function refit for each hit. The extra column `df_event` counts deaths minus location coefficients and can be negative. It is separate from residual df.

The earlier screen used the package's internal fitting routines with 50 AFT iterations, specific starting values and tolerances. In a second check with public `survreg()` defaults, six PDAC rows (ALPK2, ITK, NSUN3, SECTM1, DISP1 and CDON) and one GBM row (TSPOAP1) gave convergence warnings and different likelihood ratios. For NSUN3 the public scale was 0.2023 versus 0.03484 in the screen. The 46 and 13 counts describe the specified workflow. The public check refitted selected rows only.

### How many genes crossed the BH boundary because of sparse ranks?

At rank k among m tests the BH cutoff is 0.05 × k / m. **The 23-fold ratio is 46 divided by 2.** It compares two chosen ranks at fixed m. The Firth screen has a different denominator and changes the p-values. To isolate the rank effect we kept all other complete-case p-values unchanged and reran BH twice.

| Method | PDAC original | PDAC any | PDAC shuffled calls | GBM original | GBM any | GBM shuffled calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original survreg | 46 | 19/20 | 223 | 13 | 18/20 | 106 |
| Set event-ineligible p to 1 | 13 | 5/20 | 8 | 0 | 1/20 | 1 |
| Remove event-ineligible rows | 14 | 6/20 | 9 | 0 | 1/20 | 1 |

At fixed m = 11,404 the PDAC cutoff moved from 0.000201684 to 0.000056998, a factor of 3.54. Of the 26 eligible hits, **13 lost significance and 13 remained**. Removing the excluded rows from the denominator as well left 14, including BCL6 (q = 0.04396 versus 0.05123 at fixed m). In GBM the remaining CNTN6 call also fell away. The original call sets differed by 44 PDAC genes and 13 GBM genes. That difference combines eligibility, model fitting and multiplicity. It gives no ground truth for individual genes.

Changing only which tests contributed to BH also changed the shuffled results. Of 223 PDAC and 106 GBM complete-case shuffled calls, 179 and 98 respectively failed the event guard. Recalculating BH at fixed family size left eight calls in five PDAC shuffles and one call in one GBM shuffle. Sparse eligibility explains much of the difference. The remaining comparison changes several parts of the model together, so it cannot isolate the effect of the Firth penalty.

## C. Within-patient tumour versus normal abundance

| Gene and source ID | Measured patients | Firth log-time coefficient | p | BH q | MinProb plus Cox q | BH after leaving one patient out |
|---|---:|---:|---:|---:|---:|---:|
| PBLD ENSG00000108187.16 | 97/97 | +0.659296 | 3.030393e-6 | 0.01482468 | 0.01151039 | 96/97 |
| ARRB1 ENSG00000137486.17 | 97/97 | +1.591601 | 2.796017e-6 | 0.01482468 | 0.00773974 | 96/97 |

Both rows covered all 71 deaths. **MinProb plus Cox found exactly these two genes.** Imputation left both rows untouched. We recalculated BH from the 97 stored Dev Wave 6 leave-one-patient-out fits. Both coefficients stayed positive throughout. Omitting the fourth eligible patient took both q-values to 0.0531223. This checks influence after selection within PDAC.

### Tumour minus normal, in log2 units

We used all 88 columns, including pairs without eligible survival records. For Student's two-sided paired t-test we used complete differences per gene. For limma and ICEMAN we used an intercept, 43 patient indicators and a tumour indicator. limma reports a moderated t. ICEMAN reports a likelihood ratio, shown as its signed square root with the engine's F-tail p-value and ordinary BH q. Its fitted coefficient can differ from the arithmetic mean difference.

| Gene / test | Log2 change | t or signed root | p | BH q |
| --- | ---: | ---: | ---: | ---: |
| PBLD / Student | -1.0198331 | -6.438605 | 8.4090534e-08 | 5.9637342e-07 |
| PBLD / limma | -1.0198331 | -6.6434119 | 2.9367624e-08 | 2.2267845e-07 |
| PBLD / ICEMAN | -1.125284 | -6.8254663 | 1.5476656e-08 | 1.156591e-07 |
| ARRB1 / Student | -0.17785394 | -4.0859294 | 0.00018800159 | 0.0005987071 |
| ARRB1 / limma | -0.17785394 | -3.8013167 | 0.00041641893 | 0.0011979923 |
| ARRB1 / ICEMAN | -0.1637043 | -3.6244936 | 0.00071272414 | 0.0018919707 |

Each target has 44 complete pairs (Student df 43). For 103 other genes only one complete pair was available. We retained the full 11,404-row family for Student BH. Restricting BH to 11,301 testable rows gives q = 5.909870e-7 for PBLD and 0.000593300 for ARRB1. limma and ICEMAN returned 11,404 finite tests each. limma reported partially missing coefficients for 5,194 genes with incomplete patient coverage. The tissue contrasts were estimable, and we checked them against the mean paired differences.

### The same contrast for sparse survival hits

| Gene | Pairs | Mean change | Student t | Student p | Student q | limma q | ICEMAN change | ICEMAN q |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NUFIP1 | 5 | -0.1496 | -0.79176 | 0.4728 | 0.56643 | 0.57275 | -0.19937 | 0.4637 |
| ITK | 5 | -0.15569 | -0.60727 | 0.57645 | 0.66173 | 0.61734 | -2.4556e-06 | 0.99999 |
| NSUN3 | 3 | -0.073351 | -0.27255 | 0.81076 | 0.86362 | 0.8497 | -0.10768 | 0.84341 |
| ALPK2 | 5 | -0.75776 | -1.0098 | 0.36973 | 0.46492 | 0.29409 | -0.60411 | 0.35937 |
| LIPF | 5 | 0.48629 | 0.57833 | 0.59404 | 0.67738 | 0.54718 | 0.3269 | 0.73674 |

All five comparators have little paired information. Failure to detect a difference in three or five pairs leaves considerable uncertainty. The tissue comparison supports lower average abundance for the two survival targets. It cannot establish that changing abundance affects survival, that these are independent prognostic markers or that tumour depletion predicts survival in another cohort.

## Evidence and reproduction

The archived input hashes identify all seven primary CPTAC tables, the local GENCODE v46 GTF, prior Dev Wave 6 validation inputs and software sources. We used gene-level log2 reference intensity after the supplied normalisation, one row per gene for `iceman.de`, with further normalisation off. The inputs contain no peptide-level replication.

We joined unique stable Ensembl IDs to GENCODE v46 gene names and HGNC IDs. Versions matched exactly for 32/46 PDAC and 10/13 GBM hits. We retained both IDs for the remaining 17 version changes, including ITK (.13 to .14) and TMEM235 (.12 to .14). No symbol was assigned by name similarity.

We compiled the native library locally from the pre-release Dev Wave 6 build (and replayed the updated working-information survival penalty introduced in Dev Wave 7 and shipped in `v0.1.0`) and called its public Python APIs. We used Python 3.12, NumPy 2.5.5, no SciPy, R 4.4.3, survival 3.8-12 and limma 3.62.1. This analysis covers the two CPTAC cancer cohorts only and does not touch the PXD016278 cerebrospinal fluid data.

The companion reproduction archive contains `reproduce.sh` for the full fit and `audit_recount.R` for the independent base-R recount, which rebuilds eligibility, event counts, strata, missingness groups, annotation joins, paired tests and BH decisions from the primary tables and saved outputs without refitting ICEMAN. These large primary tables stay outside the software package.

[Read the v0.1.0 FAFO report](FAFO_V010.md) · [View the survival methods](METHODS_AND_BENCHMARKS.md#firth-anchored-accelerated-failure-time-model)
