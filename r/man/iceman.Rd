\name{iceman_de}
\alias{iceman_de}
\alias{iceman_version}
\alias{iceman_ptm}
\alias{iceman_host_profiles}
\alias{iceman_from_maxquant}
\alias{iceman_from_diann}
\title{Protein differential abundance with ICEMAN}
\description{Fit a censored model to log2 intensities, with an optional
multi-factor design. The loaders return arguments for \code{iceman_de}.}
\usage{
iceman_de(Y, protein_id, design = NULL, contrast = NULL, group = NULL,
  normalize_mode = "auto", cov_mode = "struct_qc",
  ion_qc = NULL, cell_spec_features = NULL, ion_cscore = NULL,
  Q_sub_raw = NULL, decoy_mu = NULL, decoy_var = NULL,
  anchor_kappa = 1.3, use_ascertainment = TRUE, cross_fit_cell_var = TRUE,
  use_3stratum = TRUE, anchor_q_3stratum = .25, bridge_ties = TRUE,
  rho_miss_override = NULL, use_mcbky = FALSE, mcbky_min_k = 2L,
  mcbky_eta_damp = .75, t_df_polish = 0, require_obs_estimable = FALSE,
  enforce_k1_var_floor = TRUE, pw_shorth_frac = .35, bb_mcar_mode = TRUE,
  protein_offset = NULL, protein_offset_var = NULL,
  center_offset_per_site = TRUE, protein_offset_aligned_to = "auto",
  data = NULL, grp = NULL, design_matrix = NULL, .offset_pre_normalized = FALSE, v2_core = TRUE,
  isolation_interference = NULL, rt = NULL, plex_codes = NULL,
  load_shock_guard = "off", im = NULL, charge = NULL, ortho_multi = "auto",
  csva = "off", controls = NULL, dpc = NULL, sigma2 = NULL, k_max = 10L,
  min_df_perp = 20L, sample_ids = NULL, peptides = 2L, premoderated = FALSE,
  control_mask = NULL, anchor_factors = FALSE, return_receipt_state = FALSE)
iceman_from_maxquant(x, samples = NULL, protein = NULL)
iceman_from_diann(x, samples = NULL, protein = "Protein.Group",
  quantity = "Precursor.Quantity", max_q = .01, pg_q_max = .01)
iceman_version()
iceman_ptm(Y_site, site_ids, group = NULL, design = NULL, contrast = NULL,
  protein_offset = NULL, protein_offset_var = NULL,
  host_protein_ids = NULL, host_unique_proteins = NULL,
  Y_global = NULL, global_protein_ids = NULL, global_normalize_mode = "auto",
  unmapped_site_policy = "skip", center_offset_per_site = TRUE,
  protein_offset_aligned_to = "auto", allow_unadjusted = FALSE, ...,
  data = NULL, grp = NULL, design_matrix = NULL,
  joint = NULL, global_matrix = NULL, use_hc2_guard = TRUE)
iceman_host_profiles(Y, protein_id, normalize_mode = "auto", ion_qc = NULL,
  cell_spec_features = NULL, enforce_k1_var_floor = TRUE, pw_shorth_frac = .35)
}
\arguments{
  \item{return_receipt_state}{Retain sensitive fit inputs for
  \code{\link{iceman_export_r_receipt}}. Defaults to false.}
\item{control_mask}{Binary vector in sorted retained protein order selecting independently
chosen null controls for alignment. Anchored fits keep controls in the testing family with \code{p = 1}. Supply either this argument or \code{controls}.}
\item{anchor_factors}{Logical. Restrict factor learning to controls as well.
Requires a control mask.}
\item{csva}{Use \code{"anchor_align"}, \code{"anchor_factors"}, \code{"pa_eb"}, \code{"auto"}, \code{"ruv"} or \code{"strict_orthogonal"} to fit
\code{\link{iceman_csva}} on the protein profiles. The default is \code{"off"}.
Supplying \code{control_mask} selects control alignment
by default. Anchored modes use the profile test even with zero factors.
Other modes keep the original DE result below the residual degrees of
freedom threshold or when no factors are retained. Diagnostics in \code{attr(result, "diag")} have the prefix \code{csva_}, including \code{csva_joint_r2}, \code{csva_signal_attenuation_ratio}, \code{csva_absorption_risk} and \code{csva_warning}.}
\item{controls,dpc,sigma2,k_max,min_df_perp,sample_ids,peptides,premoderated}{
Arguments to \code{\link{iceman_csva}}. Supply controls, variances and peptide
counts in protein output order and run inputs in original column order.
The default threshold is 20 residual degrees of freedom.}
\item{ortho_multi}{Use \code{"auto"} or \code{"on"} to learn auxiliary weights when the design has off-target conditions. Use \code{"off"} to disable. Two-group designs bypass the fit.}
\item{isolation_interference}{Fraction of co-isolated signal per ion or ion by run. Alternatively pass a list of \code{iota}, \code{kappa}, \code{background}, \code{omega} and optional \code{floor}, \code{scale} or \code{m_eff}. Omit to disable IsoPure.}
\item{plex_codes}{One multiplex identifier per run. The default treats all runs as one plex.}
\item{rt,im,charge}{Optional retention time, ion mobility and charge vectors, one value per ion.}
\item{load_shock_guard}{Use \code{"off"} for diagnostics only, \code{"auto"} for stable-core confirmation or \code{"on"} for known variable load. The guard requires \code{M >= 30} precursors and proteins with \code{K_g >= 3} precursors each, and we recommend per-precursor \code{(rt, im, charge)} for \code{"auto"}. Inspect \code{attr(result, "diag")} for activation and interference estimates.}
\item{joint}{Use joint host and site inference. Defaults to true for a global assay or named host table. Direct offsets retain the previous method unless explicitly enabled. Joint offsets must follow sorted unique site order.}
\item{global_matrix}{Alias for \code{Y_global}.}
\item{use_hc2_guard}{Apply the moderated contrast variance floor in the joint fit.}
\item{Y}{Numeric matrix of log2 intensities, ions by runs. Use NA or NaN for missing observations. Use at least two runs. Memory use for covariance matrices grows with the square of the run count.}
\item{protein_id}{One identifier per ion. Repeated identifiers group ions into proteins.}
\item{design,design_matrix}{Supply a numeric matrix with one row per run, or pass a one-sided formula such as \code{design = ~ grp + batch} with \code{data}. The alias \code{design_matrix} accepts a numeric matrix. An explicit design takes precedence over \code{group}.}
\item{data}{A data frame in the same order as the intensity columns. Missing values in the formula variables cause an error.}
\item{contrast}{An estimable numeric vector in design column order, an exact column name such as \code{"grp1"}, or a difference such as \code{"A - B"} for columns A and B. Check \code{colnames(model.matrix(~ grp, data))} for the available coefficient names.}
\item{group,grp}{Binary vector for a two-group analysis with at least three runs. The effect is group 1 minus group 0. For factors it is the second level minus the first.}
\item{normalize_mode}{One of auto, oof_shorth, shorth_ion, shorth_ion_force, global, stratified or none. Automatic mode runs gated split-half Shorth normalisation.}
\item{cov_mode}{Use structural quality covariates (struct_qc) or four basic covariates (base4) for multiple testing.}
\item{ion_qc,ion_cscore}{Optional ion quality and confidence vectors.}
\item{cell_spec_features}{Optional ion by run by feature array, with 1 to 31 features. A named list of ion by run matrices uses built-in ICEMAN feature transforms on the first 30 entries.}
\item{Q_sub_raw,decoy_mu,decoy_var}{Supply together. An ion by run matrix of probabilities in [0,1), and per-run decoy means and variances. Positive probabilities mark soft observations.}
\item{anchor_kappa}{Detection curve anchor multiplier.}
\item{use_ascertainment}{Apply the ascertainment correction.}
\item{cross_fit_cell_var}{Cross-fit cell variance when features are supplied.}
\item{use_3stratum,anchor_q_3stratum}{Enable the third variance stratum for eligible two-group designs and set its anchor quantile.}
\item{bridge_ties}{Refit eligible disconnected proteins with a bridging prior.}
\item{rho_miss_override}{Optional missingness correlation between 0 and 0.95.}
\item{use_mcbky,mcbky_min_k,mcbky_eta_damp}{Enable adaptive multiple testing and set minimum ion count and damping.}
\item{t_df_polish}{Degrees of freedom for optional robust polishing. Zero disables it.}
\item{require_obs_estimable}{Mask tests whose contrast is only identified through censoring.}
\item{x}{A data frame or tab-separated file of raw intensities. DIA-NN long reports need Run and Precursor.Id.}
\item{samples}{Run names in analysis order. Supply explicitly for wide tables with numeric metadata.}
\item{protein}{Protein identifier column. MaxQuant uses Proteins or Leading razor protein by default.}
\item{quantity,max_q,pg_q_max}{Quantity column, precursor \code{Q.Value} ceiling, and protein-group \code{Global.PG.Q.Value} (or \code{Lib.PG.Q.Value}) ceiling for DIA-NN reports (pass \code{NULL} to disable).}
\item{enforce_k1_var_floor}{Enforce the built-in ICEMAN variance floor for single-ion proteins.}
\item{pw_shorth_frac}{Fraction for the pairwise Shorth in automatic normalisation, between zero and one.}
\item{bb_mcar_mode}{Estimate beta-binomial run dropout for multi-ion data without host offsets.}
\item{Y_site,site_ids}{Site ion log2 intensities and matching site identifiers.}
\item{protein_offset,protein_offset_var}{Optional host log2 intensities and nonnegative variances, in run order. For direct offsets, shifts are estimated from site intensities minus the centred host offsets and applied to physical site intensities before fitting the detection curve. With \code{normalize_mode = "none"} or no finite overlap, no shifts are applied. \code{iceman_ptm} warns if host uncertainty cannot be propagated because the variance is missing.}
\item{allow_unadjusted}{By default \code{iceman_ptm} requires host offsets or a paired global table. Set to TRUE to test site abundance alone.}
\item{v2_core}{Use censored baseline refinement, moderated HC2 and directional weighting. Set to FALSE to reproduce v1.1 inference.}
\item{.offset_pre_normalized}{Internal flag used by \code{iceman_ptm} for paired global profiles. The global and site tables then have separate normalisation steps.}
\item{protein_offset_aligned_to}{Use rows, unique_sorted or auto. Auto favours input row order when dimensions coincide.}
\item{center_offset_per_site}{Centre offsets when the null design includes the intercept.}
\item{Y_global,global_protein_ids,global_normalize_mode}{Matched global ion matrix, identifiers and normalisation for estimating host offsets.}
\item{host_protein_ids,host_unique_proteins}{Supply hosts per input row, per sorted site or as a vector named by site. Supply host table identifiers when using a separate offset table.}
\item{unmapped_site_policy}{Use skip for missing offsets or zero for unadjusted sites.}
\item{...}{Options for \code{iceman_de} in decoupled mode. Joint fits accept \code{normalize_mode} (auto, oof_shorth, global or none), \code{site_ion_weights} and \code{require_obs_estimable}.}
}
\value{Host profiles contain protein_id, offset and variance. PTM results use site identifiers in the protein_id column. The loaders return a list with \code{Y} and \code{protein_id}, treating non-positive values as missing before log2 transformation. The version function returns \code{"0.1.0"}.
The analysis returns one row per retained protein in sorted order.
\code{logFC} equals \code{delta}, \code{lrt} is the likelihood-ratio statistic and
\code{t} its signed square root. \code{p_value} equals the raw \code{p_bh}.
\code{q_bh} is the ordinary BH adjustment. \code{q_value} equals the final
\code{q_dcov} after directional weighting and null budget adjustment in v2. MC-BKY is a legacy option.
The v2 columns \code{s_tilde} and \code{null_budget_cap} give the label-blind
scale and the upper bound for the cohort null budget.
When OrthoMulti fits auxiliary weights, \code{unweighted_storey} is TRUE.
These fits use the number of raw p-values above 0.5 plus one to estimate
the null tail mass. Directional weights still determine the ranking.
Other fits omit this column and retain the weighted estimate.
The output includes ion and run counts, estimability, standard errors, effective
degrees of freedom and native status codes. Runs in general designs are
counted by the sign of the canonical contrast.}
\section{Python and R result columns}{
All Python result columns keep their names in R. The identifiers are
\code{protein_id} and, for mapped sites, \code{host_protein_id}.
Counts and estimability are \code{k_ions}, \code{k_eff}, \code{n_obs_A},
\code{n_obs_B} and \code{obs_estimable}. Both interfaces report
\code{delta}, \code{se}, \code{lrt}, \code{df_add}, \code{df_use},
\code{p_bh}, \code{q_bh}, \code{w_dcov}, \code{p_dcov},
\code{q_dcov_stage1}, \code{q_dcov}, \code{status} and \code{huber_status}.
R also provides these four columns.
\tabular{ll}{
  R column \tab Python equivalent \cr
  \code{logFC} \tab \code{delta} \cr
  \code{p_value} \tab \code{p_bh} \cr
  \code{q_value} \tab \code{q_dcov} \cr
  \code{t} \tab \code{sign(delta) * sqrt(max(lrt, 0))} per row \cr
}
}
\examples{
y <- matrix(seq_len(120)/10, 20, 6)
id <- rep(1:10, each = 2)
coldata <- data.frame(grp = factor(c(0,0,0,1,1,1)))
out <- iceman_de(y, id, design = ~ grp, data = coldata, contrast = "grp1")
out <- iceman_de(y, id, design = ~ 0 + grp, data = coldata,
                 contrast = "grp1 - grp0")
}
