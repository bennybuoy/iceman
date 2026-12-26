\name{iceman_csva}
\alias{iceman_csva}
\title{Censored surrogate variable analysis for protein intensities}
\description{Estimate latent variation from censored protein intensities and test a specified design contrast with optional slope correction.}
\usage{
iceman_csva(Y, design_matrix, contrast, mode = "auto", controls = NULL,
            dpc = NULL, sigma2 = NULL, k_max = 10L, min_df_perp = 20L,
            sample_ids = NULL, protein_ids = rownames(Y), peptides = 2L,
            premoderated = FALSE,
            control_mask = NULL, anchor_factors = FALSE, return_receipt_state = FALSE)
}
\arguments{
  \item{return_receipt_state}{Retain sensitive fit inputs for
  \code{\link{iceman_export_r_receipt}}. Defaults to false.}
\item{control_mask}{Binary vector in protein order selecting independently
chosen null controls for alignment. Anchored fits keep controls in the testing family with \code{p = 1}. Supply either this argument or \code{controls}.}
\item{anchor_factors}{Logical. Restrict factor learning to controls as well.
Requires a control mask.}
\item{Y}{Numeric protein by sample matrix of log2 intensities with missing entries.}
\item{design_matrix}{Full rank sample by coefficient matrix with at most
16 columns. Include any intercept explicitly.}
\item{contrast}{Nonzero numeric vector with one weight per coefficient.}
\item{mode}{Use \code{"anchor_align"} for control alignment, \code{"anchor_factors"} for control extraction and alignment (at least 50 screened controls), \code{"pa_eb"} for parallel analysis with shrinkage or \code{"auto"} for robust modal slope estimation,
\code{"ruv"} for a control-based errors-in-variables correction or
\code{"strict_orthogonal"} to fit orthogonal factors without slope subtraction.}
\item{controls}{Logical vector selecting negative control proteins. RUV requires observed controls and at least two more usable controls than retained factors when factors are fitted.}
\item{dpc}{Detection curve intercept, slope and detection ceiling, supplied
as a triple or a sample by three matrix. When omitted, the native fitter first
tries a common curve. If calibration fails it uses run-specific curves
with an additional protein-specific dropout correction.}
\item{sigma2}{Positive variance supplied as a scalar, a vector per protein
or a matrix matching Y. If omitted, sample variances are shrunk once towards
the median with five prior degrees of freedom.}
\item{k_max}{Maximum number of factors from 0 to 15. Zero requests an unadjusted fit.}
\item{min_df_perp}{Minimum residual design degrees of freedom for factor fitting.
Below this threshold the unadjusted model is returned. At least six residual
degrees of freedom and 50 eligible proteins are needed for factor extraction.}
\item{sample_ids}{Optional unique identifiers to break ties when ordering by run profiles.}
\item{protein_ids}{Optional row labels. Defaults to row names or zero-based row numbers.}
\item{peptides}{Number of peptides per protein for screening, scalar or vector.
The default treats all proteins as supported by two peptides.}
\item{premoderated}{Set to true to skip Pearson moderation of supplied variances.}
}
\details{The robust control mode (\code{"ruv"}) keeps
eigenvalues above the leading eigenvalue times \eqn{m^{-1/4}} for
\eqn{m} usable controls. The two anchored modes require full rank
on the corrected control matrix whenever factors are retained.
Automatic adjustment uses a finite half-sample search and a modal
fraction and slope significance check. The search has no guaranteed breakdown
point. With factors, measured rows must span the augmented model.
For incomplete rows with retained factors under automatic protein-specific dropout thinning (\code{retention < 1}), the adjusted
variance is bounded below by the corresponding weighted
least squares variance on measured rows. Unthinned rows, successful common balancing, externally supplied detection curves, and complete rows retain full censored Fisher information. Estimated factors are orthogonal to the supplied design.}
\value{The overlap diagnostic \code{joint_r2} triggers \code{absorption_risk}
at 0.10. The noise-corrected \code{signal_attenuation_ratio} estimates the
fraction of root mean square contrast removed, zero without factors and
NaN if baseline energy is insufficient. The \code{warning} string lists
applicable flags or is empty. See also \code{alpha}, \code{V_alpha} and the per-factor
overlap \code{r2_x}.
A list with \code{df}, a data frame containing protein identifiers,
effects, standard errors, degrees of freedom, t statistics, raw two-sided
probabilities, Benjamini-Hochberg adjusted probabilities, observation counts
and status (0 for success, 1 for untestable rows assigned probability one),
and \code{diag}, containing the factor count, factors in original sample
order, slope weight, test statistic, modal fraction, guard flag, screen
and core counts, spectral diagnostics, fitted curves, residual design
degrees of freedom and mode.}
\examples{
x <- cbind(1, rep(0:1, each = 3))
y <- matrix(seq_len(120) / 10, 20, 6)
fit <- iceman_csva(y, x, c(0, 1))
stopifnot(fit$diag$guard_triggered)
}
