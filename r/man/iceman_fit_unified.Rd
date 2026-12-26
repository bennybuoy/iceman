\name{iceman_fit_unified}
\alias{iceman_fit_unified}
\title{Test longitudinal protein contrasts with crossed random effects}
\description{
Fits censored Gaussian mixed models with patient effects and a crossed
plate intercept. Estimates surrogate variables after whitening by the
pilot random-effect covariance and protecting the design and plate space.
}
\usage{
iceman_fit_unified(Y, X, patient, plate, contrast = NULL, Z = NULL,
                   k_max = 4L, limit = NULL, noise = 0,
                   control_mask = NULL, anchor_factors = FALSE, return_receipt_state = FALSE)
}
\arguments{
  \item{return_receipt_state}{Retain sensitive fit inputs for
  \code{\link{iceman_export_r_receipt}}. Defaults to false.}
\item{control_mask}{Binary vector in protein order selecting independently
chosen null controls for alignment. Anchored fits keep controls in the testing family with \code{p = 1}.}
\item{anchor_factors}{Logical. Restrict factor learning to controls as well.
Requires a control mask.}
  \item{Y}{Numeric matrix of proteins by visits in residual standard
  deviation units. Use \code{NA} for censored values. Each row needs at
  least two observations and variation outside the protected space.}
  \item{X}{Full-rank fixed design with one row per visit. Include any
  intercept, group indicators, continuous predictors or spline columns.}
  \item{patient}{Patient label per visit. Visits may be interleaved.
  The patient count must exceed the augmented fixed rank.}
  \item{plate}{Plate label per visit, with 2 to 256 levels. The design
  needs within-patient pairs and plates shared across patients.}
  \item{contrast}{One vector of length \code{ncol(X)} or a matrix of
  independent contrast rows. Defaults to the final coefficient.}
  \item{Z}{Patient random-effect design with one to three columns.
  Defaults to an intercept. Include a ones column to retain the intercept
  when adding slopes. Within-patient pairs must identify the covariance.}
  \item{k_max}{Maximum number of surrogate variables. Use zero to
  disable extraction. At most 12, the protein count and the residual
  dimension. The sum of this cap and the fixed column count cannot exceed 32.}
  \item{limit}{Detection threshold, scalar or one per protein.
  Required for censored data.}
  \item{noise}{Nonnegative detection noise standard deviation, scalar
  or one per protein. Detection occurs when abundance plus independent
  Gaussian noise reaches the threshold. Zero gives hard censoring.}
}
\details{
Patient and plate labels must be nonmissing strings, factors (using
their labels) or exact integers with absolute value below 2^53.
Supply larger identifiers as strings.

Parallel analysis compares roots with the maximum first root in 39
Gaussian simulations. The augmented fit updates variance components
eight times before polishing. For each contrast, corrected Huber regression
estimates alignment with the factor loadings. A consistency and signal
gate controls subtraction. Without a mask this assumes most proteins
provide information about confounding. Supplying \code{control_mask} restricts
alignment to controls. With \code{anchor_factors = TRUE}, extraction also
uses controls alone. A widespread effect aligned with the factors can also
be removed. The delta method uses joint coefficient and loading covariance
and the alignment sandwich covariance, conditional on variance components.
}
\value{The overlap diagnostic \code{joint_r2} triggers \code{absorption_risk}
at 0.10. The noise-corrected \code{signal_attenuation_ratio} estimates the
fraction of root mean square contrast removed, zero without factors and
NaN if baseline energy is insufficient. The \code{warning} string lists
applicable flags or is empty. Diagnostics are per contrast. The flag \code{irls_fallback}
records a retry with ordinary Huber alignment. Control rows have status -9.

A list in input protein order. \code{beta} and \code{se} are vectors for
one contrast or matrices with one column per contrast. \code{stat} is a
signed t statistic for one row or a joint F statistic with numerator
degrees of freedom equal to the number of rows. The complete-design ceiling is
\code{df}. Each denominator \code{df_test} is the smaller of observed
patients minus augmented rank and observed plates minus one. Count a cluster
once if any visit is measured. Masked rows have zero test degrees of freedom. \code{p} and \code{q_bh} are raw and Benjamini-Hochberg
adjusted probabilities. \code{k_used} counts retained factors.
Each row of \code{sigma2_re} gives the patient covariance in row-major
order followed by plate variance. \code{alpha_c} contains the estimated
alignment by contrast and factor. \code{omega} contains the contrast
gate weights. \code{status} is 0 for convergence, 1 for looser convergence
and negative for a masked fit with missing estimates and p equal to one.
}
\seealso{\code{\link{iceman_ns_basis}}, \code{\link{iceman_glmm}}}
\examples{
set.seed(71)
id <- rep(1:20, each = 4)
visit <- rep(0:3, 20)
plate <- sample(rep(1:5, 16))
X <- cbind(1, iceman_ns_basis(visit, knots = c(1, 2)))
Y <- matrix(rnorm(32 * 80), 32)
fit <- iceman_fit_unified(Y, X, id, plate, diag(4)[-1, ], Z = cbind(1, visit))
head(fit$q_bh)
}
