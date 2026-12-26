\name{iceman_omnibus}
\alias{iceman_omnibus}
\title{Joint F test of linear contrasts}
\description{Test whether all specified linear combinations of the design
coefficients are zero for each protein.}
\usage{
iceman_omnibus(Y, design, contrast_matrix = NULL, protein_ids = NULL,
  dpc = NULL, adjust = "both", moderate = TRUE,
  calibration_contrast = NULL, normalize_mode = "auto")
}
\arguments{
  \item{Y}{Numeric log-intensity matrix with samples in columns.
  Use NA or NaN for missing observations.}
  \item{design}{Full column rank sample-by-coefficient matrix with at most
  32 columns and positive residual degrees of freedom.}
  \item{contrast_matrix}{Independent contrast rows, one column per design
  coefficient. A vector specifies a single contrast. NULL adds an intercept and tests all supplied columns.}
  \item{protein_ids}{One protein identifier per precursor row. If NULL,
  each row is a protein summary.}
  \item{dpc}{Optional summary detection curve, given as a triple or
  one triple per sample in a three-column matrix. The entries are logistic
  intercept, non-negative slope and structural dropout probability in
  [0,1). The default estimates a common curve by inverse-probability moments.}
  \item{adjust}{One of \code{"both"}, \code{"bh"}, \code{"dcov"} or
  \code{"none"}. Unrequested adjusted values are NaN.}
  \item{moderate}{Apply empirical Bayes variance moderation. FALSE selects
  ordinary least squares for complete summaries without supplied curves.}
  \item{calibration_contrast}{A finite legacy vector for multi-row tests.
  Accepted for compatibility and ignored.}
  \item{normalize_mode}{Precursor normalisation as in \code{\link{iceman_de}}.}
}
\details{
Precursor tests use the native Huber-Schur estimates, fitted probit
detection curves and moderated variance. Joint tests use the full design
projector for residual variance and technical covariance. On complete
profiles residual degrees of freedom equal sample count minus design rank.
On incomplete profiles the observed submatrix rank is used. Only profiles
with full observed rank contribute to prior estimation. A single row uses its own normalised
comparison and the native likelihood ratio. Multi-row tests divide the
sum of nested likelihood ratios by the contrast rank and use biological
degrees of freedom without a directional censoring bonus.

Summary moderation needs at least two estimable residual variances.
For incomplete data the F reference is approximate. Failed fits remain
in the testing family with p and adjusted values of one. Native precursor
preprocessing drops rows without any observed intensities.
}
\value{A data frame with \code{protein_id} (zero-based row index for
summaries), \code{F_stat}, \code{df1}, \code{df2}, \code{p_value},
\code{q_bh} (Benjamini-Hochberg), \code{q_dcov} (symmetric covariate
weighting) and \code{valid}. Attributes \code{rank} and \code{diagnostics}
record the contrast rank and calibration parameters.}
\examples{
x <- diag(3)[rep(1:3, each = 4), ]
L <- rbind(c(-1, 1, 0), c(-1, 0, 1))
y <- matrix(sin(1:120), ncol = 12)
iceman_omnibus(y, x, L, moderate = FALSE)
}
