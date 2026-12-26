\name{iceman_glmm_precursor}
\alias{iceman_glmm_precursor}
\title{Censored mixed models for repeated precursor measurements}
\description{Estimate one contrast per protein from normalised log2 precursor
intensities. The native fit estimates detection curves and technical variances
and uses missing precursor observations in the mixed model.}
\usage{
iceman_glmm_precursor(Y, protein_ids, design, contrast, cluster_ids,
                      Z = NULL, topology = "single", .receipt=NULL)
}
\arguments{
\item{.receipt}{Internal capture environment for standalone receipt export. Leave unset for ordinary fits.}
\item{Y}{Numeric precursor by visit matrix. Use NA or NaN for missing values.}
\item{protein_ids}{One nonblank string or nonnegative integer per row.
Repeated labels group precursors, including rows that are apart.}
\item{design}{Full-rank numeric fixed design with one row per visit,
fewer columns than visits and at most 64 columns. Include any intercept.}
\item{contrast}{Finite nonzero numeric vector with one weight per design column.}
\item{cluster_ids}{One nonblank string or nonnegative integer per visit.
At least two clusters must have repeated measurements.}
\item{Z}{Random design with one row per visit and one to three columns.
Defaults to a random intercept. At least two clusters must span this design.}
\item{topology}{Only \code{"single"} is supported.}
}
\value{A list with \code{table} in first-seen protein order and
\code{diagnostics} counting masked tests, flagged reductions and excluded
protein visits with observed precursors. The table reports \code{protein_id},
\code{n_precursors}, contrast estimate \code{beta}, standard error \code{se},
degrees of freedom \code{df}, test statistic \code{stat}, raw \code{p_value},
Benjamini-Hochberg adjusted \code{q_value}, residual variance \code{sigma2_e}
and random variances \code{sigma2_u}, then \code{sigma2_u2} and
\code{sigma2_u3} when applicable. A \code{status} of 1 marks a masked test,
including proteins without full observed design rank. These keep both
probabilities at one.}
\examples{
id <- rep(1:6, each = 4)
x <- cbind(1, rep(0:3, 6))
y <- matrix(15 + sin(1:96), 4)
fit <- iceman_glmm_precursor(y, c("A","B","A","B"), x, c(0,1), id)
stopifnot(nrow(fit$table) == 2)
}
