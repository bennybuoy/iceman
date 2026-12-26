\name{iceman_glmm}
\alias{iceman_glmm}
\title{Censored mixed models for repeated protein measurements}
\description{Fit a censored Gaussian mixed model to each protein with a shared empirical variance prior.}
\usage{
iceman_glmm(Y, design_matrix, contrast, cluster_id, Z = NULL,
            batch_id = NULL, topology = "single", dpc = NULL,
            limit = NULL, gh_order = 15L, require_obs_estimable = FALSE,
            protein_ids = rownames(Y), .receipt=NULL)
}
\arguments{
\item{.receipt}{Internal capture environment for standalone receipt export. Leave unset for ordinary fits.}
\item{Y}{Protein by run matrix of log2 intensities with missing entries for censored runs.}
\item{design_matrix}{Full rank fixed design with one row per run and up to 64 columns, fewer than the number of runs. Include any intercept explicitly.}
\item{contrast}{Nonzero numeric vector with one weight per fixed effect.}
\item{cluster_id}{Cluster label for each run. At least two clusters must have repeated measurements.}
\item{Z}{Run by random effect matrix with one to three columns. Defaults to a random intercept. At least two clusters must have full random design rank.}
\item{batch_id}{Batch label for each run in nested or crossed models.}
\item{topology}{Use \code{"single"} for cluster effects only. Both \code{"nested"} and \code{"crossed"} add a batch intercept. In nested designs each cluster belongs to one batch.}
\item{dpc}{Logistic detection curve intercept, nonnegative slope and detection ceiling in (0, 1], supplied as a triple or a run by three matrix. Estimated if both dpc and limit are absent.}
\item{limit}{One finite left censoring threshold or one per run for a Tobit model. Mark observations at or below the threshold as missing and omit dpc.}
\item{gh_order}{Use 15 for adaptive quadrature or 32 to start on the denser retry grid. Slopes use multidimensional grids.}
\item{require_obs_estimable}{Mask proteins whose observed fixed design lacks full rank.}
\item{protein_ids}{Row labels. Defaults to row names or zero-based row numbers.}
}
\value{A list with \code{df} and \code{diag}. The data frame gives protein ID, contrast estimate, standard error, degrees of freedom, t statistic, two-sided p-value, BH-adjusted q-value, status and marginal variance components in design order. Masked rows have status 1 and p-value 1. Diagnostics include the fitted curves, number masked, prior covariance on the log variance scale and solver iterations.}
\examples{
id <- rep(1:8, each = 3)
x <- cbind(1, rep(-1:1, 8))
y <- matrix(sin(seq_len(96)), 4)
iceman_glmm(y, x, c(0, 1), id, dpc = c(2, 1, 1))$df
}
