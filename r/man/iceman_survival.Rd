\name{iceman_survival}
\alias{iceman_survival}
\title{Screen proteins with Firth-penalised accelerated failure time models}
\description{
Research-only analysis of right-censored survival outcomes with
potentially undetected protein abundances. Fits one model per protein.
}
\usage{
iceman_survival(Y, time, status, X = NULL, beta0 = NULL, beta1 = NULL,
                ceiling = 1, family = "auto", return_receipt_state = FALSE)
}
\arguments{
  \item{return_receipt_state}{Retain sensitive fit inputs for
  \code{\link{iceman_export_r_receipt}}. Defaults to false.}
  \item{Y}{Numeric matrix of proteins by patients. Use \code{NA}
  for undetected abundances. Each patient contributes one column.}
  \item{time}{Positive follow-up times on the original scale.}
  \item{status}{Binary outcome vector. One indicates an event and
  zero indicates right censoring.}
  \item{X}{Full-rank patient design spanning an intercept, with at most
  32 columns. Defaults to an intercept alone.}
  \item{beta0}{Logistic detection intercept, scalar or one per patient.
  Supply both detection parameters when abundances are missing.}
  \item{beta1}{Nonnegative logistic detection slope, scalar or one per patient.}
  \item{ceiling}{Maximum detection probability in (0, 1], scalar or one
  per patient. The curve at abundance y is
  \code{ceiling * plogis(beta0 + beta1 * y)}.}
  \item{family}{One of \code{"auto"}, \code{"lognormal"} or
  \code{"weibull"}. Automatic selection uses the larger covariate-only
  log likelihood for the cohort.}
}
\details{
The cohort requires at least 40 events and eight per column of X,
including the intercept. Failure raises \code{AF_EVENTS}. The model
anchors log scale to the cohort fit and applies a scalar Firth penalty
to the profile likelihood. ICEMAN uses working expected Fisher
information for this penalty throughout the profile, including separated
fits. The nuisance fit uses the observed Hessian. For missing abundances the native solver
refines steep, promising or difficult fits with 61-node quadrature
and checks the result with 121 nodes. It repeats adjustment until all
incomplete discoveries at five percent have undergone refinement.
}
\value{
A list with the selected cohort \code{family} and vectors in protein
order. \code{beta} is the change in log time per abundance unit and
\code{se} its standard error. \code{lrt} is twice the penalised
log likelihood difference. \code{r_firth} is its signed square root.
\code{d_obs} counts events with measured protein. \code{d_eff} is the
log-scale information proxy bounded by that count and the number measured.
The p-value \code{p} uses the squared root with an F distribution with
one numerator degree of freedom and \code{df} equal to \code{d_eff}
minus the number of design columns. \code{q_bh} is the Benjamini-Hochberg
adjustment. \code{refined} flags use of the denser quadrature.

Output \code{status} gives fit codes. Zero means success. Code 5
excludes a protein with fewer than 15 measured events, effective events
below 20 or nonpositive denominator degrees of freedom. Its probabilities
are missing. Other failures remain in adjustment at p equal to one.
Codes 1 through 4 indicate invalid abundance, exposure fit, optimisation
and quadrature failures respectively. Codes 6 and 7 indicate invalid
information and invalid likelihood root.
}
\examples{
set.seed(72)
Y <- matrix(rnorm(800), 8)
time <- exp(0.6 * Y[1, ] + rnorm(100))
Y[runif(length(Y)) > plogis(1 + Y)] <- NA
fit <- iceman_survival(Y, time, rep(1, 100), beta0 = 1, beta1 = 1)
fit$q_bh
}
