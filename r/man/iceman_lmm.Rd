\name{iceman_lmm}
\alias{iceman_lmm}
\title{Fit a censored longitudinal model with a random intercept}
\description{Fit one protein across visits using adaptive Gauss-Hermite integration.}
\usage{
iceman_lmm(y, design, cluster_id, limit = 0, prior = c(0,0),
            penalty = 1, order = 0L)
}
\arguments{
\item{y}{One numeric response per visit. Encode left-censored values as NA.
Omit visits that did not take place.}
\item{design}{Three numeric columns in order, an intercept of ones, treatment and time.}
\item{cluster_id}{One subject identifier per visit.}
\item{limit}{Fixed detection limit on the response scale.}
\item{prior}{Centres for log residual and log subject variance, respectively.}
\item{penalty}{Nonnegative precision of the log variance penalties.}
\item{order}{Use 32 or 64 nodes for censored clusters. Zero retries a failed
32-node fit with 64 nodes.}
}
\value{A list containing \code{theta} (intercept, treatment, time and two log
variances), \code{contrasts} (treatment and time estimates, standard errors
and local Satterthwaite degrees of freedom), and the quadrature \code{order}.}
