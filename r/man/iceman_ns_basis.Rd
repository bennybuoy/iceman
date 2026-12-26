\name{iceman_ns_basis}
\alias{iceman_ns_basis}
\title{Natural cubic spline trajectory basis}
\description{Construct a natural cubic spline using a native cardinal
interpolation basis with linear tails and no intercept.}
\usage{
iceman_ns_basis(x, df=NULL, knots=NULL, boundary_knots=NULL)
}
\arguments{
\item{x}{Finite numeric vector in sample order.}
\item{df}{Number of columns, 1 to 31. Defaults to three or one plus the supplied knot count.}
\item{knots}{Strictly increasing interior knots. Defaults to equally spaced
type seven quantiles of observations within the boundaries. Supply knots
explicitly when ties give repeated or boundary quantiles.}
\item{boundary_knots}{Lower and upper limits. Defaults to the observed range.}
}
\value{Numeric matrix with one row per sample. Omitting the contrast
in \code{\link{iceman_omnibus}} adds an intercept and tests the full trajectory.}
\examples{
y <- matrix(sin(1:240), ncol=12)
iceman_omnibus(y, design=iceman_ns_basis(1:12), moderate=FALSE)
}
