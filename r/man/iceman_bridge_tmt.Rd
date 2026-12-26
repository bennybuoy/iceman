\name{iceman_bridge_tmt}
\alias{iceman_bridge_tmt}
\title{Two-arm reporter analysis with pooled reference channels}
\description{Fit clinical and reference means jointly with a random plex effect.
An inactive plex contributes one missing trigger. Active plexes use reporter detection curves.}
\usage{
iceman_bridge_tmt(Y, design_matrix, contrast, plex_codes, is_bridge, dpc=NULL, .receipt=NULL)
}
\arguments{
\item{.receipt}{Internal capture environment for standalone receipt export. Leave unset for ordinary fits.}
\item{Y}{Log2 protein by reporter matrix with missing values.}
\item{design_matrix}{One row per channel with two distinct clinical rows. Bridge rows are ignored.}
\item{contrast}{Difference of the two clinical rows in the desired direction.}
\item{plex_codes}{Plex identifier per column. Each plex has at most 18 channels.}
\item{is_bridge}{Logical vector identifying pooled references. Entirely missing references are masked.}
\item{dpc}{Optional matrix of logistic intercept, slope and asymptote. Supply one row
for the trigger followed by one per sorted plex. By default both levels are fitted.}
}
\value{Data frame of estimates, standard errors, normal tests (infinite degrees
of freedom), BH results, active plex and clinical observation counts and status
(1 for untestable). The unweighted BH value is also returned as q_dcov.
The diag attribute contains fitted curves and missingness counts.}
