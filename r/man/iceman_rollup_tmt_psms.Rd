\name{iceman_rollup_tmt_psms}
\alias{iceman_rollup_tmt_psms}
\title{Pool reporter intensities with purity weights}
\description{Estimate unobserved interference from adjacent zero-interference
siblings. Pool by protein and precursor with squared purity weights and
estimate the effective number of contributing sources.}
\usage{
iceman_rollup_tmt_psms(reporters, protein_ids, feature_ids,
  isolation_interference=NULL, plex_codes=NULL, rt=NULL, sn=NULL, kappa=NULL, .receipt=NULL)
}
\arguments{
\item{.receipt}{Internal capture environment for standalone receipt export. Leave unset for ordinary fits.}
\item{reporters}{Nonnegative linear intensities, one spectrum per row. Mark channels outside the acquired plex as missing. The function accepts aligned rows spanning plexes and cannot infer acquisition masks.}
\item{protein_ids,feature_ids}{Protein and precursor identifiers per spectrum.}
\item{isolation_interference}{Measured fraction per spectrum. Omit for unweighted pooling.}
\item{plex_codes}{One plex identifier per reporter column.}
\item{rt,sn}{Optional retention time and finite signal to noise per spectrum.}
\item{kappa}{Optional coupling in the unit interval. Zero disables the correction.}
}
\value{Named arguments for \code{iceman_de}, including log2 intensities
and a prepared interference list with the fitted coupling and floor estimates.}
