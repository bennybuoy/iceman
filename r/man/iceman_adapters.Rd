\name{iceman_read_diann}
\alias{iceman_read_diann}
\alias{iceman_read_fragpipe}
\alias{iceman_read_maxquant}
\alias{iceman_read_spectronaut}
\alias{iceman_read_pd_tmt}
\title{Read text exports from mass spectrometry software}
\description{Read tab separated or CSV tables using base R. Only positive
finite intensities contribute to the log base two matrix.}
\usage{
iceman_read_diann(path, q_cut=0.01, pg_q_max=0.01, pg_qval_max=NULL,
  sample_names=NULL, use_normalised=FALSE, quant_col="Precursor.Quantity",
  drop_decoys=TRUE, drop_contaminants=TRUE, ...)
iceman_read_fragpipe(path, sample_cols=NULL, prefer_maxlfq=FALSE,
  drop_contaminants=TRUE, ...)
iceman_read_maxquant(path, sample_cols=NULL, drop_contaminants=TRUE, ...)
iceman_read_spectronaut(path, q_cut=0.01, sample_names=NULL,
  drop_decoys=TRUE, drop_contaminants=TRUE, ...)
iceman_read_pd_tmt(path, sample_names=NULL, drop_contaminants=TRUE, ...)
}
\arguments{
\item{path}{Path to a text report.}
\item{q_cut,pg_q_max,pg_qval_max}{Upper limits for feature, global or
library protein group and run protein group q values. NULL skips the filter.}
\item{sample_names}{Ordered run selection for long reports or replacement names for wide reports.}
\item{use_normalised,quant_col}{Request normalised DIA quantities or specify the quantity column.}
\item{drop_decoys,drop_contaminants}{Filter flags and identifiers where available.}
\item{sample_cols}{Explicit intensity column names for wide tables.}
\item{prefer_maxlfq}{Prefer MaxLFQ intensities where available.}
\item{...}{Additional arguments such as nrows for \code{utils::read.table}.}
}
\value{List containing Y, protein_ids, precursor_ids, samples, retention
time (rt), mobility (im), charge and available quality measurements.
Long reports use maximum log intensity per cell, or median for Spectronaut.
Missing optional measurements are NULL. Proteome Discoverer also returns
linear reporters, fractional interference, zero-based plex codes and
rollup_args for \code{do.call(iceman_rollup_tmt_psms, x$rollup_args)}.
Missing interference and signal to noise entries in present columns map
to zero. Check plex labels and modification keys before pooling.}
