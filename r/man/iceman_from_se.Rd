\name{iceman_from_se}
\alias{iceman_from_se}
\alias{iceman_from_qfeatures}
\alias{iceman_de_se}
\alias{iceman_de_qfeatures}
\title{Use a Bioconductor assay with ICEMAN}
\description{Extract an assay and its metadata in assay order.
These adapters require the corresponding optional Bioconductor packages.}
\usage{
iceman_from_se(se, assay_name=1L, protein_col=NULL, iota_col=NULL,
  plex_col=NULL, log2_transform=FALSE)
iceman_from_qfeatures(qf, i=1L, protein_col=NULL, ..., plex_col=NULL)
iceman_de_se(se, assay_name=1L, protein_col=NULL, ..., iota_col=NULL,
  plex_col=NULL, log2_transform=FALSE)
iceman_de_qfeatures(qf, i=1L, protein_col=NULL, ..., assay_name=1L,
  iota_col=NULL, plex_col=NULL, log2_transform=FALSE)
}
\arguments{
\item{se,qf}{A SummarizedExperiment or QFeatures object.}
\item{i}{Experiment index or name in QFeatures.}
\item{assay_name}{Assay index or name.}
\item{protein_col}{Protein identifier field in rowData. Defaults to a recognised field or row names.}
\item{iota_col,plex_col}{Optional row and column metadata names for
fractional interference and multiplex membership.}
\item{log2_transform}{TRUE for linear intensities. Nonpositive values become missing.}
\item{...}{Options passed to iceman_from_se for extraction or to
\code{\link{iceman_de}} for differential analysis. Formulas use assay colData by default.}
}
\value{Extractors return Y, protein_ids, colData, rowData, iota,
plex_codes and samples. Differential analysis returns the iceman_de result.}
