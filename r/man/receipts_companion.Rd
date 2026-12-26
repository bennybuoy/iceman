\name{render_companion_r_receipt}
\alias{render_companion_r_receipt}
\alias{render_lmm_r_receipt}
\alias{render_glmm_r_receipt}
\alias{render_glmm_precursor_r_receipt}
\alias{render_omnibus_r_receipt}
\alias{render_ptm_r_receipt}
\alias{render_tmt_r_receipt}
\alias{render_bridge_tmt_r_receipt}
\alias{verify_companion_r_receipt}
\title{Standalone base R receipts for companion models}
\description{Fit an ICEMAN model and export a numerical replay for a selected
row. The replay runs in a clean R session with no installed add-on packages.}
\usage{
render_companion_r_receipt(engine, ...)
render_lmm_r_receipt(y, design, cluster_id, idx=1L, contrast="treatment",
                     limit=0, prior=c(0,0), penalty=1, order=0L)
render_glmm_r_receipt(Y, design_matrix, contrast, cluster_id, Z=NULL, idx=1L,
                      dpc=NULL, limit=NULL, gh_order=15L, require_obs_estimable=FALSE)
render_glmm_precursor_r_receipt(Y, protein_ids, design, contrast, cluster_ids,
                                Z=NULL, idx=1L)
render_omnibus_r_receipt(Y, design, contrast_matrix=NULL, idx=1L, dpc=NULL,
                         moderate=TRUE, spline_df=NULL, knots=NULL, boundary_knots=NULL)
render_ptm_r_receipt(Y_site, site_ids, group=NULL, ..., idx=1L, joint=TRUE)
render_tmt_r_receipt(reporters, protein_ids, feature_ids,
                     isolation_interference=NULL, ..., idx=1L)
render_bridge_tmt_r_receipt(Y, design_matrix, contrast, plex_codes, is_bridge,
                            idx=1L, dpc=NULL)
verify_companion_r_receipt(script, rscript=file.path(R.home("bin"),"Rscript"))
}
\arguments{
\item{engine}{One of lmm, glmm, glmm_precursor, omnibus, ptm, tmt or bridge_tmt.}
\item{...}{Arguments for the selected renderer, or extra inputs for
\code{iceman_ptm} (joint mode) or \code{iceman_rollup_tmt_psms}.}
\item{idx}{One-based tested output row. For TMT use the sorted protein index.}
\item{y,Y,Y_site}{Log intensity responses. The LMM accepts one vector or
a matrix with a row per protein. Other models require a matrix.}
\item{design,design_matrix}{Fixed design. With spline_df, supply a numeric time vector.}
\item{contrast,contrast_matrix}{Contrast vector or matrix of independent contrast rows.
For LMM choose treatment or time.}
\item{cluster_id,cluster_ids}{One cluster identifier per visit.}
\item{limit,prior,penalty,order}{Detection threshold and LMM log-variance prior, precision and quadrature order.}
\item{Z}{Optional single-column random design.}
\item{dpc,gh_order,require_obs_estimable}{Detection curves and fit controls as in the selected model.}
\item{protein_ids,feature_ids,site_ids}{Row labels for the corresponding model.}
\item{moderate,spline_df,knots,boundary_knots}{Summary variance moderation and optional natural spline construction.}
\item{group}{Optional binary group for the joint site assay.}
\item{joint}{Logical; must be \code{TRUE} (companion PTM receipts verify joint site-host stoichiometry).}
\item{reporters,isolation_interference}{Linear reporter matrix and per-spectrum interference.}
\item{plex_codes,is_bridge}{Plex identifiers and bridge indicators per channel.}
\item{script,rscript}{Trusted script text and the Rscript executable.}
}
\details{
The scripts contain numeric data. Review them before sharing. Mixed models
use a single grouping factor and a single random coefficient. Precursor
replay needs unpooled ions. The GLMM scripts refit the pilot and final
model conditional on the cohort prior, technical variances and detection
curves. Omnibus uses summary rows. Joint PTM starts from matched run
summaries and fitted variance components. TMT checks the measured feature
rollup and separately computes a conditional soup variance with fixed mean
intensity. Bridge TMT checks conditional shifts and the joint normal test.
LMM adds a two-sided t test and BH adjustment over the supplied responses.
The numeric checksum detects edits but cannot authenticate a script.
}
\value{A character string containing the script, or the verifier output.
The verifier stops on a failed replay.}
\examples{
x <- cbind(1, seq_len(8))
y <- matrix(c(2,3,3,4,5,4,6,7),1)
script <- render_omnibus_r_receipt(y,x,c(0,1),moderate=FALSE)
}
