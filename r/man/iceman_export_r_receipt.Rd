\name{iceman_export_r_receipt}
\alias{iceman_export_r_receipt}
\alias{iceman_verify_r_receipt}
\title{Export and check a standalone Base R protein fit}
\usage{
iceman_export_r_receipt(engine, ..., file = NULL)
iceman_verify_r_receipt(file, rscript_bin = file.path(R.home("bin"), "Rscript"),
                        timeout = 60)
}
\description{
Export and verify a standalone Base R replay script for any of the 11 ICEMAN
engines. For core engines (\code{"de"}, \code{"csva"}, \code{"fit_unified"} and
\code{"survival"}), fit with \code{return_receipt_state = TRUE} and pass the
fit (or its \code{receipt_state}) and feature ID. For companion engines
(\code{"lmm"}, \code{"glmm"}, \code{"glmm_precursor"}, \code{"omnibus"},
\code{"ptm"}, \code{"tmt"} and \code{"bridge_tmt"}), pass the engine arguments
and optional 1-based \code{idx}. The generated script checks its embedded
integrity digest and prints claimed and recomputed estimates, uncertainty and
tests under vanilla stock R.
}
\arguments{
\item{engine}{One of \code{"de"}, \code{"csva"}, \code{"fit_unified"},
\code{"survival"}, \code{"lmm"}, \code{"glmm"}, \code{"glmm_precursor"},
\code{"omnibus"}, \code{"ptm"}, \code{"tmt"} or \code{"bridge_tmt"}.}
\item{...}{For core engines, \code{fit_or_state} and \code{feature_id} (unique
protein ID or row name; unlabelled matrices use zero-based IDs starting at 0).
For companion engines, the arguments forwarded to
\code{\link{render_companion_r_receipt}}.}
\item{file}{Output path for export. For verification, a path or script string.}
\item{rscript_bin}{Rscript executable for the child process.}
\item{timeout}{Time limit in seconds.}
}
\details{
Receipts include sensitive measurements and cohort p-values. Only run scripts
from trusted sources. The embedded checksum detects edits but anyone who can
replace the script can replace its checks. The verifier uses a fresh working
directory and vanilla R with the standard stats package.

Cohort fits remain fixed. DE takes direct v2 hard intensities with frozen
Huber profiles and technical covariance. Post-fit changes to the likelihood
ratio are unsupported. cSVA fixes factors, detection curves, variance priors
and alignment. Unified fits retain the cohort variance pilot and latent
factors. Survival retains the selected family, null fit and design basis.
Masked and failed tests cannot be exported.
}
\value{
Export returns the script string. Verification returns a list with
\code{passed}, \code{max_abs}, \code{checks}, \code{status} and \code{log}.
}
