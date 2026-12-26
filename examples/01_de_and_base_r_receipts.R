# LFQ/DIA precursor intensities from 24 independent samples, 12 per arm.
library(iceman)
set.seed(1901)
group <- rep(0:1, each = 12)
ids <- rep(sprintf("P%03d", 0:119), each = 3)
# Three ions share each protein's abundance and sample variation.
protein <- rnorm(120, 20, 0.8) + matrix(rnorm(120 * 24, sd = 0.3), 120)
protein[1:15, ] <- protein[1:15, ] + outer(rep(1.1, 15), group)
Y <- protein[rep(1:120, each = 3), ] + rnorm(360, sd = 0.4)
Y <- Y + rnorm(length(Y), sd = 0.2)
# Weak precursors drop out more often. Keep missing values on the log2 scale.
Y[Y + rlogis(length(Y), scale = 0.45) < 19] <- NA_real_

fit <- iceman_de(Y, ids, group = group, csva = "off", return_receipt_state = TRUE)
d <- attr(fit, "diag")
stopifnot(d$r_aux == 0, any(fit$obs_estimable))
cat(sprintf("Missing cells %.1f%% | estimable %d/%d | load warning %s\n",
            100 * mean(is.na(Y)), sum(fit$obs_estimable), nrow(fit), d$load_shock_warning))
# q_dcov is the weighted output column (directional NP-lfdr in the v2 core).
counts <- function(q) {
    calls <- is.finite(q) & q <= 0.05
    c(finite_q = sum(is.finite(q)), calls_0.05 = sum(calls),
      of_15_planted = sum(calls & fit$protein_id < "P015"))
}
print(rbind(BH = counts(fit$q_bh), dCov = counts(fit$q_dcov)))
print(fit[order(fit$q_bh)[1:3], c("protein_id", "delta", "se", "q_bh", "q_dcov")],
      digits = 4, row.names = FALSE)

# Export and verify a standalone zero-package vanilla Base-R receipt for P000.
receipt_path <- tempfile("receipt_P000_", fileext = ".R")
on.exit(unlink(receipt_path), add = TRUE)
invisible(iceman_export_r_receipt("de", fit, "P000", file = receipt_path))
check <- iceman_verify_r_receipt(receipt_path)
stopifnot(check$passed)
cat(sprintf("Base-R receipt P000 verified: checks=%d max_abs=%.2e\n",
            check$checks, check$max_abs))
