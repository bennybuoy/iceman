#!/usr/bin/env Rscript
# Standalone vanilla Base-R independent recount for the 35-matrix hostile misspecified-DGP audit.
# Uses only base + utils + stats (zero external packages). Recomputes every BH and dCov
# null-budget decision row and regime mean from raw CSVs, enforces simplex and directional
# weight-coupling invariants (p_dcov >= min(1, p_bh / (2 * w_dcov)); exact directional
# sign-weight p_dcov and Storey budget replay is verified separately by audits/verify_all_receipts.py),
# and checks exact numeric parity (< 1e-11) against Python's exported per_seed.csv and means.csv.
options(warn = 2)
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1L) stop("Usage: Rscript --vanilla recount_hostile_dgp.R <work_dir> [methods_csv]")
work_dir <- args[1]
methods <- if (length(args) >= 2L && nzchar(args[2])) strsplit(args[2], ",", fixed = TRUE)[[1]] else c("iceman")

man <- read.csv(file.path(work_dir, "frozen", "manifest.csv"), stringsAsFactors = FALSE)
stopifnot(nrow(man) == 35L, length(unique(man$seed)) == 35L, length(unique(man$regime)) == 7L)

records <- list()
for (i in seq_len(nrow(man))) {
  a <- man[i, ]
  fpath <- function(x) file.path(work_dir, "frozen", a$key, x)
  tdf <- read.csv(fpath("truth.csv"), stringsAsFactors = FALSE)
  truth <- tdf$log2FC != 0
  g <- read.csv(fpath("samples.csv"), stringsAsFactors = FALSE)$group
  y <- readBin(fpath("Y.bin"), "double", 1e6, endian = "little")
  n_true <- sum(truth)
  stopifnot(
    n_true == if (grepl("null", a$key)) 0L else 100L,
    nrow(tdf) == 1000L, !anyDuplicated(tdf$protein_id),
    identical(tdf$log2FC[truth], rep(c(0.75, -0.75), n_true / 2L)),
    length(y) == 3000L * length(g),
    identical(read.csv(fpath("ions.csv"), stringsAsFactors = FALSE)$protein_id, rep(tdf$protein_id, each = 3L)),
    all(g == rep(0:1, c(a$n0, a$n1))),
    sum(is.na(y)) == a$lod + a$mcar
  )
  for (m in methods) {
    d <- read.csv(file.path(work_dir, "raw", a$key, paste0(m, ".csv")), stringsAsFactors = FALSE)
    stopifnot(identical(d$protein_id, tdf$protein_id), length(unique(d$seconds)) == 1L, d$seconds[1] >= 0)
    if (m == "iceman") {
      req_cols <- c("p_bh", "q_bh", "w_dcov", "p_dcov", "q_dcov_stage1", "null_budget_cap", "q_dcov")
      stopifnot(all(req_cols %in% names(d)))
      ok_bh <- !is.na(d$p_bh)
      ok_dc <- !is.na(d$p_dcov)
      stopifnot(
        identical(ok_bh, !is.na(d$q_bh)),
        identical(ok_bh, ok_dc),
        identical(ok_dc, !is.na(d$q_dcov_stage1)),
        identical(ok_dc, !is.na(d$q_dcov)),
        identical(ok_dc, !is.na(d$w_dcov)),
        sum(ok_bh) >= 500L,
        max(abs(p.adjust(d$p_bh, "BH") - d$q_bh), na.rm = TRUE) < 1e-11,
        max(abs(p.adjust(d$p_dcov, "BH") - d$q_dcov_stage1), na.rm = TRUE) < 1e-11
      )
      w_ok <- d$w_dcov[ok_bh]
      p_ok <- d$p_bh[ok_bh]
      pdc_ok <- d$p_dcov[ok_dc]
      cap_ok <- d$null_budget_cap[ok_bh]
      m_ok <- length(w_ok)
      stopifnot(
        all(is.finite(p_ok) & p_ok >= 0.0 & p_ok <= 1.0),
        all(is.finite(pdc_ok) & pdc_ok >= 0.0 & pdc_ok <= 1.0),
        all(is.finite(w_ok) & w_ok >= 0.05 - 1e-9 & w_ok <= 4.5 + 1e-9),
        mean(w_ok) <= 1.0 + 1e-9,
        all(pdc_ok >= pmin(1.0, p_ok / (2.0 * w_ok)) - 1e-11),
        all(is.finite(cap_ok) & cap_ok >= 1.0 - 1e-12 & cap_ok <= 1.35 + 1e-12),
        length(unique(round(cap_ok, 12))) == 1L
      )
      mass <- max(w_ok) + sum(w_ok[p_ok > 0.5])
      b_rec <- min(max(m_ok / max(2.0 * mass, 0.60 * m_ok), 1.0), cap_ok[1])
      q_dc_rec <- p.adjust(d$p_dcov, "BH") / b_rec
      stopifnot(
        max(abs(q_dc_rec - d$q_dcov), na.rm = TRUE) < 1e-11,
        all(d$q_dcov <= d$q_dcov_stage1 + 1e-11, na.rm = TRUE)
      )
    } else {
      keep <- !is.na(d$P.Value)
      stopifnot(
        identical(keep, !is.na(d$adj.P.Val)),
        max(abs(p.adjust(d$P.Value[keep], "BH") - d$adj.P.Val[keep])) < 1e-11
      )
    }
    cols <- if (m == "iceman") c("q_bh", "q_dcov") else "adj.P.Val"
    for (col in cols) {
      q <- d[[col]]
      stopifnot(sum(is.finite(q)) >= 500L, all(q >= 0 & q <= 1, na.rm = TRUE))
      hit <- !is.na(q) & q <= 0.05
      tp <- sum(hit & truth); fp <- sum(hit & !truth); fn <- sum(!hit & truth)
      records[[length(records) + 1L]] <- data.frame(
        regime = a$regime,
        rule = if (m == "iceman") paste("ICEMAN", col) else m,
        replicate = a$replicate, seed = a$seed, true_DE = n_true,
        missing = mean(is.na(y)), scored = sum(!is.na(q)),
        calls = sum(hit), TP = tp, FP = fp,
        recall = if (n_true) tp / (tp + fn) else NA_real_,
        FDP = if (any(hit)) fp / sum(hit) else 0,
        F1 = if (n_true) 2 * tp / (2 * tp + fp + fn) else NA_real_,
        seconds = d$seconds[1], any_FP = as.integer(fp != 0L),
        stringsAsFactors = FALSE
      )
    }
  }
}

r <- do.call(rbind, records)
keys <- unique(r[c("regime", "rule")])
s <- do.call(rbind, lapply(seq_len(nrow(keys)), function(i) {
  b <- r[r$regime == keys$regime[i] & r$rule == keys$rule[i], ]
  stopifnot(identical(b$replicate, 1:5))
  data.frame(keys[i, ], seeds = nrow(b), as.list(colMeans(b[, 6:14])),
             total_FP = sum(b$FP), FWER = mean(b$FP > 0), stringsAsFactors = FALSE)
}))

# Cross-check EVERY Python-exported decision row and regime mean against Base R's recount
for (pair in list(list(file = "per_seed.csv", ref = r), list(file = "means.csv", ref = s))) {
  pfile <- file.path(work_dir, pair$file)
  stopifnot(file.exists(pfile))
  py_df <- read.csv(pfile, stringsAsFactors = FALSE, na.strings = c("NA", ""))
  ref <- pair$ref
  stopifnot(identical(names(py_df), names(ref)), nrow(py_df) == nrow(ref))
  for (col in names(ref)) {
    v_py <- py_df[[col]]
    v_r <- ref[[col]]
    if (is.character(v_r)) {
      stopifnot(identical(as.character(v_py), v_r))
    } else {
      stopifnot(
        identical(is.na(v_py), is.na(v_r)),
        identical(is.infinite(v_py), is.infinite(v_r)),
        all(!is.infinite(v_py))
      )
      ok <- is.finite(v_py) & is.finite(v_r)
      if (any(ok)) {
        mx <- max(abs(as.numeric(v_py[ok]) - as.numeric(v_r[ok])))
        if (mx >= 1e-11) stop(sprintf("Python vs Base-R mismatch in %s$%s: max_abs=%g", pair$file, col, mx))
      }
    }
  }
}

print(s[grepl("null", s$regime), c("regime", "rule", "total_FP", "FWER")], row.names = FALSE)
cat(sprintf("BASE-R RECOUNT PASS: 35 matrices, %d decision rows, %d regime means verified identically against Python (< 1e-11).\n", nrow(r), nrow(s)))
