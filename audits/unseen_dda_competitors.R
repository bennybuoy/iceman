#!/usr/bin/env Rscript
# Optional R competitor runner for the unseen classic DDA benchmarks
# (IonStar MetaMorpheus + FlashLFQ and MaxQuant 2.0.1.0 Q Exactive HF-X).
# Invoked by audits/run_unseen_dda_benchmark.py --with-r-competitors.
options(warn = 1, digits = 17)
pdf(NULL)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3L) {
  stop("Usage: Rscript unseen_dda_competitors.R <work_dir> <method> <contrast_key> [contrast_key...]")
}
work_dir <- args[1]
method <- args[2]
keys <- args[-(1:2)]

supported <- c("limpa", "msqrob2", "MSstats", "DEqMS", "limma", "limma_robust_trend", "MinProb")
if (!(method %in% supported)) {
  stop("Unknown method: ", method, " (supported: ", paste(supported, collapse = ", "), ")")
}

suppressPackageStartupMessages({
  library(limma)
  library(data.table)
})
setDTthreads(1L)
if (method == "MSstats") loadNamespace("MSstats")
if (method == "limpa") loadNamespace("limpa")
if (method == "msqrob2") suppressPackageStartupMessages(library(msqrob2))
if (method == "DEqMS") loadNamespace("DEqMS")

fit_one <- function(Y, id, g) {
  n <- nrow(Y)
  m <- ncol(Y)
  design <- model.matrix(~g)
  if (method == "MSstats") {
    long <- data.frame(
      ProteinName = rep(id, m),
      PeptideSequence = rep(paste0("F", seq_len(n)), m),
      PrecursorCharge = 2L,
      FragmentIon = "precursor",
      ProductCharge = 0L,
      IsotopeLabelType = "L",
      Condition = rep(paste0("G", g), each = n),
      BioReplicate = rep(seq_len(m), each = n),
      Run = rep(seq_len(m), each = n),
      Intensity = as.vector(2^Y)
    )
    proc <- MSstats::dataProcess(long, use_log_file = FALSE, verbose = FALSE)
    lev <- levels(proc$ProteinLevelData$GROUP)
    if (is.null(lev)) lev <- sort(unique(as.character(proc$ProteinLevelData$GROUP)))
    stopifnot(setequal(lev, c("G0", "G1")))
    L <- matrix(ifelse(lev == "G1", 1, -1), 1L, dimnames = list("diff", lev))
    b <- MSstats::groupComparison(L, proc, use_log_file = FALSE, verbose = FALSE)$ComparisonResult
    return(data.frame(id = b$Protein, fc = b$log2FC, p = b$pvalue, q = b$adj.pvalue, issue = b$issue))
  }
  if (method == "limpa") {
    z <- limpa::dpcQuant(Y, id)
    f <- eBayes(limpa::dpcDE(z, design, plot = FALSE))
    stopifnot(all(rownames(f$coefficients) %in% id))
    p <- f$p.value[, 2]
    return(data.frame(id = rownames(f$coefficients), fc = f$coefficients[, 2], p = p, q = p.adjust(p, "BH")))
  }
  ix <- split(seq_len(n), id)
  if (method == "msqrob2") {
    M <- t(vapply(ix, function(i) as.numeric(MsCoreUtils::robustSummary(Y[i, , drop = FALSE])), numeric(m)))
    colnames(M) <- colnames(Y)
    obj <- SummarizedExperiment::SummarizedExperiment(
      assays = list(data = M),
      colData = S4Vectors::DataFrame(g = g, row.names = colnames(M))
    )
    obj <- msqrob2::msqrob(obj, ~g)
    b <- msqrob2::topFeatures(SummarizedExperiment::rowData(obj)$msqrobModels, contrast = c(g = 1), sort = FALSE)
    stopifnot(identical(rownames(b), rownames(M)))
    return(data.frame(id = rownames(M), fc = b$logFC, p = b$pval, q = b$adjPval))
  }
  M <- t(vapply(ix, function(i) matrixStats::colMedians(Y[i, , drop = FALSE], na.rm = TRUE), numeric(m)))
  if (method == "MinProb") {
    centers <- apply(M, 2, quantile, 0.01, na.rm = TRUE)
    sd0 <- median(matrixStats::rowSds(M[rowMeans(!is.na(M)) > 0.5, , drop = FALSE], na.rm = TRUE), na.rm = TRUE)
    for (j in seq_len(m)) {
      miss <- is.na(M[, j])
      M[miss, j] <- rnorm(nrow(M), centers[j], sd0)[miss]
    }
  }
  if (method == "DEqMS") {
    ok <- rowSums(is.finite(M)) > 2L & rowSums(is.finite(M[, g == 0, drop = FALSE])) > 0L &
      rowSums(is.finite(M[, g == 1, drop = FALSE])) > 0L
    M <- M[ok, , drop = FALSE]
    f <- eBayes(lmFit(M, design))
    f$count <- lengths(ix)[rownames(M)]
    f <- DEqMS::spectraCounteBayes(f, coef_col = 2L)
    stopifnot(ncol(f$sca.p) == 1L)
    p <- f$sca.p[, 1]
    return(data.frame(id = rownames(M), fc = f$coefficients[, 2], p = p, q = p.adjust(p, "BH")))
  }
  if (method == "limma_robust_trend") {
    f <- eBayes(lmFit(M, design), robust = TRUE, trend = TRUE)
  } else {
    f <- eBayes(lmFit(M, design))
  }
  p <- f$p.value[, 2]
  data.frame(id = rownames(f$coefficients), fc = f$coefficients[, 2], p = p, q = p.adjust(p, "BH"))
}

dir.create(file.path(work_dir, "raw"), recursive = TRUE, showWarnings = FALSE)
for (key in keys) {
  out <- file.path(work_dir, "raw", paste0(key, "_", method, ".csv"))
  x <- fread(file.path(work_dir, "frozen", paste0(key, ".csv")), na.strings = "NaN")
  d <- fread(file.path(work_dir, "frozen", paste0(key, ".design.csv")))
  Y <- as.matrix(x[, -(1:2)])
  stopifnot(identical(colnames(Y), d$run))
  colnames(Y) <- paste0("S", seq_len(ncol(Y)))
  rownames(Y) <- paste0("F", seq_len(nrow(Y)))
  set.seed(20261225L)
  t0 <- proc.time()[["elapsed"]]
  result <- fit_one(Y, x$id, d$grp)
  elapsed <- proc.time()[["elapsed"]] - t0
  stopifnot(!anyDuplicated(result$id), all(result$id %in% x$id), nrow(result) > 0L)
  result$seconds <- elapsed
  fwrite(result, out, na = "NA")
  cat(sprintf("%s %s %d %.4f seconds\n", key, method, nrow(result), elapsed))
}
