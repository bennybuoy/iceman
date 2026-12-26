#!/usr/bin/env Rscript
# Optional R competitor runner for the 35-matrix hostile misspecified-DGP audit
# (limpa, msqrob2, limma, MinProb + limma, plus sensitivity configurations
# limma_robust_trend, two-stage protein-level msqrob2_robustSummary via
# QFeatures::aggregateFeatures + msqrob, and precursor mixed-model
# msqrob2_precursor via msqrob2::msqrobAggregate).
# Invoked by run_hostile_dgp_suite.py --with-r-competitors.
options(warn = 1, digits = 17)
pdf(NULL)
suppressPackageStartupMessages({
  library(limma)
  library(limpa)
  library(msqrob2)
  library(SummarizedExperiment)
})
cat(sprintf(
  "R %s | limma %s | limpa %s | msqrob2 %s | SummarizedExperiment %s\n",
  as.character(getRversion()),
  as.character(packageVersion("limma")),
  as.character(packageVersion("limpa")),
  as.character(packageVersion("msqrob2")),
  as.character(packageVersion("SummarizedExperiment"))
))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2L) stop("Usage: Rscript hostile_dgp_competitors.R <work_dir> <replicate> [methods...]")
work_dir <- args[1]
rep_id <- as.integer(args[2])
supported_methods <- c(
  "limpa", "msqrob2", "limma", "MinProb",
  "limma_robust_trend", "msqrob2_robustSummary", "msqrob2_precursor"
)
methods <- c("limpa", "msqrob2", "limma", "MinProb")
if (length(args) > 2L) {
  req <- args[-(1:2)]
  if (length(req) == 1L && identical(req, "all")) {
    methods <- supported_methods
  } else if (length(req) == 1L && identical(req, "all_fast")) {
    methods <- c("limpa", "msqrob2", "limma", "MinProb", "limma_robust_trend", "msqrob2_robustSummary")
  } else {
    unknown <- setdiff(req, supported_methods)
    if (length(unknown) > 0L) stop("Unknown method(s): ", paste(unknown, collapse = ", "))
    methods <- req
  }
}
if (any(c("msqrob2_robustSummary", "msqrob2_precursor") %in% methods)) {
  suppressPackageStartupMessages(library(QFeatures))
}

BiocParallel::register(BiocParallel::SerialParam(RNGseed = 20000L))
manifest <- read.csv(file.path(work_dir, "frozen", "manifest.csv"), stringsAsFactors = FALSE)
jobs <- manifest[manifest$replicate == rep_id, , drop = FALSE]

impute_minprob <- function(m) {
  good <- rowMeans(is.finite(m)) > 0.5
  s <- median(matrixStats::rowSds(m[good, , drop = FALSE], na.rm = TRUE))
  stopifnot(is.finite(s), s > 0)
  for (i in seq_len(ncol(m))) {
    missing <- is.na(m[, i])
    m[missing, i] <- rnorm(sum(missing), quantile(m[, i], 0.01, na.rm = TRUE), s)
  }
  m
}

analyse <- function(method, Y, pid, group) {
  centres <- matrixStats::colMedians(Y, na.rm = TRUE)
  y <- sweep(Y, 2, centres - median(centres))
  X <- model.matrix(~group)
  rownames(X) <- colnames(y)
  if (method == "limpa") {
    use <- rowSums(is.finite(y)) > 0
    y <- y[use, , drop = FALSE]
    curve <- dpc(y)
    prot <- dpcQuant(y, protein.id = pid[use], dpc = curve, verbose = FALSE)
    if (!anyNA(Y)) {
      fit <- limpa::voomaLmFitWithImputation(prot, design = X, plot = FALSE)
    } else {
      fit <- dpcDE(prot, X, plot = FALSE)
    }
  } else if (method == "msqrob2_robustSummary") {
    use <- rowSums(is.finite(y)) > 0
    y_use <- y[use, , drop = FALSE]
    pid_use <- pid[use]
    se_prec <- SummarizedExperiment(
      assays = list(intensity = y_use),
      rowData = S4Vectors::DataFrame(protein_id = pid_use, row.names = rownames(y_use)),
      colData = S4Vectors::DataFrame(group = group, row.names = colnames(y_use))
    )
    qf <- QFeatures::QFeatures(list(precursor = se_prec), colData = colData(se_prec))
    qf <- suppressMessages(QFeatures::aggregateFeatures(
      qf, i = "precursor", fcol = "protein_id", name = "protein", fun = MsCoreUtils::robustSummary
    ))
    qf <- msqrob2::msqrob(qf, i = "protein", formula = ~group, robust = TRUE)
    contrast <- matrix(c(0, 1), 2, 1, dimnames = list(colnames(X), "test"))
    qf <- msqrob2::hypothesisTest(qf, i = "protein", contrast = contrast)
    tab <- rowData(qf[["protein"]])$test
    pvals <- tab$pval
    pnames <- rownames(qf[["protein"]])
    stopifnot(length(pvals) == length(pnames))
    return(setNames(pvals, pnames))
  } else if (method == "msqrob2_precursor") {
    use <- rowSums(is.finite(y)) > 0
    y_use <- y[use, , drop = FALSE]
    pid_use <- pid[use]
    se_prec <- SummarizedExperiment(
      assays = list(intensity = y_use),
      rowData = S4Vectors::DataFrame(protein_id = pid_use, ion_id = rownames(y_use), row.names = rownames(y_use)),
      colData = S4Vectors::DataFrame(group = group, sample = colnames(y_use), row.names = colnames(y_use))
    )
    qf <- QFeatures::QFeatures(list(precursor = se_prec), colData = colData(se_prec))
    qf <- msqrob2::msqrobAggregate(
      qf, i = "precursor", fcol = "protein_id", formula = ~group + (1 | sample) + (1 | ion_id),
      name = "protein", aggregateFun = MsCoreUtils::robustSummary, robust = TRUE
    )
    contrast <- matrix(1, 1, 1, dimnames = list("group", "test"))
    qf <- msqrob2::hypothesisTest(qf, i = "protein", contrast = contrast)
    tab <- rowData(qf[["protein"]])$test
    pvals <- tab$pval
    pnames <- rownames(qf[["protein"]])
    stopifnot(length(pvals) == length(pnames))
    return(setNames(pvals, pnames))
  } else {
    m <- t(vapply(split(seq_along(pid), pid), function(i)
      matrixStats::colMedians(y[i, , drop = FALSE], na.rm = TRUE), numeric(ncol(y))))
    colnames(m) <- colnames(y)
    m <- m[rowSums(is.finite(m)) > 0, , drop = FALSE]
    if (method == "MinProb") m <- impute_minprob(m)
    ok <- rowSums(is.finite(m)) >= 3 & rowSums(is.finite(m[, group == 0])) > 0 &
      rowSums(is.finite(m[, group == 1])) > 0
    m <- m[ok, , drop = FALSE]
    if (method == "msqrob2") {
      se <- SummarizedExperiment(
        assays = list(intensity = m),
        colData = data.frame(group = group, row.names = colnames(m))
      )
      se <- msqrob(se, formula = ~group)
      contrast <- matrix(c(0, 1), 2, 1, dimnames = list(colnames(X), "test"))
      se <- hypothesisTest(se, contrast = contrast)
      tab <- rowData(se)$test
      stopifnot(length(tab$pval) == nrow(m), identical(rownames(se), rownames(m)))
      return(setNames(tab$pval, rownames(se)))
    }
    fit <- lmFit(m, X)
  }
  good <- is.finite(fit$sigma) & fit$df.residual > 0 & is.finite(fit$coefficients[, 2])
  if (method == "limma_robust_trend") {
    fit <- eBayes(fit[good, ], robust = TRUE, trend = TRUE)
  } else {
    fit <- eBayes(fit[good, ])
  }
  setNames(fit$p.value[, 2], rownames(fit$p.value))
}

for (j in seq_len(nrow(jobs))) {
  key <- jobs$key[j]
  dest <- file.path(work_dir, "raw", key)
  dir.create(dest, recursive = TRUE, showWarnings = FALSE)
  fpath <- function(name) file.path(work_dir, "frozen", key, name)
  pid <- read.csv(fpath("ions.csv"), stringsAsFactors = FALSE)$protein_id
  ids <- unique(pid)
  group <- read.csv(fpath("samples.csv"), stringsAsFactors = FALSE)$group
  n <- length(group)
  Y <- matrix(readBin(fpath("Y.bin"), "double", 3000L * n, endian = "little"), 3000L, n, byrow = TRUE,
              dimnames = list(paste0("I", 1:3000), paste0("S", seq_len(n))))
  stopifnot(length(ids) == 1000L, sum(is.na(Y)) == jobs$lod[j] + jobs$mcar[j])
  Y[is.nan(Y)] <- NA_real_
  for (method in methods) {
    set.seed(jobs$seed[j])
    start <- proc.time()[["elapsed"]]
    p <- analyse(method, Y, pid, group)
    stopifnot(!anyDuplicated(names(p)), all(names(p) %in% ids), any(is.finite(p)), all(p >= 0 & p <= 1, na.rm = TRUE))
    p <- unname(p[match(ids, names(p))])
    ans <- data.frame(protein_id = ids, P.Value = p, adj.P.Val = p.adjust(p, "BH"), seconds = proc.time()[["elapsed"]] - start)
    write.csv(ans, file.path(dest, paste0(method, ".csv")), row.names = FALSE, quote = FALSE)
  }
}
