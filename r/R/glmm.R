.glmm_check_obs_identifiable <- function(Y, X, contrast) {
    m <- nrow(Y)
    n <- ncol(Y)
    has <- logical(n)
    for (start in seq.int(1L, m, by = 256L)) {
        stop_i <- min(m, start + 255L)
        has <- has | (colSums(is.finite(Y[start:stop_i, , drop = FALSE])) > 0L)
        if (all(has)) return(invisible(NULL))
    }
    msg <- "Contrast is not identifiable: one or more sample groups/columns have no finite observations"
    if (!any(has)) stop(msg)
    if (!all(is.finite(X)) || !all(is.finite(contrast)) || !any(contrast != 0))
        return(invisible(NULL))
    norms <- sqrt(colSums(X * X))
    if (any(norms == 0 & contrast != 0)) stop(msg)
    c_raw <- as.double(contrast)
    c_raw_max <- max(abs(c_raw))
    if (!(c_raw_max > 0)) return(invisible(NULL))
    sc <- ifelse(norms > 0, norms, 1)
    x_obs <- sweep(X[has, , drop = FALSE], 2L, sc, "/")
    c_sc <- (c_raw / c_raw_max) / sc
    c_max <- max(abs(c_sc))
    if (!(c_max > 0)) return(invisible(NULL))
    c_unit <- c_sc / c_max
    c_norm <- sqrt(sum(c_unit * c_unit))
    s <- svd(x_obs, nu = 0L)
    if (!length(s$d) || s$d[1L] <= 1e-12) stop(msg)
    keep <- s$d > 1e-10 * s$d[1L]
    v_r <- s$v[, keep, drop = FALSE]
    proj <- as.double(v_r %*% crossprod(v_r, c_unit))
    resid <- sqrt(sum((c_unit - proj)^2))
    if (resid > 1e-8 * c_norm) stop(msg)
    invisible(NULL)
}

iceman_glmm <- function(Y, design_matrix, contrast, cluster_id, Z = NULL,
                        batch_id = NULL, topology = "single", dpc = NULL,
                        limit = NULL, gh_order = 15L, require_obs_estimable = FALSE,
                        protein_ids = rownames(Y), .receipt = NULL) {
    X <- as.matrix(design_matrix)
    g <- nrow(Y)
    n <- ncol(Y)
    p <- ncol(X)
    if (is.null(Z)) Z <- matrix(1, n, 1L)
    q <- ncol(Z)
    if (is.null(protein_ids)) protein_ids <- seq_len(g) - 1L
    top <- match(topology, c("single", "nested", "crossed")) - 1L
    stopifnot(is.matrix(Y), is.numeric(Y), g > 0, n >= 2,
              is.numeric(X), nrow(X) == n, p >= 1, p <= 64, p < n,
              is.numeric(contrast), length(contrast) == p, length(protein_ids) == g,
              is.matrix(Z), is.numeric(Z), nrow(Z) == n, q %in% 1:3,
              length(cluster_id) == n, !anyNA(cluster_id),
              length(top) == 1, !is.na(top), (top == 0) == is.null(batch_id),
              length(gh_order) == 1, gh_order %in% c(15,32),
              length(require_obs_estimable) == 1, !is.na(require_obs_estimable))
    if (top) stopifnot(length(batch_id) == n, !anyNA(batch_id))
    if (!is.null(limit)) {
        stopifnot(is.null(dpc), is.numeric(limit), length(limit) %in% c(1L,n))
        limit <- as.double(limit)
    }
    if (!is.null(dpc)) {
        if (is.list(dpc)) dpc <- do.call(cbind, dpc)
        if (n != 3L && identical(dim(dpc), c(3L, n))) dpc <- t(dpc)
        if (length(dpc) == 3L) dpc <- matrix(dpc, n, 3L, byrow = TRUE)
        stopifnot(is.numeric(dpc), identical(dim(dpc), c(n, 3L)))
        dpc <- as.double(dpc)
    }
    .glmm_check_obs_identifiable(Y, X, contrast)
    dims <- as.integer(c(g, n, p, q, length(unique(cluster_id)),
                         length(unique(batch_id)), top, gh_order, require_obs_estimable))
    if (!is.null(.receipt)) attr(dims,"receipt") <- TRUE
    fit <- .Call("ice_glmm_c", dims, match(cluster_id, unique(cluster_id)),
                 match(batch_id, unique(batch_id)), .flat(Y), .flat(X),
                 as.double(contrast), .flat(Z), dpc, limit, PACKAGE = "iceman")
    if (!is.null(.receipt)) .receipt$state <- fit$receipt
    o <- matrix(fit$out, g)
    df <- data.frame(protein_id = protein_ids, delta = o[,1], se = o[,2],
                     df = o[,3], t_stat = o[,4], p_bh = o[,5], q_bh = o[,6],
                     status = as.integer(!is.finite(o[,1])), stringsAsFactors = FALSE)
    nm <- c("var_residual", paste0("var_cluster_", seq_len(q)), if (top) "var_batch")
    df[nm] <- as.data.frame(exp(matrix(o[,-(1:6)], g, byrow = TRUE)))
    m <- fit$meta
    diag <- list(topology = topology, q = q, masked = sum(df$status),
                 eligible = as.integer(m[1]), bins = as.integer(m[2]),
                 prior_cov = matrix(m[-(1:2)], length(nm), byrow = TRUE),
                 iterations = fit$iterations, dpc = if (is.null(limit)) matrix(fit$dpc, n))
    list(df = df, diag = diag)
}

iceman_glmm_precursor <- function(Y, protein_ids, design, contrast, cluster_ids,
                                   Z = NULL, topology = "single", .receipt = NULL) {
    if (!identical(topology, "single"))
        stop("Precursor GLMM supports only topology='single'")
    stopifnot(is.matrix(Y), is.numeric(Y), length(Y) > 0,
              length(Y) <= .Machine$integer.max, !any(is.infinite(Y)))
    m <- nrow(Y)
    n <- ncol(Y)
    X <- as.matrix(design)
    p <- ncol(X)
    if (is.null(Z)) Z <- matrix(1, n, 1L)
    q <- ncol(Z)
    stopifnot(is.numeric(X), nrow(X) == n, p >= 1, p <= 64, p < n,
              all(is.finite(X)), is.numeric(contrast), is.null(dim(contrast)),
              length(contrast) == p, all(is.finite(contrast)), any(contrast != 0),
              is.matrix(Z), is.numeric(Z), nrow(Z) == n, q %in% 1:3, all(is.finite(Z)))
    labels <- function(a, size, name) {
        if (is.factor(a)) a <- as.character(a)
        if (!is.null(dim(a)) || length(a) != size || anyNA(a) ||
            !(is.character(a) && all(nzchar(trimws(enc2utf8(a), whitespace = "[\\h\\v\\x1c-\\x1f]"))) ||
              is.numeric(a) && all(is.finite(a) & a >= 0 & a == floor(a))))
            stop(name, " must be complete nonblank strings or nonnegative integers")
        a
    }
    protein_ids <- labels(protein_ids, m, "protein_ids")
    cluster_ids <- labels(cluster_ids, n, "cluster_ids")
    proteins <- unique(protein_ids)
    g <- length(proteins)
    id <- match(protein_ids, proteins)
    ord <- order(id, method = "radix")
    cl <- match(cluster_ids, unique(cluster_ids))
    if (sum(tabulate(cl) >= 2) < 2) stop("At least two clusters need repeated visits")
    dims <- as.integer(c(m,g,n,p,q,max(cl)))
    if (!is.null(.receipt)) attr(dims,"receipt") <- TRUE
    fit <- .Call("ice_glmm_precursor_c", dims,
                 id[ord] - 1L, .flat(Y[ord,,drop = FALSE]), cl - 1L,
                 .flat(X), .flat(Z), as.double(contrast), PACKAGE = "iceman")
    o <- matrix(fit$out, g)
    if (!is.null(.receipt)) .receipt$state <- fit$receipt
    v <- exp(matrix(fit$theta, g, byrow = TRUE))
    table <- data.frame(protein_id = proteins, n_precursors = tabulate(id),
                        beta = o[,1], se = o[,2], df = o[,3], stat = o[,4],
                        p_value = o[,5], q_value = o[,6], sigma2_e = v[,1],
                        sigma2_u = v[,2], status = as.integer(!is.finite(o[,1])),
                        stringsAsFactors = FALSE)
    if (q > 1) for (j in 2:q) table[[paste0("sigma2_u",j)]] <- v[,j+1]
    list(table = table, diagnostics = list(masked = sum(table$status),
         reduction_flags = fit$audit[1], excluded_cells = fit$audit[2]))
}
