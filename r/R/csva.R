.anchor_options <- function(mode, controls, control_mask, anchor_factors) {
    stopifnot(is.logical(anchor_factors), length(anchor_factors) == 1L,
              is.null(dim(anchor_factors)), !is.na(anchor_factors))
    if (!is.null(control_mask)) {
        if (!is.null(controls)) stop("Supply only one of controls and control_mask")
        controls <- control_mask
        if (mode %in% c("off", "auto")) mode <- "anchor_align"
    }
    if (anchor_factors) {
        if (!mode %in% c("off", "auto", "anchor_align", "anchor_factors"))
            stop("anchor_factors conflicts with the selected mode")
        mode <- "anchor_factors"
    }
    list(mode = mode, controls = controls)
}

.alignment_warning <- function(risk, attenuation) {
    paste(c(if (any(risk)) "absorption_risk",
            if (any(!is.finite(attenuation))) "insufficient_signal"), collapse = ",")
}

iceman_csva <- function(Y, design_matrix, contrast, mode = "auto", controls = NULL,
                        dpc = NULL, sigma2 = NULL, k_max = 10L, min_df_perp = 20L,
                        sample_ids = NULL, protein_ids = rownames(Y), peptides = 2L,
                        premoderated = FALSE, control_mask = NULL, anchor_factors = FALSE,
                        return_receipt_state = FALSE) {
    opts <- .anchor_options(mode, controls, control_mask, anchor_factors)
    mode <- opts$mode
    controls <- opts$controls
    X <- as.matrix(design_matrix)
    g <- nrow(Y)
    n <- ncol(Y)
    p <- ncol(X)
    method <- match(mode, c("strict_orthogonal", "ruv", "auto",
                            "anchor_align", "anchor_factors", "pa_eb")) - 1L
    stopifnot(length(method) == 1L, !is.na(method), is.null(dim(controls)))
    stopifnot(is.matrix(Y), is.numeric(Y), is.numeric(X), is.numeric(contrast),
              g > 0, n >= 2, nrow(X) == n, length(contrast) == p)
    stopifnot(is.logical(premoderated), is.null(dim(premoderated)),
              length(premoderated) == 1L, !is.na(premoderated))
    if (is.null(protein_ids)) protein_ids <- seq_len(g) - 1L
    if (is.null(controls)) controls <- rep(FALSE, g)
    if (length(peptides) == 1L) peptides <- rep(peptides, g)
    stopifnot(length(protein_ids) == g, length(controls) == g,
              is.logical(controls) || is.numeric(controls),
              all(controls %in% 0:1), length(peptides) == g,
              all(peptides >= 0 & peptides == floor(peptides)))
    if (method %in% 3:4 && !any(controls != 0))
        stop("Anchoring requires a nonempty control mask")
    if (method == 1L && !any(controls & rowSums(is.finite(Y)) > 0))
        stop("RUV requires observed negative controls")
    # Order proteins by their minimum and break ties with sorted profiles.
    lows <- Y[,1]
    for (j in seq_len(n)) lows <- pmin(lows, Y[,j], na.rm = TRUE)
    rows <- order(lows, method = "radix")
    ties <- which(diff(lows[rows]) == 0)
    if (length(ties)) {
        ix <- sort(unique(c(ties, ties + 1L)))
        subset <- rows[ix]
        keys <- t(apply(Y[subset,,drop = FALSE], 1, sort, na.last = TRUE))
        rows[ix] <- subset[do.call(order, c(unname(as.list(as.data.frame(keys))),
                                            list(method = "radix")))]
    }
    Y <- Y[rows,,drop = FALSE]
    controls <- controls[rows]
    peptides <- peptides[rows]
    if (identical(dim(sigma2), dim(Y))) sigma2 <- sigma2[rows,,drop = FALSE]
    key_rows <- if (mode == "anchor_factors") which(controls != 0) else seq_len(g)
    last <- 1L
    while (last < length(key_rows) && anyDuplicated(Y[key_rows[last],])) last <- last + 1L
    keys <- lapply(key_rows[seq_len(last)], function(i) Y[i,])
    if (anyDuplicated(Y[key_rows[last],])) {
        if (is.matrix(dpc)) keys <- c(keys, as.list(as.data.frame(dpc)))
        if (identical(dim(sigma2), dim(Y)))
            keys <- c(keys, lapply(key_rows, function(i) sigma2[i,]))
        keys <- c(keys, as.list(as.data.frame(X)))
    }
    if (!is.null(sample_ids)) {
        stopifnot(length(sample_ids) == n, !anyNA(sample_ids), !anyDuplicated(sample_ids))
        keys <- c(keys, list(sample_ids))
    }
    ord <- do.call(order, c(unname(keys), list(method = "radix")))
    if (!is.null(dpc)) {
        if (is.null(dim(dpc)) && length(dpc) == 3L) dpc <- matrix(dpc, n, 3L, byrow = TRUE)
        stopifnot(is.matrix(dpc), nrow(dpc) == n, ncol(dpc) == 3L)
        dpc <- .flat(dpc[ord,,drop = FALSE])
    }
    width <- 1L
    if (!is.null(sigma2)) {
        if (is.matrix(sigma2) && identical(dim(sigma2), dim(Y))) {
            width <- n
            sigma2 <- .flat(sigma2[,ord,drop = FALSE])
        } else {
            stopifnot(length(sigma2) %in% c(1L, g))
            sigma2 <- rep_len(as.double(sigma2), g)[rows]
        }
    }
    fit <- .Call("ice_csva_c", structure(g, receipt=return_receipt_state), n, p, k_max, min_df_perp, method, premoderated,
                 width, .flat(Y[,ord,drop = FALSE]), .flat(X[ord,,drop = FALSE]),
                 as.double(contrast), sigma2, dpc, as.integer(peptides),
                 as.integer(controls), PACKAGE = "iceman")
    o <- matrix(fit$out, g)[order(rows),,drop = FALSE]
    df <- data.frame(protein_id = protein_ids, delta = o[,1], se = o[,2],
                     df = o[,3], t_stat = o[,4], p_bh = o[,5], q_bh = o[,6],
                     n_obs = as.integer(o[,7]), status = as.integer(o[,8]),
                     stringsAsFactors = FALSE)
    m <- fit$meta
    k <- as.integer(m[1])
    factors <- matrix(fit$factors, n, byrow = TRUE)[order(ord),seq_len(k),drop = FALSE]
    e <- fit$extra
    diag <- list(k_hat = k, factors = factors, omega_alpha = m[2], T2_alpha = m[3],
                 modal_frac = m[4], guard_triggered = as.logical(m[5]),
                 screen = as.integer(m[6]), core = as.integer(m[7]),
                 lambda1 = m[8], MP1 = m[9],
                 dpc = matrix(fit$dpc, n, byrow = TRUE)[order(ord),,drop = FALSE],
                 df_perp = n - p, mode = mode, max_r2_x = e[1],
                 joint_r2_x = e[2], joint_r2 = e[2],
                 absorption_risk = as.logical(e[3]), pa_cutoff = e[4],
                 signal_attenuation_ratio = fit$attenuation,
                 warning = .alignment_warning(e[3] != 0, fit$attenuation),
                 contrast_scale = e[5], r2_x = e[5L + seq_len(k)],
                 alpha = e[20L + seq_len(k)],
                 V_alpha = matrix(e[35L + seq_len(k*k)], k, k, byrow = TRUE))
    if (return_receipt_state) {
        s <- fit$snapshot
        a <- matrix(s[6:(length(s)-1)], g, byrow=TRUE)[order(rows),,drop=FALSE]
        diag$receipt_state <- .receipt_state("csva", protein_ids, o[,8], o[,5],
            list(X=X, contrast=contrast, Z=factors, dpc=diag$dpc, mode=method,
                 screen=m[6], alpha=diag$alpha, V_alpha=diag$V_alpha, omega=m[2],
                 table_b=s[1], table_pi=s[length(s)], grid=s[2], energy=s[3:5], exp_joint_r2=e[2],
                 exp_attenuation=fit$attenuation),
            list(Y_g=Y[order(rows),,drop=FALSE], control=controls[order(rows)],
                 retention=a[,1], d0=a[,2], sigma2=a[,2+order(ord),drop=FALSE],
                 exp_delta=o[,1], exp_se=o[,2], exp_df=o[,3], exp_t=o[,4], exp_q_bh=o[,6]))
    }
    list(df = df, diag = diag)
}
