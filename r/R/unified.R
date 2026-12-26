.v4_curve <- function(x, n) {
    if (!is.numeric(x) || !length(x) %in% c(1L, n) || any(!is.finite(x)))
        stop("Expected a finite scalar or one value per unit")
    rep_len(as.double(x), n)
}

.v4_codes <- function(ids, n) {
    stopifnot(is.null(dim(ids)), length(ids) == n)
    # An explicit NA factor level can have a nonmissing integer code.
    if (is.factor(ids)) ids <- as.character(ids)
    if (anyNA(ids)) stop("Missing patient or plate label")
    if (is.character(ids)) {
        ids <- enc2utf8(ids)
    } else if (is.object(ids) || !is.numeric(ids) || any(!is.finite(ids)) ||
               any(abs(as.double(ids)) >= 2^53) || any(ids != trunc(ids))) {
        stop("Use exact integer patient and plate IDs or supply strings")
    }
    match(ids, sort(unique(ids), method = "radix"))
}

iceman_fit_unified <- function(Y, X, patient, plate, contrast = NULL, Z = NULL,
                               k_max = 4L, limit = NULL, noise = 0,
                               control_mask = NULL, anchor_factors = FALSE,
                               return_receipt_state = FALSE) {
    .anchor_options("auto", NULL, control_mask, anchor_factors)
    if (!is.null(control_mask)) {
        stopifnot(is.null(dim(control_mask)),
                  is.logical(control_mask) || is.numeric(control_mask),
                  length(control_mask) == nrow(Y),
                  all(control_mask %in% 0:1), any(control_mask != 0))
        control_mask <- as.integer(control_mask)
    } else if (anchor_factors) stop("anchor_factors requires control_mask")
    stopifnot(is.matrix(Y), is.numeric(Y), length(Y) > 0,
              length(Y) <= .Machine$integer.max, ncol(Y) <= 1000000)
    g <- nrow(Y)
    n <- ncol(Y)
    X <- as.matrix(X)
    p <- ncol(X)
    if (is.null(Z)) Z <- matrix(1, n, 1L)
    q <- ncol(Z)
    if (is.null(contrast)) contrast <- as.numeric(seq_len(p) == p)
    if (is.null(dim(contrast))) contrast <- matrix(contrast, 1L)
    stopifnot(is.numeric(X), nrow(X) == n, p %in% 1:32,
              is.matrix(Z), is.numeric(Z), nrow(Z) == n, q %in% 1:3,
              is.matrix(contrast), is.numeric(contrast), ncol(contrast) == p,
              nrow(contrast) %in% seq_len(p), length(k_max) == 1L,
              is.numeric(k_max), k_max %in% 0:min(12L, 32L - p, g))
    if (is.null(limit)) {
        if (anyNA(Y)) stop("Supply limit for censored Y")
        limit <- 0
    }
    curves <- cbind(.v4_curve(limit, g), .v4_curve(noise, g))
    ids <- .v4_codes(patient, n)
    plates <- .v4_codes(plate, n)
    ord <- order(ids, method = "radix")
    offsets <- c(0L, cumsum(tabulate(ids)))
    r <- nrow(contrast)
    dims <- as.integer(c(g, n, p, max(ids), max(plates), q, r, k_max))
    a <- .Call(ice_unified_v41_c, structure(dims,receipt=return_receipt_state), .flat(Y[, ord, drop = FALSE]),
               .flat(X[ord, , drop = FALSE]), offsets, plates[ord] - 1L,
               .flat(Z[ord, , drop = FALSE]), .flat(contrast), .flat(curves),
               control_mask, anchor_factors)
    risk <- matrix(a$risk, 3L, byrow = TRUE)
    s <- matrix(a$stats, g)
    h <- matrix(a$alignment, r, byrow = TRUE)
    effect <- function(v) if (r == 1L) v else matrix(v, g, byrow = TRUE)
    result <- list(beta = effect(a$beta), se = effect(a$se), stat = s[, 1], df = a$df,
         p = s[, 2], q_bh = s[, 3], k_used = a$k,
         sigma2_re = matrix(a$re, g, byrow = TRUE), status = a$status,
         alpha_c = h[, 1L + seq_len(a$k), drop = FALSE], omega = h[, 1],
         df_test = a$df_test, joint_r2 = risk[1, ],
         signal_attenuation_ratio = risk[2, ], absorption_risk = risk[1, ] >= .10,
         irls_fallback = as.logical(risk[3, ]),
         warning = .alignment_warning(risk[1, ] >= .10, risk[2, ]))
    if (return_receipt_state) {
        pos <- q*q+1
        k <- a$k
        result$receipt_state <- .receipt_state("fit_unified", .receipt_ids(Y), a$status, s[,2],
            list(X=X[ord,,drop=FALSE], patient=ids[ord]-1, plate=plates[ord]-1,
                 Z_re=Z[ord,,drop=FALSE], contrast=contrast, pilot=a$snapshot[seq_len(pos)],
                 Z_lat=a$snapshot[pos+seq_len(k*n)],
                 V_alpha=a$snapshot[pos+k*n+seq_len((r*k)^2)], alpha=result$alpha_c,
                 omega=result$omega, anchored=!is.null(control_mask), anchor_factors=anchor_factors),
            list(Y_g=Y[,ord,drop=FALSE],limit=curves[,1],noise=curves[,2],re=result$sigma2_re,
                 exp_beta=result$beta,exp_se=result$se,exp_stat=result$stat,
                 exp_df=result$df_test,exp_q_bh=result$q_bh))
    }
    result
}
