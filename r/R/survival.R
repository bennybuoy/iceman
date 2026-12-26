iceman_survival <- function(Y, time, status, X = NULL, beta0 = NULL, beta1 = NULL,
                            ceiling = 1, family = "auto", return_receipt_state = FALSE) {
    stopifnot(is.matrix(Y), is.numeric(Y), length(Y) > 0,
              length(Y) <= .Machine$integer.max, !any(is.infinite(Y)))
    g <- nrow(Y)
    n <- ncol(Y)
    families <- c("auto", "lognormal", "weibull")
    if (is.null(X)) X <- matrix(1, n, 1L)
    X <- as.matrix(X)
    stopifnot(is.numeric(time), length(time) == n, is.null(dim(time)),
              is.numeric(status) || is.logical(status), length(status) == n,
              is.null(dim(status)), is.numeric(X), nrow(X) == n,
              length(family) == 1L, family %in% families)
    curves <- NULL
    if (!is.null(beta0) || !is.null(beta1)) {
        if (is.null(beta0) || is.null(beta1)) stop("Supply both beta0 and beta1")
        curves <- .flat(cbind(.v4_curve(beta0, n), .v4_curve(beta1, n),
                              .v4_curve(ceiling, n)))
    } else if (anyNA(Y)) stop("Supply beta0 and beta1 for missing abundances")
    dims <- as.integer(c(g, n, ncol(X), match(family, families) - 1L))
    Y[is.na(Y)] <- NaN
    a <- .Call(ice_survival_v4_c, structure(dims,receipt=return_receipt_state), .flat(Y), as.double(time),
               as.double(status), .flat(X), curves)
    v <- matrix(a$out, g)
    result <- list(beta = v[, 1], se = v[, 2], r_firth = v[, 3], lrt = v[, 4],
         df = v[, 5], p = v[, 6], q_bh = v[, 7], family = families[a$family + 1L],
         d_obs = v[, 8], d_eff = v[, 9], status = a$status, refined = as.logical(v[, 10]))
    if (return_receipt_state) {
        h <- a$snapshot
        p <- ncol(X)
        result$receipt_state <- .receipt_state("survival", .receipt_ids(Y), a$status, v[,6],
            list(X=X,time=time,event=status,family=a$family,curves=as.double(curves),
                 null=h[seq_len(p+1)],a0=h[p+2],patient_order=h[p+2+seq_len(n)],
                 basis=h[p+2+n+seq_len(n*p)],eligible_mask=a$status!=5),
            list(Y_g=Y,refined=v[,10],exp_beta=v[,1],exp_se=v[,2],exp_root=v[,3],
                 exp_lrt=v[,4],exp_df=v[,5],exp_d_eff=v[,9],exp_q_bh=v[,7]))
    }
    result
}
