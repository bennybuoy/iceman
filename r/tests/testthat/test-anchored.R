test_that("control-only factors exclude controls from testing", {
    set.seed(18203)
    n <- 64L
    g <- 120L
    mask <- seq_len(g) <= 60L
    group <- seq_len(n) %% 2L
    X <- cbind(1, group)
    Y <- outer(rnorm(g), rnorm(n) + 1.4 * group) + matrix(rnorm(g*n, sd=.2), g)
    args <- list(dpc = c(40, 0, 1), sigma2 = .04, premoderated = TRUE, k_max = 2L)
    fit <- do.call(iceman_csva, c(list(Y, X, c(0,1), control_mask = mask,
                                        anchor_factors = TRUE), args))
    expect_equal(fit$diag$screen, 60)
    expect_equal(fit$diag$k_hat, 1L)
    expect_true(all(fit$df$p_bh[mask] == 1))
    expect_true(fit$diag$absorption_risk)
    expect_equal(fit$diag$joint_r2, fit$diag$joint_r2_x)
    expect_match(fit$diag$warning, "absorption_risk")
    expect_true(fit$diag$signal_attenuation_ratio > 0)
    expect_error(iceman_csva(Y, X, c(0,1), controls = mask, control_mask = mask))
    de <- do.call(iceman_de, c(list(Y + 18, seq_len(g), group = group,
                                     control_mask = mask, anchor_factors = TRUE), args))
    expect_identical(attr(de, "diag")$csva_mode, "anchor_factors")
    expect_true(all(de$p_bh[mask] == 1))
    a <- iceman_fit_unified(Y, X, rep(seq_len(n/2), each=2), rep(1:8, each=2, length.out=n),
                            k_max = 2, control_mask = mask, anchor_factors = TRUE)
    expect_true(all(a$status[mask] == -9 & a$p[mask] == 1 & a$df_test[mask] == 0))
    expect_equal(a$absorption_risk, a$joint_r2 >= .1)
    expect_error(iceman_fit_unified(Y, X, 1:n, group, anchor_factors = TRUE))
    expect_error(iceman_fit_unified(Y, X, rep(seq_len(n/2), each=2),
                                    rep(1:8, each=2, length.out=n),
                                    control_mask = ifelse(mask, "1", "0")))
    expect_error(iceman_csva(Y, X, c(0,1), control_mask = ifelse(mask, "1", "0")))

    # Control-only factor extraction must remain isolated under heterogeneous variances
    sig2 <- rep(0.04, g)
    sig2[g] <- 0.16
    het_args <- list(dpc = c(2, 2.1, 0.99), sigma2 = sig2, premoderated = TRUE, k_max = 2L)
    h0 <- do.call(iceman_csva, c(list(Y, X, c(0,1), control_mask = mask,
                                      anchor_factors = TRUE), het_args))
    Y_pert <- Y
    Y_pert[g, ] <- Y_pert[g, ] - 12
    h1 <- do.call(iceman_csva, c(list(Y_pert, X, c(0,1), control_mask = mask,
                                      anchor_factors = TRUE), het_args))
    expect_equal(h0$diag$factors, h1$diag$factors, tolerance = 1e-12)
    expect_equal(h0$df$delta[-g], h1$df$delta[-g], tolerance = 1e-12)
    expect_equal(h0$df$p_bh[-g], h1$df$p_bh[-g], tolerance = 1e-12)
})
