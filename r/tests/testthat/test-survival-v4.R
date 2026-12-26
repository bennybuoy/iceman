test_that("MNAR AFT distinguishes sparse proteins from rejected cohorts", {
    set.seed(1703)
    n <- 100
    Y <- matrix(rnorm(12*n), 12)
    innovation <- rnorm(n, sd = .65)
    latent <- function(b) exp(b * Y[1, ] + innovation)
    time <- latent(.55)
    strong <- latent(.9)
    status <- time <= 2
    time <- pmin(time, 2)
    Y[runif(length(Y)) > plogis(.8 + Y)] <- NA
    Y[12, ] <- NA
    a <- iceman_survival(Y, time, status, beta0 = .8, beta1 = 1, family = "lognormal")
    expect_equal(a$family, "lognormal")
    expect_equal(a$status[c(1, 12)], c(0, 5))
    expect_true(a$refined[1])
    expect_lt(a$q_bh[1], .05)
    expect_true(is.na(a$p[12]) && is.na(a$q_bh[12]))
    ok <- a$status == 0
    expect_equal(a$d_obs, rowSums(!is.na(Y[, status == 1])))
    expect_equal(a$r_firth[ok]^2, a$lrt[ok])
    expect_equal(a$p[ok], pf(a$lrt[ok], 1, a$df[ok], lower.tail = FALSE))
    expect_equal(a$q_bh, p.adjust(a$p, "BH"))
    expect_error(iceman_survival(Y, time, seq_len(n) <= 39, beta0 = .8, beta1 = 1),
                 "AF_EVENTS")
    expect_error(iceman_survival(Y, time, status), "beta0")

    # Negative observed curvature at the null used to mask this stronger effect.
    b <- iceman_survival(Y, pmin(strong, 2), strong <= 2, beta0 = .8,
                         beta1 = 1, family = "lognormal")
    expect_equal(b$status[1], 0)
    expect_lt(b$p[1], .05)
    expect_lt(b$q_bh[1], .05)
    expect_gt(b$beta[1], 0)
})
