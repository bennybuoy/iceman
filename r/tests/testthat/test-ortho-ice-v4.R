# Independent native fixtures. Keep the missingness mask fixed when adding load.
ortho_assay <- function(n, g, k=5L) {
    set.seed(514L+n)
    id <- rep(seq_len(g)-1L, each=k)
    x <- rep(0:1, n/2)
    y <- matrix(rnorm(g*k*n, sd=.22), g*k)
    y <- y + rep(rnorm(g, 18, 1.4), each=k) + rnorm(g*k, sd=.45)
    y <- y + matrix(rnorm(g*n, sd=.38), g)[id+1L,] + outer(.24*(id%%10L == 0L), x)
    score <- y + rlogis(length(y), scale=.75)
    y[score < quantile(score, .4)] <- NA_real_
    list(y=y, id=id, group=x, loading=rnorm(n, sd=.7))
}

# The binary64 Python/R comparison runs in tests/test_ortho_ice_v4.py.
test_that("group and design inputs agree across the inference thresholds", {
    for (n in c(16L, 64L, 128L, 200L, 400L)) {
        d <- ortho_assay(n, 60L)
        a <- iceman_de(d$y, d$id, group=d$group)
        b <- iceman_de(d$y, d$id, design=cbind(1, d$group), contrast=c(0, 1),
                       normalize_mode="oof_shorth")
        expect_identical(a$protein_id, b$protein_id)
        for (key in c("delta", "se", "lrt", "q_bh", "q_dcov")) {
            expect_identical(is.na(a[[key]]), is.na(b[[key]]))
            expect_lte(max(abs(a[[key]] - b[[key]]), na.rm=TRUE), 1e-12)
        }
        for (key in c("q_bh", "q_dcov"))
            expect_identical(which(a[[key]] <= .05), which(b[[key]] <= .05))
        expect_true(sum(is.finite(a$t)) > 50L)
    }
})

test_that("run order resolves tied prefixes and treats both missing encodings alike", {
    y <- rbind(c(NA,NaN,2,2,2), c(1,0,3,2,2), c(0,0,0,1,1))
    expect_identical(.run_order(y), c(4L,5L,3L,2L,1L))
    expect_identical(.run_order(y,TRUE),
                     .run_order(sweep(y,2,1:5,"+"),TRUE))
})

test_that("orthogonal two-arm fits withstand run loading after MNAR detection", {
    for (case in list(c(200L, 500L, 5L), c(400L, 500L, 5L), c(400L, 5000L, 1L))) {
        n <- case[1]
        d <- ortho_assay(n, case[2], case[3])
        expect_equal(mean(is.na(d$y)), .4)
        expect_gt(sd(d$loading), .55)
        a <- iceman_de(d$y, d$id, group=d$group)
        b <- iceman_de(sweep(d$y, 2, d$loading, "+"), d$id,
                       design=cbind(1,d$group), contrast=c(0,1))
        expect_identical(a$protein_id, b$protein_id)
        expect_identical(is.na(a$delta), is.na(b$delta))
        expect_lt(max(abs(a$delta-b$delta), na.rm=TRUE), 1e-12)
        null <- a$protein_id%%10L != 0L
        ta <- mean(a$t[null], na.rm=TRUE)
        tb <- mean(b$t[null], na.rm=TRUE)
        expect_lt(abs(ta), .1)
        expect_lte(abs(ta-tb), 1e-12)
        for (key in c("q_bh","q_dcov")) {
            called <- which(a[[key]] <= .05)
            expect_identical(called, which(b[[key]] <= .05))
            expect_gt(sum(!null[called]), .6 * sum(!null))
            expect_lt(mean(null[called]), .05)
            cat("N", n, "K", case[3], key, "null t", ta, "FP", sum(null[called]), "calls", length(called), "\n")
        }
    }
})
