library(iceman)
# The same data under reversed visit order and a different subject code.
set.seed(10)
id <- rep(1:34, each = 4)
x <- cbind(1, id %% 2, rep(0:3, 34))
y <- 1 + 0.3*x[,2] + 0.12*x[,3] + rnorm(34)[id]*0.6 + rnorm(length(id))*0.5
y[y < 0] <- NA_real_
fit <- iceman_lmm(y, x, id)
stopifnot(identical(fit, iceman_lmm(rev(y), x[length(id):1,], rev(91-id))),
          all(is.finite(fit$theta)), all(fit$contrasts[,"df"] > 0))

fixture <- readRDS(file.path("fixtures", "GL4.rds"))
v2 <- do.call(iceman_de, fixture$args)
stopifnot(all(c("s_tilde", "null_budget_cap") %in% names(v2)),
          any(is.finite(v2$q_dcov)))

# Check the full fitting path beyond both historical workspace limits.
for (dims in list(c(24L, 18L), c(1025L, 2L))) {
    n <- dims[1]
    p <- dims[2]
    x <- cbind(1, seq_len(n) %% 2, matrix(rnorm(n*(p-2)), n))
    y <- matrix(rnorm(6*n, 15, .1), 6) + rep(.1*x[,2],each=6)
    d <- iceman_de(y, rep(1:3,each=2), design=x, contrast=diag(p)[,2],
                   normalize_mode="none")
    stopifnot(all(d$status == 0), all(is.finite(d$delta)))
}
