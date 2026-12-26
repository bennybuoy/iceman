# Working expected-Fisher Firth AFT screen. Synthetic research example.
library(iceman)
set.seed(1903)
n <- 160
age_z <- rnorm(n)
X <- cbind(1, age_z)
Y <- matrix(rnorm(12 * n), 12)  # centred log2 abundance
log_time <- 0.75 * Y[1, ] - 0.25 * age_z + rnorm(n, sd = 0.7)
follow_up <- rnorm(n, 0.4, 0.5)
event <- log_time <= follow_up
time <- exp(pmin(log_time, follow_up))
# Use the same detection curve for simulation and fitting.
Y[runif(length(Y)) > 0.98 * plogis(1 + 1.2 * Y)] <- NA_real_
screen <- function(t, e) iceman_survival(Y, t, e, X, beta0 = 1, beta1 = 1.2, ceiling = 0.98)
fit <- screen(time, event)
stopifnot(fit$status[1] == 0, fit$beta[1] > 0)
cat(sprintf("%d patients | %d events | %d censored | %.1f%% missing | %s\n",
            n, sum(event), sum(!event), 100 * mean(is.na(Y)), fit$family))
cat("Positive beta means longer log time per unit of abundance.\n")
tab <- as.data.frame(fit[c("beta", "se", "d_obs", "d_eff", "q_bh", "status")])
print(head(tab, 3), digits = 4)

# Earlier administrative cut-off leaves only 30 events. Reject the cohort.
cut <- sort(time[event])[30]
guard <- tryCatch(screen(pmin(time, cut), event & time <= cut), error = identity)
stopifnot(inherits(guard, "error"), grepl("AF_EVENTS", conditionMessage(guard)))
cat("AF_EVENTS | 30 events below max(40, 8 x design columns)\n")

# Separate stress test. All high-marker patients reach the study end.
high <- rep(0:1, n / 2)
latent <- exp(-1 + 3 * high + runif(n, -0.6, 0.6))
seen <- latent <= 1
sep <- iceman_survival(rbind(high), pmin(latent, 1), seen, family = "lognormal")
stopifnot(sep$status == 0, is.finite(sep$beta))
cat(sprintf("Separated marker | low events %d/80 | high events %d/80 | finite beta %.3f\n",
            sum(seen[high == 0]), sum(seen[high == 1]), sep$beta))
