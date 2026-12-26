# Check factor alignment in an independent screen, then model repeat visits.
library(iceman)
set.seed(1902)
group <- rep(0:1, 32)
X <- cbind(1, group)
# Preselect 80 null proteins. A technical factor partially tracks the group.
controls <- seq_len(240) <= 80
batch <- rnorm(64) + 1.3 * group
Y <- outer(rnorm(240), batch) + matrix(rnorm(240 * 64, sd = 0.35), 240)
Y[81:105, ] <- Y[81:105, ] + outer(rep(1, 25), group)
Y[runif(length(Y)) > 0.98 * plogis(2 + Y)] <- NA_real_
blind <- iceman_csva(Y, X, c(0, 1), dpc = c(2, 1, 0.98), k_max = 2)
anchored <- iceman_csva(Y, X, c(0, 1), dpc = c(2, 1, 0.98), k_max = 2,
                        control_mask = controls, anchor_factors = TRUE)
stopifnot(all(anchored$df$p_bh[controls] == 1), anchored$diag$k_hat > 0)
risk <- function(fit) {
    d <- fit$diag
    data.frame(k = d$k_hat, joint_r2 = d$joint_r2,
               signal_attenuation_ratio = d$signal_attenuation_ratio,
               absorption_risk = d$absorption_risk)
}
print(rbind(blind = risk(blind), anchored = risk(anchored)), digits = 3)
cat("If alignment is high, compare with the unadjusted analysis.\n")

# Separate cohort. Patients switch plates across four visits. Each plate
# receives specimens from both arms. Test the entire arm by time interaction.
patient <- rep(0:39, each = 4)
visit <- rep(0:3, 40)
arm <- patient %% 2
plate <- (patient %/% 2 + 3 * visit) %% 10
B <- iceman_ns_basis(visit, knots = c(1, 2))
X <- cbind(1, arm, B, arm * B)
Y <- matrix(rnorm(32 * 160, sd = 0.5), 32) +
     matrix(rnorm(32 * 40, sd = 0.7), 32)[, patient + 1] +
     matrix(rnorm(32 * 10, sd = 0.4), 32)[, plate + 1]
Y[1:6, ] <- Y[1:6, ] + outer(rep(0.65, 6), arm * visit)
Y[Y + rnorm(length(Y), sd = 0.3) < -0.7] <- NA_real_
fit <- iceman_fit_unified(Y, X, patient, plate, contrast = diag(8)[6:8, ],
                          limit = -0.7, noise = 0.3, k_max = 0)
stopifnot(any(fit$status == 0))
cat("Arm by visit | 40 patients | 160 samples | 10 plates\n")
tab <- data.frame(protein = 0:31, F = fit$stat, q_bh = fit$q_bh, status = fit$status)
print(tab[order(tab$q_bh)[1:4], ], digits = 4, row.names = FALSE)
