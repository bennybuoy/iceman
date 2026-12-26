# TMT, matched sites, mixed models and five local text imports.
library(iceman)
set.seed(1904)
# Three plexes, each with one pooled bridge and four samples per arm.
# One precursor per protein makes each rolled row a protein summary here.
plex <- rep(1:3, each = 9)
bridge <- rep(0:8 == 0, 3)
arm <- rep(c(0, rep(0:1, 4)), 3)
X <- cbind(1, arm)
target <- rnorm(60, 15, 0.5) + matrix(rnorm(60 * 27, sd = 0.22), 60)
target[1:8, ] <- target[1:8, ] + outer(rep(1, 8), arm)
target[, bridge] <- log2(rowMeans(2^target[, !bridge]))
target <- sweep(target, 2, c(0, 0.4, -0.2)[plex], "+")
# Mix linear reporters with background in each peptide-spectrum match (PSM).
pid <- rep(1:60, each = 9)
acquired <- rep(rep(1:3, each = 3), 60)
io <- runif(length(pid), 0.05, 0.40)
mix <- 0.7 * io
reporters <- (1 - mix) * 2^target[pid, ] + mix * 2^matrix(rnorm(540 * 27, 15, 0.3), 540)
reporters[outer(acquired, plex, "!=")] <- NA_real_
rolled <- iceman_rollup_tmt_psms(reporters, pid, pid, io, plex_codes = plex, kappa = 0.7)
result <- iceman_bridge_tmt(rolled$Y, X, c(0, 1), plex, bridge)
stopifnot(attr(result, "diag")$n_clinical == 24, any(result$status == 0))
cat(sprintf("IsoPure | %d PSMs | mean effective interference %.1f%%\n",
            length(pid), 100 * mean(rolled$isolation_interference$iota)))
cat("Bridge TMT | 24 samples | 3 reference channels\n")
result$protein <- rolled$protein_id
print(result[1:3, c("protein", "n_active_plexes", "delta", "q_bh")], digits = 4, row.names = FALSE)

# Independent matched assays. Both hosts rise, only the second site gains
# an extra log2 unit. Keep the host mapping explicit.
group <- rep(0:1, each = 12)
hosts <- sprintf("H%02d", 0:59)
H <- matrix(rnorm(60 * 24, 18, 0.4), 60)
H[1:2, ] <- H[1:2, ] + outer(c(1, 1), group)
S <- H - 2 + rnorm(length(H), sd = 0.2)
S[2, ] <- S[2, ] + group
sites <- iceman_ptm(S, paste0(hosts, "_S10"), group, joint = TRUE, Y_global = H,
                    global_protein_ids = hosts, host_protein_ids = hosts)
stopifnot(attr(sites, "diag")$joint, all(is.finite(sites$delta[1:2])))
cat("Joint PTM | site change relative to host\n")
print(sites[1:2, c("protein_id", "host_protein_id", "delta", "se", "q_bh")],
      digits = 4, row.names = FALSE)

# A third study has three visits per patient and a fixed detection limit.
patient <- rep(1:24, each = 3)
visit <- rep(0:2, 24)
design <- cbind(1, (patient - 1) %% 2, visit)
Y <- matrix(rnorm(30 * 72, 1, 0.6), 30) + matrix(rnorm(30 * 24, sd = 0.5), 30)[, patient]
Y[1:4, ] <- Y[1:4, ] + outer(rep(1, 4), design[, 2] + 0.3 * visit)
Y[Y <= 0] <- NA_real_
one <- iceman_lmm(Y[1, ], design, patient, limit = 0)
panel <- iceman_glmm(Y, design, c(0, 1, 0), patient, limit = 0)
# Test arm and age jointly using one baseline sample per patient.
baseline <- cbind(design[visit == 0, 2], rnorm(24))
joint <- iceman_omnibus(Y[, visit == 0], baseline)
stopifnot(panel$df$status[1] == 0, joint$valid[1])
cat("First protein | LMM for repeated visits\n")
print(one$contrasts, digits = 3)
cat(sprintf("GLMM arm delta %.3f | baseline omnibus F %.3f\n", panel$df$delta[1], joint$F_stat[1]))

# Tiny text fixtures double as a loader reference. Replace path with a local export.
formats <- c(
    iceman_read_diann = "Run\tProtein.Group\tPrecursor.Id\tPrecursor.Quantity\tQ.Value\nA\tH01\tp\t128\t0.001",
    iceman_read_maxquant = "Proteins\tIntensity A\tIntensity B\nH01\t128\t256",
    iceman_read_fragpipe = "Protein\tA Intensity\tB Intensity\nH01\t128\t256",
    iceman_read_spectronaut = "R.FileName\tPG.ProteinGroups\tEG.PrecursorId\tEG.TotalQuantity\nA\tH01\tp\t128",
    iceman_read_pd_tmt = "Proteins\tAbundance 126\tAbundance 127\nH01\t128\t256"
)
cat("Loader                       First log2 intensity\n")
for (name in names(formats)) {
    path <- tempfile(fileext = ".tsv")
    writeLines(formats[[name]], path)
    loaded <- getExportedValue("iceman", name)(path)
    unlink(path)
    stopifnot(loaded$Y[1, 1] == 7, loaded$protein_ids[1] == "H01")
    cat(sprintf("%-29s%.1f\n", name, loaded$Y[1, 1]))
}
# Bioconductor quick reference for log2 assays with a protein_id row field.
# iceman_de_se(se, protein_col = "protein_id", group = group)
# iceman_de_qfeatures(qf, i = 1L, protein_col = "protein_id", group = group)
