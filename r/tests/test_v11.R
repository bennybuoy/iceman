library(iceman)
options(warn = 2)
bad <- function(x) inherits(try(force(x), silent = TRUE), "try-error")
stopifnot(iceman_version() == "0.1.0")

# An unbalanced, partially observed GLM exercises the large-run code path.
set.seed(110)
meta <- data.frame(grp = factor(rep(0:1, c(19,21))), batch = factor(rep(1:2,20)))
X <- model.matrix(~ grp + batch, meta)
id <- rep(1:60, each = 3)
y <- matrix(rnorm(180*40, 18, .25), 180)
y[1:30,20:40] <- y[1:30,20:40]+1
y[sample(length(y), 1200)] <- NA_real_
fit <- iceman_de(y, id, design = ~ grp + batch, data = meta, contrast = "grp1")
stopifnot(nrow(fit) == 60, all(fit$status == 0), median(fit$delta[1:10]) > .7,
          identical(fit, iceman_de(y, id, design_matrix = X, contrast = c(0,1,0))),
          identical(fit, iceman_de(y, id, design = X, contrast = "grp1")))
stopifnot(bad(iceman_de(y, id, design = ~ grp, data = meta[-1,], contrast = "grp1")),
          bad(iceman_de(y, id, design = ~ grp, data = within(meta, grp[3] <- NA),
                        contrast = "grp1")),
          bad(iceman_de(y, id, design = X, contrast = "grp1 - absent")),
          bad(iceman_de(y, id, design = X, contrast = "grp1 - grp1")),
          bad(iceman_de(y, id, design = X, contrast = "grp1 - batch2 - grp1")),
          bad(iceman_de(y, id, design = X, design_matrix = X, contrast = "grp1")),
          bad(iceman_de(y, id, grp = meta$grp, group = meta$grp)))
# Test beyond the previous native limit.
profiles <- function(n) .Call("iceman_prelim_profiles", rep(10,n), 0L, 1L,
                              1L, 1L, n, PACKAGE = "iceman")$P0
stopifnot(length(profiles(1024L)) == 1024L, length(profiles(1025L)) == 1025L)

y <- matrix(rnorm(180*6, 18, .15), 180)
grp <- rep(0:1, each = 3)
meta <- data.frame(grp = factor(grp))
simple <- iceman_de(y, id, design = ~ grp, data = meta, contrast = "grp1")
stopifnot(identical(simple, iceman_de(y, id, design = ~ grp, data = meta, contrast = c(0,1))),
          identical(iceman_de(y,id,grp=grp), iceman_de(y,id,group=grp)))
means <- cbind(A=grp,B=1-grp)
stopifnot(identical(iceman_de(y,id,design=means,contrast="A - B"),
                    iceman_de(y,id,design=means,contrast=c(1,-1))))
off <- matrix(rep(20 + 2*grp, each = 60), 60)
zero <- off*0
stopifnot(bad(iceman_ptm(y,id,grp,allow_unadjusted=FALSE)),
          nrow(iceman_ptm(y,id,grp,allow_unadjusted=TRUE)) == 60)
warned <- 0L
direct <- withCallingHandlers(
    iceman_ptm(y,id,design=~grp,data=meta,contrast="grp1",protein_offset=off),
    warning = function(w) {
        stopifnot(grepl("protein_offset_var",conditionMessage(w)))
        warned <<- warned+1L
        invokeRestart("muffleWarning")
    })
stopifnot(warned == 1L, abs(median(direct$delta)) < .1,
          identical(direct, iceman_ptm(y,id,design_matrix=model.matrix(~grp,meta),
                    contrast=c(0,1),protein_offset=off,protein_offset_var=zero)))
unaligned <- iceman_ptm(y,id,grp=grp,protein_offset=off,protein_offset_var=zero,
                        normalize_mode="none")
stopifnot(median(unaligned$delta) < -1.8)
# Fewer than ten sites and no finite host overlap must both be safe.
tiny <- iceman_ptm(y[1:24,],id[1:24],grp,protein_offset=off[1:8,],protein_offset_var=zero[1:8,])
missing <- iceman_ptm(y,id,grp,protein_offset=off*NA_real_,protein_offset_var=zero)
stopifnot(nrow(tiny)==8, any(is.finite(tiny$p_bh)), all(is.na(missing$p_bh)))

# For large sparse panels, ten proteins with half the runs observed suffice.
h <- list(k_eff=rep(2L,10), obs_runs=rep(rep(1:0,each=20),10),
          eta_obs=rep(c(seq_len(20),rep(NA_real_,20)),10))
dispersion <- getFromNamespace(".dispersion","iceman")
stopifnot(dispersion(h,list(two=TRUE),40L) == var(seq_len(20)))
h$obs_runs[1] <- 0L
stopifnot(dispersion(h,list(two=TRUE),40L) == .15)
small <- .Call("iceman_fit_d0_mixed_df_winsor", numeric(9), rep(2,9), 9L, 1e-7,
               PACKAGE="iceman")
stopifnot(identical(small,list(d0_eb=4,bias_corr=1)))

# DIA-NN loader Global.PG.Q.Value filter + wide numeric metadata exclusion (B2)
diann_wide <- data.frame(
    Protein.Group = c("P1", "P2_BAD"),
    Precursor.Id = c("AA_2", "BB_2"),
    Proteotypic = c(1L, 1L),
    Global.PG.Q.Value = c(0.002, 0.40),
    PEP = c(0.001, 0.001),
    s1 = c(1024, 2048),
    s2 = c(2048, 4096),
    stringsAsFactors = FALSE
)
dw <- iceman_from_diann(diann_wide)
stopifnot(nrow(dw$Y) == 1L, ncol(dw$Y) == 2L, identical(dw$protein_id, "P1"),
          identical(colnames(dw$Y), c("s1", "s2")))
dw_all <- iceman_from_diann(diann_wide, pg_q_max = NULL)
stopifnot(nrow(dw_all$Y) == 2L, ncol(dw_all$Y) == 2L)
