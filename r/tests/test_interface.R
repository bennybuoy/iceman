library(iceman)
bad <- function(x) inherits(try(force(x),silent=TRUE),"try-error")
dll <- getLoadedDLLs()[["iceman"]]
calls <- getDLLRegisteredRoutines(dll)$.Call
stopifnot(!dll[["dynamicLookup"]], length(calls) == 62,
          identical(calls$ortho_disp$numParameters, 8L),
          identical(calls$ortho_sparse$numParameters, 6L),
          identical(calls$iceman_pairwise_mode_sync$numParameters, 7L),
          identical(calls$iceman_ice_lrt$numParameters, 35L),
          identical(calls$ice_np_c$numParameters, 14L),
          bad(.Call("ortho_disp", 1L, 2L, c(0,1), 1L, c(1,2), c(0,0), c(1,1), 1, PACKAGE="iceman")),
          bad(.Call("ortho_sparse", 2L, 200L, c(0,1), c(1,2), 1, c(0,1), PACKAGE="iceman")),
          identical(calls$ice_unified_v4_c$numParameters, 8L),
          identical(calls$ice_unified_v41_c$numParameters, 10L),
          identical(calls$ice_survival_v4_c$numParameters, 6L),
          "ice_ns_basis" %in% names(calls),
          "ice_log_covariate_c" %in% names(calls),
          bad(.Call("ice_log_covariate_c", 1L, FALSE, PACKAGE="iceman")),
          "ice_glmm_precursor_c" %in% names(calls),
          bad(.Call("iceman_bh_adjust", 0.1, 2L, PACKAGE="iceman")),
          bad(iceman_ptm(matrix(1,2,3),1:2,c(0,1,0),protein_offset_var=matrix(1,2,3))))
long <- data.frame(Protein.Group = c("A","A","B","B"), Precursor.Id = c("p","p","q","q"),
                   Run = c("x","y","x","y"), Precursor.Quantity = c(4,8,2,16),
                   Q.Value = c(.001,.002,.003,.2))
mq <- data.frame(Proteins=c("A","B","C"), Reverse=c("","","+"),
                 Intensity.x=c(4,2,1), Intensity.y=c(8,0,1))
a <- iceman_from_diann(long)
b <- iceman_from_maxquant(mq)
stopifnot(identical(unname(a$Y),unname(b$Y)),identical(a$protein_id,b$protein_id),
          bad(iceman_from_diann(rbind(long,long))))
set.seed(15)
y <- matrix(rnorm(2400,10,.3),400,6)
y[sample(length(y),200)] <- NA
id <- rep(1:100,each=4)
group <- c(1,1,1,0,0,0)
stopifnot(bad(iceman_de(y,id,group=rep(1,6))), bad(iceman_de(y,id,diag(6),group)),
          bad(iceman_de(y,id,group=group, Q_sub_raw=matrix(0,400,6))),
          bad(iceman_de(y,id,group=group,cell_spec_features=array(1,c(400,6,32)))))
for (mode in c("global","stratified","shorth_ion","shorth_ion_force","oof_shorth")) {
    z <- iceman_de(y,id,group=group,normalize_mode=mode)
    stopifnot(nrow(z)==100,any(is.finite(z$p_value)))
}
q <- matrix(0,400,6)
q[1:3,1] <- .2
z <- iceman_de(y,id,group=group,cell_spec_features=array(rnorm(4800),c(400,6,2)),
               ion_qc=runif(400),ion_cscore=runif(400),Q_sub_raw=q,
               decoy_mu=rep(8,6),decoy_var=rep(1,6))
stopifnot(nrow(z)==100,any(is.finite(z$p_value)))
single <- iceman_de(y,seq_len(400),group=group,require_obs_estimable=TRUE)
stopifnot(all(is.na(single$p_value[!single$obs_estimable])))

offset <- matrix(rnorm(600),100,6)
var <- matrix(.01,100,6)
a <- iceman_ptm(y,id,group,protein_offset=offset,protein_offset_var=var)
b <- iceman_ptm(y,id,group,protein_offset=offset[id,],protein_offset_var=var[id,])
stopifnot(isTRUE(all.equal(a,b,tolerance=1e-12)),bad(iceman_ptm(y,id,group,protein_offset=offset,protein_offset_var=-var)))
z <- iceman_de(y,id,group=group,cell_spec_features=list(Q.Value=matrix(runif(2400),400),Ms1.Area=2^y))
stopifnot(nrow(z)==100,any(is.finite(z$p_value)))

# Check the TMT residual-subspace adjustment when technical variance is large.
argv <- commandArgs(FALSE)
file_arg <- grep("^--file=", argv, value = TRUE)
if ("-f" %in% argv) file_arg <- argv[match("-f",argv)+1L]
here <- if (length(file_arg)) dirname(normalizePath(sub("^--file=", "", file_arg[1]))) else getwd()
tmt <- readRDS(file.path(here, "fixtures", "TMT.rds"))
eb <- .Call("iceman_fit_ovc_eb", tmt$s2, rep(14,200), rep(.07,200), tmt$ave,
            rep(4L,200), 200L, 1, .85, 1e-7, PACKAGE = "iceman")
stopifnot(eb$scalars6[6] > .15, eb$scalars6[6] < .4,
          max(abs(unlist(eb) - tmt$expected)) <= 1e-12)

cl <- rep(1:6, each = 4)
X <- cbind(1, rep(0:3, 6))
Y <- matrix(15 + sin(1:96), 4)
Y[4,] <- NA_real_
ids <- c("A", "B", "A", "C")
fit <- iceman_glmm_precursor(Y, ids, X, c(0,1), cl)
stopifnot(identical(fit$table$protein_id, c("A","B","C")),
          identical(fit$table$n_precursors, c(2L,1L,1L)),
          fit$table$status[3] == 1, fit$table$q_value[3] == 1,
          bad(iceman_glmm_precursor(Y, ids, X, c(0,1), cl, topology = "crossed")),
          bad(iceman_glmm_precursor(Y, ids, X, c(0,1), rep(1,24))),
          bad(iceman_glmm_precursor(Y, ids, X*0, c(0,1), cl)),
          bad(iceman_glmm_precursor(Y, c(ids[1:3], NA), X, c(0,1), cl)),
          bad(iceman_glmm_precursor(Y, ids, X, c(0,Inf), cl)))

set.seed(315)
design <- diag(3)[rep(1:3,8),]
L <- rbind(c(-1,1,0),c(-1,0,1))
Y <- matrix(rnorm(120*24,15,.6),120)
id <- rep(1:40,each=3)
Y[1:5,1] <- NA_real_
a <- iceman_omnibus(Y,design,L)
b <- iceman_omnibus(Y,design,L,id)
one <- iceman_omnibus(Y,design,L[1,],id)
ref <- iceman_de(Y,id,design,L[1,])
stopifnot(nrow(a)==120, nrow(b)==40, all(b$df1==2), any(a$valid), any(b$valid),
          identical(names(a), names(b)), identical(one$F_stat,ref$lrt),
          bad(iceman_omnibus(Y,design,L*0)), bad(iceman_omnibus(Y,design,L*0,id)),
          bad(iceman_omnibus(Y,design,L,moderate=FALSE)))
