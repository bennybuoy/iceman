library(iceman)
set.seed(136)
id <- rep(1:120, each=4)
m <- length(id)
group <- rep(0:1, 4)
io <- rep(c(0, .2, .5, .8), 120)
base <- matrix(rnorm(120*8), 120)[id,]
y <- 14 + rnorm(m) + log2((1-io)*2^base + io) + matrix(rnorm(m*8,sd=.02),m)
plain <- iceman_de(y,id,group=group)
stopifnot(identical(plain,iceman_de(y,id,group=group,isolation_interference=io*0)),
          identical(plain,iceman_de(y,id,group=group,load_shock_guard="off")))
iso <- iceman_de(y,id,group=group,isolation_interference=io,plex_codes=rep(1:2,each=4))
stopifnot(attr(iso,"diag")$kappa_hat>0, any(is.finite(iso$se)))
load <- seq(-1,1,length.out=8)
z <- 14 + outer(1+rnorm(m,sd=.45),load) + matrix(rnorm(m*8,sd=.05),m)
z[1:45,1] <- NA_real_
z[46:75,2] <- NA_real_
z[76:90,3] <- NA_real_
for (mode in c("on","auto")) {
    a <- iceman_de(z,id,group=group,load_shock_guard=mode,rt=seq_len(m))
    stopifnot(attr(a,"diag")$load_shock_active,attr(a,"diag")$load_shock_edf_factor>1)
}
for (site in list(id,as.character(id))) {
    a <- iceman_ptm(y,site,group,joint=TRUE,global_matrix=z,global_protein_ids=id,
                    host_protein_ids=id)
    stopifnot(attr(a,"diag")$joint,attr(a,"n_mapped_sites")==120L,
              all(as.character(a$protein_id)==a$host_protein_id),any(is.finite(a$p_bh)))
}

expect_error <- function(expr, pattern) {
    msg <- tryCatch({force(expr); ""}, error=conditionMessage)
    stopifnot(grepl(pattern, msg, fixed=TRUE))
}
for (value in c(-.01, 25)) {
    bad <- replace(io, 1:2, c(NA_real_, value))
    expect_error(iceman_de(y,id,group=group,isolation_interference=bad),
                 "divide percentage values by 100")
}
expect_error(iceman_from_maxquant(data.frame(Intensity.A=1, Intensity.B=2)), "protein")

clusters <- rep(0:3, each=2)
visits <- 0:7
design <- cbind(1, clusters %% 2, visits %% 2)
for (bad in list(visits, rep(1,8)))
    expect_error(iceman_lmm(visits,design,bad), "clusters")
expect_error(iceman_lmm(visits,design[,c(1,2,2)],clusters), "rank 3")
visits[seq(2,8,2)] <- NA
expect_error(iceman_lmm(visits,design,clusters), "rank 3")

for (g in c(4,60)) {
    for (missing_arm in c("host","site",if (g == 60) "four_hosts")) {
        set.seed(42)
        ids <- seq_len(g)
        grp <- rep(0:1, each=4)
        site <- matrix(rnorm(16*g,18),2*g)
        host <- matrix(rnorm(8*g,20),g)
        dropped <- if (missing_arm == "four_hosts") 4L else g
        if (missing_arm == "site") {
            site[,grp == 1] <- NA
        } else {
            if (missing_arm == "four_hosts") host[host < 19 & row(host) > 4] <- NA
            host[seq_len(dropped),grp == 1] <- NA
        }
        fit <- function(j) iceman_ptm(site[,j],rep(ids,each=2),grp[j],joint=TRUE,
            Y_global=host[,j],global_protein_ids=ids,host_protein_ids=ids)
        out <- fit(1:8)
        stopifnot(nrow(out) == g, sum(is.finite(out$p_bh)) == g - dropped,
                  all(is.nan(out$p_bh[seq_len(dropped)])),
                  all(is.na(out$q_bh[seq_len(dropped)])),
                  !any(out$q_bh <= .05 | out$q_dcov <= .05, na.rm=TRUE),
                  identical(out$p_bh, fit(sample(8))$p_bh))
    }
}

set.seed(123)
g <- 60L; n <- 8L; ids <- seq_len(g)
host <- matrix(rnorm(g * 3L * n, 20, 0.2), g, 3L * n)
site <- host - 2.0
host[1:30, 1:n] <- NA
x_treat <- cbind(1, rep(c(0, 1, 0), each = n), rep(c(0, 0, 1), each = n))
x_cell <- cbind(rep(c(1, 0, 0), each = n), rep(c(0, 1, 0), each = n), rep(c(0, 0, 1), each = n))
r_tr <- iceman_ptm(site, ids, design = x_treat, contrast = c(0, 1, 0), joint = TRUE,
                   Y_global = host, global_protein_ids = ids, host_protein_ids = ids,
                   normalize_mode = "none", global_normalize_mode = "none")
r_ce <- iceman_ptm(site, ids, design = x_cell, contrast = c(-1, 1, 0), joint = TRUE,
                   Y_global = host, global_protein_ids = ids, host_protein_ids = ids,
                   normalize_mode = "none", global_normalize_mode = "none")
stopifnot(all(is.na(r_tr$p_bh[1:30])), all(is.na(r_ce$p_bh[1:30])))

h8 <- matrix(rnorm(g * 8L, 20, 0.2), g, 8L)
s8 <- h8 - 2.0
g1 <- c(0, 0, 0, 1, 1, 1, 1, 1)
u1 <- iceman_ptm(s8, ids, g1, joint = TRUE, Y_global = h8, global_protein_ids = ids, host_protein_ids = ids)
u2 <- iceman_ptm(s8, ids, 1 - g1, joint = TRUE, Y_global = h8, global_protein_ids = ids, host_protein_ids = ids)
stopifnot(sum(is.finite(u1$p_bh)) == g, sum(is.finite(u2$p_bh)) == g,
          max(abs(u1$se - u2$se), na.rm = TRUE) < 1e-4)

s8[1, ] <- h8[1, ] - 2.0 + rep(c(0.05, -0.05), 4L)
x_unc <- cbind(1, c(0, 0, 0, 0, 1, 1, 1, 1))
x_cen <- cbind(1, c(-0.5, -0.5, -0.5, -0.5, 0.5, 0.5, 0.5, 0.5))
ru <- iceman_ptm(s8, ids, design = x_unc, contrast = c(0, 1), joint = TRUE, Y_global = h8, global_protein_ids = ids, host_protein_ids = ids, normalize_mode = "none", global_normalize_mode = "none")
rc <- iceman_ptm(s8, ids, design = x_cen, contrast = c(0, 1), joint = TRUE, Y_global = h8, global_protein_ids = ids, host_protein_ids = ids, normalize_mode = "none", global_normalize_mode = "none")
stopifnot(max(abs(ru$se - rc$se), na.rm = TRUE) < 1e-4)


# Two registered Block 2 APIs and the automatic raw-spectrum path.
set.seed(142)
x <- matrix(rexp(120*8),120,8)
ids <- rep(1:20,each=6)
feat <- rep(1:60,each=2)
io <- rep(c(.2,.4),60)
plex <- rep(1:2,each=4)
rolled <- iceman_rollup_tmt_psms(x,ids,feat,io,plex,kappa=.5)
stopifnot(isTRUE(all.equal(2^rolled$Y, unname(rowsum(x*(1-.5*io)^2,feat)))))
model <- cbind(1,rep(0:1,4))
z <- iceman_bridge_tmt(log2(x),model,c(0,1),plex,rep(c(FALSE,FALSE,FALSE,TRUE),2))
stopifnot(all(z$n_obs_clinical==6),all(z$n_active_plexes==2))
direct <- iceman_de(log2(x),ids,group=model[,2],plex_codes=plex,
    isolation_interference=list(feature_ids=feat,iota=io,kappa=.5))
stopifnot(nrow(direct)==20)

profile <- list(kappa=.5,iota=matrix(.2,120,8),mode=numeric(8),omega=diag(8),
                scale=matrix(1,120,8),background=matrix(1,120,8))
invalid <- function(z) inherits(try(force(z),silent=TRUE),"try-error")
for (field in c("iota","omega","mode","scale","background")) {
    corrupt <- profile
    corrupt[[field]][1] <- NaN
    stopifnot(invalid(iceman_de(log2(x),ids,group=model[,2],isolation_interference=corrupt)))
}
for (v in c(Inf,NaN))
    stopifnot(invalid(iceman_rollup_tmt_psms(x,ids,feat,sn=rep(v,120))))
x[1,1] <- -1
stopifnot(invalid(iceman_rollup_tmt_psms(x,ids,feat)))
x[1,1] <- 501
stopifnot(invalid(iceman_de(x,ids,group=model[,2],isolation_interference=profile)))
