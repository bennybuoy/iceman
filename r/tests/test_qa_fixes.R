library(iceman)
set.seed(4)
fails <- function(expr) inherits(try(force(expr),silent=TRUE),"try-error")
n <- 40L
x <- cbind(1,rep(0:1,20))
id <- rep(1:20,each=2)
y <- matrix(rnorm(20*n),20)+rep(x[,2]+5,each=20)
fit <- function(A) iceman_glmm(y,x%*%A,A[2,],id,dpc=c(0,1,1))$df
a <- fit(diag(2))
stopifnot(!any(a$status))
for (A in list(diag(c(1,.1)),diag(c(1,.01)),diag(c(1,.001)),matrix(c(2,1,-.3,1),2))) {
    b <- fit(A)
    stopifnot(identical(a$status,b$status),identical(a$q_bh<=.05,b$q_bh<=.05),
              max(abs(as.matrix(a[,2:7])-as.matrix(b[,2:7])))<1e-11)
}
y <- matrix(rnorm(140*n),140)+rnorm(140)
y[runif(length(y))>plogis(y)] <- NA_real_
# The run-wise fallback uses canonical protein order for all reductions.
y <- y[order(apply(y,1,min,na.rm=TRUE)),,drop=FALSE]
ord <- do.call(order,c(lapply(seq_len(140),function(i) y[i,]),list(method="radix")))
v <- as.double(t(y[,ord]))
d <- .Call("iceman_fit_dpc_12start",v,0:139,1:140,v,140L,140L,n,1.3,PACKAGE="iceman")
curve <- cbind(d$alpha_s*sqrt(8/pi),d$beta_s*sqrt(8/pi),1-d$pi0_s)[order(ord),]
a <- iceman_csva(y,x,c(0,1))
b <- iceman_csva(y,x,c(0,1),dpc=curve)
stopifnot(identical(a$df,b$df),all(a$diag$dpc==curve),identical(a$diag$factors,b$diag$factors))

x <- diag(3)[rep(1:3,each=20),]
y <- outer(seq(-1,1,length.out=100),rep(0:1,30))+matrix(rep(0:2,each=20),100,60,byrow=TRUE)
v <- rep(c(.2,1,1,.2,.2,1),10)
a <- iceman_csva(y,x,c(-1,1,0),"strict_orthogonal",dpc=c(0,0,1),
                 sigma2=matrix(v,100,60,byrow=TRUE))
ref <- qr.solve(cbind(x,a$diag$factors)/sqrt(v),t(y)/sqrt(v))
stopifnot(a$diag$k_hat==1,max(abs(a$df$delta-(ref[2,]-ref[1,])))<1e-12)

# The R projection wrapper estimates a scale-equivariant prior from 30 rows.
project <- function(s) {
    x <- cbind(1/3,rep(c(1,1,-2),each=3)/sqrt(18))
    y <- rep(rep(c(.5,1,-.8),each=3)+rep(c(0,.2,.1),3),30)*s
    obs <- rep(1L,270)
    .Call("ice_om_project_c",30L,30L,9L,2L,0:29,1:30,y,rep(.05*s*s,270),
          obs,y,NULL,NULL,obs,y,rep(as.double(diag(9)*.05*s*s),30),
          rep(1,30),rep(1,30),rep(.7,9),rep(.6/s,9),as.double(t(x)),
          rep(c(-1,1,0),each=3),FALSE,PACKAGE="iceman")$U
}
stopifnot(project(1)[1]>0,max(abs(project(.5)-project(2)))<1e-12)
y <- matrix(rnorm(60*12),60)
profile <- function(scale=1,mode=0,omega=diag(12)) {
    io <- list(iota=matrix(.2,60,12),omega=omega,background=matrix(1,60,12),
               mode=rep(mode,12),scale=scale,kappa=.5)
    iceman_de(y,1:60,group=rep(0:1,6),plex_codes=rep(0:1,each=6),isolation_interference=io)
}
bad <- diag(12)
bad[1,2] <- .5
stopifnot(all(profile(10)$se>profile()$se),fails(profile(mode=10)),
          fails(profile(omega=-diag(12))),fails(profile(omega=bad)))
a <- iceman_bridge_tmt(rbind(c(2,NA,NA,NA),c(2,1,NA,NA)),matrix(rep(0:1,2)),1,
                       c(0,0,1,1),rep(FALSE,4))
stopifnot(all(attr(a,"diag")$ms1_missing==1),all(attr(a,"diag")$reporter_missing==c(1,0)))
r <- matrix(seq_len(120),40)
ids <- rep(1:20,each=2)
b <- iceman_rollup_tmt_psms(r,ids,ids,rep(.5,40),kappa=0)
stopifnot(!any(b$isolation_interference$omega!=0),!any(b$isolation_interference$iota!=0),
          all(b$Y==log2(rowsum(r,ids))),fails(iceman_rollup_tmt_psms(r,ids,ids,rt=1)),
          fails(iceman_rollup_tmt_psms(r[,1,drop=FALSE],ids,ids)))
y <- outer(rnorm(150),rnorm(22))+matrix(rnorm(150*22,sd=.1),150)
de <- function(n,mode) iceman_de(y[,seq_len(n)],1:150,group=seq_len(n)%%2,
                                  csva=mode,dpc=c(2,0,1),sigma2=.01,controls=1:150<=100)
a <- de(21,"auto")
stopifnot(attr(a,"diag")$csva_guard_triggered,identical(a$delta,de(21,"off")$delta))
for (mode in c("auto","strict_orthogonal","ruv")) {
    d <- attr(de(22,mode),"diag")
    stopifnot(d$csva_df_perp==20,d$csva_k_hat>0,!d$csva_guard_triggered,d$csva_mode==mode)
}

# v3.1 omnibus calibration must survive precursor permutations and unit changes.
set.seed(31)
x <- diag(3)[rep(1:3,6),]
L <- rbind(c(-1,1,0),c(-1,0,1))
ids <- rep(0:29,each=3)
y <- matrix(rnorm(90*18,15,.4),90)
y[1:30,] <- sweep(y[1:30,],2,x[,2],"+")
y[sample(length(y),80)] <- NA_real_
a <- iceman_omnibus(y,x,L,ids)
same_fit <- function(b, tol) {
    stopifnot(all(a$valid), identical(a$valid,b$valid),
              max(abs(a$F_stat-b$F_stat),abs(a$df2-b$df2),abs(a$q_bh-b$q_bh)) <= tol,
              identical(a$q_bh<=.05,b$q_bh<=.05))
}
for (i in list(90:1,sample(90))) same_fit(iceman_omnibus(y[i,],x,L,ids[i]),1e-12)
for (j in 1:3) {
    s <- rep(1,3)
    s[j] <- 1e-11
    same_fit(iceman_omnibus(y,sweep(x,2,s,"*"),sweep(L,2,s,"*"),ids),1e-11)
}
labels <- rep(c("\u03b2","nan","A"),30)
Encoding(labels) <- "unknown"
if (l10n_info()[["UTF-8"]]) {
    b <- iceman_omnibus(y,x,L,labels)
    stopifnot(identical(b$protein_id,c("A","nan","\u03b2")))
}
labels[1] <- NA_character_
stopifnot(fails(iceman_omnibus(y,x,L,labels)))

# A missing arm cannot support a difference. The other mean is estimable.
x <- cbind(1,rep(0:1,32))
y <- matrix(15,2,64)
y[1,2] <- NA_real_
y[2,x[,2]==1] <- NA_real_
fit <- function(c, curve) iceman_csva(y,x,c,dpc=curve,sigma2=.25,k_max=0)$df
d <- c(-17,1,1)
for (curve in list(d,cbind(-17+seq(0,1,length.out=64),1,1))) {
    a <- fit(c(0,1),curve)
    stopifnot(abs(fit(c(1,0),curve)$delta[2]-15)<1e-10)
    shift <- if (is.matrix(curve)) curve[2,1] else curve[1]
    score <- function(mu) {
        z <- function(t) plogis(shift+mu+.5*t)
        miss <- integrate(function(t) dnorm(t)*(1-z(t)),-10,10,rel.tol=1e-11)$value
        grad <- integrate(function(t) dnorm(t)*z(t)*(1-z(t)),-10,10,rel.tol=1e-11)$value
        31*(15-mu)/.25-grad/miss
    }
    ref <- uniroot(score,c(14,15),tol=1e-12)$root-15
    stopifnot(a$status[1]==0,abs(a$delta[1]-ref)<1e-8,
              a$status[2]!=0,is.na(a$delta[2]),a$p_bh[2]==1)
}
for (bad in list(.5,c(.5),matrix(.5,64,1),matrix(d,3,1)))
    stopifnot(fails(fit(c(0,1),bad)))
for (flag in list(2,1,NaN,NA,matrix(TRUE)))
    stopifnot(fails(iceman_csva(y,x,c(0,1),sigma2=.25,premoderated=flag)))

# Rejected siblings still count in the report, with no likelihood weight.
x <- cbind(1,rep(0:1,12))
cl <- rep(1:6,each=4)
y <- matrix(rnorm(100*24,15,.4),100)
y[1,] <- y[1,]+.49*x[,2]
y[runif(length(y))<.15] <- NA_real_
fit <- function(y,ids,cl) iceman_glmm_precursor(y,ids,x,c(0,1),cl)$table
a <- fit(y,1:100,cl)
for (k in c(1,5)) {
    b <- fit(rbind(y,matrix(NA_real_,k,24)),c(1:100,rep(1,k)),cl)
    stopifnot(b$n_precursors[1]==k+1,is.finite(a$beta[1]),
              max(abs(a$beta-b$beta),abs(a$q_value-b$q_value))<=1e-14)
}
b <- fit(y+1e6,1:100,cl)
stopifnot(max(abs(as.matrix(a)-as.matrix(b)))<=1e-11,
          fails(fit(y,c("\u00a0",2:100),cl)),
          fails(fit(y,1:100,ifelse(cl==1,"\u00a0",cl))))

# Identical marginal quantiles leave protein-specific run profiles distinct.
set.seed(35)
x <- diag(3)[rep(1:3,6),]
ids <- rep(0:29,each=3)
y <- rnorm(30,15,1)[ids+1] + matrix(rnorm(90*18,0,.4),90)
y[1:30,] <- sweep(y[1:30,],2,.45*x[,2],"+")
target <- rowMeans(apply(y,2,sort))
y <- apply(y,2,function(v) target[order(order(v))])
a <- iceman_omnibus(y,x,L,ids)
for (i in list(1:90,90:1)) for (j in list(1:18,18:1)) {
    b <- iceman_omnibus(y[i,j],x[j,],L,ids[i])
    same_fit(b,1e-12)
    stopifnot(identical(attr(a,"diagnostics")$calibration_contrast,
                        attr(b,"diagnostics")$calibration_contrast))
}

# A partially detected arm can have two distinct likelihood maxima.
x <- cbind(1,rep(0:1,32))
y <- matrix(rep(c(15,NA_real_),32),3,64,byrow=TRUE)
y[,2] <- c(18,20.8,22)
for (curve in list(cbind(-59-x[,2],4,.95),c(-60,4,.95))) {
    a <- iceman_csva(y,x,c(0,1),dpc=curve,sigma2=.25,k_max=0)$df
    mu <- 15+a$delta[1]
    miss <- integrate(function(t) dnorm(t)*(1-.95*plogis(-60+4*(mu+.5*t))),
                      -10,10,rel.tol=1e-11)$value
    ll <- -2*(18-mu)^2+31*log(miss)
    stopifnot(all(a$status==0),max(abs(a$delta-c(-.589112,-.267463,7)))<1e-6,
              abs(ll+31.822688)<1e-6)
}

# Signed zeros belong to the same design cell even with an empty arm.
y <- matrix(rep(c(15,NA_real_),32),1)
for (denom in c(Inf,-Inf)) {
    zero <- 1/denom
    stopifnot(1/zero == denom)
    x[1,2] <- zero
    a <- iceman_csva(y,x,c(1,0),dpc=c(-17,1,1),sigma2=.25,k_max=0)$df
    stopifnot(a$status==0,abs(a$delta-15)<1e-10)
}

# Failed proteins cannot contribute to the factor degrees of freedom.
set.seed(50)
x <- cbind(1,rep(0:1,12))
y <- matrix(rnorm(400),100) %*% matrix(rnorm(96),4)+matrix(rnorm(2400,0,.1),100)
y[51:100,x[,2]==1] <- NA_real_
fit <- function(k) iceman_csva(y,x,c(0,1),mode="strict_orthogonal",
                               dpc=c(1,0,1),sigma2=.01,peptides=rep(c(2,k),each=50))
a <- fit(1)
b <- fit(2)
stopifnot(a$diag$k_hat>0,a$diag$screen==50,b$diag$screen==50,
          sum(a$df$status)==50,sum(b$df$status)==50,
          identical(a$diag$factors,b$diag$factors),
          identical(a$df$df,b$df$df),identical(a$df$q_bh,b$df$q_bh))
