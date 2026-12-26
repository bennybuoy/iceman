library(iceman)
set.seed(571)
id <- rep(1:12, each=4)
x <- cbind(1, rep(c(-1.5,-.5,.5,1.5),12))
y <- matrix(rnorm(48*48),48) + matrix(rnorm(48*12),48)[,id]
y[1:10,] <- y[1:10,] + rep(2*x[,2],each=10)
y[sample(length(y),300)] <- NA
y[48,] <- NA
fit <- function(..., dpc=c(2,1,1)) iceman_glmm(y,x,c(0,1),id,dpc=dpc,...)
a <- fit()
b <- fit(Z=x)
stopifnot(sum(a$df$delta[1:10]>0,na.rm=TRUE)>=8,
          a$df$status[48]==1, a$df$p_bh[48]==1, b$diag$q==2,
          all(b$df$var_cluster_2>0,na.rm=TRUE))
for (top in c("nested","crossed")) {
    batch <- if (top=="nested") (id-1)%/%3 else (1:48)%%3
    m <- fit(topology=top,batch_id=batch)
    stopifnot(m$diag$masked<10,all(m$df$var_batch>0,na.rm=TRUE))
}
m <- fit(dpc=NULL)
stopifnot(identical(m$df,fit(dpc=m$diag$dpc)$df))
bad <- function(x) inherits(try(force(x),silent=TRUE),"try-error")
stopifnot(bad(fit(limit=1)),bad(fit(topology="crossed")),
          bad(fit(topology="nested",batch_id=1:48)),bad(fit(dpc=c(1,1,Inf))),
          bad(fit(Z=cbind(x,x))),bad(fit(dpc=NULL,limit=1)))
y[which(y<=-1)] <- NA
tobit <- fit(dpc=NULL,limit=-1)
stopifnot(tobit$diag$masked<10,is.null(tobit$diag$dpc),
          identical(tobit$df,fit(dpc=NULL,limit=rep(-1,48))$df))
