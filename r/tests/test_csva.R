library(iceman)
set.seed(14)
x <- cbind(1, rep(0:1, 20))
y <- outer(rnorm(200), rnorm(40) + x[,2]) + matrix(rnorm(8000, sd=.4), 200)
fit <- function(y, x, ...) iceman_csva(y, x, c(0, 1), dpc=c(3,.2,.99),
                                       sigma2=.16, ...)
a <- fit(y[,1:6], x[1:6,])
b <- fit(y[,1:6], x[1:6,], k_max=0, min_df_perp=0)
stopifnot(a$diag$guard_triggered, identical(a$df,b$df))
ord <- sample(40)
for (mode in c("auto","ruv","strict_orthogonal")) {
    a <- fit(y, x, mode=mode, controls=seq_len(200) <= 100)
    b <- fit(y[,ord], x[ord,], mode=mode, controls=seq_len(200) <= 100, sample_ids=ord)
    stopifnot(identical(a$df,b$df), a$diag$k_hat > 0,
              max(abs(crossprod(x,a$diag$factors))) < 1e-12,
              identical(a$diag$factors[ord,,drop=FALSE],b$diag$factors))
}

bad <- function(x) inherits(try(force(x),silent=TRUE),"try-error")
control <- seq_len(200) == 1
empty <- y
empty[control,] <- NA
stopifnot(bad(fit(y,x,mode="ruv",controls=control)),
          bad(fit(empty,x,mode="ruv",controls=control)))
for (p in 2:4) {
    X <- diag(p)[rep(seq_len(p),each=4),]
    contrast <- c(-1,1,rep(0,p-2))
    Y <- matrix(rep(0:(p-1),each=4),60,nrow(X),byrow=TRUE)
    for (s in c(.0001,.01,.3,1,100)) {
        f <- iceman_csva(Y,X,contrast,dpc=c(0,0,1),k_max=0,sigma2=s)
        stopifnot(max(abs(f$df$delta-1))<1e-12)
    }
}
X <- diag(3)[rep(1:3,length.out=40),]
contrast <- c(-1,1,0)
check <- function(y,X,c) iceman_csva(y,X,c,dpc=c(3,.2,.99),sigma2=.16)
ref <- check(y,X,contrast)
stopifnot(identical(ref$df,check(y[,ord],X[ord,],contrast)$df))
for (A in list(diag(c(1,1e-200,1e6)),diag(3)+.1)) {
    fit2 <- check(y,X%*%A,drop(crossprod(A,contrast)))
    stopifnot(max(abs(as.matrix(fit2$df)-as.matrix(ref$df))) < 1e-10)
}
