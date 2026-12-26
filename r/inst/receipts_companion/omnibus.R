# Rebuild the cardinal natural cubic basis, including linear extrapolation.
if (spline_df) {
    if (!length(knots)) knots <- quantile(time[time>=boundary[1] & time<=boundary[2]],
                                         seq_len(spline_df-1)/spline_df,names=FALSE,type=7)
    nodes <- c(boundary[1],knots,boundary[2])
    B <- rbind(0,diag(spline_df))
    X <- cbind(1,vapply(seq_len(spline_df),function(j)
        splinefun(nodes,B[,j],method="natural")(time),numeric(length(time))))
    C <- diag(ncol(X))[-1,,drop=FALSE]
}
p <- ncol(X)
q <- nrow(C)
Q <- qr.Q(qr(X))
# Map contrast rows to the orthonormal coefficient space.
tested <- solve(crossprod(X,Q),t(C))
null <- Q%*%qr.Q(qr(tested),complete=TRUE)[,-seq_len(q),drop=FALSE]
residual <- function(y) {
    obs <- is.finite(y)
    df <- sum(obs)-p
    fit <- qr(Q[obs,,drop=FALSE])
    if (df<=0 || fit$rank<p) return(c(NA,NA))
    ss <- sum(qr.resid(fit,y[obs])^2)
    if (ss<=sum(y[obs]^2)*(64*.Machine$double.eps*length(y))^2) return(c(NA,NA))
    c(ss/df,df)
}
raw <- apply(Y,1,residual)
y <- Y[idx,]
df <- raw[2,idx]+d0
v <- raw[1,idx]
if (d0>0) {
    # The fitted prior supplies the pooled selection-corrected scale and df.
    a <- raw[2,]/2
    s0 <- exp(mean(log(raw[1,])+log(a)-digamma(a),na.rm=TRUE)+digamma(d0/2)-log(d0/2))
    v <- (d0*pooled+raw[2,idx]*v*(pooled/s0))/df
}
rule <- gh(15)
profile <- function(D) {
    ok <- is.finite(y)
    Xo <- D[ok,,drop=FALSE]
    b <- if (ncol(D)) qr.solve(Xo,y[ok]) else numeric()
    last <- -Inf
    for (it in 1:60) {
        mu <- drop(D%*%b)
        score <- (y-mu)/v
        info <- rep(1/v,length(y))
        ll <- -sum((y[ok]-mu[ok])^2)/(2*v)
        for (i in which(!ok)) {
            s <- plogis(-dpc[i,1]-dpc[i,2]*(mu[i]+sqrt(v)*rule$x))
            prob <- sum(rule$w*(dpc[i,3]+(1-dpc[i,3])*s))
            wt <- rule$w*(1-dpc[i,3])*s*(1-s)/prob
            ll <- ll+log(prob)
            score[i] <- -dpc[i,2]*sum(wt)
            info[i] <- score[i]^2-dpc[i,2]^2*sum(wt*(1-2*s))
        }
        if (!ncol(D)) return(ll)
        if (ll<last-1e-13*(1+abs(last))) {
            f <- f/2
            b <- old+f*step
            next
        }
        g <- drop(crossprod(D,score))
        step <- drop(solve(crossprod(D,info*D),g))
        if (sum(step*g)<1e-16) return(ll)
        last <- ll
        old <- b
        f <- 1
        b <- b+step
    }
    stop("Profile did not converge")
}
F_stat <- if (anyNA(y)) max(0,2*(profile(Q)-profile(null)))/q else
    sum(crossprod(qr.Q(qr(tested)),crossprod(Q,y))^2)/(q*v)
answer <- c(F_stat=F_stat,df1=q,df2=df,p=pf(F_stat,q,df,lower.tail=FALSE))
