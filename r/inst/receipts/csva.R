# Censored surrogate variable analysis. Refit on the original design
# (a change of basis from the protected QR) with fixed latent factors.
tolerance <- 1e-10
n <- length(Y_g)
X <- rowmat(X,n)
dpc <- rowmat(dpc,n)
k <- length(alpha)
Z <- matrix(Z,n,k,byrow=TRUE)
D <- cbind(X,Z)
seen <- is.finite(Y_g)
sd_g <- sqrt(sigma2)
stopifnot(!control || !(mode %in% c(3,4)))
# Standard-normal logistic moments, including the native interpolation
# of score and information and the derivative of the interpolated score.
integrate_cell <- function(a,b,ceiling) {
    h <- .25/max(1,abs(b)/2)
    m <- ceiling(9/h)
    z <- (-m:m)*h
    w <- h*dnorm(z)
    det <- ceiling*plogis(a+b*z)
    miss <- w*((1-ceiling)+ceiling*plogis(-a-b*z))
    q <- sum(miss)
    first <- sum(w*z*(if (a>0) -ceiling*plogis(-a-b*z) else det))
    u <- -first/max(q,1e-100)
    c(u,max(1e-15,sum(w*det*z*z)-u*first),1-sum(miss*z*z)/max(q,1e-100)+u*u,q)
}
lookup <- function(a,b,ceiling,direct) {
    interp <- function(scale,slope) {
        ix <- (a+16)*scale
        i <- min(floor(ix),32*scale-1)
        l <- integrate_cell(i/scale-16,slope,ceiling)
        r <- integrate_cell((i+1)/scale-16,slope,ceiling)
        value <- l+(ix-i)*(r-l)
        value[3] <- (l[1]-r[1])*scale*b
        value
    }
    if (!direct && abs(a)<16 && ceiling==table_pi && b==table_b) {
        v <- interp(64,b)
    } else if (!direct && grid && ceiling==table_pi && abs(a)<16 && b>=0 && b<8) {
        j <- floor(32*b)
        v <- (1-32*b+j)*interp(32,j/32)+(32*b-j)*interp(32,(j+1)/32)
    } else v <- integrate_cell(a,b,ceiling)
    if (retention!=1) {
        h <- retention*v[4]/(1-retention+retention*v[4])
        v[2] <- max(1e-15,retention*(v[2]-(1-h)*v[4]*v[1]^2))
        v[3] <- h*(v[3]-(1-h)*v[1]^2)
        v[1] <- v[1]*h
    }
    v[1:3]
}
measured <- D[seen,,drop=FALSE]
saturated <- !k && nrow(unique(X))==ncol(X)
if (saturated && qr(measured)$rank < ncol(D)) {
    keys <- apply(X,1,paste,collapse="\r")
    ukeys <- unique(keys)
    uX <- X[match(ukeys,keys),,drop=FALSE]
    cid <- match(keys,ukeys)
    w_cell <- drop(solve(t(uX),contrast))
    active <- vapply(seq_along(ukeys),function(c) any(seen[cid==c]),logical(1))
    counts <- tabulate(cid,length(ukeys))
    stopifnot(all(abs(w_cell[!active]) <= 1e-12*sqrt(counts[!active])))
    mu_cell <- info_cell <- numeric(length(ukeys))
    for (c in which(active)) {
        idx <- which(cid==c)
        s_idx <- idx[seen[idx]]
        mc <- sum(Y_g[s_idx]/sigma2[s_idx])/sum(1/sigma2[s_idx])
        for (it in seq_len(100)) {
            mom <- vapply(idx,function(i)
                lookup(dpc[i,1]+dpc[i,2]*mc,dpc[i,2]*sd_g[i],dpc[i,3],TRUE),numeric(3))
            uc <- ifelse(seen[idx],(Y_g[idx]-mc)/sigma2[idx],mom[1,]/sd_g[idx])
            wc <- ifelse(seen[idx],1,pmax(0,mom[3,]))/sigma2[idx]
            step <- sum(uc)/sum(wc)
            if (abs(step)<1e-13) break
            mc <- mc + step/max(1,abs(step)/(2*min(sd_g[idx])))
            if (it==100) stop("Cell profile did not converge")
        }
        mom <- vapply(idx,function(i)
            lookup(dpc[i,1]+dpc[i,2]*mc,dpc[i,2]*sd_g[i],dpc[i,3],TRUE),numeric(3))
        mu_cell[c] <- mc
        info_cell[c] <- sum(mom[2,]/sigma2[idx])
    }
    full <- n-ncol(D)
    nu <- sum(seen)-sum(active)
    df <- min(full,nu+d0)
    theta <- sum(w_cell[active]*mu_cell[active])
    se <- sqrt(sum(w_cell[active]^2/info_cell[active]))
    stat <- theta/se
    p <- 2*pt(-abs(stat),df)
} else {
    Cm <- solve(crossprod(measured,measured/sigma2[seen]))
    b <- drop(Cm %*% crossprod(measured,Y_g[seen]/sigma2[seen]))
    for (it in seq_len(100)) {
        mu <- drop(D %*% b)
        moments <- vapply(seq_len(n),function(i)
            lookup(dpc[i,1]+dpc[i,2]*mu[i],dpc[i,2]*sd_g[i],dpc[i,3],!k),numeric(3))
        u <- ifelse(seen,(Y_g-mu)/sigma2,moments[1,]/sd_g)
        info <- moments[2,]/sigma2
        w <- if (k && it==1) info else ifelse(seen,1,pmax(0,moments[3,]))/sigma2
        step <- drop(solve(crossprod(D,D*w),crossprod(D,u)))
        if (max(abs(step))<1e-13) break
        b <- b + step/max(1,max(abs(D %*% step)/sd_g)/2)
        if (it==100) stop("Profile did not converge")
    }
    if (!k && !saturated) {
        info <- vapply(seq_len(n),function(i)
            lookup(dpc[i,1]+dpc[i,2]*mu[i],dpc[i,2]*sd_g[i],dpc[i,3],FALSE)[2],0)/sigma2
    }
    full <- n-ncol(D)
    cost <- if (k) k*full/screen else 0
    nu <- sum(seen)-ncol(D)-cost
    df <- min(full-cost,nu+d0)
    phi <- sum(u^2/info)/max(1,full-cost)
    scale <- if (d0>0) (d0-2+nu*phi)/(d0-2+nu) else 1
    C <- solve(crossprod(D,D*info))*scale
    a <- c(contrast,-omega*alpha)
    j <- ncol(X)+seq_len(k)
    propagate <- function(S) {
        v <- sum(a*(S %*% a))
        if (k) v <- v+omega^2*sum(V_alpha*(tcrossprod(b[j])+S[j,j,drop=FALSE]))
        v
    }
    theta <- sum(a*b)
    var <- propagate(C)
    if (k && any(!seen) && retention < 1) var <- max(var,propagate(Cm*scale))
    se <- sqrt(var)
    stat <- theta/se
    p <- 2*pt(-abs(stat),df)
}
norm2 <- sum(contrast*solve(crossprod(X),contrast))*(n-ncol(X))
overlap <- sum((alpha*omega)^2)/norm2
check("joint_r2",overlap/(1+overlap),exp_joint_r2)
ratio <- if (!k) 0 else if (energy[3]>0 && energy[1]>=1e-30*energy[3])
    1-sqrt(1-min(1,max(0,energy[2]/energy[1]))) else NA_real_
if (is.na(ratio)) {
    stopifnot(is.na(exp_attenuation))
    cat("Attenuation undefined for insufficient cohort signal\n")
} else check("attenuation",ratio,exp_attenuation)
check("delta",theta,exp_delta)
check("se",se,exp_se)
check("df",df,exp_df)
check("t",stat,exp_t)
