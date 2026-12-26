# Rebuild visit summaries from the raw ion matrix. Calibration provides
# per-ion noise, technical variance, retention mask and detection curves.
stopifnot(k_eff>0,all(keep %in% 0:1))
Y <- Y[keep>0,,drop=FALSE]
sig2 <- sig2[keep>0]
if (centre) Y <- ifelse(abs(Y)<2^20,round(Y*2^33)/2^33,Y)-origin
n <- ncol(Y)
k <- nrow(Y)
obs <- is.finite(Y)
ok <- colSums(obs)>0
A <- Y[,ok,drop=FALSE]
w0 <- is.finite(A)/sig2
a <- rowMeans(A,na.rm=TRUE)
a <- a-weighted.mean(a,rowSums(w0))
eta <- numeric(ncol(A))
A[is.na(A)] <- 0
weights_at <- function(a,eta) {
    err <- abs(sweep(A-a,2,eta,"-"))
    w0*pmin(1,1.345*sqrt(sig2)/pmax(err,1e-30))
}
# Eliminate the visit means, with a zero-sum constraint on ion offsets.
schur <- function(w) {
    mass <- colSums(w)
    K <- diag(rowSums(w)+bridged,k)-tcrossprod(sweep(w,2,mass,"/"),w)
    rhs <- rowSums(w*A)-drop(w%*%(colSums(w*A)/mass))
    a <- drop(solve(K+if (bridged) 0 else 1/k,rhs))
    list(a=a,eta=colSums(w*(A-a))/mass)
}
w <- w0
if (k==2 && !bridged) {
    both <- colSums(w>0)==2
    diff <- A[1,both]-A[2,both]
    bounds <- range(diff)
    cap <- 1.345/sqrt(max(sig2))
    for (it in 1:54) {
        mid <- mean(bounds)
        score <- sum(pmax(-cap,pmin(cap,(diff-mid)/sum(sig2))))
        if (score==0) { bounds[] <- mid; break }
        bounds[if (score>0) 1 else 2] <- mid
    }
    a <- c(1,-1)*mean(bounds)/2
    eta <- colSums(w*(A-a))/colSums(w)
    j <- which.min(sig2)
    eta[both] <- A[j,both]-a[j]-c(1,-1)[j]*sig2[j]*
                 pmax(-cap,pmin(cap,(diff-2*a[1])/sum(sig2)))
    w <- weights_at(a,eta)
}
for (it in 1:1200) {
    old <- eta
    if (bridged) {
        z <- schur(w)
        a <- z$a
        eta <- z$eta
    } else {
        eta <- colSums(w*(A-a))/colSums(w)
        a <- rowSums(w*sweep(A,2,eta,"-"))/rowSums(w)
        eta <- eta+mean(a)
        a <- a-mean(a)
    }
    new <- weights_at(a,eta)
    change <- max(abs(w-new)*sig2)
    w <- new
    if (it>=4 && max(abs(old-eta))<1e-9 && change<1e-8) break
}
z <- schur(w)
a <- z$a
y <- rep(NA_real_,n)
y[ok] <- z$eta
count <- colSums(obs)
within <- sum(rowSums(obs)*(1-rowSums(obs)/n))
rho <- if (k>1 && within>1e-9)
    max(0,min(.95,((sum(count^2)-sum(count)^2/n)/within-1)/(k-1)*n/(n+8))) else 0
smooth <- function(x) { x <- min(1,max(0,x)); x*x*(3-2*x) }
taper <- smooth(sum(!ok)/2)*(1-smooth((k_eff-6)/2))
# Three Newton updates for partially detected ion baselines.
if (!bridged && k_eff>=2 && sum(ok)>=2 && taper>0 && any(!obs[,ok])) {
    initial <- a
    w <- weights_at(a,z$eta)
    H <- rowSums(w)
    for (u in seq_len(k)) {
        j <- which(ok & !obs[u,])
        if (!length(j)) next
        score <- sum(w[u,]*(A[u,]-initial[u]-z$eta))
        b <- dpc[j,2]*sqrt(pi/8)
        den <- sqrt(1+b^2*(max(1e-4,sig2[u])+tech[j]))
        for (it in 1:3) {
            t <- (dpc[j,1]*sqrt(pi/8)+b*(a[u]+y[j]))/den
            mills <- dpc[j,3]*dnorm(t)/pmax(1e-300,1-dpc[j,3]+dpc[j,3]*pnorm(-t))
            wt <- pmin(1,pmax(0,(2.4-t)/1.2))/(1+pmax(0,k-count[j]-1)*rho)
            grad <- score-(H[u]+.2)*(a[u]-initial[u])-sum(wt*b/den*mills)
            curv <- H[u]+.2+sum(wt*(b/den)^2*pmax(0,mills*(mills-t)))
            a[u] <- initial[u]+max(-1.25,min(1.25,a[u]-initial[u]+max(-.6,min(.6,grad/curv))))
        }
    }
    a <- a-weighted.mean(a,H)
    y[ok] <- y[ok]+taper*(colSums(w*(A-a))/colSums(w)-y[ok])
    a <- initial+taper*(a-initial)
}
check(a,alpha_ion[keep>0],"ion offsets")
ions <- lapply(seq_len(n),function(i) {
    j <- which(!obs[,i])
    if (!length(j)) return(NULL)
    j <- j[order(a[j])]
    m <- length(j)
    wt <- 1/(1+(m-1)*rho)
    if (m<=8) return(cbind(a[j],sig2[j],wt))
    t(vapply(1:4,function(r) {
        group <- j[(floor(m*(r-1)/4)+1):floor(m*r/4)]
        c(mean(a[group]),mean(sig2[group]),wt*length(group))
    },numeric(3)))
})
tech[!ok] <- 0
