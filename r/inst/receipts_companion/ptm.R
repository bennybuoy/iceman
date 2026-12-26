# Joint-PTM v2. Rotate the contrast to the last coefficient, then fit
# host abundance and site-minus-host change together under full and null.
p <- ncol(X)
norm <- sqrt(sum(contrast^2))
v <- contrast/norm
v[1] <- v[1]-1
if (sum(v^2)>1e-28) X <- X-2*(X%*%v)%*%t(v)/sum(v^2)
X <- cbind(X[,-1,drop=FALSE],X[,1]/norm)
covar <- lambda_sh*th
sv <- ts+lambda_sh*covar
miss <- function(curve,mu,var) {
    a <- 1/sqrt(1+pi/8*curve[2]^2*var)
    s <- plogis(pmin(40,pmax(-40,(curve[1]+curve[2]*mu)*a)))
    list(m=1-pmin(1-1e-12,pmax(1e-12,curve[3]*s)),
         d=curve[3]*s*(1-s)*curve[2]*a)
}
rule <- gh(5)
objective <- function(x) {
    d <- length(x)
    f <- .00005*sum(x^2)
    g <- .0001*x
    for (i in seq_along(S)) {
        z <- X[i,]
        h <- sum(z*x[seq_len(p)])
        s <- h+sum(z[seq_len(d-p)]*x[p+seq_len(d-p)])
        a <- H[i]-h
        b <- S[i]-s
        A <- th+vh[i]
        B <- sv+vs[i]
        if (is.finite(a) && is.finite(b)) {
            det <- max(A*B-covar^2,1e-12)
            u <- (-B*a+covar*b)/det
            v <- (covar*a-A*b)/det
            f <- f+.5*(log(det)-a*u-b*v)
        } else if (is.finite(b)) {
            r <- covar/B
            M <- miss(ch,h+r*b,max(0,th-r*covar))
            u <- M$d/M$m
            v <- -b/B-r*u
            f <- f+.5*(log(B)+b*b/B)-log(M$m)
        } else if (is.finite(a)) {
            r <- covar/A
            M <- miss(cs,s+r*a,max(0,sv-r*covar))
            v <- M$d/M$m
            u <- -a/A-r*v
            f <- f+.5*(log(A)+a*a/A)-log(M$m)
        } else {
            l <- if (lambda_sh<1e-6) 0 else sqrt(th)*rule$x
            mh <- miss(ch,h+l,if (lambda_sh<1e-6) th else 0)
            ms <- miss(cs,s+lambda_sh*l,ts)
            wt <- if (lambda_sh<1e-6) 1 else rule$w
            mass <- max(if (lambda_sh<1e-6) 0 else 1e-12,sum(wt*mh$m*ms$m))
            u <- sum(wt*mh$d*ms$m)/mass
            v <- sum(wt*ms$d*mh$m)/mass
            f <- f-log(mass)
        }
        g <- g+c(z*(u+v),z*v)[seq_len(d)]
    }
    list(f=f,g=g)
}
fit <- function(x,steps) {
    M <- diag(length(x))
    a <- objective(x)
    for (it in seq_len(steps)) {
        mg <- max(abs(a$g))
        if (mg<1e-10) break
        direction <- -drop(M%*%a$g)
        if (sum(direction*a$g)>=0) {
            M <- diag(length(x))
            direction <- -a$g
        }
        slope <- sum(direction*a$g)
        for (step in 2^-(0:11)) {
            z <- x+step*direction
            b <- objective(z)
            accept <- is.finite(b$f) && (b$f<=a$f+1e-4*step*slope ||
                       (abs(step*slope)<=1e-11*max(1,abs(a$f)) && max(abs(b$g))<mg))
            if (accept) break
        }
        if (!accept) break
        s <- z-x
        y <- b$g-a$g
        sy <- sum(s*y)
        if (sy>max(1e-24,1e-20*sum(s*s))) {
            u <- drop(M%*%y)
            M <- M+(outer((1+sum(u*y)/sy)*s-u,s)-outer(s,u))/sy
        }
        x <- z
        a <- b
    }
    list(x=x,f=a$f)
}
pinv <- function(M) {
    e <- eigen(M,symmetric=TRUE)
    keep <- e$values>1e-12*max(e$values)
    V <- e$vectors[,keep,drop=FALSE]
    V%*%(t(V)/e$values[keep])
}
ols <- function(y) {
    ok <- is.finite(y)
    sparse <- sum(ok)<p
    if (sparse) {
        y[!ok] <- mean(y[ok])
        ok[] <- TRUE
    }
    D <- X[ok,,drop=FALSE]
    drop(pinv(crossprod(D)+diag(.01*sparse,p))%*%crossprod(D,y[ok]))
}
host <- ols(H)
full <- fit(c(host,ols(S)-host),40)
d <- 2*p
null <- fit(full$x[-d],35)
delta <- full$x[d]
lrt <- max(0,2*(null$f-full$f))
if (lrt>1e-3 && abs(delta)>1e-6) se <- abs(delta)/sqrt(lrt) else {
    M <- apply(diag(1e-5,d),2,function(step)
        (objective(full$x+step)$g-objective(full$x-step)$g)/2e-5)
    se <- sqrt(pinv((M+t(M))/2)[d,d])
    if (lrt<=1e-3) lrt <- (delta/se)^2
}
df <- max(residual_df,sum(is.finite(S))-p,0)+ref
answer <- c(delta=delta,se=se,df=df,stat=delta/se,lrt=lrt,p=pf(lrt,1,df,lower.tail=FALSE))
