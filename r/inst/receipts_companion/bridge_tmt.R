bridge <- as.logical(bridge)
# Two clinical means and a shared, unknown bridge mean. The Woodbury
# inverse conditions on each plex once, including its observed bridge.
clinical <- !bridge
levels <- unique(X[clinical,,drop=FALSE])
diff <- levels[2,]-levels[1,]
stopifnot(nrow(levels)==2,min(max(abs(diff-contrast)),max(abs(diff+contrast)))<=1e-12)
arm <- rep(3,ncol(Y))
j <- which.max(abs(diff))
arm[clinical] <- 1+(X[clinical,j]==levels[2,j])
if (max(abs(diff+contrast))<=1e-12) arm[clinical] <- 3-arm[clinical]
masked <- bridge & colSums(is.finite(Y))==0
blocks <- split(seq_along(plex),factor(plex,levels=seq_len(max(plex))))
add <- function(a) Reduce("+",a,init=0)
moments <- function(y) {
    means <- sizes <- numeric()
    ss <- df <- 0
    for (i in blocks) {
        a <- y[i[clinical[i] & is.finite(y[i])]]
        if (!length(a)) next
        size <- length(a)
        ss <- ss+max(0,add(a*a)-add(a)^2/size)
        df <- df+size-1
        sizes <- c(sizes,size)
        means <- c(means,add(a)/size)
    }
    m <- length(means)
    res <- ss/max(1,df)
    tau <- if (m>1) (add(means^2)-add(means)^2/m)/(m-1)-res*add(1/sizes)/m else 0
    c(res,df,tau,max(0,m-1))
}
M <- apply(Y,1,moments)
tau0 <- max(0,add(M[3,])/max(1,sum(M[4,]>0)))
res0 <- max(1e-8,add(M[1,]*M[2,])/max(1,add(M[2,])))
res <- (M[1,idx]*M[2,idx]+5*res0)/(M[2,idx]+5)
tau <- max(0,(M[4,idx]*M[3,idx]+5*tau0)/(M[4,idx]+5))
pr <- 1/max(res,1e-10)
y <- Y[idx,]
coef <- vapply(1:3,function(j) mean(y[arm==j],na.rm=TRUE),0.)
pool <- is.finite(coef[3])
if (!pool) coef[3] <- mean(coef[1:2])
for (it in 1:7) {
    A <- matrix(0,3,3)
    rhs <- numeric(3)
    dropout <- function(x,curve,mu,v) {
        f <- 1/sqrt(1+pi/8*curve[2]^2*v)
        z <- (curve[1]+curve[2]*mu)*f
        p <- curve[3]*plogis(z)
        q <- max(1e-300,1-curve[3]+curve[3]*plogis(-z))
        g <- -curve[2]*f*p*plogis(-z)/q
        rhs <<- rhs+x*g
        A <<- A+tcrossprod(x)*(g*g*q/max(1e-300,p))
    }
    for (m in seq_along(blocks)) {
        i <- blocks[[m]]
        j <- i[is.finite(y[i])]
        if (!length(j)) {
            mu <- coef[arm[i]]
            power <- 2^(mu-max(mu))
            x <- drop(crossprod(diag(3)[arm[i],,drop=FALSE],power/sum(power)))
            dropout(x,dpc[1,],max(mu)+log2(mean(power)),tau+res/length(i))
            next
        }
        D <- diag(3)[arm[j],,drop=FALSE]
        w <- colSums(D)*pr
        err <- drop(crossprod(D,(y[j]-coef[arm[j]])*pr))
        f <- tau/(1+tau*sum(w))
        rhs <- rhs+err-w*f*sum(err)
        A <- A+diag(w)-f*tcrossprod(w)
        for (j in i[!is.finite(y[i]) & !masked[i]])
            dropout(diag(3)[arm[j],],dpc[m+1,],coef[arm[j]],tau+res)
    }
    if (!pool) {
        A[3,] <- A[,3] <- 0
        A[3,3] <- 1
        rhs[3] <- 0
    }
    V <- solve(A)
    step <- drop(V%*%rhs)
    coef <- coef+step
    if (max(abs(step))<1e-7) break
}
aligned <- y
for (i in blocks) {
    j <- i[is.finite(y[i])]
    shift <- tau/(1+tau*length(j)*pr)*sum((y[j]-coef[arm[j]])*pr)
    aligned[i] <- y[i]-shift
}
check(aligned,claimed_aligned,"aligned channels")
answer <- student(coef[2]-coef[1],sqrt(V[1,1]+V[2,2]-2*V[1,2]),Inf)
