# Single grouping factor and one random coefficient. Refit the pilot from
# the observed mean and variance, then apply the cohort EB prior.
n <- nrow(X)
p <- ncol(X)
d <- p+2
fixed <- seq_len(p)
variance <- p+1:2
Q <- qr.Q(qr(X))
direction <- drop(solve(crossprod(X,Q),contrast))
if (engine=="glmm_precursor" && p>1) {
    # The native precursor QR snaps oriented columns to a binary grid.
    # A unit rotation is immaterial to the isotropic fixed-effect ridge.
    axis <- direction/sqrt(sum(direction^2))
    rot <- qr.Q(qr(matrix(axis)),complete=TRUE)
    Q <- Q%*%cbind(rot[,-1,drop=FALSE],axis)
    direction <- c(rep(0,p-1),sqrt(sum(direction^2)))
    for (j in seq_len(p-1)) {
        cols <- j:(p-1)
        A <- Q[,cols,drop=FALSE]
        ss <- rowSums(A^2)
        pivot <- which(ss>=max(ss)/(1+1e-13))[1]
        v <- A[pivot,]
        sign <- if (v[1]<0) -1 else 1
        v[1] <- v[1]+sign*sqrt(ss[pivot])
        Q[,cols] <- A-2*tcrossprod(A%*%v,v)/sum(v*v)
        Q[,j] <- -sign*Q[,j]
    }
    Q <- round(Q*2^43)/2^43
}
ridge <- if (qr(Q[is.finite(y),,drop=FALSE])$rank==p) 1e-5 else .01
block <- split(seq_len(n),cluster)
rule <- lapply(c(3,9,15,32),gh)
# The missing-ion terms have two derivatives in the log residual variance.
terms <- function(i,e) {
    if (hard) {
        if (is.finite(y[i])) return(NULL)
        a <- limit[i]/sqrt(e)
        b <- -1/sqrt(e)
        return(cbind(a,b,1,-a/2,-b/2,a/4,b/4))
    }
    ion <- ions[[i]]
    if (!length(ion)) return(NULL)
    B <- dpc[i,2]
    obs <- is.finite(y[i])
    f <- if (obs) tech[i]/(e+tech[i]) else 1
    v <- e*f
    level <- if (obs) y[i] else 0
    ft <- f*(f-1)
    D <- 1+pi/8*B^2*(ion[,2]+v)
    dt <- -.5*pi/8*B^2*v*f/D
    dtt <- 3*dt^2+dt*(2*f-1)
    a <- (dpc[i,1]+B*ion[,1]+B*(1-f)*level)/sqrt(D)
    b <- B*f/sqrt(D)
    z <- B*ft/sqrt(D)
    zz <- z*(2*f-1+2*dt)
    cbind(a,b,ion[,3],dt*a-z*level,dt*b+z,dtt*a-zz*level,dtt*b+zz)
}
missing <- function(z,ceiling) {
    if (hard) {
        l <- pnorm(z,log.p=TRUE)
        u <- exp(dnorm(z,log=TRUE)-l)
        return(list(ll=l,u=u,k=u*(u+z)))
    }
    s <- plogis(z)
    t <- plogis(-z)
    if (ceiling==1) return(list(ll=plogis(-z,log.p=TRUE),u=-s,k=s*t))
    m <- 1-ceiling+ceiling*t
    u <- -ceiling*s*t/m
    list(ll=log(pmax(1e-300,m)),u=u,k=-u*(t^2-(1-ceiling)*s^2)/m)
}
evaluate <- function(b,grid,pilot=FALSE) {
    if (pilot) {
        prior <- numeric(2)
        precision <- diag(if (hard) .1 else .05,2)
    }
    e <- exp(b[p+1])
    L <- Z*exp(b[d]/2)
    base <- drop(Q%*%b[fixed])
    prec <- 1/(e+tech)
    diff <- b[variance]-prior
    penalty <- drop(precision%*%diff)
    G <- c(-ridge*b[fixed],-penalty)
    H <- diag(c(rep(ridge,p),0,0))
    H[variance,variance] <- precision
    ll <- -.5*(sum(diff*penalty)+ridge*sum(b[fixed]^2))
    for (i in block) {
        Xb <- Q[i,,drop=FALSE]
        l <- L[i]
        o <- is.finite(y[i])
        w <- prec[i]*o
        r <- ifelse(o,y[i]-base[i],0)
        A <- 1+sum(w*l*l)
        centre <- h <- sum(w*r*l)/A
        ll <- ll+.5*(sum(log(w[o])-log(2*pi))-sum(w*r*r)+A*h*h-log(A))
        J <- A
        tms <- lapply(i,terms,e=e)
        active <- which(lengths(tms)>0)
        if (length(active)) for (it in 1:12) {
            grad <- A*(centre-h)
            J <- A
            for (j in active) {
                T <- tms[[j]]
                m <- missing(T[,1]+T[,2]*(base[i[j]]+l[j]*h),dpc[i[j],3])
                grad <- grad+l[j]*sum(T[,3]*T[,2]*m$u)
                J <- J+l[j]^2*sum(T[,3]*T[,2]^2*pmax(0,m$k))
            }
            step <- grad/J
            if (abs(step)<1e-8 || it==12) break
            h <- h+max(-3,min(3,step))
        }
        # Three nodes integrate the uncensored quadratic score moments exactly.
        laplace <- length(active)>0 && grid==0
        gh0 <- if (laplace) list(x=0,w=1) else rule[[if (length(active)) grid else 1]]
        u <- h+gh0$x/sqrt(J)
        lw <- log(gh0$w)+.5*(log(A/J)+gh0$x^2-A*(u-centre)^2)
        mu <- base[i]+outer(l,u)
        residual <- r-outer(l,u)
        s <- w*residual
        k <- matrix(w,length(i),length(u))
        ratio <- e*prec[i]
        v <- s*residual
        em <- ratio*s
        ge <- .5*ratio*(v-o)
        ee <- .5*ratio*(ratio*v-(1-ratio)*(v-o))
        for (j in active) for (a in seq_len(nrow(tms[[j]]))) {
            T <- tms[[j]][a,]
            m <- missing(T[1]+T[2]*mu[j,],dpc[i[j],3])
            lw <- lw+T[3]*m$ll
            score <- T[3]*m$u
            info <- T[3]*m$k
            dt <- T[4]+T[5]*mu[j,]
            s[j,] <- s[j,]+score*T[2]
            k[j,] <- k[j,]+info*T[2]^2
            em[j,] <- em[j,]+info*dt*T[2]-score*T[5]
            ge[j,] <- ge[j,]+score*dt
            ee[j,] <- ee[j,]+info*dt^2-score*(T[6]+T[7]*mu[j,])
        }
        prob <- exp(lw-max(lw))
        ll <- ll+max(lw)+log(sum(prob))
        prob <- prob/sum(prob)
        F <- outer(l/2,u)
        score <- rbind(crossprod(Xb,s),colSums(ge),colSums(s*F))
        g <- drop(score%*%prob)
        G <- G+g
        # Marginal information is mean complete information minus score covariance.
        M <- tcrossprod(g)-tcrossprod(sweep(score,2,prob,"*"),score)
        M[fixed,fixed] <- M[fixed,fixed]+crossprod(Xb,Xb*drop(k%*%prob))
        M[fixed,variance] <- M[fixed,variance]+crossprod(Xb,cbind(em%*%prob,(k*F)%*%prob))
        M[variance,fixed] <- t(M[fixed,variance,drop=FALSE])
        M[p+1,p+1] <- M[p+1,p+1]+sum(colSums(ee)*prob)
        M[d,p+1] <- M[p+1,d] <- M[d,p+1]+sum(colSums(em*F)*prob)
        M[d,d] <- M[d,d]+sum(colSums(k*F^2)*prob)-g[d]/2
        if (laplace) {
            # Under the local Gaussian approximation each score is a
            # quadratic in a standard normal. Integrate its first two moments.
            rc <- -l/sqrt(J)
            F0 <- l/2
            extra <- .5*ratio*w*rc^2
            cross <- F0*drop(k)*rc/sqrt(J)
            U <- c(drop(crossprod(Xb,k*rc)),sum(em*rc),
                   sum(F0*(k*rc*h+s/sqrt(J))))
            quad <- c(rep(0,p),sum(extra),sum(cross))
            G <- G+quad
            M <- M-tcrossprod(U)-2*tcrossprod(quad)
            M[p+1,p+1] <- M[p+1,p+1]+sum((2*ratio-1)*extra)
            M[d,p+1] <- M[p+1,d] <- M[d,p+1]+sum(o*ratio*cross)
            M[d,d] <- M[d,d]+sum(k*F0^2)/J-.5*sum(cross)
        }
        H <- H+M
    }
    list(ll=ll,g=G,H=H)
}
mean_y <- mean(y,na.rm=TRUE)
var_y <- max(.001,mean((y-mean_y)^2,na.rm=TRUE))
b <- c(colSums(Q)*mean_y,rep(log(.5*var_y),2))
for (pilot in c(TRUE,FALSE)) {
    grid <- if (pilot) { if (pilot_retry) 4 else 0 } else if (retry) 4 else 2
    fit <- evaluate(b,grid,pilot)
    converged <- FALSE
    for (it in 0:39) {
        damp <- 0
        repeat {
            U <- tryCatch(chol(fit$H+diag(damp*c(rep(1/n,p),1,1))),error=function(e) NULL)
            if (!is.null(U)) break
            damp <- if (damp==0) .01 else damp*5
            stopifnot(damp<=1e7)
        }
        V <- chol2inv(U)
        step <- drop(V%*%fit$g)
        mx <- max(sqrt(sum(step[fixed]^2)/n),abs(step[variance]))
        if (grid==0 && (it>=4 || (!damp && mx<.002))) {
            converged <- TRUE
            break
        }
        if (grid==2 && (mx<.005 || it>=5)) {
            grid <- 3
            fit <- evaluate(b,grid,pilot)
            next
        }
        if (!damp && mx<1e-6) {
            converged <- TRUE
            break
        }
        f <- 1/max(1,mx)
        repeat {
            trial <- evaluate(b+step*f,grid,pilot)
            if (grid==0 || trial$ll>=fit$ll-1e-7 || (hard && mx*f<.15)) break
            stopifnot(f>=1e-6)
            f <- f/2
        }
        b <- b+step*f
        fit <- trial
    }
    stopifnot(converged)
}
# Fourth-order stencil and the v3 variance correction.
phi <- solve(fit$H[fixed,fixed,drop=FALSE])
x <- drop(phi%*%direction)
D <- matrix(0,p,2)
grad <- numeric(2)
for (j in 1:2) for (side in 1:4) {
    trial <- b
    trial[p+j] <- trial[p+j]+.01*c(-2,-1,1,2)[side]
    M <- evaluate(trial,grid)$H
    weight <- c(1,-8,8,-1)[side]/.12
    if (hard) {
        grad[j] <- grad[j]+weight*drop(direction%*%solve(M)[fixed,fixed,drop=FALSE]%*%direction)
    } else D[,j] <- D[,j]-weight*drop(M[fixed,fixed,drop=FALSE]%*%x)
}
v <- drop(direction%*%V[fixed,fixed,drop=FALSE]%*%direction)
if (!hard) {
    grad <- drop(crossprod(D,x))
    v <- v+sum(V[variance,variance]*crossprod(D,phi%*%D))
}
den <- drop(grad%*%V[variance,variance]%*%grad)
df <- max(1,min(if (hard) Inf else sum(is.finite(y))-p+15,2*v^2/max(den,1e-30)))
answer <- c(student(sum(b[fixed]*direction),sqrt(v),df),sigma2_e=exp(b[p+1]),sigma2_u=exp(b[d]))
