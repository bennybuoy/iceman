# Working expected-Fisher Firth accelerated failure time fit.
# Family 1 is log-normal, family 2 is Weibull. Research use only.
tolerance <- 1e-9
n <- length(Y_g)
stopifnot(identical(as.logical(eligible_mask),eligible),all(sort(patient_order)==seq_len(n)))
X <- rowmat(X,n)[patient_order,,drop=FALSE]
Q <- rowmat(basis,n)
stopifnot(max(abs(qr.resid(qr(X),Q)))<1e-8)
P <- ncol(X)
J <- seq_len(P)
y <- Y_g[patient_order]
e <- event[patient_order]
lt <- log(time[patient_order])
if (length(curves)) curves <- rowmat(curves,n)[patient_order,,drop=FALSE]
seen <- is.finite(y)
mis <- which(!seen)
joint <- length(mis)>0
weib <- family==2
log_sigma0 <- null[P+1]
d_obs <- sum(e[seen])
anchor <- a0*10/d_obs
gh <- jacobi(sqrt(1:14))
gl <- jacobi((1:60)/sqrt(4*(1:60)^2-1))
# The pilot is GH15. The refined integral uses composite GL61 with
# normal density weights and additional panels for sharp transitions.
mesh <- function(slope,z,a,b,fine) {
    if (!fine) return(gh)
    cuts <- c(-12,-4,4,12)
    if (b>2.5) cuts <- c(cuts,(10*(-4:4)-a)/b)
    if (weib && abs(slope)>.45) cuts <- c(cuts,(z-c(seq(-40,0,8),3,7))/slope)
    else if (abs(slope)>1.5) cuts <- c(cuts,(z-seq(-12,12,4))/slope)
    cuts <- sort(unique(cuts[abs(cuts)<=12]))
    width <- diff(cuts)/2
    x <- as.vector(outer(gl$x,width)+rep(cuts[-length(cuts)]+width,each=61))
    list(x=x,w=as.vector(outer(2*gl$w,width))*dnorm(x))
}
# Time score and negative Hessian in location and log scale.
time_block <- function(z,r,logs,event,normal=FALSE) {
    if (weib && !normal) {
        k <- exp(z)
        u <- k-event
        ll <- event*(z-logs)-k
    } else {
        tail <- pnorm(z,lower.tail=FALSE,log.p=TRUE)
        u <- ifelse(event,z,exp(dnorm(z,log=TRUE)-tail))
        k <- ifelse(event,1,u*(u-z))
        ll <- ifelse(event,dnorm(z,log=TRUE)-logs,tail)
    }
    list(ll=ll,u=r*u,v=z*u-event,A=k*r*r,B=r*(u+z*k),C=z*(u+z*k),k=k)
}
eff <- time_block((lt-drop(Q %*% null[J]))*exp(-log_sigma0),exp(-log_sigma0),log_sigma0,e)
d_eff <- max(d_obs,min(sum(seen),sum(eff$C[seen])/2))
df <- d_eff-P
check("d_eff",d_eff,exp_d_eff,tolerance)
# Non-detection integral in the normal mean and log SD.
drop_block <- function(c,mu,tau,fine) {
    a <- c[1]+c[2]*mu
    b <- c[2]*tau
    grid <- mesh(0,0,a,b,fine)
    h <- tau*grid$x
    q <- plogis(-a-b*grid$x)
    s <- sum(grid$w*(1-c[3]+c[3]*q))
    d <- -grid$w*c[3]*c[2]*q*(1-q)/s
    dd <- d*c[2]*(2*q-1)
    g <- c(sum(d),sum(h*d))
    H <- tcrossprod(g)-matrix(c(sum(dd),sum(h*dd),sum(h*dd),sum(h*h*dd)+g[2]),2)
    list(ll=log(s),g=g,H=H)
}
sym <- function(x,y) tcrossprod(x,y)+tcrossprod(y,x)
# Exact normal convolution followed by logistic dropout under the shifted
# posterior. Derivatives use (mu, log tau, time location, log sigma, beta).
convolution <- function(c,mu,tau,t,r,logs,event,beta,fine) {
    k <- beta*tau*r
    z <- (t-beta*mu)*r
    R <- 1/(1+k*k)
    a <- k*R
    ap <- (1-k*k)*R^2
    app <- -2*k*(3-k*k)*R^3
    M <- tau*a*z
    l <- time_block(z*sqrt(R),r*sqrt(R),logs+.5*log1p(k*k),event)
    m <- drop_block(c,mu+M,tau*sqrt(R),fine)
    I <- diag(5)
    dl <- c(beta,0,1,0,mu)
    dl2 <- sym(I[1,],I[5,])
    axis <- I[2,]-I[4,]
    dk <- k*axis+tau*r*I[5,]
    dk2 <- k*tcrossprod(axis)+tau*r*sym(axis,I[5,])
    dz <- -r*dl-z*I[4,]
    dz2 <- -r*dl2+r*sym(I[4,],dl)+z*tcrossprod(I[4,])
    ds <- I[4,]+a*dk
    du <- I[2,]-a*dk
    ds2 <- ap*tcrossprod(dk)+a*dk2
    dM <- tau*(ap*z*dk+a*dz)
    dm <- I[1,]+M*I[2,]+dM
    dm2 <- tau*((app*tcrossprod(dk)+ap*dk2)*z+ap*sym(dk,dz)+a*dz2)+
        sym(I[2,],dM)+M*tcrossprod(I[2,])
    T <- rbind(dm,du)
    H <- l$A*tcrossprod(dl)+l$B*sym(dl,ds)+l$C*tcrossprod(ds)+
         t(T)%*%m$H%*%T-l$u*dl2-(l$v-m$g[2])*ds2-m$g[1]*dm2
    list(ll=l$ll+m$ll,g=l$u*dl+l$v*ds+m$g[1]*dm+m$g[2]*du,H=H)
}
missing_block <- function(i,mu,tau,t,r,logs,beta,fine) {
    c <- curves[i,]
    if (!weib && (e[i] || c[2]==0))
        return(convolution(c,mu,tau,t,r,logs,e[i],beta,fine))
    k <- beta*tau*r
    z <- (t-beta*mu)*r
    grid <- mesh(k,z,c[1]+c[2]*mu,c[2]*tau,fine)
    h <- tau*grid$x
    Y <- mu+h
    q <- plogis(-c[1]-c[2]*Y)
    miss <- 1-c[3]+c[3]*q
    d <- -c[2]*c[3]*(1-q)*q/pmax(miss,1e-300)
    K <- d*(d-c[2]*(2*q-1))
    l <- time_block(z-k*grid$x,r,logs,rep(e[i],length(h)))
    W <- grid$w*miss*exp(l$ll)
    total <- sum(W)
    w <- W/total
    f <- d+beta*l$u
    G <- cbind(f,h*f,l$u,l$v,Y*l$u)
    F <- K+beta^2*l$A
    A <- beta*l$A
    B <- beta*l$B
    H <- rbind(cbind(F,h*F,A,B,Y*A-l$u),
               cbind(h*F,h*(h*F-f),h*A,h*B,h*(Y*A-l$u)),
               cbind(A,h*A,l$A,l$B,Y*l$A),
               cbind(B,h*B,l$B,l$C,Y*l$B),
               cbind(Y*A-l$u,h*(Y*A-l$u),Y*l$A,Y*l$B,Y^2*l$A))
    g <- drop(crossprod(w,G))
    H <- matrix(colSums(matrix(H,nrow=length(w))*w),5)-crossprod(G,G*w)+tcrossprod(g)
    list(ll=log(total),g=g,H=H)
}
# Build the observed likelihood Hessian jointly, including the exposure
# nuisance parameters for incomplete rows and the scale anchor.
offset <- if (joint) P+1 else 0
D <- offset+P+2
idx <- seq_len(D-1)
objective <- function(b,fine,exposure=FALSE) {
    d <- length(b)
    g <- numeric(d)
    H <- matrix(0,d,d)
    ll <- 0
    add <- function(j,X,l) {
        g[j] <<- drop(crossprod(X,l$u))
        g[max(j)+1] <<- sum(l$v)
        H[j,j] <<- crossprod(X,X*l$A)
        H[j,max(j)+1] <<- H[max(j)+1,j] <<- drop(crossprod(X,l$B))
        H[max(j)+1,max(j)+1] <<- sum(l$C)
    }
    if (joint) {
        mu <- drop(Q %*% b[J])
        tau <- exp(b[P+1])
        l <- time_block((y[seen]-mu[seen])/tau,1/tau,b[P+1],rep(1,sum(seen)),TRUE)
        ll <- sum(l$ll)
        add(J,Q[seen,,drop=FALSE],l)
    }
    if (!exposure) {
        logs <- b[D-1]
        r <- exp(-logs)
        t <- lt-drop(Q %*% b[offset+J])
        beta <- b[D]
        if (joint && !fine && abs(beta*tau*r)>=1.5) return(NULL)
        l <- time_block((t[seen]-beta*y[seen])*r,r,logs,e[seen])
        add(offset+J,Q[seen,,drop=FALSE],l)
        ll <- ll+sum(l$ll)-.5*anchor*(logs-log_sigma0)^2
        g[D] <- sum(y[seen]*l$u)
        g[D-1] <- g[D-1]-anchor*(logs-log_sigma0)
        H[D-1,D-1] <- H[D-1,D-1]+anchor
        H[D,offset+J] <- drop(crossprod(Q[seen,,drop=FALSE],y[seen]*l$A))
        H[D,D-1] <- sum(y[seen]*l$B)
        H[D,D] <- sum(y[seen]^2*l$A)
        H[,D] <- H[D,]
    }
    for (i in mis) {
        v <- if (exposure) drop_block(curves[i,],mu[i],tau,fine) else
            missing_block(i,mu[i],tau,t[i],r,logs,beta,fine)
        x <- c(Q[i,],1)
        map <- c(rep(1,P),2)
        if (!exposure) {
            x <- c(x,x,1)
            map <- c(map,rep(3,P),4,5)
        }
        ll <- ll+v$ll
        g <- g+x*v$g[map]
        H <- H+tcrossprod(x)*v$H[map,map]
    }
    list(ll=ll,g=g,H=H)
}
# Six moment entries per patient. Events use expected information and
# survivors use a rank-one block. Average under the latent posterior.
block <- function(Y,z,r,event,w) {
    cc <- if (weib) .42278433509846714 else 0
    k <- if (weib) exp(z) else time_block(z,1,0,event)$k
    w <- w*ifelse(event,1,k)
    A <- w*r*r
    B <- w*r*ifelse(event,cc,z)
    C <- w*ifelse(event,if (weib) pi^2/6+cc^2 else 2,z*z)
    cbind(A,B,C,Y*A,Y*B,Y*Y*A)
}
fisher <- function(b,fine) {
    r <- exp(-b[D-1])
    beta <- b[D]
    t <- lt-drop(Q %*% b[offset+J])
    shift <- numeric(P)
    for (pass in 1:3) {
        s <- drop(Q %*% shift)
        V <- block(y-s,(t-beta*y)*r,r,e,1)
        for (i in mis) {
            c <- curves[i,]
            c[1] <- c[1]+c[2]*s[i]
            mu <- sum(Q[i,]*b[J])-s[i]
            tau <- exp(b[P+1])
            slope <- beta*tau*r
            centre <- (t[i]-beta*s[i]-beta*mu)*r
            if (!weib && e[i]) {
                q <- 1+slope*slope
                mu <- mu+tau*slope*centre/q
                tau <- tau/sqrt(q)
                slope <- 0
            }
            grid <- mesh(slope,centre,c[1]+c[2]*mu,c[2]*tau,fine)
            Y <- mu+tau*grid$x
            z <- centre-slope*grid$x
            w <- grid$w*(1-c[3]+c[3]*plogis(-c[1]-c[2]*Y))
            if (weib) w <- w*exp(e[i]*z-exp(z))
            else if (!e[i]) w <- w*pnorm(-z)
            V[i,] <- colSums(block(Y,z,r,rep(e[i],length(z)),w))/sum(w)
        }
        M <- matrix(0,P+1,P+1)
        M[J,J] <- crossprod(Q,Q*V[,1])
        M[P+1,J] <- M[J,P+1] <- drop(crossprod(Q,V[,2]))
        M[P+1,P+1] <- anchor+sum(V[,3])
        h <- c(crossprod(Q,V[,4]),sum(V[,5]))
        u <- solve(M,h)
        total <- sum(V[,6])
        I <- total-sum(h*u)
        if (I>0.5*total || pass==3) return(I)
        shift <- shift+u[J]
    }
}
profile <- function(b,fine,curvature) {
    l <- objective(b,fine)
    if (is.null(l) || !is.finite(l$ll)) return(NULL)
    A <- l$H[idx,idx,drop=FALSE]
    if (inherits(try(chol(A),silent=TRUE),"try-error")) return(NULL)
    tangent <- c(solve(A,-l$H[idx,D]),1)
    step <- c(solve(A,l$g[idx]),0)
    I <- fisher(b,fine)
    if (!is.finite(I) || I<=0) return(NULL)
    Y <- y
    if (joint) Y[mis] <- Q[mis,,drop=FALSE] %*% b[J]
    rate <- max(sqrt(I),abs(tangent[D-1]),.1*exp(-b[D-1])*abs(Y+Q %*% tangent[offset+J]))
    h <- .001/rate
    v <- b+h*tangent
    u <- b-h*tangent
    if (curvature) {
        change <- .5*(objective(v,fine)$g+objective(u,fine)$g)-l$g
        adj <- solve(A,change[idx])
        v[idx] <- v[idx]+adj
        u[idx] <- u[idx]+adj
    }
    up <- log(fisher(v,fine)/I)
    down <- log(fisher(u,fine)/I)
    list(I=I,U=sum(tangent*l$g)+.25*(up-down)/h,
         J=sum(l$H[D,]*tangent)-.5*(up+down)/h^2,
         value=l$ll+.5*log(I),tangent=tangent,step=step)
}
direct <- function(b,fine,warm) {
    a <- profile(b,fine,FALSE)
    base <- a$value
    if (!is.null(warm)) {
        alt <- profile(warm,fine,FALSE)
        if (!is.null(alt) && alt$value>base) {
            a <- alt
            b <- warm
        }
    }
    for (it in 0:59) {
        db <- a$U/(if (a$J>.05*a$I) a$J else a$I)
        size <- max(abs(a$U)/sqrt(a$I),abs(a$step))
        if (size<2e-7) {
            final <- profile(b,fine,TRUE)
            return(list(b=b,J=final$J,base=base,value=final$value))
        }
        f <- min(1,2/max(size,abs(db)*sqrt(a$I)))
        repeat {
            if (f<=1e-5) return(list(b=b))
            trial <- b+f*(a$step+a$tangent*db)
            alt <- profile(trial,fine,it>=16)
            if (!is.null(alt) && (alt$value>=a$value-1e-10 || abs(alt$U)/sqrt(alt$I)<size || size<=.02)) break
            f <- f/2
        }
        b <- trial
        a <- alt
    }
    list(b=b)
}
exposure_fit <- function(b,fine) {
    for (it in 1:60) {
        l <- objective(b,fine,TRUE)
        ridge <- 0
        repeat {
            H <- l$H+diag(ridge*pmax(1,abs(diag(l$H))))
            if (!inherits(try(chol(H),silent=TRUE),"try-error")) break
            ridge <- if (ridge) ridge*10 else 1e-6
            if (ridge>1e8) stop("Exposure rank")
        }
        step <- solve(H,l$g)
        gain <- sum(step*l$g)
        if (!ridge && gain<1e-15) return(b)
        f <- 1
        while (objective(b+f*step,fine,TRUE)$ll<l$ll+1e-4*f*gain-3e-15*n) {
            f <- f/2
            if (f<1e-10) stop("Exposure search")
        }
        b <- b+f*step
    }
    stop("Exposure fit")
}
initial <- warm <- NULL
if (joint) {
    x <- Q[seen,,drop=FALSE]
    b <- solve(crossprod(x),crossprod(x,y[seen]))
    initial <- c(b,.5*log(mean((y[seen]-x %*% b)^2)))
}
for (fine in if (refined) c(FALSE,TRUE) else FALSE) {
    if (joint) initial <- exposure_fit(initial,fine)
    fit <- direct(c(initial,null,0),fine,warm)
    if (joint && !is.null(fit$J) &&
        objective(fit$b[seq_len(offset)],fine,TRUE)$ll>objective(initial,fine,TRUE)$ll+1e-9) {
        initial <- exposure_fit(fit$b[seq_len(offset)],fine)
        fit <- direct(c(initial,null,0),fine,fit$b)
    }
    if (!is.null(fit$J)) warm <- fit$b
}
stopifnot(isTRUE(fit$J>0))
beta <- fit$b[D]
lrt <- max(0,2*(fit$value-fit$base))
root <- sign(beta)*sqrt(lrt)
p <- pf(root^2,1,df,lower.tail=FALSE)
cat(sprintf("Penalised null %.15g   Full %.15g\n",fit$base,fit$value))
check("beta",beta,exp_beta,tolerance)
check("se",1/sqrt(fit$J),exp_se,tolerance)
check("lrt",lrt,exp_lrt,tolerance)
check("signed root",root,exp_root,tolerance)
check("df",df,exp_df,tolerance)
