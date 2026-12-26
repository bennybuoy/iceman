# Conditional differential abundance fit. Raw hard intensities determine
# active runs. The Huber profiles and accepted ion classes are frozen.
tolerance <- 1e-10
n <- length(v_contrast)
X0 <- matrix(X_null,nrow=n,byrow=TRUE)
Y <- rowmat(pooled,K)
raw <- matrix(Y_g,ncol=n,byrow=TRUE)
stopifnot(identical(is.finite(Y_g),is.finite(Y_normalised)))
seen <- observed>0 & is.finite(eta_obs)
active <- seen | colSums(is.finite(raw))==0
o <- which(seen)
dpc <- rowmat(dpc,n)
s2 <- rowmat(sig2_cell,K)
s2[!is.finite(s2) | s2<=1e-12] <- 1e-4
latent <- rep(tau_fit,n)
if (length(offset_var)) latent <- latent+pmax(0,offset_var)
if (tech_width<0) {
    tech <- diag(v_tech[o],length(o))
} else if (tech_width==0) {
    tech <- rowmat(v_tech,n)[o,o,drop=FALSE]
} else {
    F <- rowmat(v_tech[seq_len(n*tech_width)],tech_width)[,o,drop=FALSE]
    tech <- diag(F[1,],length(o))-tcrossprod(F[2,])+crossprod(F[-(1:2),,drop=FALSE])
    if (blocked) {
        edges <- rowmat(v_tech[-seq_len(n*tech_width)],n)
        for (i in seq_along(o)) for (j in seq(1,63,2)) {
            at <- match(edges[o[i],j],o)
            if (!is.na(at)) tech[i,at] <- tech[i,at]+edges[o[i],j+1]
        }
    }
}
R <- chol(diag(latent[o],length(o))+gam*tech)
P <- chol2inv(R)
constant <- -length(o)*log(2*pi)/2-sum(log(diag(R)))
post <- latent
post[o] <- pmax(1e-12,latent[o]-latent[o]^2*diag(P))
gh <- jacobi(sqrt(1:15))
# Conditional log dropout, first derivative and negative second derivative.
dropout <- function(mu,var,a,b,pi0) {
    den <- sqrt(1+b*b*var)
    slope <- b/den
    z <- a/den+slope*mu
    pm <- pmax(1e-300,pi0+(1-pi0)*pnorm(-z))
    mills <- ifelse(pm>1e-300,(1-pi0)*dnorm(z)/pm,0)
    cbind(ifelse(z<0,log1p(-(1-pi0)*pnorm(z)),log(pm)),
          -slope*mills,slope^2*mills*(mills-z))
}
cell <- function(i,centre) {
    ids <- which(!is.finite(Y[,i]) | !seen[i])
    if (!length(ids)) return(numeric(3))
    z <- centre+sqrt(post[i])*gh$x
    l <- matrix(0,16,3)
    for (j in ids) l <- l+dropout(z+alpha_ion[j],s2[j,i],dpc[i,1],dpc[i,2],dpc[i,3])
    l <- l/(1+(length(ids)-1)*rho_miss)
    logw <- log(gh$w)+l[,1]
    w <- exp(logw-max(logw))
    total <- sum(w)
    w <- w/total
    g <- sum(w*l[,2])
    c(max(logw)+log(total),g,sum(w*(l[,3]-l[,2]^2))+g^2)
}
# Integrate the beta-binomial dropout mixture in log odds. Given the
# dropout rate, each missing run has a Bernoulli indicator. Total covariance
# supplies both the within-rate and between-rate pieces of the Hessian.
gl <- jacobi((1:23)/sqrt(4*(1:23)^2-1))
mix <- function(l) {
    m <- length(l)
    a <- bb[1]
    b <- bb[2]+sum(active)-m
    if (!a) return(list(ll=sum(l),q=rep(1,m),cov=matrix(0,m,m)))
    if (!m) return(list(ll=lbeta(a,b)-lbeta(a,bb[2]),q=numeric(),cov=matrix(0,0,0)))
    density <- function(x) {
        z <- exp(-abs(x))
        sum(log(if (x>0) 1+z*exp(l) else z+exp(l)))+
            (if (x>0) -b*x else a*x)-(a+b+m)*log1p(z)
    }
    lo <- max(-748,min(l)-48)
    peak <- optimize(density,c(lo,48),maximum=TRUE)
    nodes <- weights <- numeric()
    for (edge in c(lo,48)) {
        x <- peak$maximum
        repeat {
            dx <- sign(edge-x)*min(3,abs(edge-x))
            if (!dx) {
                nodes <- c(nodes,x)
                weights <- c(weights,1/(if (edge<0) a else b))
                break
            }
            while (density(x+dx)<density(x)-6 && abs(dx)>1e-12) dx <- dx/2
            nodes <- c(nodes,x+.5*dx*(1+gl$x))
            weights <- c(weights,abs(dx)*gl$w)
            x <- if (abs(dx)>=abs(edge-x)) edge else x+dx
            if (density(x)<peak$objective-55) break
        }
    }
    w <- weights*exp(vapply(nodes,density,0)-peak$objective)
    ll <- peak$objective+log(sum(w))-lbeta(a,bb[2])
    w <- w/sum(w)
    prob <- plogis(outer(nodes,l,function(x,y)y-x))
    q <- drop(crossprod(w,prob))
    V <- crossprod(prob,prob*w)-tcrossprod(q)
    diag(V) <- q*(1-q)
    list(ll=ll,q=q,cov=V)
}
evaluate <- function(b,X,full) {
    d <- length(b)
    mu <- drop(X %*% b)
    residual <- eta_obs[o]-mu[o]
    score <- drop(P %*% residual)
    Xi <- X[o,,drop=FALSE]
    PX <- P %*% Xi
    ll <- constant-sum(score*residual)/2
    G <- matrix(0,n,d)
    G[o,] <- Xi*score
    H <- crossprod(Xi,PX)
    centre <- mu
    centre[o] <- mu[o]+latent[o]*score
    J <- X
    J[o,] <- Xi-latent[o]*PX
    terms <- matrix(0,n,3)
    for (i in which(active & (!seen | colSums(!is.finite(Y))>0)))
        terms[i,] <- cell(i,centre[i])
    miss <- which(!seen & active)
    latent_drop <- mix(terms[miss,1])
    ll <- ll+sum(terms[o,1])+latent_drop$ll
    U <- terms[miss,2]*J[miss,,drop=FALSE]
    H <- H-crossprod(U,latent_drop$cov %*% U)
    terms[miss,2:3] <- terms[miss,2:3,drop=FALSE]*latent_drop$q
    G <- G+terms[,2]*J
    H <- H+crossprod(J,terms[,3]*J)
    if (ascertain) for (j in seq_len(K)) {
        t <- dropout(alpha_ion[j]+mu,s2[j,]+latent,dpc[,1],dpc[,2],dpc[,3])[active,,drop=FALSE]
        m <- mix(t[,1])
        weight <- 1/(1+(K-1)*rho_miss)
        ll <- ll-weight*log(-expm1(min(-1e-12,m$ll)))
        if (m$ll>=-1e-12 || m$ll< -700) next
        odds <- exp(m$ll)/(-expm1(m$ll))
        Xa <- X[active,,drop=FALSE]
        U <- t[,2]*Xa
        h <- crossprod(Xa,(m$q*t[,3])*Xa)-crossprod(U,m$cov %*% U)
        g <- drop(crossprod(U,m$q))
        G[active,] <- G[active,,drop=FALSE]+weight*odds*m$q*U
        H <- H+weight*odds*(h-(1+odds)*tcrossprod(g))
    }
    g <- colSums(G)
    if (full) {
        ll <- ll-b[d]^2/72
        g[d] <- g[d]-b[d]/36
        H[d,d] <- H[d,d]+1/36
    }
    list(b=b,ll=ll,H=H,g=g,G=G,J=J,curv=terms[,3],PX=PX)
}
unit <- ncol(X0)==1 && all(X0==1)
fit <- function(b,X,full) {
    a <- evaluate(b,X,full)
    if (!length(b)) return(a)
    for (i in seq_len(80)) {
        step <- drop(solve(a$H,a$g))
        gain <- sum(step*a$g)
        if (gain>=0 && (gain<(if (unit) 1e-13 else 1e-22) ||
            max(abs(step))<(if (unit) 1e-10 else 1e-12))) return(a)
        if (gain<0) step <- a$g
        step <- step/max(1,max(abs(step))/4)
        for (j in 0:45) {
            trial <- evaluate(a$b+step/2^j,X,full)
            if (trial$ll>=a$ll || (gain<1e-9 && trial$ll>=a$ll-1e-13*(1+abs(a$ll)) &&
                max(abs(trial$g))<max(abs(a$g)))) break
        }
        a <- trial
    }
    stop("Newton iteration did not converge")
}
Xo <- X0[o,,drop=FALSE]
start <- if (unit) mean(eta_obs[o]) else if (!ncol(X0)) numeric() else
    drop(solve(crossprod(Xo,P %*% Xo)+diag(1e-10,ncol(Xo)),crossprod(Xo,P %*% eta_obs[o])))
null <- fit(start,X0,FALSE)
X <- cbind(X0,v_contrast)
alt <- fit(c(null$b,0),X,TRUE)
V <- solve(alt$H)
d <- ncol(X)
variance <- V[d,d]
if (n>28 && df_rep>25) {
    hat <- alt$curv*rowSums((alt$J %*% V)*alt$J)
    hat[o] <- hat[o]+rowSums((X[o,,drop=FALSE] %*% V)*alt$PX)
    influence <- drop(alt$G %*% V[d,])
    sand <- sum(influence^2/pmax(1e-8,1-pmax(0,hat)))
    variance <- variance+(df_rep-25)/(df_rep+25)*max(0,sand-variance)
}
raw_lrt <- max(0,2*(alt$ll-null$ll))
# The native test scales the squared root by the HC2 variance ratio.
lrt <- raw_lrt*(V[d,d]/variance)
cat(sprintf("Raw LRT %.15g   Variance ratio %.15g\n",raw_lrt,V[d,d]/variance))
cat(sprintf("Null log likelihood %.15g   Full log likelihood %.15g\n",null$ll,alt$ll))
df <- df_eff+prior_df+df_add
p <- pf(lrt,1,df,lower.tail=FALSE)
check("delta",alt$b[d],exp_delta)
check("se",sqrt(variance),exp_se)
check("lrt",lrt,exp_lrt,1e-9)
check("df_use",df,exp_df)
# Rebuild directional weighted p-values and the capped Storey budget.
w <- w_dcov_all[eligible]
stopifnot(all(sign_weight[eligible]>0),all(w>0),mean(w)<=1+1e-11)
pv <- p_all[eligible]
directional_p <- pmin(1,p_all/sign_weight)
directional_p[protein_idx] <- min(1,p/sign_weight[protein_idx])
mass <- if (unweighted) 1+sum(pv>.5) else max(w)+sum(w[pv>.5])
budget <- if (length(w)<50) 1 else max(1,min(cap,length(w)/max(2*mass,.6*length(w))))
check("q_dcov",bh(directional_p)/budget,exp_q_dcov)
