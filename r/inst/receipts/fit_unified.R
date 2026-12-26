# Crossed random effects. The residual variance is one. Work in a QR
# basis for fixed effects. Solve the joint equations before marginalising.
tolerance <- 1e-9
n <- length(Y_g)
X <- rowmat(X,n)
Z_re <- rowmat(Z_re,n)
L <- matrix(contrast,ncol=ncol(X),byrow=TRUE)
r <- nrow(L)
k <- length(alpha)/r
q <- ncol(Z_re)
design <- cbind(X,sqrt(n)*matrix(Z_lat,n,k))
fixed <- ncol(design)
qrD <- qr(design)
map <- solve(qr.R(qrD))
A <- outer(plate,sort(unique(plate)),"==")*1
U <- outer(patient,sort(unique(patient)),"==")*1
B <- U[,rep(seq_len(ncol(U)),each=q),drop=FALSE]*Z_re[,rep(seq_len(q),ncol(U)),drop=FALSE]
D <- cbind(qr.Q(qrD),A,B)
plate_cols <- fixed+seq_len(ncol(A))
pat_cols <- fixed+ncol(A)+seq_len(ncol(B))
pat <- split(pat_cols,rep(seq_len(ncol(U)),each=q))
Sigma <- rowmat(pilot[seq_len(q*q)],q)
tau <- pilot[q*q+1]
b <- numeric(ncol(D))
v <- numeric(n)
seen <- is.finite(Y_g)
for (it in 1:68) {
    penalty <- matrix(0,length(b),length(b))
    penalty[plate_cols,plate_cols] <- diag(1/tau,ncol(A))
    penalty[pat_cols,pat_cols] <- kronecker(diag(ncol(U)),solve(Sigma))
    mu <- drop(D %*% b)
    s <- sqrt(1+noise^2)
    z <- (limit-mu)/s
    mills <- exp(dnorm(z,log=TRUE)-pnorm(z,log.p=TRUE))
    h <- mills*(mills+z)
    w <- ifelse(seen,1,h/s^2)
    third <- (h*(2*mills+z)-mills)/s^3
    score <- ifelse(seen,Y_g-mu,-mills/s-.5*third*v)
    V <- chol2inv(chol(crossprod(D,D*w)+penalty))
    step <- drop(V %*% (crossprod(D,score)-penalty %*% b))
    b <- b+step
    pred <- rowSums((D %*% V)*D)
    change <- max(abs(step[seq_len(fixed)])/sqrt(n),abs(step[-seq_len(fixed)]),abs(pred-v))
    v <- pred
    if (it<=8) {
        tau <- .9*mean(b[plate_cols]^2+diag(V)[plate_cols])+.1*tau
        post <- lapply(pat,function(ix) tcrossprod(b[ix])+V[ix,ix,drop=FALSE])
        Sigma <- .9*Reduce("+",post)/length(post)+.1*Sigma
    } else if (change<1e-7) break
}
stopifnot(change<1e-6)
check("random_variance",c(t(Sigma),tau),re,tolerance)
# Factor the marginal working covariance independently. Its whitened
# information must reproduce the fixed block of the joint inverse.
R <- diag(1/w,n)+tau*tcrossprod(A)+B %*% kronecker(diag(ncol(U)),Sigma) %*% t(B)
white <- forwardsolve(t(chol(R)),design)
C <- solve(crossprod(white))
ix <- seq_len(fixed)
stopifnot(max(abs(C-map %*% V[ix,ix,drop=FALSE] %*% t(map)))<tolerance)
coef <- drop(map %*% b[ix])
M <- cbind(L,-omega*matrix(alpha,r,k,byrow=TRUE))
theta <- drop(M %*% coef)
S <- M %*% C %*% t(M)
if (k) {
    j <- ncol(X)+seq_len(k)
    second <- tcrossprod(coef[j])+C[j,j,drop=FALSE]
    Va <- rowmat(V_alpha,r*k)
    for (a in seq_len(r)) for (d in seq_len(r)) {
        block <- Va[(a-1)*k+seq_len(k),(d-1)*k+seq_len(k),drop=FALSE]
        S[a,d] <- S[a,d]+omega[a]*omega[d]*sum(second*block)
    }
}
se <- sqrt(diag(S))
df <- min(length(unique(patient[seen]))-fixed,length(unique(plate[seen]))-1)
Fstat <- sum(theta*solve(S,theta))/r
stat <- if (r==1) theta/se else Fstat
p <- pf(Fstat,r,df,lower.tail=FALSE)
check("contrast",theta,exp_beta,tolerance)
check("se",se,exp_se,tolerance)
check("stat",stat,exp_stat,tolerance)
check("df_test",df,exp_df,tolerance)
