# ICEMAN rolls PSMs up to features on the linear scale. The calibrated
# background, floor, coupling and Omega come from the acquisition cohort.
w <- (1-kappa*io)^2
K <- max(feature)
n <- ncol(Y)
signal <- interference <- base <- scale <- weights <- matrix(0,K,n)
jacobian <- soup <- matrix(0,K,n)
for (j in seq_along(floors)) {
    cols <- which(plex==j)
    R <- Y[,cols,drop=FALSE]
    mask <- is.finite(R)
    amp <- rowSums(R,na.rm=TRUE)/pmax(1,rowSums(mask))
    pool <- function(x) {
        z <- mask*x
        z[!mask] <- 0
        rowsum(z,feature)
    }
    mass <- w*amp*pmin(.88,kappa*io+floors[j])
    total <- pool(mass)
    signal[,cols] <- pool(w*R)
    weights[,cols] <- pool(w)
    interference[,cols] <- total/pmax(pool(w*amp),1e-30)
    base[,cols] <- ifelse(total>0,pool(mass*bg[,cols,drop=FALSE])/pmax(1e-30,total),1)
    eff <- rowsum(mass,feature)^2/pmax(1e-30,rowsum(mass^2,feature))
    scale[,cols] <- rep(sqrt(2.5/pmax(1,eff)),length(cols))
    # Additional physical diagnostics for positive solutions of the
    # mixture, conditional on a fixed mean intensity in each feature.
    mean_signal <- rowMeans(replace(signal[,cols,drop=FALSE],signal[,cols,drop=FALSE]<=0,NA),na.rm=TRUE)
    q <- interference[,cols,drop=FALSE]
    mix <- signal[,cols,drop=FALSE]/mean_signal
    target <- (mix-q*base[,cols,drop=FALSE])/(1-q)
    J <- (1-q)*target/mix
    jacobian[,cols] <- ifelse(target>0,J,NA_real_)
    lever <- q*scale[,cols,drop=FALSE]/(log(2)*mix*J)
    lever[!is.finite(lever) | target<=0] <- NA_real_
    for (h in seq_len(K)) {
        Sigma_soup <- tcrossprod(lever[h,])*Omega[cols,cols,drop=FALSE]
        soup[h,cols] <- diag(Sigma_soup)
    }
}
signal[signal<=0] <- NA_real_
check(interference,claimed_iota,"iota")
check(base,claimed_background,"background")
check(scale,claimed_scale,"Herfindahl scale")
check(weights,claimed_weights,"channel weights")
check(jacobian,claimed_J,"conditional Jacobian")
# Additional protein diagnostic sums the native feature signals before log2.
protein <- colSums(signal,na.rm=TRUE)
protein[protein<=0] <- NA_real_
check(log2(protein),claimed_protein,"protein log2 weighted total")
check(soup,claimed_soup,"conditional soup variance")
answer <- log2(signal)
