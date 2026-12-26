# Linear reporter intensities, one PSM per row. The feature index is
# common across plexes. Missing intensities never contribute to a sum.
iceman_rollup_tmt_psms <- function(reporters, protein_ids, feature_ids,
                                    isolation_interference=NULL, plex_codes=NULL,
                                    rt=NULL, sn=NULL, kappa=NULL, .receipt=NULL) {
    if (any(reporters < 0 | reporters > 2^500, na.rm=TRUE))
        stop("Expected nonnegative linear reporter intensities <= 2^500 or NA")
    if (!is.null(sn) && any(!is.finite(sn))) stop("Expected finite sn per PSM")
    m <- nrow(reporters)
    n <- ncol(reporters)
    if(is.null(plex_codes)) plex_codes <- integer(n)
    if(is.null(isolation_interference)) isolation_interference <- numeric(m)
    if(is.null(rt)) rt <- rep(NaN,m)
    stopifnot(is.matrix(reporters),m>0,n>=2,length(protein_ids)==m,length(feature_ids)==m,
              !anyNA(protein_ids),!anyNA(feature_ids),length(plex_codes)==n,!anyNA(plex_codes),
              length(rt)==m,is.null(sn)||length(sn)==m,length(isolation_interference)==m,
              all(isolation_interference>=0 & isolation_interference<=1))
    plex <- match(plex_codes,sort(unique(plex_codes),method="radix"))-1L
    ord <- order(protein_ids,method="radix")
    r <- reporters[ord,,drop=FALSE]
    r[!is.finite(r) | r<=0] <- NA_real_
    p <- unname(protein_ids[ord])
    f <- feature_ids[ord]
    sort_id <- order(p,f,method="radix")
    id <- sort_id[!duplicated(data.frame(p=p[sort_id],f=f[sort_id]))]
    ix <- integer(m)
    ix[sort_id] <- cumsum(sort_id %in% id)
    cnt <- rle(as.character(p))$lengths
    en <- cumsum(cnt)
    io <- isolation_interference[ord]
    if (!is.null(kappa)) stopifnot(length(kappa)==1, kappa>=0, kappa<=1)
    if (!any(io>0) || (!is.null(kappa) && kappa==0)) {
        width <- if(n>128 && max(tabulate(plex+1L))<=32) 32L else n
        z <- list(background=rep(1,m*n), omega=numeric(as.double(n)*width), kappa=0)
    } else z <- .Call("ice_iso_prepare_c",m,length(cnt),n,en-cnt,en,plex,.flat(log2(r)),
               rep(as.double(io),each=n),as.double(rt[ord]),if(!is.null(sn)) as.double(sn[ord]),
               PACKAGE="iceman")
    if(is.null(kappa)) kappa <- z$kappa
    if(!any(io>0)) kappa <- 0
    stopifnot(length(kappa)==1,kappa>=0,kappa<=1)
    bg <- matrix(z$background,m,byrow=TRUE)
    om <- matrix(z$omega,n,byrow=TRUE)
    y <- q <- background <- scale <- matrix(0,length(id),n)
    floors <- numeric(max(plex)+1)
    mode <- numeric(n)
    scores <- list()
    for(j in seq_along(floors)) {
        cols <- which(plex==j-1)
        a <- r[,cols,drop=FALSE]
        b <- bg[,cols,drop=FALSE]
        nc <- length(cols)
        block <- om[cols,if(ncol(om)==n) cols else seq_len(nc),drop=FALSE]
        eig <- eigen(block,symmetric=TRUE)
        t <- eig$vectors[,1]
        ok <- rowSums(is.finite(a))==nc
        dev <- a/rowMeans(a)-b
        if(sum((dev[ok,,drop=FALSE]%*%t)^3)<0) t <- -t
        mode[cols] <- t*sqrt(max(0,eig$values[1]))
        zero <- ok & io==0
        labels <- p[zero]
        if(nc>2 && length(labels)-length(unique(labels))>=30 && eig$values[1]>1e-10) {
            u <- diff(dev[zero,,drop=FALSE])
            u <- u[labels[-1]==labels[-length(labels)],,drop=FALSE]
            along <- as.vector(u%*%t)^2
            excess <- along-pmax(0,(rowSums(u*u)-along)/(nc-2))
            if(any(excess>0)) floors[j] <- min(.88,stats::median(sqrt(excess[excess>0]/(2*nc))))
        }
        mask <- is.finite(a)
        amp <- rowSums(a,na.rm=TRUE)/pmax(1,rowSums(mask))
        pool <- function(x) {
            x <- mask*x
            x[!mask] <- 0
            rowsum(x,ix)
        }
        raw <- pool(a)
        raw[raw<=0] <- NA_real_
        mass <- amp*pmin(kappa*io,1)
        base <- ifelse(pool(mass)>0,pool(mass*b)/pmax(pool(mass),1e-30),1)
        scores[[j]] <- as.vector((raw/rowMeans(raw)-base)%*%mode[cols])
        w <- (1-kappa*io)^2
        sig <- pool(w*a)
        sig[sig<=0] <- NA_real_
        y[,cols] <- log2(sig)
        mass <- w*amp*pmin(kappa*io+floors[j],.88)
        inter <- pool(mass)
        q[,cols] <- inter/pmax(pool(w*amp),1e-30)
        background[,cols] <- ifelse(inter>0,pool(mass*b)/pmax(inter,1e-30),1)
        ne <- rowsum(mass,ix)^2/pmax(rowsum(mass^2,ix),1e-30)
        scale[,cols] <- sqrt(2.5/pmax(1,ne))
    }
    total <- 0
    for(j in seq_along(scores)) for(i in seq_len(j-1)) {
        ok <- is.finite(scores[[i]]+scores[[j]])
        g <- p[id][ok]
        if(length(g)-length(unique(g))<30) next
        centre <- function(a) a[ok]-stats::ave(a[ok],g)
        a <- centre(scores[[i]])
        b <- centre(scores[[j]])
        den <- sqrt(sum(a*a)*sum(b*b))
        if(den>0) total <- total+sum(a*b)/den
    }
    rho <- max(0,min(1,total/max(1,choose(length(scores),2))))
    if (!is.null(.receipt))
        .receipt$inputs <- list(Y=r,feature=ix,protein=p,io=io,bg=bg,plex=plex+1L)
    list(Y=y,protein_id=p[id],plex_codes=plex_codes,
         isolation_interference=list(iota=q,kappa=as.double(kappa>0),background=background,
           omega=om,scale=scale,mode=sqrt(rho)*mode,rho=rho,
           estimated_floor=floors,estimated_kappa=kappa))
}
