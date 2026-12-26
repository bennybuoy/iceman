iceman_bridge_tmt <- function(Y, design_matrix, contrast, plex_codes, is_bridge, dpc=NULL, .receipt=NULL) {
    X <- as.matrix(design_matrix)
    n <- ncol(Y)
    stopifnot(is.matrix(Y),length(Y)>0,!any(is.infinite(Y)),nrow(X)==n,
              length(contrast)==ncol(X),length(plex_codes)==n,!anyNA(plex_codes),
              length(is_bridge)==n,all(is_bridge %in% 0:1))
    bridge <- as.logical(is_bridge)
    clin <- X[!bridge,,drop=FALSE]
    levels <- unique(clin)
    stopifnot(nrow(levels)==2,all(is.finite(levels)))
    diff <- levels[2,]-levels[1,]
    arm <- rep(-1L,n)
    col <- which.max(abs(diff))
    id <- clin[,col]==levels[2,col]
    if (all(abs(diff+contrast)<=1e-12)) id <- !id else
        stopifnot(all(abs(diff-contrast)<=1e-12))
    arm[!bridge] <- as.integer(id)
    arm[bridge & colSums(is.finite(Y))==0] <- -3L
    codes <- sort(unique(plex_codes),method="radix")
    plex <- match(plex_codes,codes)
    b <- length(codes)
    counts <- tabulate(plex)
    width <- max(counts)
    stopifnot(width<=18,b<=4096)
    ord <- order(plex,method="radix")
    slot <- seq_len(n)+rep((seq_len(b)-1)*width-cumsum(counts)+counts,counts)
    labels <- rep(-2L,b*width)
    labels[slot] <- arm[ord]
    packed <- matrix(NaN,nrow(Y),b*width)
    packed[,slot] <- Y[,ord,drop=FALSE]
    if(!is.null(dpc)) stopifnot(is.matrix(dpc),nrow(dpc)==b+1,ncol(dpc)==3)
    g <- nrow(Y)
    if (!is.null(.receipt)) attr(g,"receipt") <- TRUE
    z <- .Call("ice_bridge_tmt_c",g,b,width,.flat(packed),labels,
               if(!is.null(dpc)) .flat(dpc),PACKAGE="iceman")
    if (!is.null(.receipt)) {
        .receipt$aligned <- matrix(z$receipt,g,byrow=TRUE)[,slot[order(ord)],drop=FALSE]
        .receipt$plex <- plex
    }
    o <- matrix(z$out,nrow(Y))
    ans <- as.data.frame(o[,1:10,drop=FALSE])
    names(ans) <- c("delta","se","df","t_stat","p_bh","q_bh","q_dcov",
                    "n_active_plexes","n_obs_clinical","status")
    rownames(ans) <- rownames(Y)
    attr(ans,"diag") <- list(dpc=matrix(z$curves,ncol=3,byrow=TRUE),plex_codes=codes,
                             ms1_missing=o[,11],reporter_missing=o[,12],n_clinical=sum(arm>=0))
    ans
}
