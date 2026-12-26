.joint_perm <- function(y, site_ids, host, host_ids, x) {
    n <- ncol(y)
    perm <- seq_len(n)
    starts <- perm == 1L
    refine_row <- function(row_vals) {
        ix <- which(!starts | c(!starts[-1L], FALSE))
        if (!length(ix)) return(TRUE)
        group <- cumsum(starts)[ix]
        v <- row_vals[perm[ix]]
        v[is.na(v)] <- Inf
        o <- order(group, v, method = "radix")
        perm[ix] <<- perm[ix[o]]
        v <- v[o]
        starts[ix[-1L]] <<- starts[ix[-1L]] | (v[-1L] != v[-length(v)])
        all(starts)
    }
    refine_grouped <- function(mat, ids) {
        ids <- .canon_ids(ids)
        id_ord <- order(ids, method = "radix")
        rl <- rle(unname(ids[id_ord]))
        en <- cumsum(rl$lengths)
        st <- en - rl$lengths + 1L
        for (g in seq_along(rl$lengths)) {
            len <- rl$lengths[g]
            grp_rows <- id_ord[st[g]:en[g]]
            if (len == 1L) {
                if (refine_row(mat[grp_rows, ])) return(TRUE)
            } else {
                blk <- mat[grp_rows, , drop = FALSE]
                for (j in seq_len(n)) blk[, j] <- sort(blk[, j], decreasing = TRUE, na.last = TRUE)
                for (r in seq_len(len)) if (refine_row(blk[r, ])) return(TRUE)
            }
        }
        FALSE
    }
    if (refine_grouped(y, site_ids)) return(perm)
    if (refine_grouped(host, host_ids)) return(perm)
    tx <- t(x)
    for (r in seq_len(nrow(tx))) if (refine_row(tx[r, ])) break
    perm
}

.joint_summary <- function(y, ids, perm, mode, weights=NULL) {
    stopifnot(is.matrix(y),is.numeric(y),ncol(y)==length(perm),
              !any(is.infinite(y)),length(ids)==nrow(y),!anyNA(ids))
    ids <- .canon_ids(ids)
    rows <- which(rowSums(is.finite(y))>0)
    stopifnot(length(rows)>0)
    rows <- rows[.canonical_row_order(y, ids[rows], row_idx = rows, perm = perm)]
    key <- rle(unname(ids[rows]))
    en <- cumsum(key$lengths)
    if (!is.null(weights)) {
        stopifnot(length(weights)==nrow(y))
        weights <- as.double(weights[rows])
    }
    mode <- switch(mode,none=0L,auto=1L,oof_shorth=1L,global=2L,
                   stop("Unsupported joint normalisation mode"))
    a <- .Call("ice_joint_summary_c",length(rows),length(en),length(perm),mode,
               en-key$lengths,en,.flat(y[rows,perm,drop=FALSE]),weights,PACKAGE="iceman")
    c(a,list(ids=key$values,counts=key$lengths))
}

.joint <- function(y,id,model,global,gid,hp,gmode,offset,variance,hosts,hc,
                   normalize_mode="auto",site_ion_weights=NULL,require_obs_estimable=FALSE,
                   cov_mode="struct_qc",v2_core=TRUE,.receipt=NULL) {
    n <- ncol(y)
    x <- model$design
    if (is.factor(id)) id <- as.character(id)
    host <- if(is.null(global)) offset else global
    stopifnot(is.matrix(host),ncol(host)==n,is.null(global)||is.null(offset),
              ncol(x)<=n,n>=2L,n<=.MAX_N_LIMIT,
              length(id)==nrow(y),!anyNA(id),!any(is.infinite(y)),!any(is.infinite(host)))
    host_perm_ids <- if (!is.null(global)) {
        stopifnot(length(gid)==nrow(host),!anyNA(gid))
        gid
    } else if (!is.null(hosts)) {
        stopifnot(length(hosts)==nrow(host),!anyNA(hosts))
        hosts
    } else {
        seq_len(nrow(host))
    }
    perm <- .joint_perm(y, id, host, host_perm_ids, x)
    site <- .joint_summary(y,id,perm,normalize_mode,site_ion_weights)
    sites <- site$ids
    allsites <- sort(unique(id),method="radix")
    g <- length(sites)
    if (!is.null(global)) {
        h <- .joint_summary(global,gid,perm,gmode)
        hosts <- h$ids
    } else {
        if (is.null(variance)) variance <- matrix(.01,nrow(offset),n)
        stopifnot(identical(dim(variance),dim(offset)),!any(is.infinite(offset)),
                  all(is.finite(variance[is.finite(offset)])),all(variance[is.finite(offset)]>=0))
        k <- rep.int(1L,nrow(offset))
        if (is.null(hosts)) {
            if (nrow(offset)==length(allsites)) {
                idx <- match(sites,allsites)
                offset <- offset[idx,,drop=FALSE]
                variance <- variance[idx,,drop=FALSE]
            }
            hosts <- sites
            hp <- stats::setNames(sites,sites)
            k <- site$k
        }
        stopifnot(length(hosts)==nrow(offset),!anyDuplicated(hosts))
        h <- list(eta=.flat(offset[,perm,drop=FALSE]),
                  variance=.flat(pmax(variance[,perm,drop=FALSE],1e-6)),
                  k=k,curve=c(-50,1,0))
    }
    stopifnot(!is.null(hp),length(hosts)>0)
    if(!is.null(names(hp))) labels <- hp[match(as.character(sites),names(hp))]
    else if (length(hp)==length(id)) {
        if(any(hp!=hp[match(id,id)])) stop("Conflicting hosts for one site")
        labels <- hp[match(sites,id)]
    } else if(length(hp)==length(allsites)) labels <- hp[match(sites,allsites)]
    else {stopifnot(length(hp)==g); labels <- hp}
    labels <- unname(as.character(labels))
    labels[is.na(labels)] <- ""
    keep <- as.character(hosts) %in% labels
    if(sum(keep)>=30) {
        hosts <- hosts[keep]
        h$eta <- h$eta[rep(keep,each=n)]
        h$variance <- h$variance[rep(keep,each=n)]
        h$k <- h$k[keep]
    }
    idx <- match(labels,as.character(hosts),nomatch=0L)-1L
    design <- .flat(x[perm,,drop=FALSE])
    if (!is.null(.receipt)) attr(design,"receipt") <- TRUE
    z <- .Call("ice_joint_c",g,length(hosts),n,ncol(x),hc,require_obs_estimable,
               design,as.double(model$contrast),site$eta,site$variance,
               site$k,site$counts,h$eta,h$variance,h$k,idx,site$curve,h$curve,PACKAGE="iceman")
    if (!is.null(.receipt)) {
        .receipt$inputs <- list(X=x[perm,,drop=FALSE],contrast=model$contrast,
            S=matrix(site$eta,g,byrow=TRUE),vs=matrix(site$variance,g,byrow=TRUE),
            H=matrix(h$eta,length(hosts),byrow=TRUE),vh=matrix(h$variance,length(hosts),byrow=TRUE),
            cs=site$curve,ch=h$curve,hosts=idx+1L,state=matrix(z$receipt,g,byrow=TRUE))
    }
    a <- matrix(z$out,g,byrow=TRUE)
    f <- matrix(z$flags,g,byrow=TRUE)
    t <- a[,1]/a[,2]
    df <- a[,4]
    p <- a[,5]
    dc <- .Call("iceman_dcov_bh_mcbky",t,ifelse(is.finite(df),df,1),z$cov,site$k,
                g,7L,FALSE,0L,0,p,f[,8],PACKAGE="iceman")
    ans <- data.frame(protein_id=sites,host_protein_id=labels,k_ions=site$counts,k_eff=site$k,
        n_obs_S=f[,1],n_obs_H=f[,2],n_obs_pair=f[,3],n_rescued_runs=f[,4],
        n_obs_A=f[,5],n_obs_B=f[,6],rescued_from_drop=f[,7]>0,sparse_rescued_capped=f[,8]>0,
        obs_estimable=f[,7]==0,logFC=a[,1],delta=a[,1],se=a[,2],lrt=a[,3],df_use=df,t=t,
        p_value=p,q_value=dc$q_dcov,p_bh=p,q_bh=.Call("iceman_bh_adjust",p,g,PACKAGE="iceman")$q,
        w_dcov=dc$w_dcov,p_dcov=dc$p_dcov,q_dcov_stage1=dc$q_stage1,q_dcov=dc$q_dcov,
        status=f[,9],stringsAsFactors=FALSE)
    attr(ans,"n_mapped_sites") <- sum(idx>=0)
    attr(ans,"diag") <- list(joint=TRUE,lambda_sh=z$diag[9],n_hc2_raised=z$diag[7])
    ans
}
