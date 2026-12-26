# Companion receipts use the same standalone numerical kernels in both bindings.
.receipt_index <- function(i,n) {
    stopifnot(length(i)==1,is.numeric(i),is.finite(i),i==floor(i),i>=1,i<=n)
    as.integer(i)
}

.receipt_literal <- function(x) {
    if (!length(x)) return("numeric()")
    a <- sprintf("%.17g",as.double(x))
    a[is.na(x)] <- "NA_real_"
    lines <- vapply(split(a,(seq_along(a)-1)%/%8),paste,character(1),collapse=",")
    s <- paste0("c(",paste(lines,collapse=",\n  "),")")
    if (is.matrix(x)) sprintf("matrix(%s,%d,%d)",s,nrow(x),ncol(x)) else s
}

.receipt_seal <- function(engine,tol,values) {
    x <- c(as.double(unlist(values,use.names=FALSE)),
           as.double(charToRaw(engine)),as.double(tol))
    tag <- ifelse(is.na(x),1,ifelse(is.infinite(x),2+as.numeric(x<0),0))
    x[!is.finite(x) | x==0] <- 0
    a <- c(as.integer(writeBin(x,raw(),endian="little")),tag)
    c(length(x),sum(a),sum(a*(seq_along(a) %% 65521)))
}

.receipt_render <- function(engine,...) {
    args <- list(...)
    if (engine!="tmt" && anyNA(args$claim)) stop("Choose a tested row")
    units <- switch(engine,glmm=c("summary","glmm"),
                    glmm_precursor=c("glmm_precursor","glmm"),engine)
    paths <- system.file("receipts_companion",package="iceman",mustWork=TRUE)
    read <- function(name) readLines(file.path(paths,paste0(name,".R")),warn=FALSE)
    tol <- if (startsWith(engine,"glmm")) "1e-9" else "1e-10"
    paste(c(paste0("# ICEMAN v",iceman_version()," companion receipt. Run with Rscript --vanilla."),
            sprintf('engine <- "%s"',engine),paste("tolerance <-",tol),
            paste(names(args),"<-",vapply(args,.receipt_literal,character(1))),
            paste0("ledger <- list(",paste(names(args),collapse=","),")"),
            paste("seal <-",.receipt_literal(.receipt_seal(engine,as.numeric(tol),args))),
            unlist(lapply(c("common",units,"finish"),read))),collapse="\n")
}

verify_companion_r_receipt <- function(script,rscript=file.path(R.home("bin"),"Rscript")) {
    path <- tempfile(fileext=".R")
    on.exit(unlink(path))
    writeLines(script,path)
    out <- suppressWarnings(system2(rscript,c("--vanilla",shQuote(path)),
        env=c("R_LIBS_USER=","R_LIBS_SITE=","R_LIBS=","R_DEFAULT_PACKAGES=stats",
              "OMP_NUM_THREADS=2","OPENBLAS_NUM_THREADS=1","MKL_NUM_THREADS=1"),
        stdout=TRUE,stderr=TRUE))
    nonempty <- out[nzchar(trimws(out))]
    last <- if (length(nonempty)) trimws(nonempty[length(nonempty)]) else ""
    m <- regmatches(last,regexec("^PASS (lmm|glmm|glmm_precursor|omnibus|ptm|tmt|bridge_tmt) max_abs_diff=([0-9.e+-]+)$",last))[[1]]
    lim <- if (length(m) && startsWith(m[2],"glmm")) 1e-9 else 1e-10
    err <- if (length(m)) suppressWarnings(as.numeric(m[3])) else NA_real_
    if (!is.null(attr(out,"status")) || any(grepl("FAIL",out,fixed=TRUE)) ||
        !length(m) || !is.finite(err) || err < 0 || err > lim)
        stop(paste(out,collapse="\n"))
    paste(out,collapse="\n")
}

render_lmm_r_receipt <- function(y,design,cluster_id,idx=1L,contrast="treatment",
                                 limit=0,prior=c(0,0),penalty=1,order=0L) {
    if (!is.matrix(y)) y <- matrix(y,1)
    i <- .receipt_index(idx,nrow(y))
    k <- match.arg(contrast,c("treatment","time"))
    fits <- lapply(seq_len(nrow(y)),function(j)
        iceman_lmm(y[j,],design,cluster_id,limit,prior,penalty,order))
    rows <- do.call(rbind,lapply(fits,function(z) z$contrasts[k,]))
    stat <- rows$estimate/rows$se
    prob <- .Call("iceman_t_sf_two_sided_vec",stat,rows$df,nrow(y),PACKAGE="iceman")
    prob <- prob$out
    q <- .Call("iceman_bh_adjust",prob,nrow(y),PACKAGE="iceman")$q
    .receipt_render("lmm",y=y[i,],X=design,cluster=match(cluster_id,unique(cluster_id)),
        prior=prior,penalty=penalty,limit=limit,order_used=fits[[i]]$order,
        contrast=diag(3)[if (k=="time") 3 else 2,],idx=i,p_all=prob,
        claim=c(unlist(rows[i,]),stat[i],prob[i],q[i]))
}

.receipt_mixed <- function(engine,tab,i,state,X,contrast,cluster,Z,...) {
    n <- nrow(X)
    stopifnot(tab$status[i]==0)
    r <- state[(i-1)*8+seq_len(8)]
    fields <- if (engine=="glmm")
        c("delta","se","df","t_stat","p_bh","var_residual","var_cluster_1","q_bh") else
        c("beta","se","df","stat","p_value","sigma2_e","sigma2_u","q_value")
    .receipt_render(engine,...,X=X,contrast=as.double(contrast),
        cluster=match(cluster,unique(cluster)),Z=if (is.null(Z)) rep(1,n) else as.double(Z),
        prior=r[1:2],precision=matrix(r[3:6],2,byrow=TRUE),pilot_retry=r[7],retry=r[8],
        idx=i,p_all=tab[[fields[5]]],
        claim=unlist(tab[i,fields]))
}

render_glmm_r_receipt <- function(Y,design_matrix,contrast,cluster_id,Z=NULL,idx=1L,
                                  dpc=NULL,limit=NULL,gh_order=15L,require_obs_estimable=FALSE) {
    i <- .receipt_index(idx,nrow(Y))
    stopifnot(is.null(Z) || ncol(Z)==1)
    e <- new.env()
    fit <- iceman_glmm(Y,design_matrix,contrast,cluster_id,Z,dpc=dpc,limit=limit,
        gh_order=gh_order,require_obs_estimable=require_obs_estimable,.receipt=e)
    .receipt_mixed("glmm",fit$df,i,e$state,as.matrix(design_matrix),contrast,cluster_id,Z,
        y=Y[i,],hard=!is.null(limit),limit=if (is.null(limit)) 0 else rep_len(limit,ncol(Y)),
        dpc=if (is.null(limit)) fit$diag$dpc else matrix(1,ncol(Y),3))
}

render_glmm_precursor_r_receipt <- function(Y,protein_ids,design,contrast,cluster_ids,
                                            Z=NULL,idx=1L) {
    e <- new.env()
    stopifnot(is.null(Z) || ncol(Z)==1)
    tab <- iceman_glmm_precursor(Y,protein_ids,design,contrast,cluster_ids,Z,.receipt=e)$table
    g <- nrow(tab)
    n <- ncol(Y)
    i <- .receipt_index(idx,g)
    r <- e$state[-seq_len(g*8)]
    perm <- r[2+seq_len(n)]+1
    curves <- matrix(r[2+n+seq_len(3*n)],n)
    tech <- r[2+4*n+(i-1)*n+seq_len(n)]
    meta <- matrix(r[-seq_len(2+4*n+g*n)],ncol=3,byrow=TRUE)
    codes <- match(protein_ids,unique(protein_ids))
    ions <- meta[g+which(sort(codes)==i),,drop=FALSE]
    if (!meta[i,3] || any(ions[,1]>1)) stop("Requires retained, unpooled precursor rows")
    .receipt_mixed("glmm_precursor",tab,i,e$state,as.matrix(design)[perm,,drop=FALSE],
        contrast,cluster_ids[perm],if (!is.null(Z)) Z[perm,],
        Y=Y[codes==i,perm,drop=FALSE],centre=r[1],origin=r[2],hard=0,
        tech=tech,dpc=curves,bridged=meta[i,2],k_eff=meta[i,3],
        keep=ions[,1],sig2=ions[,2],alpha_ion=ions[,3])
}

render_omnibus_r_receipt <- function(Y,design,contrast_matrix=NULL,idx=1L,dpc=NULL,
                                     moderate=TRUE,spline_df=NULL,knots=NULL,boundary_knots=NULL) {
    i <- .receipt_index(idx,nrow(Y))
    if (!is.null(spline_df)) {
        stopifnot(is.null(contrast_matrix))
        if (is.null(boundary_knots)) boundary_knots <- range(design)
        data <- list(spline_df=spline_df,time=design,boundary=boundary_knots,
                     knots=if (is.null(knots)) numeric() else knots)
        design <- iceman_ns_basis(design,spline_df,knots,boundary_knots)
    } else if (is.null(contrast_matrix)) {
        data <- list(spline_df=0,X=cbind(1,design),C=diag(ncol(design)+1)[-1,,drop=FALSE])
    } else {
        if (is.null(dim(contrast_matrix))) contrast_matrix <- matrix(contrast_matrix,1)
        data <- list(spline_df=0,X=design,C=contrast_matrix)
    }
    tab <- iceman_omnibus(Y,design,contrast_matrix,moderate=moderate,dpc=dpc,adjust="bh")
    D <- attr(tab,"diagnostics")
    if (is.null(dpc)) dpc <- c(D$intercept,D$slope,0)
    if (!is.matrix(dpc)) dpc <- matrix(dpc,ncol(Y),3,byrow=TRUE)
    do.call(.receipt_render,c(list(engine="omnibus",Y=Y),data,
        list(dpc=dpc,pooled=D$s0_sq,d0=D$d0,idx=i,p_all=tab$p_value,
             claim=unlist(tab[i,c("F_stat","df1","df2","p_value","q_bh")]))))
}

render_ptm_r_receipt <- function(Y_site,site_ids,group=NULL,...,idx=1L,joint=TRUE) {
    if (is.null(joint)) joint <- TRUE
    if (!isTRUE(joint)) stop("Companion PTM receipts cover joint=TRUE fits only")
    e <- new.env()
    tab <- iceman_ptm(Y_site,site_ids,group,...,joint=TRUE,.receipt=e)
    a <- e$inputs
    i <- .receipt_index(idx,nrow(tab))
    j <- a$hosts[i]
    stopifnot(j>0,tab$status[i]==0)
    valid <- is.finite(tab$p_bh)
    .receipt_render("ptm",S=a$S[i,],vs=a$vs[i,],H=a$H[j,],vh=a$vh[j,],X=a$X,
        contrast=a$contrast,cs=a$cs,ch=a$ch,th=a$state[i,1],ts=a$state[i,2],
        lambda_sh=attr(tab,"diag")$lambda_sh,residual_df=a$state[i,3],ref=a$state[i,4],
        idx=sum(valid[seq_len(i)]),p_all=tab$p_bh[valid],
        claim=unlist(tab[i,c("delta","se","df_use","t","lrt","p_bh","q_bh")]))
}

render_bridge_tmt_r_receipt <- function(Y,design_matrix,contrast,plex_codes,is_bridge,
                                        idx=1L,dpc=NULL) {
    e <- new.env()
    i <- .receipt_index(idx,nrow(Y))
    tab <- iceman_bridge_tmt(Y,design_matrix,contrast,plex_codes,is_bridge,dpc,.receipt=e)
    stopifnot(tab$status[i]==0)
    .receipt_render("bridge_tmt",Y=Y,X=as.matrix(design_matrix),contrast=contrast,
        plex=e$plex,bridge=is_bridge,dpc=attr(tab,"diag")$dpc,claimed_aligned=e$aligned[i,],
        idx=i,p_all=tab$p_bh,claim=unlist(tab[i,1:6]))
}

render_tmt_r_receipt <- function(reporters,protein_ids,feature_ids,
                                 isolation_interference=NULL,...,idx=1L) {
    e <- new.env()
    z <- iceman_rollup_tmt_psms(reporters,protein_ids,feature_ids,
                                isolation_interference,...,.receipt=e)
    a <- e$inputs
    cal <- z$isolation_interference
    proteins <- unique(z$protein_id)
    protein <- proteins[.receipt_index(idx,length(proteins))]
    mask <- a$protein==protein
    rows <- z$protein_id==protein
    Y <- a$Y[mask,,drop=FALSE]
    feature <- match(a$feature[mask],sort(unique(a$feature[mask])))
    io <- a$io[mask]
    kappa <- cal$estimated_kappa
    weights <- rowsum(is.finite(Y)*(1-kappa*io)^2,feature)
    q <- cal$iota[rows,,drop=FALSE]
    bg <- cal$background[rows,,drop=FALSE]
    scale <- cal$scale[rows,,drop=FALSE]
    claim <- z$Y[rows,,drop=FALSE]
    omega <- matrix(0,ncol(Y),ncol(Y))
    pooled <- colSums(Y*(1-kappa*io)^2,na.rm=TRUE)
    pooled[pooled<=0] <- NA_real_
    jacobian <- soup <- matrix(NA_real_,nrow(q),ncol(q))
    for (j in unique(a$plex)) {
        cols <- which(a$plex==j)
        block <- cal$omega[cols,if (ncol(cal$omega)==ncol(Y)) cols else seq_along(cols),drop=FALSE]
        omega[cols,cols] <- block
        raw <- 2^claim[,cols,drop=FALSE]
        sig <- raw/rowMeans(raw,na.rm=TRUE)-(q*bg)[,cols,drop=FALSE]
        jacobian[,cols] <- ifelse(sig>0,sig*rowMeans(raw,na.rm=TRUE)/raw,NA_real_)
        lever <- (q*scale)[,cols,drop=FALSE]/(log(2)*sig)
        lever[!is.finite(lever) | sig<=0] <- NA_real_
        soup[,cols] <- sweep(lever^2,2,diag(block),"*")
    }
    .receipt_render("tmt",Y=Y,io=io,bg=a$bg[mask,,drop=FALSE],Omega=omega,kappa=kappa,
        plex=a$plex,feature=feature,floors=cal$estimated_floor,claimed_iota=q,
        claimed_scale=scale,claimed_background=bg,claimed_weights=weights,
        claimed_soup=soup,claimed_J=jacobian,claimed_protein=log2(pooled),claim=claim)
}

render_companion_r_receipt <- function(engine,...) {
    fn <- switch(engine,lmm=render_lmm_r_receipt,glmm=render_glmm_r_receipt,
        glmm_precursor=render_glmm_precursor_r_receipt,omnibus=render_omnibus_r_receipt,
        ptm=render_ptm_r_receipt,tmt=render_tmt_r_receipt,bridge_tmt=render_bridge_tmt_r_receipt,
        stop("Unknown companion engine"))
    fn(...)
}
