.receipt_ids <- function(y) {
    if (is.null(rownames(y))) seq_len(nrow(y))-1L else rownames(y)
}

.receipt_state <- function(engine, ids, status, p, common, rows, extra=NULL) {
    list(engine=engine,ids=as.character(ids),status=status,p_all=p,
         common=common,rows=rows,extra=extra)
}

.receipt_de <- function(x,i) {
    n <- x$n
    g <- length(x$start)
    start <- x$start[i]
    k <- x$end[i]-start
    meta <- x$snapshot[5*(i-1)+1:5]
    pos <- 5*g+start*(1+2*n)
    ix <- start*n+seq_len(k*n)
    width <- if (is.null(x$tech)) -1 else meta[4]
    size <- (if (width) width else n)*n+64*n*meta[5]
    W <- if (width<0) x$diagonal[(i-1)*n+seq_len(n)] else x$tech[meta[3]+seq_len(size)]
    list(Y_g=x$raw[ix], Y_normalised=x$normalised[ix], K=meta[1],
         alpha_ion=x$snapshot[pos+seq_len(meta[1])],rho_miss=meta[2],
         pooled=x$snapshot[pos+k+seq_len(meta[1]*n)],
         sig2_cell=x$snapshot[pos+k+k*n+seq_len(meta[1]*n)],tech_width=width,
         blocked=meta[5],v_tech=W,offset_var=as.double(x$offset[(i-1)*n+seq_len(n)]))
}

.receipt_template <- function(name) {
    file <- system.file("receipts",paste0(name,".R"),package="iceman",mustWork=TRUE)
    paste0(paste(readLines(file,warn=FALSE),collapse="\n"),"\n")
}

.receipt_line <- function(key,x) {
    if (is.matrix(x)) x <- .flat(x)
    if (!length(x)) return(paste0(key," <- numeric(0)\n"))
    if (any(is.infinite(x))) stop("Infinite receipt input")
    values <- sprintf("%.17g",as.double(x))
    values[is.na(x)] <- "NA_real_"
    ends <- seq_along(values) %% 12L==0L & seq_along(values)<length(values)
    values[ends] <- paste0(values[ends],",\n  ")
    sep <- ifelse(ends | seq_along(values)==length(values),"",",")
    paste0(key," <- c(",paste0(values,sep,collapse=""),")\n")
}

.export_core_r_receipt <- function(engine,fit_or_state,feature_id,file=NULL) {
    fit <- fit_or_state
    state <- if (is.data.frame(fit)) attr(fit,"receipt_state") else
        if (!is.null(fit$diag$receipt_state)) fit$diag$receipt_state else
        if (!is.null(fit$receipt_state)) fit$receipt_state else fit
    if (!engine %in% c("de","csva","fit_unified","survival") ||
        !identical(engine,state$engine)) stop("Expected matching fit with return_receipt_state=TRUE")
    id <- enc2utf8(as.character(feature_id))
    stopifnot(length(id)==1L,!is.na(id))
    i <- which(state$ids==id)
    if (length(i)!=1L) stop("Expected a unique feature ID")
    if (!state$status[i] %in% (if (engine=="fit_unified") 0:1 else 0))
        stop("Feature was not tested successfully")
    fields <- c(state$common,list(protein_idx=i,p_all=state$p_all,feature_utf8=as.integer(charToRaw(id)),
                exp_p=state$p_all[i]),lapply(state$rows,function(v) if(is.matrix(v)) v[i,] else v[i]))
    if (engine=="de") {
        if (fields$native_lrt!=fields$exp_lrt) stop("Post-fit adjusted DE likelihood is unsupported")
        fields$native_lrt <- NULL
        fields <- c(fields,.receipt_de(state$extra,i))
    }
    keys <- sort(names(fields),method="radix")
    values <- vapply(keys,function(k) .receipt_line(k,fields[[k]]),"")
    hash <- .receipt_template("sha256")
    env <- new.env(parent=baseenv())
    eval(parse(text=hash),envir=env)
    body <- paste0(hash,.receipt_template("start"),"# ICEMAN ",iceman_version()," ",engine,"\n",
                   paste(values,collapse=""),.receipt_template("table"),
                   .receipt_template(engine),.receipt_template("end"))
    body <- paste0(sprintf("# Byte sum %016.0f\n",sum(as.numeric(charToRaw(body)))),body)
    script <- paste0("# SHA256 ",env$sha256(charToRaw(body)),"\n",body)
    if (!is.null(file)) writeBin(charToRaw(script),file)
    script
}

iceman_export_r_receipt <- function(engine,...,file=NULL) {
    if (engine %in% c("de","csva","fit_unified","survival")) {
        if (missing(file)) return(.export_core_r_receipt(engine,...))
        return(.export_core_r_receipt(engine,...,file=file))
    }
    if (engine %in% c("lmm","glmm","glmm_precursor","omnibus","ptm","tmt","bridge_tmt")) {
        script <- render_companion_r_receipt(engine,...)
        if (!is.null(file)) writeBin(charToRaw(paste0(script,"\n")),file)
        return(script)
    }
    stop("Expected matching fit with return_receipt_state=TRUE or a valid companion engine")
}

iceman_verify_r_receipt <- function(file,rscript_bin=file.path(R.home("bin"),"Rscript"),timeout=60) {
    dir <- tempfile("iceman-")
    dir.create(dir)
    on.exit(unlink(dir,recursive=TRUE),add=TRUE)
    path <- file.path(dir,"receipt.R")
    if (grepl("\n",file,fixed=TRUE)) writeBin(charToRaw(file),path)
    else if (!file.copy(file,path)) stop("Cannot read receipt")
    bytes <- readBin(path,"raw",file.size(path))
    if (length(bytes)>=9L && identical(rawToChar(bytes[1:9]),"# SHA256 ")) {
        nl <- which(bytes==as.raw(10L))[1]
        if (is.na(nl) || nl!=74L) {
            return(list(passed=FALSE,max_abs=NA_real_,checks=0L,status=1L,log="FAIL: malformed SHA256 header"))
        }
        env_h <- new.env(parent=baseenv())
        eval(parse(text=.receipt_template("sha256")),envir=env_h)
        dig <- env_h$sha256(bytes[-seq_len(74L)])
        if (!identical(rawToChar(bytes[1:74]),paste0("# SHA256 ",dig,"\n"))) {
            return(list(passed=FALSE,max_abs=NA_real_,checks=0L,status=1L,log="FAIL: SHA256 mismatch before execution"))
        }
    }
    old <- setwd(dir)
    on.exit(setwd(old),add=TRUE,after=FALSE)
    env <- c("R_LIBS_USER=","R_LIBS_SITE=","R_LIBS=","R_DEFAULT_PACKAGES=stats",
             "OMP_NUM_THREADS=2","OPENBLAS_NUM_THREADS=1","MKL_NUM_THREADS=1")
    out <- tryCatch(suppressWarnings(system2(rscript_bin,c("--vanilla","receipt.R"),
        stdout=TRUE,stderr=TRUE,env=env,timeout=timeout)),error=function(e)
        structure(conditionMessage(e),status=-1L))
    status <- attr(out,"status")
    if (is.null(status)) status <- 0L
    log_txt <- paste(out,collapse="\n")
    if (any(grepl("FAIL:",out,fixed=TRUE))) {
        return(list(passed=FALSE,max_abs=NA_real_,checks=0L,status=if (status==0L) 1L else status,log=log_txt))
    }
    nonempty <- trimws(out[nzchar(trimws(out))])
    fail_pat <- "^ICEMAN_REPLAY status=FAIL max_abs=([0-9.e+-]+|Inf) checks=([0-9]+)$"
    fail_idx <- which(grepl(fail_pat,nonempty))
    if (length(fail_idx) || any(grepl("ICEMAN_REPLAY status=FAIL",out,fixed=TRUE))) {
        err_val <- NA_real_
        chk_val <- 0L
        if (length(fail_idx)) {
            fm <- regmatches(nonempty[fail_idx[length(fail_idx)]],
                             regexec(fail_pat,nonempty[fail_idx[length(fail_idx)]]))[[1]]
            if (length(fm)) {
                err_val <- suppressWarnings(as.numeric(fm[2]))
                chk_val <- suppressWarnings(as.integer(fm[3]))
            }
        }
        return(list(passed=FALSE,max_abs=err_val,checks=chk_val,status=if (status==0L) 1L else status,log=log_txt))
    }
    last <- if (length(nonempty)) nonempty[length(nonempty)] else ""
    match <- regmatches(last,regexec("^ICEMAN_REPLAY status=(PASS|FAIL) max_abs=([0-9.e+-]+|Inf) checks=([0-9]+)$",last))[[1]]
    if (length(match)) {
        error <- as.numeric(match[3])
        count <- as.integer(match[4])
        return(list(passed=isTRUE(status==0L && count>0 && match[2]=="PASS" && is.finite(error) && error>=0 && error<=1e-9),
                    max_abs=error,checks=count,status=status,log=log_txt))
    }
    match_c <- regmatches(last,regexec("^PASS (lmm|glmm|glmm_precursor|omnibus|ptm|tmt|bridge_tmt) max_abs_diff=([0-9.e+-]+)$",last))[[1]]
    if (length(match_c)) {
        error <- as.numeric(match_c[3])
        lim <- if (startsWith(match_c[2],"glmm")) 1e-9 else 1e-10
        return(list(passed=isTRUE(status==0L && is.finite(error) && error>=0 && error<=lim),
                    max_abs=error,checks=1L,status=status,log=log_txt))
    }
    list(passed=FALSE,max_abs=NA_real_,checks=0L,status=status,log=log_txt)
}
