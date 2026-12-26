# Keep identifiers as text, including leading zeroes and literal backslashes.
.unquote_tsv_vec <- function(x, na_empty = TRUE) {
    if (!is.character(x)) return(x)
    idx <- which(!is.na(x) & startsWith(x, "\"") & endsWith(x, "\"") & nchar(x) >= 2L)
    if (length(idx)) {
        s <- substr(x[idx], 2L, nchar(x[idx]) - 1L)
        s <- gsub("\"\"", "\"", s, fixed = TRUE)
        if (na_empty) s[s %in% c("", "NA", "NaN")] <- NA_character_
        x[idx] <- s
    }
    x
}

.ice_table <- function(path, ...) {
    if (grepl("\\.(parquet|pq)$", path, ignore.case = TRUE)) {
        if (!requireNamespace("arrow", quietly = TRUE))
            stop("Parquet input requires the 'arrow' R package; install arrow or export as TSV")
        a <- as.data.frame(arrow::read_parquet(path), stringsAsFactors = FALSE, check.names = FALSE)
        for (nm in names(a)) {
            if (is.factor(a[[nm]]) || inherits(a[[nm]], "arrow_string") || inherits(a[[nm]], "vctrs_vctr"))
                a[[nm]] <- as.character(a[[nm]])
        }
        if (anyNA(names(a)) || any(!nzchar(trimws(names(a)))) || anyDuplicated(names(a)))
            stop("Duplicate or blank column names")
        return(a)
    }
    is_csv <- grepl("\\.csv(\\.gz)?$", path, TRUE)
    sep <- if (is_csv) "," else "\t"
    quote_char <- if (is_csv) "\"" else ""
    a <- utils::read.table(path,header=TRUE,sep=sep,
        check.names=FALSE,quote=quote_char,comment.char="",colClasses="character",
        stringsAsFactors=FALSE,na.strings=c("","NA","NaN"),...)
    if (!is_csv) {
        names(a) <- .unquote_tsv_vec(names(a), na_empty = FALSE)
        for (i in seq_along(a)) a[[i]] <- .unquote_tsv_vec(a[[i]], na_empty = TRUE)
    }
    if (anyNA(names(a)) || any(!nzchar(trimws(names(a)))) || anyDuplicated(names(a)))
        stop("Duplicate or blank column names")
    a
}
.pick_col <- function(a,choices,required=FALSE) {
    k <- intersect(choices,names(a))
    if (length(k)) return(k[1])
    if (required) stop("Expected one of ",paste(choices,collapse=", "))
    NULL
}
.num <- function(x) suppressWarnings(as.double(x))
.measure <- function(a,cols) {
    k <- .pick_col(a,cols)
    if (!is.null(k)) .num(a[[k]])
}
.keep_ids <- function(a,p,drop,drop_decoy=drop) {
    s <- as.character(a[[p]])
    ok <- !is.na(s) & nzchar(trimws(s))
    if (drop) ok <- ok & !grepl("(^|[;|])(CON__|Cont_|contam_)",s,ignore.case=TRUE)
    if (drop_decoy) ok <- ok & !grepl("(^|[;|])(REV__|rev_)",s,ignore.case=TRUE)
    ok
}
.check_names <- function(x, field="sample names") {
    if (!is.character(x) || anyNA(x) || any(!nzchar(trimws(x))) || anyDuplicated(x))
        stop("Expected distinct, non-missing ", field)
}
.ice_long <- function(a,p,f,r,v,samples,qc,score,spec,median_dup=FALSE) {
    if (!length(f)) stop("Missing feature key")
    a[[p]] <- as.character(a[[p]])
    a[[r]] <- as.character(a[[r]])
    for (fk in f) a[[fk]] <- as.character(a[[fk]])
    z <- .num(a[[v]])
    keep <- which(is.finite(z) & z>0 & stats::complete.cases(a[c(p,f,r)]))
    a <- a[keep,,drop=FALSE]
    z <- log2(z[keep])
    if (is.null(samples)) samples <- sort(unique(a[[r]]),method="radix")
    .check_names(samples)
    j <- match(a[[r]],samples)
    ix <- which(!is.na(j))
    if (!length(ix)) stop("No positive observations in selected samples")
    ix <- ix[do.call(order,c(unname(as.list(a[ix,unique(c(p,f)),drop=FALSE])),list(method="radix")))]
    a <- a[ix,,drop=FALSE]
    first <- !duplicated(a[unique(c(p,f))])
    m <- sum(first)
    cell <- cumsum(first)+m*(j[ix]-1)
    pivot <- function(x,fun=max) {
        if (is.null(x)) return(NULL)
        y <- matrix(NA_real_,m,length(samples),dimnames=list(NULL,samples))
        good <- is.finite(x)
        ind <- cell[good]
        y[ind] <- x[good]
        dup <- duplicated(ind) | duplicated(ind,fromLast=TRUE)
        if (any(dup)) {
            groups <- split(x[good][dup],ind[dup])
            y[as.integer(names(groups))] <- vapply(groups,fun,numeric(1))
        }
        y
    }
    keys <- a[first,f,drop=FALSE]
    features <- if (length(f)==1) keys[[1]] else do.call(paste,c(keys,list(sep=":")))
    quality <- function(cols,fun) {
        y <- pivot(.measure(a,cols),fun)
        if (!is.null(y)) {
            z <- suppressWarnings(apply(y,1L,fun,na.rm=TRUE))
            z[!is.finite(z)] <- NA_real_
            z
        }
    }
    spec <- intersect(spec,names(a))
    cell_qc <- lapply(spec,function(k) pivot(.num(a[[k]]),
        if (grepl("Q[._]?Value|PEP",k,TRUE)) min else max))
    names(cell_qc) <- spec
    list(Y=pivot(z[ix],if (median_dup) stats::median else max),
         protein_ids=a[[p]][first],precursor_ids=features,samples=samples,
         rt=quality(c("RT","Retention time","EG.ApexRT"),stats::median),
         im=quality(c("IM","Ion mobility index"),stats::median),
         charge=quality(c("Precursor.Charge","Charge","FG.Charge"),stats::median),
         ion_qc=quality(qc,min),ion_cscore=quality(score,max),cell_spec_features=cell_qc)
}

.ice_wide <- function(a,p,cols,samples=cols,precursor=NULL,pd=FALSE) {
    if (!length(cols) || !all(cols %in% names(a)) || length(samples)!=length(cols))
        stop("Invalid or missing sample intensity columns")
    .check_names(cols,"source columns")
    .check_names(samples)
    x <- matrix(.num(as.matrix(a[cols])),nrow(a),length(cols))
    x[!is.finite(x) | x<=0] <- NA_real_
    ok <- rowSums(is.finite(x))>0
    a <- a[ok,,drop=FALSE]
    x <- x[ok,,drop=FALSE]
    if (!nrow(x)) stop("No positive observations")
    nms <- names(a)
    names(a) <- tolower(trimws(nms))
    k <- .pick_col(a,c("isolation interference [%]","isolation interference in percent",
                        "isolation interference (%)","isolation.interference","isolation interference","pif","purity"))
    io <- NULL
    if (!is.null(k)) {
        raw <- trimws(a[[k]])
        percent <- endsWith(raw,"%")
        raw <- sub(",",".",sub("%$","",raw),fixed=TRUE)
        io <- .num(raw)
        # Parse short fixed-point percentages with one IEEE division.
        # R's strtod may otherwise round twice near a binary midpoint.
        fixed <- grepl("^[0-9]+[.][0-9]+$",raw) & nchar(raw)<=16L
        digits <- sub(".","",raw[fixed],fixed=TRUE)
        io[fixed] <- as.double(digits)/10^nchar(sub("^[0-9]+[.]","",raw[fixed]))
        finite <- is.finite(io)
        if (grepl("%|percent",k)) {
            io <- io/100
        } else if (any(finite & percent)) {
            if (all(percent[finite])) {
                io <- io/100
            } else {
                scale_mask <- finite & (percent | io > 1)
                io[scale_mask] <- io[scale_mask]/100
            }
        } else if (any(finite & io>1)) {
            io <- io/100
        }
        if (k %in% c("pif","purity")) io <- 1-io
        io <- pmax(0,pmin(1,io))
        io[!finite] <- 0
    }
    rx <- "(?i).*\\b(?:plex|mixture)[ _-]*([a-z0-9]+).*"
    tag <- ifelse(grepl(rx,cols,perl=TRUE),sub(rx,"\\1",cols,perl=TRUE),
        ifelse(grepl("^Reporter intensity( corrected)? [0-9]+ .+",cols,TRUE),
        sub("^Reporter intensity( corrected)? [0-9]+ (.+)$","\\2",cols,ignore.case=TRUE),""))
    plex <- if (pd || all(nzchar(tag)) || !is.null(io)) match(tag,unique(tag))-1L
    key <- .pick_col(a,c("plex","plex id","plex_id","mixture","tmt plex"))
    if (!is.null(key) && length(unique(plex))<=1L) {
        row_plex <- trimws(a[[key]])
        missing <- is.na(row_plex) | !nzchar(row_plex)
        if (any(missing) && !all(missing))
            stop("Incomplete row-level Plex labels for repeated channels")
        labels <- unique(row_plex[!missing])
        if (length(labels)>1L) {
            code <- match(row_plex,labels)-1L
            expanded <- matrix(NA_real_,nrow(x),length(labels)*ncol(x))
            for (j in seq_len(ncol(x))) expanded[cbind(seq_len(nrow(x)),code*ncol(x)+j)] <- x[,j]
            plex <- rep(seq_along(labels)-1L,each=ncol(x))
            samples <- unlist(lapply(labels,function(k) paste(k,samples,sep=":")),use.names=FALSE)
            .check_names(samples)
            x <- expanded
        }
    }
    colnames(x) <- samples
    rt <- .measure(a,c("rt","rt in min","rt [min]","retention time","retention time [min]"))
    sn <- .measure(a,c("average reporter sn","average reporter s/n","average.reporter.sn"))
    names(a) <- nms
    f <- .pick_col(a,c(precursor,"Precursor.Id","Modified sequence","Modified Sequence",
                       "Peptide Sequence","Sequence","Peptide","Stripped.Sequence","Annotated Sequence"))
    id <- if (is.null(f)) rownames(a) else a[[f]]
    charge <- .measure(a,c("Precursor.Charge","Charge"))
    res <- list(Y=log2(x),protein_ids=as.character(a[[p]]),precursor_ids=as.character(id),samples=samples,
                rt=rt,im=.measure(a,c("IM","1/K0")),charge=charge,
                ion_qc=.measure(a,c("PEP","Percolator PEP","Qvality PEP","PEP by Search Engine A CHIMERYS")),
                ion_cscore=.measure(a,c("Score","Percolator SVMScore","SVMScore","SVMScore by Search Engine A CHIMERYS")),
                isolation_interference=io,plex_codes=plex,cell_spec_features=list())
    if (pd) {
        res$reporters <- x
        res$feature_ids <- paste(id,if ("Modifications" %in% names(a)) a$Modifications else "",
                                 if (is.null(charge)) "" else charge,sep=":")
        if (!is.null(sn)) sn[!is.finite(sn)] <- 0
        res$sn <- sn
        res$Isolation.Interference <- io
        res$Average.Reporter.SN <- sn
        res$rollup_args <- res[intersect(c("reporters","protein_ids","feature_ids",
            "isolation_interference","plex_codes","rt","sn"),names(res))]
    }
    res
}

iceman_read_diann <- function(path,q_cut=0.01,pg_q_max=0.01,pg_qval_max=NULL,
                              sample_names=NULL,use_normalised=FALSE,quant_col="Precursor.Quantity",
                              drop_decoys=TRUE,drop_contaminants=TRUE,...) {
    a <- .ice_table(path,...)
    p <- .pick_col(a,c("Protein.Group","Protein.Ids"),TRUE)
    ok <- .keep_ids(a,p,drop_contaminants,drop_decoy=drop_decoys)
    gate <- function(k,lim) if (!is.null(k) && !is.null(lim)) .num(a[[k]])<=lim else TRUE
    if (drop_decoys && "Decoy" %in% names(a)) ok <- ok & !tolower(as.character(a$Decoy)) %in% c("1","1.0","true")
    ok <- ok & gate(.pick_col(a,"Q.Value"),q_cut) &
        gate(.pick_col(a,c("Global.PG.Q.Value","Lib.PG.Q.Value")),pg_q_max) &
        gate(.pick_col(a,"PG.Q.Value"),pg_qval_max)
    a <- a[which(ok),,drop=FALSE]
    f <- .pick_col(a,c("Precursor.Id","Stripped.Sequence"),TRUE)
    r <- .pick_col(a,c("Run","File.Name"))
    spec <- c("Q.Value","CScore","PG.Q.Value","PEP","Ms1.Profile.Corr","Quantity.Quality",
              "Empirical.Quality","FWHM","Evidence","Mass.Evidence","Ms1.Area","Ms1.Apex.Mz.Delta","Normalisation.Noise")
    if (is.null(r)) {
        cols <- setdiff(names(a),c("Protein.Group","Protein.Ids","Protein.Names","Genes",
            "First.Protein.Description","Proteotypic","Stripped.Sequence","Modified.Sequence",
            "Precursor.Charge","Precursor.Id","Precursor.Mz","RT","IM","Predicted.RT","Predicted.IM",
            "Lib.Q.Value","Lib.PG.Q.Value","Global.Q.Value","Global.PG.Q.Value","Decoy",spec))
        if (is.null(sample_names)) sample_names <- basename(chartr("\\","/",cols))
        return(.ice_wide(a,p,cols,sample_names,f))
    }
    if (use_normalised && quant_col=="Precursor.Quantity" && "Precursor.Normalised" %in% names(a))
        quant_col <- "Precursor.Normalised"
    .ice_long(a,p,f,r,.pick_col(a,quant_col,TRUE),sample_names,c("PEP","Q.Value"),"CScore",spec)
}

.reporter_cols <- function(nms) {
    cols <- grep("^Reporter intensity corrected [0-9]+",nms,value=TRUE,ignore.case=TRUE)
    if (!length(cols)) cols <- grep("^(Reporter intensity [0-9]+|Abundance[: ])",nms,value=TRUE,ignore.case=TRUE)
    cols
}

# TMT-Integrator accepts arbitrary labels. Only infer a wholly numeric panel.
.fragpipe_abundance_cols <- function(a) {
    metadata <- c("protein","protein id","protein accession","protein group","gene","gene name",
        "description","protein length","organism","length","charge","peptides","unique peptides",
        "total peptides","index","protein existence","peptide","sequence","modified sequence",
        "indistinguishable proteins","protein description","rt","rt in min","rt [min]",
        "retention time","retention time [min]","mass","observed mass","calculated mass",
        "m/z","im","1/k0","pep","purity","pif","isolation interference",
        "isolation interference [%]","isolation interference (%)","isolation interference in percent",
        "average reporter sn","average reporter s/n","plex","plex id","mixture","tmt plex")
    key <- gsub("[._ ]+"," ",tolower(trimws(names(a))))
    cols <- names(a)[!key %in% metadata & !grepl("(^| )(spectral count|score|probability)$",key)]
    if (!all(vapply(a[cols],function(x) {
        z <- .num(x)
        any(is.finite(z)) && all(is.na(x) | is.finite(z))
    },logical(1)))) stop("Ambiguous FragPipe abundance table, specify sample_cols")
    cols
}

iceman_read_fragpipe <- function(path,sample_cols=NULL,prefer_maxlfq=FALSE,drop_contaminants=TRUE,...) {
    a <- .ice_table(path,...)
    p <- .pick_col(a,c("Protein ID","Protein","Protein.Group","Protein Accession"),TRUE)
    ok <- .keep_ids(a,p,drop_contaminants)
    if (drop_contaminants && "Protein" %in% names(a))
        ok <- ok & .keep_ids(a,"Protein",TRUE,drop_decoy=TRUE)
    a <- a[ok,,drop=FALSE]
    if (is.null(sample_cols)) {
        mx <- grep(" MaxLFQ Intensity$",names(a),value=TRUE)
        sample_cols <- setdiff(grep(" Intensity$",names(a),value=TRUE),mx)
        if ((prefer_maxlfq || !length(sample_cols)) && length(mx)) sample_cols <- mx
        if (!length(sample_cols)) sample_cols <- .reporter_cols(names(a))
        if (!length(sample_cols)) sample_cols <- grep("^(TMT[-_ ]?)?1[23][0-9][NC]?($|[ _-])",names(a),value=TRUE)
        if (!length(sample_cols) && grepl("^abundance_",basename(path),ignore.case=TRUE))
            sample_cols <- .fragpipe_abundance_cols(a)
    }
    if (!length(sample_cols))
        stop("No FragPipe intensity columns found, specify sample_cols")
    s <- sub("( MaxLFQ)? Intensity$","",sample_cols)
    z <- .ice_wide(a,p,sample_cols,s)
    sp <- paste(s,"Spectral Count")
    if (all(sp %in% names(a)) && length(s)==ncol(z$Y)) {
        x <- matrix(.num(as.matrix(a[sample_cols])),nrow(a))
        z$cell_spec_features$spectral_count <- matrix(.num(as.matrix(a[sp])),nrow(a))[
            rowSums(is.finite(x) & x>0)>0,,drop=FALSE]
    }
    z
}

iceman_read_maxquant <- function(path,sample_cols=NULL,drop_contaminants=TRUE,...) {
    a <- .ice_table(path,...)
    p <- .pick_col(a,c("Proteins","Leading razor protein","Protein IDs","Majority protein IDs"),TRUE)
    ok <- .keep_ids(a,p,drop_contaminants)
    if (drop_contaminants) for (k in intersect(c("Reverse","Potential contaminant","Contaminant"),names(a)))
        ok <- ok & !as.character(a[[k]]) %in% "+"
    a <- a[ok,,drop=FALSE]
    if (is.null(sample_cols)) {
        sample_cols <- grep("^Intensity ",names(a),value=TRUE)
        if (!length(sample_cols)) sample_cols <- .reporter_cols(names(a))
        if (!length(sample_cols)) sample_cols <- grep("^LFQ intensity ",names(a),value=TRUE)
        if (!length(sample_cols) && "Intensity" %in% names(a))
            return(.ice_long(a,p,c(.pick_col(a,c("Modified sequence","Sequence"),TRUE),
                 .pick_col(a,"Charge")),.pick_col(a,c("Experiment","Raw file"),TRUE),
                 "Intensity",NULL,"PEP","Score",character()))
    }
    .ice_wide(a,p,sample_cols,sub("^(Intensity |LFQ intensity )","",sample_cols))
}

.pick_pd_abundance_cols <- function(nms) {
    patterns <- c(
        "^Abundance:",
        "^Abundance +(?:F[0-9]+|[0-9]+[NC]?)\\b",
        "^Abundances *\\(Normalized\\)",
        "^Abundances *\\(Scaled\\)",
        "^Abundances *\\(Grouped\\)"
    )
    for (pat in patterns) {
        cols <- grep(pat, nms, value = TRUE, perl = TRUE, ignore.case = (pat != "^Abundance:" && pat != "^Abundance +(?:F[0-9]+|[0-9]+[NC]?)\\b"))
        if (length(cols)) return(cols)
    }
    other <- grep("^Abundances *\\([^)]+\\)", nms, value = TRUE, perl = TRUE, ignore.case = TRUE)
    if (length(other)) {
        tags <- tolower(sub("^(Abundances *\\([^)]+\\)).*$", "\\1", other, perl = TRUE, ignore.case = TRUE))
        return(other[tags == tags[1L]])
    }
    character()
}

iceman_read_pd_tmt <- function(path,sample_names=NULL,drop_contaminants=TRUE,...) {
    a <- .ice_table(path,...)
    p <- .pick_col(a,c("Master Protein Accessions","Protein Accessions","Proteins"),TRUE)
    ok <- .keep_ids(a,p,drop_contaminants)
    if (drop_contaminants && "Contaminant" %in% names(a))
        ok <- ok & !tolower(as.character(a$Contaminant)) %in% c("true","1","+")
    cols <- .pick_pd_abundance_cols(names(a))
    if (is.null(sample_names)) sample_names <- cols
    .ice_wide(a[ok,,drop=FALSE],p,cols,sample_names,pd=TRUE)
}

iceman_read_spectronaut <- function(path,q_cut=0.01,sample_names=NULL,
                                    drop_decoys=TRUE,drop_contaminants=TRUE,...) {
    a <- .ice_table(path,...)
    names(a) <- gsub("_",".",names(a),fixed=TRUE)
    p <- .pick_col(a,c("PG.ProteinGroups","PG.ProteinAccessions","EG.ProteinId"),TRUE)
    r <- .pick_col(a,c("R.FileName","R.Condition"),TRUE)
    v <- .pick_col(a,c("FG.Quantity","EG.TotalQuantity (Settings)","EG.TotalQuantity.(Settings)",
        "EG.TotalQuantity","FG.MS2Quantity","FG.MS1Quantity","FG.TotalPeakArea",
        "PEP.Quantity","F.PeakArea","PG.Quantity"),TRUE)
    eg <- .pick_col(a,c("EG.PrecursorId","EG.ModifiedSequence"))
    f <- switch(strsplit(v,".",fixed=TRUE)[[1]][1],
        PG=p, PEP=.pick_col(a,c("PEP.StrippedSequence","PEP.GroupingKey",eg),TRUE),
        F=c(.pick_col(a,eg,TRUE),.pick_col(a,"FG.Charge"),.pick_col(a,"F.FrgIon"),.pick_col(a,"F.Charge")),
        if (startsWith(v,"EG.") && !is.null(eg)) eg else if ("FG.Id" %in% names(a)) "FG.Id"
        else c(.pick_col(a,eg,TRUE),.pick_col(a,"FG.Charge")))
    q <- .pick_col(a,c("EG.Qvalue","FG.Qvalue","PG.Qvalue"))
    ok <- .keep_ids(a,p,drop_contaminants,drop_decoy=drop_decoys) & !grepl("<error>|connectionclosedexception",
        paste(a[[p]],a[[r]]),ignore.case=TRUE)
    if (drop_decoys && "EG.IsDecoy" %in% names(a))
        ok <- ok & !tolower(as.character(a$EG.IsDecoy)) %in% c("true","1","yes")
    if (!is.null(q) && !is.null(q_cut)) ok <- ok & .num(a[[q]])<=q_cut
    .ice_long(a[which(ok),,drop=FALSE],p,f,r,v,sample_names,q,"FG.ShapeQualityScore",
        c("EG.Qvalue","PG.Qvalue","FG.SignalToNoise","FG.PrecursorSignalToNoise",
          "FG.ShapeQualityScore","FG.ShapeQualityScore (MS1)","FG.ShapeQualityScore.(MS1)",
          "FG.ShapeQualityScore (MS2)","FG.ShapeQualityScore.(MS2)",
          "EG.ApexRT","FG.MS1Quantity","FG.MS2Quantity"),TRUE)
}
