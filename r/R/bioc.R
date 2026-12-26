.biopkg <- function(pkg) {
    if (!requireNamespace(pkg,quietly=TRUE)) stop("Install ",pkg," to use this adapter")
}

.validate_plex <- function(z) {
    if (anyNA(z)) stop("Plex column must not contain missing (NA) values")
    match(z, unique(z)) - 1L
}

iceman_from_se <- function(se, assay_name=1L, protein_col=NULL,
                           iota_col=NULL, plex_col=NULL, log2_transform=FALSE) {
    .biopkg("SummarizedExperiment")
    if (!inherits(se,"SummarizedExperiment")) stop("Expected a SummarizedExperiment")
    anames <- SummarizedExperiment::assayNames(se)
    n_assays <- length(SummarizedExperiment::assays(se))
    if (is.character(assay_name)) {
        if (length(assay_name) != 1L || is.na(assay_name) || !assay_name %in% anames) {
            stop("Assay '", assay_name, "' not found in SummarizedExperiment (available: ",
                 paste(anames, collapse = ", "), ")")
        }
    } else if (is.numeric(assay_name)) {
        if (length(assay_name) != 1L || is.na(assay_name) || assay_name < 1L || assay_name > n_assays) {
            stop("Assay index ", assay_name, " out of bounds for SummarizedExperiment with ",
                 n_assays, " assay(s)")
        }
    } else {
        stop("Expected 'assay_name' to be a single assay name or integer index")
    }
    y <- as.matrix(SummarizedExperiment::assay(se,assay_name))
    r <- as.data.frame(SummarizedExperiment::rowData(se))
    d <- as.data.frame(SummarizedExperiment::colData(se))
    extract <- function(tab,key,defaults) {
        if (is.null(key)) key <- intersect(defaults,names(tab))[1]
        if (is.na(key)) return(NULL)
        if (!key %in% names(tab)) stop("Missing metadata column '", key, "'")
        tab[[key]]
    }
    ids <- extract(r,protein_col,c("protein_ids","protein_id","Protein.Group","Protein.Ids"))
    if (is.null(ids)) ids <- rownames(y)
    if (!is.numeric(y)) stop("Assay matrix must be numeric")
    if (is.null(ids) || length(ids) != nrow(y)) {
        stop("No protein IDs found; supply 'protein_col' in rowData or set rownames on the SummarizedExperiment")
    }
    ids_chr <- as.character(ids)
    if (anyNA(ids) || any(!nzchar(trimws(ids_chr)))) {
        stop("Protein IDs must be non-missing, non-empty strings")
    }
    if (log2_transform) {
        y[y<=0] <- NA_real_
        y <- log2(y)
    } else {
        fin <- y[is.finite(y)]
        if (length(fin) && max(fin) > 500) {
            stop("Assay intensities exceed 500 (max = ", signif(max(fin), 4),
                 "), which looks like linear rather than log2 scale; set log2_transform = TRUE")
        }
    }
    io <- extract(r,iota_col,c("iota","isolation_interference"))
    if (!is.null(io)) {
        if (!is.numeric(io) || length(io) != nrow(y)) {
            stop("Isolation interference column must be a numeric vector with one entry per row")
        }
        if (anyNA(io) || any(!is.finite(io))) {
            stop("Isolation interference values must be finite (no NA/NaN/Inf)")
        }
        if (any(io < 0 | io > 1)) {
            stop("Isolation interference must be a fraction in [0, 1]; divide percentage values by 100")
        }
    }
    plex <- extract(d,plex_col,c("plex_codes","plex","mixture"))
    if (!is.null(plex)) plex <- .validate_plex(plex)
    list(Y=y,protein_ids=ids_chr,colData=d,rowData=r,iota=io,
         plex_codes=plex,samples=colnames(y))
}

iceman_from_qfeatures <- function(qf, i=1L, protein_col=NULL, ..., plex_col=NULL) {
    .biopkg("QFeatures")
    if (!inherits(qf,"QFeatures")) stop("Expected QFeatures")
    qnames <- names(qf)
    if (is.character(i)) {
        if (length(i) != 1L || is.na(i) || !i %in% qnames) {
            stop("Assay '", i, "' not found in QFeatures (available: ",
                 paste(qnames, collapse = ", "), ")")
        }
    } else if (is.numeric(i)) {
        if (length(i) != 1L || is.na(i) || i < 1L || i > length(qf)) {
            stop("Assay index ", i, " out of bounds for QFeatures with ", length(qf), " assay(s)")
        }
    } else {
        stop("Expected 'i' to be a single assay name or integer index")
    }
    a <- iceman_from_se(qf[[i]],protein_col=protein_col,...)
    # A MultiAssayExperiment may have distinct primary and assay sample names.
    cd <- as.data.frame(SummarizedExperiment::colData(qf))
    if (ncol(cd)) {
        .biopkg("MultiAssayExperiment")
        sm <- as.data.frame(MultiAssayExperiment::sampleMap(qf))
        name <- if (is.character(i)) i else qnames[i]
        sm <- sm[as.character(sm$assay)==name,,drop=FALSE]
        id <- as.character(sm$primary[match(a$samples,sm$colname)])
        if (anyNA(id) || any(!id %in% rownames(cd))) stop("Incomplete sample map")
        for (k in setdiff(names(cd),names(a$colData)))
            a$colData[[k]] <- cd[[k]][match(id,rownames(cd))]
        if (is.null(a$plex_codes)) {
            key <- intersect(c("plex_codes","plex","mixture"),names(a$colData))[1]
            if (!is.na(key)) a$plex_codes <- .validate_plex(a$colData[[key]])
        }
    }
    if (!is.null(plex_col)) {
        if (!plex_col %in% names(a$colData)) stop("Missing metadata column '", plex_col, "'")
        a$plex_codes <- .validate_plex(a$colData[[plex_col]])
    }
    a
}

.bio_de <- function(a,...) {
    args <- list(...)
    nms <- names(args)
    if (is.null(nms)) nms <- rep("", length(args))
    has_named_design <- "design" %in% nms
    pos <- which(!nzchar(nms))
    design_val <- if (has_named_design) args[["design"]] else if (length(pos)) args[[pos[1L]]] else NULL
    if (inherits(design_val,"formula")) {
        if (is.null(args[["data"]])) args[["data"]] <- a$colData
        has_contrast <- ("contrast" %in% nms) && !is.null(args[["contrast"]])
        if (!has_contrast) {
            c_idx <- if (has_named_design) 1L else 2L
            has_contrast <- length(pos) >= c_idx && !is.null(args[[pos[c_idx]]])
        }
        if (!has_contrast) {
            stop("Formula 'design' requires a 'contrast' (column name or numeric contrast vector)")
        }
    }
    if (!"isolation_interference" %in% nms) args$isolation_interference <- a$iota
    if (!"plex_codes" %in% nms) args$plex_codes <- a$plex_codes
    do.call(iceman_de,c(list(Y=a$Y,protein_id=a$protein_ids),args))
}

iceman_de_se <- function(se, assay_name=1L, protein_col=NULL, ..., iota_col=NULL,
                         plex_col=NULL, log2_transform=FALSE) {
    .bio_de(iceman_from_se(se,assay_name,protein_col,iota_col,plex_col,log2_transform),...)
}

iceman_de_qfeatures <- function(qf, i=1L, protein_col=NULL, ..., assay_name=1L,
                                iota_col=NULL, plex_col=NULL, log2_transform=FALSE) {
    .bio_de(iceman_from_qfeatures(qf,i,protein_col,assay_name=assay_name,
        iota_col=iota_col,plex_col=plex_col,log2_transform=log2_transform),...)
}
