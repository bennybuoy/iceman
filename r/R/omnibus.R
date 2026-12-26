.omnibus_table <- function(ids, out, rank, df, info) {
    z <- matrix(out, ncol=5L, byrow=TRUE)
    ans <- data.frame(protein_id=ids, F_stat=z[,1], df1=rank, df2=df, p_value=z[,2],
                      q_bh=z[,3], q_dcov=z[,5], valid=as.logical(z[,4]))
    attr(ans,"rank") <- rank
    attr(ans,"diagnostics") <- info
    ans
}

iceman_ns_basis <- function(x, df=NULL, knots=NULL, boundary_knots=NULL) {
    if (is.null(df)) df <- if (is.null(knots)) 3L else length(knots)+1L
    stopifnot(is.numeric(x), is.null(dim(x)), length(df)==1L, is.numeric(df),
              df>=1, df<=31, df==as.integer(df),
              is.null(knots) || (is.numeric(knots) && length(knots)==df-1),
              is.null(boundary_knots) || (is.numeric(boundary_knots) && length(boundary_knots)==2))
    matrix(.Call("ice_ns_basis",as.double(x),as.integer(df),
                 if (!is.null(knots)) as.double(knots),
                 if (!is.null(boundary_knots)) as.double(boundary_knots),
                 PACKAGE="iceman"),ncol=df,byrow=TRUE)
}

iceman_omnibus <- function(Y, design, contrast_matrix=NULL, protein_ids=NULL,
                           dpc=NULL, adjust="both", moderate=TRUE,
                           calibration_contrast=NULL, normalize_mode="auto") {
    if (is.null(contrast_matrix)) {
        stopifnot(is.matrix(design), ncol(design)<=31L)
        design <- cbind(1,design)
        contrast_matrix <- diag(ncol(design))[-1,,drop=FALSE]
    }
    stopifnot(is.matrix(Y), is.numeric(Y), length(Y)>0, length(Y)<=.Machine$integer.max,
              nrow(Y)<=.Machine$integer.max%/%16L, !any(is.infinite(Y)), any(is.finite(Y)),
              is.matrix(design), is.numeric(design), all(is.finite(design)),
              is.numeric(contrast_matrix), all(is.finite(contrast_matrix)),
              is.logical(moderate), length(moderate)==1, !is.na(moderate),
              length(adjust)==1, adjust %in% c("both","bh","dcov","none"))
    if (is.null(dim(contrast_matrix))) contrast_matrix <- matrix(contrast_matrix,1)
    n <- ncol(Y)
    p <- ncol(design)
    q <- nrow(contrast_matrix)
    stopifnot(n==nrow(design), n<=1000000, p<n, p<=32, is.matrix(contrast_matrix),
              ncol(contrast_matrix)==p, q>=1, q<=p)
    if (is.null(protein_ids)) {
        stopifnot(is.null(calibration_contrast), identical(normalize_mode,"auto"))
        if (!is.null(dpc)) {
            if (is.null(dim(dpc)) && length(dpc)==3) dpc <- matrix(dpc,n,3,byrow=TRUE)
            stopifnot(moderate, is.numeric(dpc), identical(dim(dpc),c(n,3L)))
            dpc <- .flat(dpc)
        }
        g <- nrow(Y)
        a <- .Call("iceman_omnibus_summary",.flat(Y),.flat(design),.flat(contrast_matrix),
                   dpc,moderate,g,n,p,q,PACKAGE="iceman")
        names(a$diag) <- c("intercept","slope","s0_sq","d0","curve_code")
        ans <- .omnibus_table(seq_len(g)-1L,a$out,q,a$fitted[g+seq_len(g)],as.list(a$diag))
    } else {
        stopifnot(moderate, is.null(dpc))
        if (!is.null(calibration_contrast)) {
            stopifnot(q>1, is.numeric(calibration_contrast), is.null(dim(calibration_contrast)),
                      length(calibration_contrast)==p, all(is.finite(calibration_contrast)))
            calibration_contrast <- as.double(calibration_contrast)
        }
        ans <- .de_core(Y,protein_ids,design,calibration_contrast,normalize_mode=normalize_mode,
                        ortho_multi="off",omnibus=contrast_matrix)
    }
    if (!adjust %in% c("both","bh")) ans$q_bh <- NaN
    if (!adjust %in% c("both","dcov")) ans$q_dcov <- NaN
    ans
}
