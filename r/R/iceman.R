iceman_version <- function() as.character(utils::packageVersion("iceman"))
.MAX_N_LIMIT <- .Machine$integer.max

# Align offsets after the hard-observation filter and before duplicate pooling.
.align_offsets <- function(offset, variance, mode, rows, counts, m, n, model, centre) {
    stopifnot(mode %in% c("auto","rows","unique_sorted"))
    if (is.null(offset)) {
        if (!is.null(variance)) stop("Offset variance requires protein_offset")
        return(list(mean = NULL, var = NULL))
    }
    stopifnot(is.matrix(offset), is.numeric(offset), ncol(offset) == n,
              !any(is.infinite(offset)))
    if (!is.null(variance))
        stopifnot(identical(dim(variance),dim(offset)), is.numeric(variance),
                  !any(is.infinite(variance)), all(variance >= 0, na.rm = TRUE))
    if (mode == "auto") mode <- if (nrow(offset) == m) "rows" else "unique_sorted"
    g <- length(counts)
    if (mode == "rows") {
        stopifnot(nrow(offset) == m)
        segment <- rep(seq_len(g), counts)
        average <- function(x) {
            z <- x[rows,,drop = FALSE]
            if (all(counts == 1)) return(z)
            rowsum(z,segment,reorder = FALSE,na.rm = TRUE) /
                rowsum(1*is.finite(z),segment,reorder = FALSE)
        }
        offset <- average(offset)
        if (!is.null(variance)) variance <- average(variance)
    } else stopifnot(nrow(offset) == g)
    intercept <- model$two
    if (centre && !intercept && model$p > 0) {
        s <- svd(matrix(model$X,n,byrow = TRUE),nv = 0)
        u <- s$u[,s$d > 1e-10*max(s$d[1],1e-12),drop = FALSE]
        intercept <- sqrt(sum((1-u %*% colSums(u))^2)) <= 1e-8*sqrt(n)
    }
    # Alignment always centres the host. Likelihood centring needs an intercept.
    means <- apply(offset, 1, function(z) {
        x <- sort(z[is.finite(z)])
        if (length(x)) .pair_sum(x)/length(x) else 0
    })
    centred <- offset-means
    list(mean = .flat(if (centre && intercept) centred else offset),
         centred = centred, var = if (!is.null(variance)) .pos(.flat(variance)))
}

# Only residual modelling works on offset-corrected values. The physical
# detection curve and censored likelihood need the original intensities.
.adjusted <- function(h, offset) {
    if (!is.null(offset)) {
        h$obs_runs <- as.integer(h$obs_runs > 0 & is.finite(offset))
        h$eta_obs <- ifelse(h$obs_runs > 0,h$eta_obs-offset,NaN)
    }
    h
}

.host_projection <- function(var, adj, model, g, n) {
    if (!length(var) || !any(var > 0)) return(list(rep = numeric(g), hc = numeric(g)))
    width <- if (n > 128) 1 else n
    W <- numeric(as.double(g)*width*n)
    step <- if (width == n) n+1 else 1
    W[rep((seq_len(g)-1)*width*n, each=n) + rep(1+(seq_len(n)-1)*step,g)] <- var
    wd <- ifelse(adj$obs_runs > 0,var,NaN)
    a <- if (model$two)
        .Call("iceman_compute_2group_resid_tech_var", W, wd, adj$obs_runs,
              as.integer(model$g > .5), g, n, PACKAGE = "iceman") else
        .Call("iceman_compute_glm_resid_tech_var", adj$eta_obs, W, wd, adj$obs_runs,
              model$X, model$p, model$v, g, n, PACKAGE = "iceman")
    repvar <- .pos(ifelse(is.finite(a$v_tech_rep),a$v_tech_rep,a$v_tech_sym))
    list(rep = repvar, hc = .pos(a$v_tech_hc2,repvar))
}

iceman_ptm <- function(Y_site, site_ids, group = NULL, design = NULL, contrast = NULL,
                       protein_offset = NULL, protein_offset_var = NULL,
                       host_protein_ids = NULL, host_unique_proteins = NULL,
                       Y_global = NULL, global_protein_ids = NULL,
                       global_normalize_mode = "auto", unmapped_site_policy = "skip",
                       center_offset_per_site = TRUE, protein_offset_aligned_to = "auto",
                       allow_unadjusted = FALSE, ..., data = NULL, grp = NULL, design_matrix = NULL,
                       joint = NULL, global_matrix = NULL, use_hc2_guard = TRUE) {
    if (!is.null(global_matrix)) {
        stopifnot(is.null(Y_global))
        Y_global <- global_matrix
    }
    if (is.null(joint)) joint <- !identical(list(...)$v2_core,FALSE) &&
        (!is.null(Y_global) || !is.null(host_unique_proteins))
    if (joint) {
        model <- .model(design,contrast,group,ncol(Y_site),data,grp,design_matrix)
        return(.joint(Y_site,site_ids,model,Y_global,global_protein_ids,host_protein_ids,
                      global_normalize_mode,protein_offset,protein_offset_var,host_unique_proteins,
                      use_hc2_guard,...))
    }
    stopifnot(is.matrix(Y_site), length(site_ids) == nrow(Y_site), !anyNA(site_ids),
              unmapped_site_policy %in% c("skip","zero"), is.logical(allow_unadjusted),
              length(allow_unadjusted) == 1L, !is.na(allow_unadjusted))
    if (is.null(protein_offset) && is.null(Y_global) && !isTRUE(allow_unadjusted)) {
        stop("iceman_ptm() requires protein_offset or Y_global (pass allow_unadjusted = TRUE to run unadjusted)")
    }
    if (!is.null(protein_offset) && is.null(Y_global) && is.null(protein_offset_var))
        warning("External protein_offset supplied without protein_offset_var or Y_global. ",
                "Joint alignment of site-minus-host residuals cannot propagate ",
                "host estimation uncertainty (V_off).", call. = FALSE)
    if (is.factor(site_ids)) site_ids <- as.character(site_ids)
    hard <- is.finite(Y_site)
    q <- list(...)$Q_sub_raw
    if (!is.null(q)) {
        stopifnot(identical(dim(q),dim(Y_site)), all(q >= 0 & q < 1))
        hard <- hard & q == 0
    }
    sites <- sort(unique(site_ids[rowSums(hard)>0]),method = "radix")
    if (!length(sites)) stop("No finite hard-threshold observations")
    if (!is.null(Y_global) || !is.null(global_protein_ids)) {
        stopifnot(!is.null(global_protein_ids), is.matrix(Y_global),
                  ncol(Y_global) == ncol(Y_site), is.null(protein_offset), is.null(protein_offset_var))
        host <- iceman_host_profiles(Y_global,global_protein_ids,global_normalize_mode)
        host_unique_proteins <- host$protein_id
        protein_offset <- host$offset
        protein_offset_var <- host$variance
    }
    mapped <- length(sites)
    hosts <- NULL
    if (!is.null(host_unique_proteins)) {
        stopifnot(!is.null(host_protein_ids), is.matrix(protein_offset),
                  nrow(protein_offset) == length(host_unique_proteins),
                  ncol(protein_offset) == ncol(Y_site), !anyDuplicated(host_unique_proteins))
        if (!is.null(protein_offset_var)) stopifnot(identical(dim(protein_offset_var),dim(protein_offset)))
        hp <- as.character(host_protein_ids)
        if (!is.null(names(host_protein_ids))) {
            hosts <- hp[match(as.character(sites),names(host_protein_ids))]
        } else if (length(hp) == nrow(Y_site)) {
            if (!identical(hp, hp[match(site_ids,site_ids)])) stop("Conflicting hosts for the same site")
            hosts <- hp[match(sites,site_ids)]
        } else {
            stopifnot(length(hp) == length(sites))
            hosts <- hp
        }
        hosts[is.na(hosts)] <- ""
        idx <- match(hosts,as.character(host_unique_proteins))
        mapped <- sum(!is.na(idx))
        protein_offset <- protein_offset[idx,,drop = FALSE]
        if (unmapped_site_policy == "zero") protein_offset[is.na(idx),] <- 0
        if (!is.null(protein_offset_var)) protein_offset_var <- protein_offset_var[idx,,drop = FALSE]
        protein_offset_aligned_to <- "unique_sorted"
    }
    ans <- iceman_de(Y_site,site_ids,design,contrast,group,protein_offset=protein_offset,
                     protein_offset_var=protein_offset_var,center_offset_per_site=center_offset_per_site,
                     protein_offset_aligned_to=protein_offset_aligned_to, data=data,
                     grp=grp, design_matrix=design_matrix, .offset_pre_normalized=!is.null(Y_global), ...)
    if (!is.null(hosts)) ans <- data.frame(ans[1],host_protein_id=hosts,ans[-1],stringsAsFactors=FALSE)
    attr(ans,"n_mapped_sites") <- if (is.null(protein_offset)) 0L else mapped
    ans
}

.cell_features <- function(x, y) {
    if (!is.list(x)) return(x)
    if (length(x) && is.null(names(x))) stop("Supply named cell feature matrices")
    slices <- list()
    for (i in seq_len(min(length(x),30L))) {
        a <- x[[i]]
        stopifnot(is.matrix(a),is.numeric(a),identical(dim(a),dim(y)),!any(is.infinite(a)))
        ok <- is.finite(a) & is.finite(y)
        if (!any(ok)) next
        key <- tolower(names(x)[i])
        storage.mode(a) <- "double"
        if (grepl("q[.]value|qval|qvalue|pep|proba",key)) {
            a <- .Call("iceman_feature_log", a, TRUE, PACKAGE = "iceman")
        } else if (grepl("area|intensity|quantity|signaltonoise|snr",key) &&
                   min(a[ok]) >= 0 && max(a[ok]) > 25) {
            a <- .Call("iceman_feature_log", a, FALSE, PACKAGE = "iceman")
        }
        a[is.finite(y) & !is.finite(a)] <- stats::median(a[ok])
        slices[[length(slices)+1L]] <- a
    }
    if (length(slices)) array(unlist(slices,use.names=FALSE),c(dim(y),length(slices)))
}


.flat <- function(x) as.double(t(x))
.clip <- function(x, low, high) pmin(pmax(x, low), high)
.quant <- function(x, p) stats::quantile(x, p, na.rm = TRUE, names = FALSE)
.pos <- function(x, fallback = 0) ifelse(is.finite(x) & x > 0, x, fallback)
# The reference splits long contiguous doubles on an eight-value boundary.
.pair_sum <- function(x) {
    n <- length(x)
    if (n == 0) return(0)
    if (n <= 128) return(.sum_runs(x,n))
    mid <- (n %/% 16L)*8L
    .pair_sum(x[seq_len(mid)]) + .pair_sum(x[(mid+1):n])
}
.weighted <- function(x,w) .pair_sum(x*w)/.pair_sum(w)

# Compute slopes first to preserve the reference order of operations.
.interpolate <- function(grid, pred, x) {
    i <- findInterval(x,grid)
    j <- .clip(i,1L,length(grid)-1L)
    slope <- diff(pred)/diff(grid)
    out <- pred[j]+slope[j]*(x-grid[j])
    out[i == 0] <- pred[1]
    out[i == length(grid)] <- pred[length(grid)]
    out
}

# Sum the contiguous run axis in eight lanes, matching the v7 reductions.
.sum_runs <- function(x, n) {
    x[is.na(x)] <- 0
    a <- matrix(x, n)
    if (n > 128) {
        mid <- (n %/% 16L)*8L
        return(.sum_runs(a[seq_len(mid),,drop=FALSE],mid) +
               .sum_runs(a[(mid+1):n,,drop=FALSE],n-mid))
    }
    if (n < 8) return(Reduce("+", lapply(seq_len(n), function(i) a[i, ])))
    lane <- a[1:8, , drop = FALSE]
    for (j in seq_len(n %/% 8 - 1L))
        lane <- lane + a[j * 8 + 1:8, , drop = FALSE]
    pair <- lane[c(1,3,5,7), , drop = FALSE] + lane[c(2,4,6,8), , drop = FALSE]
    s <- (pair[1, ] + pair[2, ]) + (pair[3, ] + pair[4, ])
    for (j in seq_len(n %% 8)) s <- s + a[n - n %% 8 + j, ]
    s
}

.model <- function(design, contrast, group, n, data, grp, design_matrix) {
    if (!is.null(grp)) {
        if (!is.null(group)) stop("Supply only one of group and grp")
        group <- grp
    }
    if (!is.null(design_matrix)) {
        if (!is.null(design)) stop("Supply only one of design and design_matrix")
        design <- design_matrix
    }
    if (inherits(design, "formula")) {
        if (length(design) != 2L || !is.data.frame(data) || nrow(data) != n)
            stop("Use a one-sided formula and supply data with one row per run")
        frame <- stats::model.frame(design, data, na.action = stats::na.fail)
        design <- stats::model.matrix(attr(frame, "terms"), frame)
    }
    if (is.null(design)) {
        if (is.factor(group) || is.character(group)) group <- as.integer(factor(group)) - 1L
        if (!is.null(contrast) || n < 3 || length(group) != n || !is.null(dim(group)) ||
            !setequal(group, c(0, 1))) stop("Supply two populated groups or a design and contrast")
        g <- as.double(group)
        return(list(X = rep(1, n), p = 1L, v = g - mean(g), two = TRUE, g = g, design=cbind(1,g), contrast=c(0,1)))
    }
    if (is.character(contrast)) {
        cols <- colnames(design)
        if (length(contrast) != 1L || is.na(contrast) || is.null(cols) || anyDuplicated(cols))
            stop("Named contrasts require a single string and unique design column names")
        key <- trimws(contrast)
        terms <- if (key %in% cols) key else trimws(strsplit(key, "-", fixed = TRUE)[[1]])
        if (!length(terms) || length(terms) > 2L || endsWith(key, "-") ||
            any(!nzchar(terms)) || !all(terms %in% cols) || anyDuplicated(terms))
            stop("Use one design column or a difference of two distinct columns")
        contrast <- numeric(length(cols))
        contrast[match(terms, cols)] <- c(1, -1)[seq_along(terms)]
    }
    stopifnot(is.matrix(design), is.numeric(design), nrow(design) == n,
              all(is.finite(design)), is.numeric(contrast), length(contrast) == ncol(design),
              all(is.finite(contrast)), sum(contrast^2) > 1e-24)
    a <- .Call("iceman_canonical_glm_reparam", .flat(design), as.double(contrast), n,
               ncol(design), PACKAGE = "iceman")
    p <- a$p_null
    x <- a$X_null[seq_len(n*p)]
    v <- a$v_contrast
    two <- p == 1L && all(abs(x - 1) <= 1e-11) && abs(diff(range(v)) - 1) <= 1e-11 &&
        all(pmin(abs(v - min(v)), abs(v - max(v))) <= 1e-11)
    list(X = x, p = p, v = v, two = two, g = as.double(v > if (two) mean(range(v)) else 0),
         design=design,contrast=contrast)
}

.cols_have_obs <- function(y) {
    m <- nrow(y)
    n <- ncol(y)
    has <- logical(n)
    for (start in seq.int(1L, m, by = 256L)) {
        stop_i <- min(m, start + 255L)
        has <- has | (colSums(is.finite(y[start:stop_i, , drop = FALSE])) > 0L)
        if (all(has)) break
    }
    has
}

.canon_ids <- function(ids) {
    if (is.factor(ids)) ids <- as.character(ids)
    if (is.character(ids)) ids <- enc2utf8(ids)
    ids
}

.canonical_run_order <- function(y, ids, relative = FALSE) {
    ids <- .canon_ids(ids)
    n <- ncol(y)
    perm <- seq_len(n)
    starts <- perm == 1L
    origin <- rep(NA_real_, n)
    id_ord <- order(ids, method = "radix")
    rl <- rle(unname(ids[id_ord]))
    en <- cumsum(rl$lengths)
    st <- en - rl$lengths + 1L
    for (g in seq_along(rl$lengths)) {
        len <- rl$lengths[g]
        grp_rows <- id_ord[st[g]:en[g]]
        if (len == 1L) {
            blk <- y[grp_rows, , drop = FALSE]
        } else {
            blk <- y[grp_rows, , drop = FALSE]
            for (j in seq_len(n)) blk[, j] <- sort(blk[, j], decreasing = TRUE, na.last = TRUE)
        }
        for (r in seq_len(len)) {
            ix <- which(!starts | c(!starts[-1L], FALSE))
            if (!length(ix)) return(perm)
            group <- cumsum(starts)[ix]
            cols <- perm[ix]
            v <- blk[r, cols]
            if (relative) {
                new <- is.na(origin[cols])
                origin[cols[new]] <- v[new]
                v <- v - origin[cols]
            }
            v[is.na(v)] <- Inf
            o <- order(group, v, method = "radix")
            perm[ix] <- perm[ix[o]]
            v <- v[o]
            starts[ix[-1L]] <- starts[ix[-1L]] | v[-1L] != v[-length(v)]
            if (all(starts)) return(perm)
        }
    }
    perm
}

.canonical_row_order <- function(y, ids, row_idx = NULL, perm = NULL) {
    ids <- .canon_ids(ids)
    ord <- order(ids, method = "radix")
    rl <- rle(unname(ids[ord]))
    if (all(rl$lengths == 1L)) return(ord)
    en <- cumsum(rl$lengths)
    st <- en - rl$lengths + 1L
    n <- if (is.null(perm)) ncol(y) else length(perm)
    for (g in which(rl$lengths > 1L)) {
        s <- st[g]
        c_len <- rl$lengths[g]
        sub <- ord[s:(s + c_len - 1L)]
        starts <- seq_len(c_len) == 1L
        for (j in seq_len(n)) {
            ix <- which(!starts | c(!starts[-1L], FALSE))
            if (!length(ix)) break
            grp_k <- cumsum(starts)[ix]
            col_j <- if (is.null(perm)) j else perm[j]
            src <- if (is.null(row_idx)) sub[ix] else row_idx[sub[ix]]
            v <- y[src, col_j]
            v[is.na(v)] <- Inf
            loc <- order(grp_k, v, method = "radix")
            sub[ix] <- sub[ix[loc]]
            v <- v[loc]
            starts[ix[-1L]] <- starts[ix[-1L]] | (v[-1L] != v[-length(v)])
            if (all(starts)) break
        }
        ord[s:(s + c_len - 1L)] <- sub
    }
    ord
}

# Refine only runs with identical prefixes. Treat NA and NaN as one last key.
.run_order <- function(y, relative=FALSE) {
    perm <- seq_len(ncol(y))
    starts <- perm == 1L
    origin <- rep(NA_real_, ncol(y))
    for (i in seq_len(nrow(y))) {
        ix <- which(!starts | c(!starts[-1L], FALSE))
        if (!length(ix)) break
        group <- cumsum(starts)[ix]
        cols <- perm[ix]
        v <- y[i,cols]
        if (relative) {
            # Quotas in the streaming detection fit depend on run order.
            new <- is.na(origin[cols])
            origin[cols[new]] <- v[new]
            v <- v-origin[cols]
        }
        v[is.na(v)] <- Inf
        o <- order(group, v, method="radix")
        perm[ix] <- perm[ix[o]]
        v <- v[o]
        starts[ix[-1L]] <- starts[ix[-1L]] | v[-1L] != v[-length(v)]
    }
    perm
}

.normalise <- function(y, st, en, m, g, n, mode, frac, centred = NULL, model = NULL) {
    # Estimate shifts on site-minus-host residuals, using post-pooling counts.
    # Apply them to physical intensities for DPC and the likelihood.
    target <- y
    joint <- !is.null(centred) && mode != "none"
    if (joint) {
        target <- y - .flat(centred[rep(seq_len(g),en-st),,drop=FALSE])
        if (!any(is.finite(target))) mode <- "none"
    }
    profiles <- function(z) .Call("iceman_prelim_profiles", z, st, en, m, g, n,
                                  PACKAGE = "iceman")$P0
    if (mode == "none") return(list(y = y, cell = 0, shift = numeric(n), P = profiles(y)))
    if (n > 128L && mode %in% c("auto", "oof_shorth") && !is.null(model)) {
        x <- cbind(matrix(model$X, n, model$p, byrow=TRUE), model$v)
        z <- .Call("iceman_pairwise_mode_sync", profiles(target), en-st, g, n,
                   if (frac > 0) frac else .35, .flat(x), ncol(x), PACKAGE="iceman")$shifts
        y <- y-z
        return(list(y=y, cell=z, shift=z, P=profiles(y)))
    }
    if (mode %in% c("auto", "oof_shorth", "shorth_ion", "shorth_ion_force")) {
        a <- if (mode %in% c("auto", "oof_shorth"))
            .Call("iceman_oof_shorth_sync", target, st, en, m, g, n, frac, PACKAGE = "iceman") else
            .Call("iceman_smooth_shorth_sync", target, st, en, m, g, n,
                  mode == "shorth_ion_force", PACKAGE = "iceman")
        y <- if (joint) y-a$cell_shifts else a$Y_norm
        return(list(y = y, cell = a$cell_shifts, P = profiles(y),
                    shift = rowMeans(matrix(a$cell_shifts, n))))
    }
    P <- profiles(target)
    if (mode == "global") {
        z <- .Call("iceman_pairwise_mode_sync", P, en-st, g, n, NULL, NULL, NULL, PACKAGE = "iceman")$shifts
        return(list(y = y-z, cell = z, shift = z, P = if (joint) profiles(y-z) else P-z))
    }
    if (mode == "stratified") {
        a <- .Call("iceman_stratified_mode_sync", target, P, st, en, m, g, n, PACKAGE = "iceman")
        y <- y - a$cell_shifts
        return(list(y = y, cell = a$cell_shifts, shift = a$mean_shifts, P = profiles(y)))
    }
    stop("Unknown normalisation mode")
}

.ion_variance <- function(y, st, en, m, g, n, qc, cf, d, soft, cross, floor_k1, host, edf=1) {
    r <- .Call("iceman_ion_medpolish_resid", y, st, en, m, g, n, PACKAGE = "iceman")
    if (all(en-st == 1)) return(list(s = numeric(as.double(m)*n), prior = numeric(m)))
    ss <- r$ion_ss * edf
    df <- r$ion_df
    a <- .Call("iceman_fit_ion_var_prior", y, ss, df, qc, m, n, st, en, g, floor_k1, PACKAGE = "iceman")
    if (a$n_valid < 50) {
        if (host) return(list(s=rep(.09,as.double(m)*n),prior=rep(.09,m)))
        valid <- is.finite(ss) & ss > 1e-8 & df >= 1
        if (any(valid)) med <- stats::median(ss[valid]) else {
            rv <- apply(matrix(y, n), 2, stats::var, na.rm = TRUE)
            med <- if (any(is.finite(rv))) stats::median(rv, na.rm = TRUE)/2 else 0.09
        }
        med <- .clip(med, 1e-3, 2)
        s <- ifelse(is.finite(ss) & df > 0, (8*med + df*ss)/(8+df), med)
        return(list(s = rep(.clip(s, 1e-4, 4), each = n), prior = rep(med, m)))
    }
    if (soft) {
        Y <- matrix(y, n)
        for (i in which(en-st >= 2)) {
            rows <- (st[i]+1):en[i]
            for (u in rows[df[rows] > 0]) for (v in rows[df[rows] <= 0]) {
                x <- Y[,u]
                z <- Y[,v]
                if (identical(is.finite(x), is.finite(z)) &&
                    all(abs(x-z) <= .002 + 5e-9*(abs(x)+abs(z)), na.rm = TRUE)) {
                    ss[v] <- ss[u]
                    df[v] <- df[u]
                }
            }
        }
    }
    prior <- a$s0_geom
    base <- rep(ifelse(is.finite(ss) & df > 0, (8*prior + df*ss)/(8+df),
                       .clip(prior*a$jensen_mult, 1e-4, 4)), each = n)
    if (!d) return(list(s = base, prior = prior))
    b <- .Call("iceman_fit_cell_var_oof", y, a$im_safe, base, r$cell_resid, r$cell_df_scale,
               cf, st, en, m, g, n, d, cross, floor_k1, PACKAGE = "iceman")
    if (b$applied) {
        mult <- ifelse(is.finite(y), b$sig2_cell/pmax(base, 1e-12), NA_real_)
        prior <- .clip(prior*.pos(colMeans(matrix(mult, n), na.rm = TRUE), 1), 1e-4, 6)
    }
    list(s = b$sig2_cell, prior = prior)
}

.dispersion <- function(h, model, n) {
    obs <- colSums(matrix(h$obs_runs != 0, n))
    ok <- h$k_eff >= 3 & obs >= max(n-1,4)
    if (sum(ok) < 20) ok <- h$k_eff >= 2 & obs >= max(n-2,2)
    if (n > 32 && sum(ok) < 10) ok <- h$k_eff >= 2 & obs >= max(ceiling(n/2),8)
    if (sum(ok) < 10) return(.15)
    eta <- t(matrix(h$eta_obs, n))
    full <- ok & obs == n
    if (!model$two && (model$p >= 2 || !is.null(model$frame)) && sum(full) >= 10) {
        x <- if (is.null(model$frame)) matrix(model$X,n,byrow=TRUE) else model$frame
        s <- svd(x, nv = 0)
        rank <- sum(s$d > 1e-10*max(s$d[1], 1e-12))
        if (rank && n-rank >= 2) {
            q <- s$u[,seq_len(rank),drop=FALSE]
            e <- eta[full,,drop=FALSE]
            e <- e - tcrossprod(e %*% q,q)
            return(.quant(rowSums(e^2)/(n-rank), .25))
        }
    }
    # Match the contiguous nanvar reduction and linear quartile interpolation.
    # A one-ulp change here propagates through the clinical taper and prior.
    e <- t(eta[ok,,drop=FALSE])
    mu <- .sum_runs(e,n)/obs[ok]
    v <- sort(.sum_runs((e-rep(mu,each=n))^2,n)/(obs[ok]-1))
    h <- (length(v)-1)/4
    i <- floor(h)+1
    frac <- h-floor(h)
    step <- v[i+1]-v[i]
    if (frac < .5) v[i]+frac*step else v[i+1]-(1-frac)*step
}

# The last 64 rows of a blocked protein hold index/value pairs.
.scale_csr <- function(w,g,n,scale) {
    off <- w[seq_len(g+1)]
    scale <- rep_len(scale,n)
    for (i in seq_len(g)) {
        begin <- g+1+off[i]*n
        end <- g+1+off[i+1]*n
        if ((off[i+1]-off[i])%%3==0) {
            end <- end-64*n
            val <- end+2*seq_len(32*n)
            col <- w[val-1]
            w[val] <- w[val]*rep(scale,each=32)*scale[pmax(1,col)]
        }
        idx <- (begin+1):end
        w[idx] <- w[idx]*scale
        idx <- begin+seq_len(n)
        w[idx] <- w[idx]*scale
    }
    w
}

# Refit only disconnected proteins, replacing complete blocks of outputs.
.bridge_ties <- function(h, y, s, prior, st, en, grp, n, polish, taper) {
    keep <- h$keep_ion > 0
    w <- 1/h$keep_ion[keep]
    a <- h$alpha_ion[keep]
    v <- if (sum(w) >= 50)
        .clip(.weighted((a-.weighted(a,w))^2,w), 1.5, 6) else 3
    v <- .clip(v/max(taper,.25), 1.5, 12)
    for (i in which(h$huber_status == 1 & en-st >= 2)) {
        rows <- (st[i]+1):en[i]
        cells <- (as.double(st[i])*n+1):(as.double(en[i])*n)
        k <- length(rows)
        z <- .Call("iceman_huber_schur", y[cells], s[cells], prior[rows], 0L, k,
                   grp, k, 1L, n, polish, v, if(n>128 && length(h$V_tech_full)!=as.double(length(st))*n*n) -1L else n, PACKAGE = "iceman")
        if (z$huber_status != 0L)
            stop("Schur bridge refit failed for protein ", i, " (status ", z$huber_status, ")")
        for (key in names(z)) {
            if (n>128 && key %in% c("V_tech_full","U_xi") && length(z[[key]])!=as.double(n)*n) {
                off <- length(st)+1+h[[key]][i]*n
                h[[key]][off+seq_len(length(z[[key]])-2)] <- z[[key]][-c(1,2)]
                next
            }
            width <- length(z[[key]])
            j <- if (key %in% c("alpha_ion","keep_ion")) rows else (i-1)*width+seq_len(width)
            h[[key]][j] <- z[[key]]
        }
    }
    h$bridge_var <- v
    h
}

# Optional third variance stratum, estimated from low-dispersion anchors.
.third <- function(h, ave, sd, counts, group, prob) {
    pc <- h$ms_pc_raw
    pw <- h$ms_pw_raw
    c0 <- h$c_omega
    ok <- is.finite(pc) & is.finite(pw) & is.finite(c0) & pc > 1e-12 & pw > 1e-12 &
        c0 > 1e-12 & h$df_pc >= 1 & h$df_pw >= 1 & is.finite(ave) & is.finite(sd)
    ok[is.na(ok)] <- FALSE
    anc <- rep(FALSE, length(ok))
    if (sum(ok) >= 40) {
        edges <- .quant(ave[ok], (0:4)/4)
        for (i in 1:4) {
            bin <- ok & ave >= edges[i] & ave <= edges[i+1] + (if (i == 4) 1e-9 else -1e-12)
            if (sum(bin) >= 10) anc <- anc | (bin & sd <= .quant(sd[bin],prob))
        }
    }
    if (sum(anc) < 30) anc <- ok
    if (sum(anc) < 30) return(NULL)
    bias <- function(x) .Call("iceman_digamma_vec", x, length(x), PACKAGE = "iceman")$out - log(x)
    variance <- function(x) .Call("iceman_trigamma_vec", x, length(x), PACKAGE = "iceman")$out
    a <- h$df_pc[anc]/2
    b <- h$df_pw[anc]/2
    v <- variance(a)+variance(b)
    y <- log(pc[anc]/pw[anc]) - (bias(a)-bias(b))
    winsor <- function(x) .clip(x, .quant(x,.02), .quant(x,.98))
    z <- winsor(y/sqrt(v))
    if (mean(z) < .12 || mean(z)*sqrt(length(z))/max(stats::sd(z),1e-6) < 4) return(NULL)
    w <- 1/pmax(v, 1e-6)
    centre <- .weighted(c0[anc],w)
    mu <- if (sum(anc) >= 80) {
        fit <- .Call("iceman_fit_smooth_trend_1d", ave[anc], winsor(y), w, sum(anc),
                     PACKAGE = "iceman")
        .interpolate(fit$grid64, fit$pred64, ifelse(is.finite(ave),ave,stats::median(ave[anc])))
    } else rep(.weighted(winsor(y),w), length(ok))
    rho <- pmax(0,(.Call("iceman_trend_exp", mu, PACKAGE = "iceman")-1)/max(centre,1e-12))
    n <- length(group)
    leak <- (2*sum(group)*sum(!group)/(n*(n-1)))*((counts-1)/counts)
    list(scale = 1/(1+leak*rho), rho = rho)
}

.residuals <- function(h, model, counts, n, g, third, prob, adj) {
    group <- model$g > .5
    obs <- adj$obs_runs > 0
    na <- colSums(matrix(obs & group, n))
    nb <- colSums(matrix(obs & !group, n))
    eta <- adj$eta_obs
    ave <- .sum_runs(h$eta_obs,n)/colSums(matrix(is.finite(h$eta_obs),n))
    mult <- ifelse(h$df_int >= 1, (8+h$df_int*pmax(h$phi_int,1))/(8+h$df_int), 1)
    project <- function(w, seen = adj$obs_runs) .Call("iceman_compute_2group_resid_tech_var", w$W_tech, w$w_diag,
                                  seen, as.integer(group), g, n, PACKAGE = "iceman")
    scale <- function(x, rho = NULL) .Call("iceman_scale_or_blend_w_tech", h$V_tech_full,
        h$v_tech_diag, if (!is.null(rho)) h$U_xi, h$obs_runs, x, rho, g, n, h$iso_factors, NULL, PACKAGE = "iceman")
    pc <- NULL
    if (is.null(h$V_tech_full)) {
        w <- list(W_tech=NULL, w_diag=NULL)
        blind <- numeric(g)
    } else if (all(counts == 1)) {
        w <- list(W_tech = numeric(length(h$V_tech_full)), w_diag = ifelse(h$obs_runs>0,0,NaN))
        if(n>128 && length(w$W_tech)!=as.double(g)*n*n) w$W_tech[seq_len(g+1)] <- h$V_tech_full[seq_len(g+1)]
        blind <- numeric(g)
    } else {
        w <- scale(mult)
        blind <- project(w,h$obs_runs)$v_tech_sym
        if (third && model$two) {
            centre <- .sum_runs(eta,n)/(na+nb)
            sd <- sqrt(.sum_runs((eta-rep(centre,each=n))^2,n)/(na+nb))
            pc <- .third(h, ave, sd, counts, group, prob)
            if (!is.null(pc)) w <- scale(pc$scale, pc$rho)
        }
    }
    if (model$two) {
        r <- if (is.null(w$W_tech))
            list(v_tech_rep=blind, v_tech_sym=blind, v_tech_hc2=blind) else project(w)
        ss <- function(mask, k) {
            x <- eta
            x[!mask] <- NaN
            .sum_runs((x-rep(.sum_runs(x,n)/k,each=n))^2,n)
        }
        sa <- ss(group,na)
        sb <- ss(!group,nb)
        df <- pmax(na-1,0)+pmax(nb-1,0)
        r$df_rep <- df
        r$s2_rep <- ifelse(df >= 1, (sa+sb)/pmax(df,1), NaN)
        r$is_obs_estimable <- na >= 1 & nb >= 1
        r$b2_hc2 <- na >= 2 & nb >= 2
        va <- ifelse(na >= 2, sa/pmax(na-1,1), 0)/pmax(na,1)
        vb <- ifelse(nb >= 2, sb/pmax(nb-1,1), 0)/pmax(nb,1)
        r$vhc2 <- va+vb
        r$vols <- 1/pmax(na,1)+1/pmax(nb,1)
        den <- va^2/pmax(na-1,1)+vb^2/pmax(nb-1,1)
        r$satt <- ifelse(r$b2_hc2 & den > 1e-24, .clip(r$vhc2^2/pmax(den,1e-24),1,df),df)
    } else {
        W <- w$W_tech
        wd <- w$w_diag
        if (!is.null(model$scale)) {
            width <- length(W)/(as.double(g)*n)
            if (width == n) W <- W*as.double(outer(model$scale,model$scale)) else W <- .scale_csr(W,g,n,model$scale)
            wd <- wd*model$scale^2
        }
        r <- .Call("iceman_compute_glm_resid_tech_var", eta, W, wd,
            adj$obs_runs, model$X, model$p, model$v, g, n, PACKAGE = "iceman")
        r$is_obs_estimable <- as.logical(r$is_obs_estimable)
        r$b2_hc2 <- as.logical(r$b2_hc2)
    }
    c(r, w, list(ave = ave, na = na, nb = nb, blind = .pos(blind), mult = mult, pc = pc,
                 floor = if (is.null(pc)) .85 else .75))
}

.posterior <- function(r, eb, tech, rho, rho_vec, high, two, vo, floor_tau, v2_core) {
    df <- r$df_rep
    d <- eb$d0_eff
    s <- r$s2_rep
    gam <- eb$scalars6[5]
    valid <- is.finite(s) & df >= 1
    i <- which(valid & (high > 0 | !r$is_obs_estimable) & s > 1.5*eb$sigma0)
    threshold <- .01+.04*high
    if (length(i)) {
        p <- vapply(i, function(j) .Call("iceman_f_sf_vec", s[j]/eb$sigma0[j], df[j],
                        eb$d0_base[j], 1L, PACKAGE = "iceman")$p, numeric(1))
        cand <- eb$d0_base[i]*.clip(1/(1+sqrt(threshold/pmax(p,1e-15))),.01,1)
        if (high > 0) cand <- pmin(cand,d[i])
        d[i] <- ifelse(p < threshold, cand, d[i])
    }
    if (!is.null(rho_vec))
        d <- d*pmax((1-.clip((rho_vec-rho)/max(.95-rho,.05),0,1))^2,.01)
    hom <- ifelse(valid,(d*eb$sigma0+df*s)/(d+df),eb$sigma0)
    vt <- .pos(tech)
    vh <- .pos(r$v_tech_hc2,vt)
    if (v2_core) {
        bf <- if (two) df else r$df_bf
        satt <- if (two) r$satt else df
        x <- cbind(df,bf,r$b2_hc2,r$na,r$nb,satt,d,eb$sigma0,eb$tau0_sq,s,
                   r$vhc2/pmax(r$vols,1e-12),vt,vh,vo$rep,vo$hc,hom)
        z <- matrix(.Call("ice_hc_c",length(df),two,high,gam,floor_tau,
                          .flat(x),PACKAGE="iceman")$post,ncol=3)
        return(list(s=z[,1],tau=z[,2],df=z[,3]+d,d=d,gam=gam))
    }
    hc <- (d*(eb$tau0_sq+gam*vh+vo$hc)+df*(r$vhc2/pmax(r$vols,1e-12)))/pmax(d+df,1e-12)
    tau <- function(x,t,v) pmin(x,pmax(x-gam*t-v,pmax(eb$tau0_sq*.25,floor_tau)))
    t0 <- tau(hom,vt,vo$rep)
    b <- r$b2_hc2
    if (two && high > 0) {
        rel <- ifelse(b & r$na != r$nb, (hc-hom)/pmax(hom,1e-12), 0)
        u <- .clip((rel-1e-6)/.05,0,1)
        df <- df - high*(u*u*(3-2*u))*(df-r$satt)
    }
    list(tau = ifelse(b,pmax(t0,tau(hc,vh,vo$hc)),t0), s = ifelse(b,pmax(hom,hc),hom),
         df = df+d, d = d, gam = gam)
}

# Gauss-Hermite nodes for a standard normal and normalised log weights.
.gh_z <- c(-6.6308781983931295, -5.472225705949343, -4.492955302520012, -3.6008736241715487,
           -2.760245047630702, -1.9519803457163336, -1.1638291005549648, -.3867606045005574)
.gh_z <- c(.gh_z, -rev(.gh_z))
.gh_w <- c(-22.621843735297293, -15.848470719591083, -11.08765562744474, -7.55023800234077,
           -4.924420313983548, -3.051567395833779, -1.8430209362213679, -1.2497776047982965)
.gh_w <- c(.gh_w, rev(.gh_w))

.prepare <- function(Y,protein_id,model,normalize_mode,ion_qc,cell_spec_features,
                     enforce_k1_var_floor,pw_shorth_frac,host=FALSE,ion_cscore=NULL,
                     Q_sub_raw=NULL,decoy_mu=NULL,decoy_var=NULL,anchor_kappa=1.3,
                     cross_fit_cell_var=TRUE,use_3stratum=FALSE,t_df_polish=0,cov_mode="base4",
                     offset=NULL,variance=NULL,alignment="auto",centre=TRUE,paired=FALSE,
                     guard="off",rt=NULL,im=NULL,charge=NULL,io=NULL,plex=NULL,ortho=FALSE,plain=FALSE,
                     canon_rows=TRUE) {
    stopifnot(length(pw_shorth_frac)==1, pw_shorth_frac>=0, pw_shorth_frac<=1)
    stopifnot(is.matrix(Y), is.numeric(Y), !any(is.infinite(Y)),
              ncol(Y) >= 2, ncol(Y) <= .MAX_N_LIMIT, length(protein_id) == nrow(Y),
              is.null(dim(protein_id)), !anyNA(protein_id),
              normalize_mode %in% c("auto","none","oof_shorth","global","stratified",
                                    "shorth_ion","shorth_ion_force"),
              cov_mode %in% c("base4","struct_qc"))
    n <- ncol(Y)
    if (is.factor(protein_id)) protein_id <- as.character(protein_id)
    soft <- !is.null(Q_sub_raw)
    stopifnot(soft == !is.null(decoy_mu), soft == !is.null(decoy_var))
    hard <- Y
    if (soft) {
        stopifnot(identical(dim(Y),dim(Q_sub_raw)), all(Q_sub_raw >= 0 & Q_sub_raw < 1),
                  length(decoy_mu) == n, length(decoy_var) == n, all(is.finite(decoy_mu)),
                  all(is.finite(decoy_var)), all(decoy_var > 1e-6))
        hard[Q_sub_raw > 0] <- NaN
    }
    rows <- which(rowSums(is.finite(hard)) > 0)
    if (!length(rows)) stop("No finite hard-threshold intensities remain")
    if (is.character(protein_id)) protein_id <- enc2utf8(protein_id)
    if (canon_rows) {
        rows <- rows[.canonical_row_order(Y, protein_id[rows], row_idx = rows)]
    } else {
        rows <- rows[order(protein_id[rows], method = "radix")]
    }
    ids <- rle(unname(protein_id[rows]))
    g <- length(ids$values)
    en <- cumsum(ids$lengths)
    vector_input <- function(x) {
        if (is.null(x)) return(NULL)
        stopifnot(length(x) == nrow(Y), is.null(dim(x)), !any(is.infinite(x)))
        as.double(x[rows])
    }
    d <- 0L
    cf <- NULL
    cell_spec_features <- .cell_features(cell_spec_features,Y)
    if (!is.null(cell_spec_features)) {
        shape <- dim(cell_spec_features)
        stopifnot(length(shape) == 3, identical(shape[1:2],dim(Y)), shape[3] %in% 1:31,
                  !any(is.infinite(cell_spec_features)))
        d <- shape[3]
        cf <- as.double(aperm(cell_spec_features[rows,,,drop = FALSE],3:1))
    }
    shock <- numeric(n+10L)
    shock[6] <- 1
    mode <- match(guard,c("off","auto","on"))-1L
    stopifnot(length(mode)==1L,!is.na(mode))
    coord <- function(x) if(is.null(x)) rep(NaN,length(rows)) else vector_input(x)
    if (!host && canon_rows && g < length(rows) && n >= 6L && n <= 256L) {
        meta <- if(mode && !is.null(c(rt,im,charge))) c(coord(rt),coord(im),coord(charge))
        a <- .Call("ice_wposs_c",length(rows),g,n,mode,en-ids$lengths,en,
                   .flat(hard[rows,,drop=FALSE]),meta,PACKAGE="iceman")
        shock <- a$diag
        if (shock[5] || mode==2L) {
            psi <- matrix(a$psi,ncol=n,byrow=TRUE)
            Y[rows,] <- Y[rows,,drop=FALSE]-psi
            hard[rows,] <- hard[rows,,drop=FALSE]-psi
        }
    }
    iso <- list(kappa=0)
    if (!is.null(io)) {
        prepared <- is.list(io)
        x <- if(prepared) io$iota else io
        if(is.null(dim(x)) && length(x)==nrow(Y)) x <- matrix(x,nrow(Y),n)
        stopifnot(identical(dim(x),dim(Y)))
        if (any(is.finite(x) & (x < -1e-6 | x > 1 + 1e-6)))
            stop("isolation_interference must be a fraction in [0, 1]; divide percentage values by 100")
        if (any(is.finite(Y) & !is.finite(x)))
            stop("IsoPure iota must be finite on observed cells")
        x <- .clip(x[rows,,drop=FALSE],0,1)
        x[!is.finite(x)] <- 0
        if(any(x>0) || (prepared && any(io$floor>0))) {
            if(is.null(plex)) plex <- integer(n)
            stopifnot(length(plex)==n,!anyNA(plex))
            plex <- match(plex,sort(unique(plex),method="radix"))-1L
            if(prepared && !is.null(io$kappa)) {
                if (io$kappa>0) .validate_iso_covariance(io$omega,io$mode,plex)
                iso <- list(kappa=io$kappa,background=.flat(io$background[rows,,drop=FALSE]),
                            omega=.flat(io$omega))
                if(n>128 && max(tabulate(plex+1L))<=32 && ncol(io$omega)==n) {
                    om <- matrix(0,n,32)
                    for (idx in split(seq_len(n),plex))
                        om[idx,seq_along(idx)] <- io$omega[idx,idx]
                    iso$omega <- .flat(om)
                }
            } else iso <- .Call("ice_iso_prepare_c",length(rows),g,n,en-ids$lengths,en,
                plex,.flat(hard[rows,,drop=FALSE]),.flat(x),coord(rt),NULL,PACKAGE="iceman")
            if(iso$kappa>0) {
                field <- function(key,default) {
                    v <- if(prepared) io[[key]]
                    if(is.null(v)) return(rep(default,length(x)))
                    .flat(v[rows,,drop=FALSE])
                }
                fac <- if(prepared && !is.null(io$m_eff))
                    sqrt(2.5/pmax(1,field("m_eff",2.5))) else field("scale",1)
                floor <- field("floor",0)
                stopifnot(all(is.finite(fac)&fac>0),all(floor>=0&floor<=1))
                if(prepared) iso$mode <- io$mode
                aux <- rbind(pmin(.88,.flat(x)*iso$kappa+floor),iso$background,fac)
                if(d) aux <- rbind(matrix(cf,nrow=d),aux)
                cf <- as.double(aux)
            }
        }
    }
    pool_d <- d+3L*(iso$kappa>0)
    off <- .align_offsets(offset,variance,alignment,rows,ids$lengths,nrow(Y),n,model,centre)
    pool <- .Call("iceman_pool_and_collinearity", .flat(Y[rows,,drop=FALSE]),
        .flat(hard[rows,,drop=FALSE]), en-ids$lengths, en, vector_input(ion_qc), cf, pool_d,
        vector_input(ion_cscore), if (soft) .flat(Q_sub_raw[rows,,drop=FALSE]),
        length(rows), g, n, PACKAGE = "iceman")
    m <- pool$M_new
    if (iso$kappa>0) {
        pooled <- matrix(pool$cf,nrow=pool_d)
        iso$aux <- as.double(pooled[d+1:2,seq_len(as.double(m)*n),drop=FALSE])
        pool$cf <- as.double(pooled[seq_len(d),,drop=FALSE])
        iso$fac <- as.double(pooled[d+3,seq_len(as.double(m)*n)])
        iso$plex <- plex
    }
    st <- pool$starts
    en <- pool$ends
    counts <- en-st
    k1 <- all(counts == 1)
    cells <- seq_len(as.double(m)*n)
    hard <- pool$Y_hard[cells]
    # Remove the arbitrary loading origin before computing incomplete profiles.
    if (ortho && normalize_mode %in% c("auto","oof_shorth") && is.null(offset) &&
        !soft && is.null(io) && (guard == "off" || n > 256L)) {
        centre_run <- apply(matrix(hard, n), 1L, stats::median, na.rm=TRUE)
        centre_run[!is.finite(centre_run)] <- 0
        hard <- hard - centre_run
    }
    norm <- .normalise(hard, st, en, m, g, n, normalize_mode, pw_shorth_frac,
                       if (!paired) off$centred, if (ortho) model)
    off$centred <- NULL
    y <- norm$y
    dpc <- if (!host) .Call("iceman_fit_dpc_12start", y, st, en, norm$P, m, g, n, anchor_kappa,
                 PACKAGE = "iceman")
    ion <- .ion_variance(y, st, en, m, g, n, pool$qc[seq_len(m)], pool$cf[seq_len(as.double(m)*n*d)],
                         d, soft, cross_fit_cell_var, enforce_k1_var_floor, host, shock[6])
    grp <- if (use_3stratum && model$two && !k1) model$g
    width <- if (n <= 128) n else if (!iso$kappa) -1L else
        if(max(tabulate(plex+1L))<=32) -2L else n
    if (plain && k1 && model$two) {
        # Bound transient Schur storage and discard the zero covariance.
        size <- max(1L, 600000L %/% n)
        blocks <- lapply(seq.int(1L, g, by=size), function(i) {
            rows <- i:min(g, i+size-1L)
            cells <- (as.double(i-1L)*n+1):(as.double(max(rows))*n)
            b <- length(rows)
            z <- .Call("iceman_huber_schur", y[cells], ion$s[cells], ion$prior[rows],
                       seq_len(b)-1L, seq_len(b), NULL, b, b, n, t_df_polish, 0, -1L,
                       PACKAGE="iceman")
            z[c("V_tech_full","U_xi","v_tech_diag")] <- NULL
            z
        })
        h <- lapply(names(blocks[[1L]]), function(key)
            unlist(lapply(blocks, `[[`, key), use.names=FALSE))
        names(h) <- names(blocks[[1L]])
    } else {
        h <- .Call("iceman_huber_schur", y, ion$s, ion$prior, st, en, grp, m, g, n,
                   t_df_polish, 0, width, PACKAGE = "iceman")
    }
    list(h=h, off=off, ids=ids, g=g, m=m, n=n, st=st, en=en, counts=counts, k1=k1,
         soft=soft, cells=cells, pool=pool, norm=norm, y=y, ion=ion, dpc=dpc, grp=grp, shock=shock, iso=iso)
}

iceman_host_profiles <- function(Y, protein_id, normalize_mode = "auto", ion_qc = NULL,
                                 cell_spec_features = NULL, enforce_k1_var_floor = TRUE,
                                 pw_shorth_frac = .35) {
    a <- .prepare(Y,protein_id,NULL,normalize_mode,ion_qc,cell_spec_features,
                  enforce_k1_var_floor,pw_shorth_frac,host=TRUE)
    h <- a$h
    mult <- ifelse(h$df_int >= 1,(8+h$df_int*pmax(h$phi_int,1))/(8+h$df_int),1)
    ok <- h$obs_runs > 0
    variance <- ifelse(ok,pmax(h$v_tech_diag*rep(mult,each=a$n),0),0)
    list(protein_id=a$ids$values, offset=matrix(ifelse(ok,h$eta_obs,NaN),a$g,byrow=TRUE),
         variance=matrix(variance,a$g,byrow=TRUE))
}

.validate_iso_covariance <- function(omega, mode, plex) {
    n <- length(plex)
    dense <- is.matrix(omega) && identical(dim(omega), c(n,n))
    if (!dense && !(n>128 && max(tabulate(plex+1L))<=32 &&
                    is.matrix(omega) && identical(dim(omega),c(n,32L))))
        stop("Invalid IsoPure covariance dimensions")
    if (!is.null(mode) && length(mode)!=n) stop("Expected one IsoPure mode value per run")
    check <- function(a, scale) {
        tol <- 64*.Machine$double.eps*nrow(a)*scale
        if (any(!is.finite(a)) || max(abs(a-t(a)))>tol ||
            min(eigen(a,symmetric=TRUE,only.values=TRUE)$values) < -tol)
            stop("IsoPure omega and within-plex residual covariance must be symmetric positive semidefinite and compatible with mode")
    }
    if (dense) check(omega,max(abs(omega)))
    for (idx in split(seq_len(n),plex)) {
        block <- omega[idx,if(dense) idx else seq_along(idx),drop=FALSE]
        scale <- max(abs(block))
        if (!dense) check(block,scale)
        if (!is.null(mode)) check(block-tcrossprod(mode[idx]),scale)
    }
}

iceman_de <- function(Y, protein_id, design = NULL, contrast = NULL, group = NULL,
                      normalize_mode = "auto", cov_mode = "struct_qc",
                      ion_qc = NULL, cell_spec_features = NULL, ion_cscore = NULL,
                      Q_sub_raw = NULL, decoy_mu = NULL, decoy_var = NULL,
                      anchor_kappa = 1.3, use_ascertainment = TRUE, cross_fit_cell_var = TRUE,
                      use_3stratum = TRUE, anchor_q_3stratum = .25, bridge_ties = TRUE,
                      rho_miss_override = NULL, use_mcbky = FALSE, mcbky_min_k = 2L,
                      mcbky_eta_damp = .75, t_df_polish = 0, require_obs_estimable = FALSE,
                      enforce_k1_var_floor = TRUE, pw_shorth_frac = .35, bb_mcar_mode = TRUE,
                      protein_offset = NULL, protein_offset_var = NULL,
                      center_offset_per_site = TRUE, protein_offset_aligned_to = "auto",
                      data = NULL, grp = NULL, design_matrix = NULL, .offset_pre_normalized = FALSE,
                      v2_core = TRUE, isolation_interference = NULL, rt = NULL,
                      plex_codes = NULL, load_shock_guard = "off", im = NULL, charge = NULL,
                      ortho_multi = "auto", csva = "off", controls = NULL,
                      dpc = NULL, sigma2 = NULL, k_max = 10L, min_df_perp = 20L,
                      sample_ids = NULL, peptides = 2L, premoderated = FALSE,
                      control_mask = NULL, anchor_factors = FALSE, return_receipt_state = FALSE) {
    opts <- .anchor_options(csva, controls, control_mask, anchor_factors)
    csva <- opts$mode
    controls <- opts$controls
    .de_core(Y, protein_id, design, contrast, group, normalize_mode, cov_mode, ion_qc,
             cell_spec_features, ion_cscore, Q_sub_raw, decoy_mu, decoy_var, anchor_kappa,
             use_ascertainment, cross_fit_cell_var, use_3stratum, anchor_q_3stratum,
             bridge_ties, rho_miss_override, use_mcbky, mcbky_min_k, mcbky_eta_damp,
             t_df_polish, require_obs_estimable, enforce_k1_var_floor, pw_shorth_frac,
             bb_mcar_mode, protein_offset, protein_offset_var, center_offset_per_site,
             protein_offset_aligned_to, data, grp, design_matrix, .offset_pre_normalized,
             v2_core, isolation_interference, rt, plex_codes, load_shock_guard, im, charge,
             ortho_multi, csva, controls, dpc, sigma2, k_max, min_df_perp, sample_ids,
             peptides, premoderated, return_receipt_state=return_receipt_state)
}

.de_core <- function(Y, protein_id, design = NULL, contrast = NULL, group = NULL,
                      normalize_mode = "auto", cov_mode = "struct_qc",
                      ion_qc = NULL, cell_spec_features = NULL, ion_cscore = NULL,
                      Q_sub_raw = NULL, decoy_mu = NULL, decoy_var = NULL,
                      anchor_kappa = 1.3, use_ascertainment = TRUE, cross_fit_cell_var = TRUE,
                      use_3stratum = TRUE, anchor_q_3stratum = .25, bridge_ties = TRUE,
                      rho_miss_override = NULL, use_mcbky = FALSE, mcbky_min_k = 2L,
                      mcbky_eta_damp = .75, t_df_polish = 0, require_obs_estimable = FALSE,
                      enforce_k1_var_floor = TRUE, pw_shorth_frac = .35, bb_mcar_mode = TRUE,
                      protein_offset = NULL, protein_offset_var = NULL,
                      center_offset_per_site = TRUE, protein_offset_aligned_to = "auto",
                      data = NULL, grp = NULL, design_matrix = NULL, .offset_pre_normalized = FALSE,
                      v2_core = TRUE, isolation_interference = NULL, rt = NULL,
                      plex_codes = NULL, load_shock_guard = "off", im = NULL, charge = NULL,
                      ortho_multi = "auto", csva = "off", controls = NULL,
                      dpc = NULL, sigma2 = NULL, k_max = 10L, min_df_perp = 20L,
                      sample_ids = NULL, peptides = 2L, premoderated = FALSE, omnibus = NULL,
                      return_receipt_state = FALSE) {
    if (return_receipt_state && (!v2_core || !is.null(Q_sub_raw) ||
        !is.null(protein_offset) || !is.null(omnibus) || csva!="off"))
        stop("Use direct v2 hard-intensity DE for receipt capture")
    stopifnot(length(csva)==1, csva %in% c("off","auto","ruv","strict_orthogonal",
                                               "anchor_align","anchor_factors","pa_eb"))
    anchored <- startsWith(csva, "anchor_")
    cs_diag <- NULL
    if (csva!="off") {
        stopifnot(length(min_df_perp)==1, min_df_perp>=0, min_df_perp<=.Machine$integer.max,
                  min_df_perp==floor(min_df_perp))
        cs_dpc <- dpc
    }
    stopifnot(length(ortho_multi)==1, ortho_multi %in% c("auto","on","off"))
    stopifnot(is.matrix(Y), ncol(Y)>=2, ncol(Y)<=.MAX_N_LIMIT)
    if (v2_core && !is.null(isolation_interference)) {
        if (any(Y > 500, na.rm=TRUE)) stop("IsoPure requires log2 intensities <= 500")
        if (is.list(isolation_interference)) {
            for (key in c("omega","mode","scale","kappa","rho","m_eff","floor"))
                if (any(!is.finite(isolation_interference[[key]])))
                    stop("IsoPure ", key, " must be finite")
            bg <- isolation_interference$background
            if (!is.null(bg) && (!identical(dim(bg),dim(Y)) || any(is.finite(Y) & !is.finite(bg))))
                stop("IsoPure background must match Y and be finite on observed cells")
        }
    }
    if (any(is.infinite(Y))) stop("Y must not contain +/-Inf; encode missing observations as NA")
    if (any(is.finite(Y) & Y > 500))
        stop("Input intensities exceed 500; ICEMAN expects log2-transformed intensities (use log2_transform=TRUE for linear assays)")
    if(v2_core && is.list(isolation_interference) && !is.null(isolation_interference$feature_ids)) {
        io <- isolation_interference
        rolled <- iceman_rollup_tmt_psms(2^Y,protein_id,io$feature_ids,io$iota,
                                          plex_codes,rt,io$sn,io$kappa)
        Y <- rolled$Y
        protein_id <- rolled$protein_id
        isolation_interference <- rolled$isolation_interference
        rt <- NULL
    }
    plain <- v2_core && ncol(Y) > 256L && (load_shock_guard == "off" || ncol(Y) > 256L) &&
        is.null(ion_qc) && is.null(cell_spec_features) && is.null(ion_cscore) &&
        is.null(Q_sub_raw) && is.null(isolation_interference)
    relative <- v2_core && ncol(Y) > 128L && normalize_mode %in% c("auto","oof_shorth") &&
        (load_shock_guard == "off" || ncol(Y) > 256L) && is.null(protein_offset) && is.null(Q_sub_raw) &&
        is.null(isolation_interference)
    if (v2_core) {
        stopifnot(is.null(dim(protein_id)), length(protein_id) == nrow(Y), !anyNA(protein_id))
        perm <- .canonical_run_order(Y, protein_id, relative = relative)
        reorder_runs <- function(x) {
            if (is.null(x)) return(NULL)
            stopifnot(ncol(x) == length(perm))
            if (length(dim(x)) == 3) x[,perm,,drop=FALSE] else x[,perm,drop=FALSE]
        }
        if (is.list(isolation_interference)) {
            io <- isolation_interference
            if(is.matrix(io$iota)) io$iota <- reorder_runs(io$iota)
            for(key in c("scale","floor","m_eff")) if(!is.null(io[[key]])) {
                v <- io[[key]]
                if(is.null(dim(v))) {
                    stopifnot(length(v) %in% c(1,nrow(Y)))
                    v <- matrix(v,nrow(Y),ncol(Y))
                } else if(ncol(v)!=ncol(Y)) {
                    idx <- match(plex_codes,sort(unique(plex_codes),method="radix"))
                    stopifnot(length(idx)==ncol(Y),max(idx)==ncol(v))
                    v <- v[,idx,drop=FALSE]
                }
                stopifnot(identical(dim(v),dim(Y)))
                io[[key]] <- reorder_runs(v)
            }
            if(!is.null(io$mode)) io$mode <- as.double(io$mode[perm])
            io$background <- reorder_runs(io$background)
            if(!is.null(io$omega)) {
                if(ncol(io$omega)==length(perm)) {
                    io$omega <- io$omega[perm,perm,drop=FALSE]
                } else {
                    stopifnot(ncol(io$omega)==32,nrow(io$omega)==length(perm))
                    om <- matrix(0,length(perm),32)
                    for(idx in split(seq_along(perm),plex_codes[perm])) {
                        src <- perm[idx]
                        om[idx,seq_along(idx)] <- io$omega[src,match(src,sort(src)),drop=FALSE]
                    }
                    io$omega <- om
                }
            }
            isolation_interference <- io
        } else if(is.matrix(isolation_interference))
            isolation_interference <- reorder_runs(isolation_interference)
        if(!is.null(plex_codes)) {
            stopifnot(length(plex_codes)==length(perm))
            plex_codes <- plex_codes[perm]
        }
        Y <- reorder_runs(Y)
        if (is.matrix(design)) design <- design[perm,,drop=FALSE]
        if (is.matrix(design_matrix)) design_matrix <- design_matrix[perm,,drop=FALSE]
        if (!is.null(data)) {
            stopifnot(nrow(data)==length(perm))
            data <- data[perm,,drop=FALSE]
        }
        if (!is.null(group)) {stopifnot(length(group)==length(perm)); group <- group[perm]}
        if (!is.null(grp)) {stopifnot(length(grp)==length(perm)); grp <- grp[perm]}
        Q_sub_raw <- reorder_runs(Q_sub_raw)
        decoy_mu <- decoy_mu[perm]
        decoy_var <- decoy_var[perm]
        protein_offset <- reorder_runs(protein_offset)
        protein_offset_var <- reorder_runs(protein_offset_var)
        cell_spec_features <- if (is.list(cell_spec_features))
            lapply(cell_spec_features,reorder_runs) else reorder_runs(cell_spec_features)
    }
    multi_test <- !is.null(omnibus) && nrow(omnibus)>1L
    if (!is.null(omnibus)) {
        p <- ncol(design)
        coords <- .Call("iceman_omnibus_anchor", .flat(design), .flat(omnibus), contrast,
                        nrow(design), p, nrow(omnibus), PACKAGE="iceman")
        contrast <- coords[seq_len(p)]
        qr <- matrix(coords[-seq_len(p)], ncol=p, byrow=TRUE)
        model <- .model(qr[-nrow(qr),,drop=FALSE],qr[nrow(qr),],group,ncol(Y),data,grp,design_matrix)
        if (model$p + 1L != p) stop("Omnibus calibration lost design rank")
    } else model <- .model(design,contrast,group,ncol(Y),data,grp,design_matrix)
    ortho <- v2_core && ncol(Y) > 128L
    if (v2_core && model$two && is.null(omnibus)) {
        model$X <- rep(1, ncol(Y))
        model$v <- model$g - mean(model$g)
    }
    if (v2_core && !model$two) {
        model$X <- round(model$X*1e13)/1e13
        unit <- 10^floor(log10(max(abs(model$v))))
        model$v <- round(model$v/unit*1e13)/1e13*unit
        model$g <- as.double(model$v > 0)
    }
    if (multi_test) {
        contrast <- NULL
        model$frame <- qr[-nrow(qr),,drop=FALSE]
        model$X <- .flat(model$frame[,-p,drop=FALSE])
        model$v <- model$frame[,p]
        model$two <- FALSE
        model$g <- numeric(nrow(design))
    }
    if (is.null(omnibus)) {
        hard_chk <- Y
        if (!is.null(Q_sub_raw) && identical(dim(Q_sub_raw), dim(Y)))
            hard_chk[Q_sub_raw > 0] <- NaN
        col_has_obs <- .cols_have_obs(hard_chk)
        if (!all(col_has_obs)) {
            ident_msg <- "Contrast is not identifiable: one or more sample groups/columns have no finite observations"
            if (!any(col_has_obs)) stop(ident_msg)
            if (model$two) {
                if (!(any(col_has_obs & model$g > 0.5) && any(col_has_obs & model$g <= 0.5)))
                    stop(ident_msg)
            } else {
                v_obs <- model$v[col_has_obs]
                v_tot <- max(sqrt(sum(model$v^2)), 1e-12)
                if (model$p > 0L) {
                    x0_obs <- matrix(model$X, ncol(Y), model$p, byrow = TRUE)[col_has_obs, , drop = FALSE]
                    s_obs <- svd(x0_obs, nv = 0L)
                    keep_obs <- s_obs$d > 1e-10 * max(if (length(s_obs$d)) s_obs$d[1L] else 0, 1e-12)
                    if (any(keep_obs)) {
                        u_k <- s_obs$u[, keep_obs, drop = FALSE]
                        v_perp <- v_obs - as.double(u_k %*% crossprod(u_k, v_obs))
                    } else {
                        v_perp <- v_obs
                    }
                } else {
                    v_perp <- v_obs
                }
                if (sqrt(sum(v_perp^2)) <= 1e-8 * v_tot) stop(ident_msg)
            }
        }
    }
    a <- .prepare(Y,protein_id,model,normalize_mode,ion_qc,cell_spec_features,
                  enforce_k1_var_floor,pw_shorth_frac,FALSE,ion_cscore,Q_sub_raw,decoy_mu,
                  decoy_var,anchor_kappa,cross_fit_cell_var,use_3stratum,t_df_polish,cov_mode,
                  protein_offset,protein_offset_var,protein_offset_aligned_to,
                  center_offset_per_site,.offset_pre_normalized,
                  if(v2_core) load_shock_guard else "off",rt,im,charge,
                  if(v2_core) isolation_interference,plex_codes,ortho,plain && is.null(omnibus),
                  canon_rows = isTRUE(v2_core))
    iso <- a$iso
    h <- a$h
    ids <- a$ids
    g <- a$g
    m <- a$m
    n <- a$n
    st <- a$st
    en <- a$en
    counts <- a$counts
    k1 <- a$k1
    soft <- a$soft
    cells <- a$cells
    pool <- a$pool
    norm <- a$norm
    y <- a$y
    ion <- a$ion
    dpc <- a$dpc
    grp <- a$grp
    off <- a$off
    om <- list(meta=c(0,0))
    if(v2_core && ortho_multi!="off" && model$p>=2) {
        init <- .adjusted(h,off$mean)
        om <- .Call("ice_om_project_c",m,g,n,model$p,st,en,y,ion$s,h$obs_runs,
                    h$eta_obs,off$mean,off$var,init$obs_runs,init$eta_obs,h$V_tech_full,
                    h$phi_int,h$df_int,dpc$alpha_s,dpc$beta_s,model$X,model$v,k1,
                    PACKAGE="iceman")
    }
    q <- .dispersion(.adjusted(h,off$mean),model,n)
    u <- .clip((q-.025)/(.080-.025),0,1)
    taper <- 1-3*(u*u)+2*(u*u*u)
    u <- .clip((q-.080)/(.120-.080),0,1)
    high <- 3*(u*u)-2*(u*u*u)
    if (bridge_ties && taper > 0 && any(h$huber_status == 1))
        h <- .bridge_ties(h,y,ion$s,ion$prior,st,en,grp,n,t_df_polish,taper)
    col <- .Call("iceman_compute_collinearity_all", y, ion$s, st, en, m, g, n, PACKAGE = "iceman")
    if (iso$kappa>0) {
        idf <- .Call("iceman_ion_medpolish_resid",y,st,en,m,g,n,PACKAGE="iceman")$ion_df
        z <- .Call("curved_huber_schur_isopure_v2_c",m,g,n,st,en,iso$plex,iso$aux,
            iso$omega,pool$Y_hard[cells],y,ion$s,ion$prior,idf,h$obs_runs,h$keep_ion,
            h$huber_status,h$is_bridged,if(is.null(h$bridge_var)) 3 else h$bridge_var,
            col$rho_col,h$df_int,h$alpha_ion,h$eta_obs,h$v_tech_diag,h$V_tech_full,
            h$phi_int,iso$fac,iso$mode,PACKAGE="iceman")
        h[names(z)] <- z
        if(is.list(isolation_interference) && !is.null(isolation_interference$rho))
            h$iso_rho <- isolation_interference$rho
        h$iso_factors <- list(st,en,iso$plex,h$keep_ion,z$lever,iso$omega,z$mode)
    }
    rho <- 0
    rv <- NULL
    if (!is.null(rho_miss_override)) {
        stopifnot(length(rho_miss_override) == 1, rho_miss_override >= 0, rho_miss_override <= .95)
        rho <- rho_miss_override
    } else if (!k1) {
        mult <- ifelse(h$df_int >= 1, (8+h$df_int*pmax(h$phi_int,1))/(8+h$df_int), 1)
        vd <- ifelse(h$obs_runs > 0, h$v_tech_diag*rep(mult,each=n), NaN)
        tau <- max(q,.01)
        rho <- .Call("iceman_estimate_rho_miss_gh7", y, st, en, h$eta_obs, h$obs_runs,
            vd, h$alpha_ion, h$keep_ion, ion$s, dpc$alpha_s, dpc$beta_s, dpc$pi0_s,
            tau, m, g, n, PACKAGE = "iceman")$rho3[3]
        if (high > 0) rv <- .Call("iceman_estimate_per_prot_rho_eb", y, st, en, h$eta_obs,
            h$obs_runs, vd, h$alpha_ion, h$keep_ion, ion$s, dpc$alpha_s, dpc$beta_s,
            dpc$pi0_s, tau, rho, high, m, g, n, PACKAGE = "iceman")$rho_vec
    }
    if (v2_core && !k1) {
        polished <- .Call(if (iso$kappa>0) "ice_iso_polish_c" else "ice_polish_c", m,g,n,st,en,y,ion$s,h$obs_runs,h$v_tech_diag,
            h$keep_ion,h$k_eff,h$huber_status,h$is_bridged,
            pmax(col$rho_col, if (is.null(rv)) rho else rv),dpc$alpha_s,dpc$beta_s,
            dpc$pi0_s,h$alpha_ion,h$eta_obs,PACKAGE="iceman")
        h$alpha_ion <- polished$alpha_ion
        h$eta_obs <- polished$eta_obs
    }
    adj <- .adjusted(h,off$mean)
    if (csva!="off") {
        df_perp <- n-model$p-1L
        profiles <- matrix(adj$eta_obs,g,byrow=TRUE)
        profiles[matrix(adj$obs_runs,g,byrow=TRUE)==0] <- NA_real_
        if (csva=="ruv" && (length(controls)!=g || !all(controls %in% 0:1) ||
                            !any(controls & rowSums(is.finite(profiles))>0)))
            stop("RUV requires observed negative controls")
        if (!anchored && df_perp < min_df_perp) {
            cs_diag <- list(mode=csva,guard_triggered=TRUE,df_perp=df_perp,k_hat=0L,
                            factors=matrix(numeric(),n,0),omega_alpha=0,T2_alpha=0,modal_frac=0,
                            joint_r2=0,joint_r2_x=0,signal_attenuation_ratio=0,
                            absorption_risk=FALSE,warning="")
        } else {
            original <- if(v2_core) order(perm) else seq_len(n)
            full <- cbind(matrix(model$X,n,model$p,byrow=TRUE),model$v)
            adjusted <- iceman_csva(profiles[,original,drop=FALSE],full[original,,drop=FALSE],
                c(numeric(model$p),1),mode=csva,controls=controls,dpc=cs_dpc,sigma2=sigma2,
                k_max=k_max,min_df_perp=min_df_perp,sample_ids=sample_ids,
                protein_ids=ids$values,peptides=peptides,premoderated=premoderated)
            cs_diag <- adjusted$diag
        }
        names(cs_diag) <- paste0("csva_",names(cs_diag))
        if (anchored || cs_diag$csva_k_hat>0) {
            attr(adjusted$df,"diag") <- cs_diag
            return(adjusted$df)
        }
    }
    phi <- rep(1,n)
    if (v2_core && !multi_test && !model$two && model$p >= 2) {
        full <- cbind(matrix(model$X,n,byrow=TRUE),model$v)
        phi <- .Call("ice_phi_c",g,n,ncol(full),.flat(full),adj$eta_obs,adj$obs_runs,
                     h$k_eff,PACKAGE="iceman")$phi
    }
    weighted <- model
    if (any(phi != 1)) {
        scale <- 1/sqrt(phi)
        weighted$v <- model$v*scale
        weighted$X <- model$X*rep(scale,each=model$p)
        weighted$scale <- scale
        adj$eta_obs <- adj$eta_obs*scale
    }
    r <- .residuals(h,weighted,counts,n,g,use_3stratum,anchor_q_3stratum,adj)
    if (multi_test) {
        r$is_obs_estimable <- r$na+r$nb-r$df_rep == p
        r$b2_hc2[] <- FALSE
    }
    vo <- .host_projection(off$var/phi,adj,weighted,g,n)
    tech <- ifelse(r$df_rep >= 1, r$v_tech_rep, r$v_tech_sym)
    if (v2_core && model$two && is.null(off$mean) && is.null(weighted$scale) &&
        min(sum(model$g), n-sum(model$g)) >= 5L) {
        r$s2_rep <- .Call("ortho_disp", g, n, model$g, h$obs_runs, adj$eta_obs,
                          dpc$alpha_s, dpc$beta_s, r$s2_rep, PACKAGE="iceman")
    }
    s2 <- ifelse(r$is_obs_estimable & r$df_rep >= 1, r$s2_rep, NaN)
    if (any(vo$rep > 0)) s2 <- ifelse(is.finite(s2),pmax(s2-vo$rep,1e-8),NaN)
    eb <- .Call("iceman_fit_ovc_eb", s2, r$df_rep, tech, r$ave, h$k_eff, g, taper,
                r$floor, if (model$two) 1e-7 else 1e-13, PACKAGE = "iceman")
    # Multiplex residual-subspace calibration is shared by the prior and LRT.
    scale <- eb$scalars6[6]
    floor_tau <- 5e-4
    if (scale < 1) {
        valid <- is.finite(s2) & s2 > 1e-12 & is.finite(tech) & tech >= 0 &
            is.finite(r$df_rep) & r$df_rep >= 1
        if (any(valid)) floor_tau <- floor_tau*min(1,max(stats::median(s2[valid]),1e-8)/.02)
        if (!is.null(r$W_tech)) {
            width <- length(r$W_tech)/(as.double(g)*n)
            if (width == n) r$W_tech <- r$W_tech*scale else r$W_tech <- .scale_csr(r$W_tech,g,n,sqrt(scale))
        }
        for (name in c("w_diag","v_tech_hc2","blind")) r[[name]] <- r[[name]]*scale
        tech <- tech*scale
    }
    if (any(vo$rep > 0)) eb$sigma0 <- eb$tau0_sq + eb$scalars6[5]*.pos(tech) + vo$rep
    has_tech <- any(r$blind > 1e-12)
    post <- .posterior(r,eb,tech,rho,rv,high,model$two,vo,floor_tau,v2_core)
    tau_fit <- post$tau
    fit_var <- off$var
    if (any(phi != 1)) {
        tau_fit <- pmax(post$tau*min(phi),1e-10)
        extra <- rep(post$tau,each=n)*(phi-min(phi))
        fit_var <- if (is.null(off$var)) extra else off$var+extra
    }
    bb <- if (bb_mcar_mode && !k1 && is.null(off$mean))
        .Call("iceman_mcar",h$eta_obs,h$obs_runs,h$k_eff,dpc$globals4,g,n,PACKAGE="iceman") else c(0,1)
    if(iso$kappa>0) {
        # Keep the plex structure with zero precursor noise and unit coisolation.
        if (k1) {
            mult <- numeric(g)
            post$gam <- 1
            has_tech <- TRUE
        } else mult <- if(is.null(r$pc)) r$mult else r$pc$scale
        r$W_tech <- .Call("iceman_scale_or_blend_w_tech",h$V_tech_full,h$v_tech_diag,
            if(!is.null(r$pc)) h$U_xi,h$obs_runs,mult*min(1,scale),r$pc$rho,
            g,n,h$iso_factors,post$gam,PACKAGE="iceman")$W_tech
    }
    fit <- .Call("iceman_ice_lrt", if (soft) pool$Y[cells]-norm$cell else y,
        pool$qsub[cells], h$alpha_ion, ion$s, h$keep_ion, st, en, m, h$eta_obs,
        if (is.null(r$W_tech)) numeric(as.double(g)*n) else r$w_diag,
        r$W_tech, has_tech, use_ascertainment, rho, rv, h$obs_runs, tau_fit, post$gam,
        dpc$alpha_s, dpc$beta_s, dpc$pi0_s, if (soft) as.double(decoy_mu)-norm$shift,
        if (soft) as.double(decoy_var), model$X, model$p, model$v, .gh_z, .gh_w,
        g, n, off$mean, fit_var, structure(bb,receipt=return_receipt_state),
        if (multi_test) list(nrow(omnibus),.flat(design),.flat(omnibus),post$df),
        if (v2_core && n > 28L && !multi_test && any(r$df_rep > 25, na.rm=TRUE)) r$df_rep,
        PACKAGE = "iceman")
    if (return_receipt_state) original_lrt <- fit$lrt
    if (require_obs_estimable) {
        for (key in c("delta","se","lrt")) fit[[key]][!r$is_obs_estimable] <- NaN
        fit$status[!r$is_obs_estimable] <- -1L
    }
    # The first ion seeds each segment before the pairwise reduction.
    segment <- rep(seq_len(g), counts)
    sum_by_protein <- function(x) unname(vapply(split(x,segment),
        function(z) z[1]+.pair_sum(z[-1]), numeric(1)))
    add <- numeric(g)
    if (!multi_test && taper > 0) {
        maxdf <- max(n-model$p-1,1)
        k <- sum_by_protein(ifelse(h$keep_ion > 0,1/pmax(h$keep_ion,1),0))
        eligible <- h$k_eff >= 2 & k >= 1.999999
        total <- ifelse(is.finite(fit$se) & fit$se > 1e-8,1/fit$se^2,1)
        info <- if (model$two) 1/pmax(post$s*r$vols,1e-10) else r$norm2_vc_perp/pmax(post$s,1e-10)
        cens <- 1-.clip(ifelse(r$is_obs_estimable,info,0)/pmax(total,1e-10),0,1)
        eff <- pmax(if (is.null(rv)) rho else rv, col$rho_col)
        frail <- k/(1+pmax(k-1,0)*eff)
        co <- ifelse(eligible & frail > 1,(frail-1)/pmax(frail,1),0)
        gate <- 1/(1+(post$tau/.05)^2)
        add <- ifelse(eligible,pmin(taper*pmax(maxdf-r$df_rep,0)*cens*co*gate,
                                    pmax(maxdf+post$d-post$df,0)),0)
    }
    df <- post$df+add
    if(a$shock[5]) {
        full <- cbind(matrix(model$X,n,byrow=TRUE),model$v)
        z <- .Call("ice_shock_lrt_c",g,n,ncol(full),.flat(full),a$shock,as.integer(counts),
            as.integer(r$is_obs_estimable),fit$delta,fit$se,fit$lrt,PACKAGE="iceman")
        fit[names(z)] <- z
    }
    fm <- 1-sum_by_protein(colMeans(matrix(is.finite(y),n)))/counts
    if (!multi_test) {
        if (v2_core && g >= 500L && n >= 100L && model$two) {
            z <- .Call("ortho_sparse", g, n, fm, fit$delta, fit$se, fit$lrt, PACKAGE="iceman")
            fit[names(z)] <- z
        }
        stat <- ifelse(is.finite(fit$lrt),pmax(fit$lrt,0),NaN)
        t <- sign(fit$delta)*sqrt(stat)
        p <- .Call("iceman_f_sf_vec", stat, 1, df, g, PACKAGE = "iceman")$p
        bh <- .Call("iceman_bh_adjust", p, g, PACKAGE = "iceman")$q
    }
    k <- pmin(counts,col$k_indep)
    # Use the same log1p reduction as the reference before covariate weighting.
    lk1 <- .Call("iceman_feature_log", as.double(k), FALSE, PACKAGE = "iceman")
    if (v2_core) {
        blind <- .Call("ice_blind_c",m,g,n,st,en,y,ion$s,h$obs_runs,h$eta_obs,
            col$k_indep,col$rho_col,rho,dpc$globals4,off$mean,off$var,PACKAGE="iceman")
        if (iso$kappa>0 && has_tech) {
            excess <- pmax(r$blind-blind$vt,0)
            blind$vt <- blind$vt+excess
            blind$se <- sqrt(blind$se^2+4/pmax(r$na+r$nb,2)*excess)
        }
        r$ave <- blind$ave
        r$blind <- blind$vt
    }
    cov <- cbind(lk1,r$ave,fm,fm^2)
    if (cov_mode == "struct_qc") {
        cov <- cbind(lk1, k < 1.5, r$ave, fm, fm^2,
                     (1-(r$na+r$nb)/n)*log(pmax(k,1)))
        if (has_tech) cov <- cbind(cov, .Call("ice_log_covariate_c",r$blind,FALSE,PACKAGE="iceman"))
        if (!is.null(pool$cs)) {
            cs <- pool$cs[seq_len(m)]
            cov <- cbind(cov,sum_by_protein(ifelse(is.finite(cs),cs,0))/sum_by_protein(is.finite(cs)*1))
        }
    }
    cap <- if (bb[1] > 0) as.integer(!r$is_obs_estimable & r$na+r$nb <= 2)
    if (!is.null(omnibus)) {
        if (!multi_test) {
            ok <- fit$status==0 & is.finite(p) & is.finite(fit$lrt) & fit$lrt>=0 &
                is.finite(r$s2_rep) & r$s2_rep>0 & r$is_obs_estimable
            fit <- .flat(cbind(ifelse(ok,fit$lrt,NaN), ifelse(ok,p,1), 1, ok, 1))
        }
        varying <- apply(Y,1L,function(z) length(unique(z[is.finite(z)]))>1L)
        fit[5L*seq_len(g)-1L][!ids$values %in% protein_id[varying]] <- 0
        out <- .Call("iceman_omnibus_adjust",fit,.flat(cov),cap,g,ncol(cov),PACKAGE="iceman")
        return(.omnibus_table(ids$values,out,nrow(omnibus),df,
               list(s0_sq=eb$sigma0,d0=post$d,calibration_contrast=contrast,df_rep=r$df_rep)))
    }
    rank <- om$meta[1]
    if(rank>0) {
        U <- matrix(om$U,g,byrow=TRUE)
        energy <- rowMeans(U[,seq_len(rank),drop=FALSE]^2)
        cov <- cbind(cov,.Call("ice_log_covariate_c",energy,TRUE,PACKAGE="iceman"),0)
    }
    dc <- if (v2_core)
        .Call("ice_np_c",structure(g,receipt=return_receipt_state),ncol(cov),t,df,p,blind$se,.flat(cov),cap,high,om$U,model$p+1,rank,
              n,fm,PACKAGE="iceman") else
        .Call("iceman_dcov_bh_mcbky", t, df, .flat(cov), h$k_eff, g, ncol(cov),
                use_mcbky, mcbky_min_k, mcbky_eta_damp, p, cap, PACKAGE = "iceman")
    ans <- data.frame(protein_id = ids$values, k_ions = counts, k_eff = h$k_eff,
        n_obs_A = r$na, n_obs_B = r$nb, obs_estimable = r$is_obs_estimable,
        logFC = fit$delta, delta = fit$delta, se = fit$se, lrt = fit$lrt, t = t,
        df_add = add, df_use = df, p_value = p, q_value = dc$q_dcov, p_bh = p, q_bh = bh,
        w_dcov = dc$w_dcov, p_dcov = dc$p_dcov, q_dcov_stage1 = dc$q_stage1, q_dcov = dc$q_dcov,
        status = fit$status, huber_status = h$huber_status, stringsAsFactors = FALSE)
    if (v2_core) {
        ans$s_tilde <- blind$se
        ans$null_budget_cap <- 1+.35*(1-high)
        if (rank>0) ans$unweighted_storey <- TRUE
    }
    attr(ans,"diag") <- list(kappa_hat=iso$kappa,iso_rho=if(is.null(h$iso_rho)) 0 else h$iso_rho,
        ortho_multi=rank>0,r_aux=rank,ortho_overlap=as.logical(om$meta[2]),max_beta_norm=dc$norm,
        load_shock_warning=as.logical(a$shock[1]),
        load_shock_c=a$shock[2],load_shock_mp_ratio=a$shock[3],load_shock_miss_rng=a$shock[4],
        load_shock_active=as.logical(a$shock[5]),load_shock_edf_factor=a$shock[6],
        load_shock_sigma_gamma2=a$shock[7],load_shock_core_ratio=a$shock[9],
        load_shock_alignment=a$shock[10])
    if (!is.null(cs_diag)) attr(ans,"diag") <- c(attr(ans,"diag"),cs_diag)
    if (return_receipt_state) {
        rows <- function(x) matrix(x,g,byrow=TRUE)
        attr(ans,"receipt_state") <- .receipt_state("de",ids$values,fit$status,p,
            list(X_null=model$X,v_contrast=model$v,dpc=cbind(dpc$alpha_s,dpc$beta_s,dpc$pi0_s),
                 bb=bb,gam=post$gam,ascertain=use_ascertainment,w_dcov_all=dc$w_dcov,
                 sign_weight=dc$sign_weight,cap=1+.35*(1-high),unweighted=rank>0),
            list(eta_obs=rows(h$eta_obs),observed=rows(h$obs_runs),tau_fit=tau_fit,
                 df_rep=r$df_rep,df_eff=post$df-post$d,prior_df=post$d,df_add=add,exp_delta=fit$delta,exp_se=fit$se,
                 exp_lrt=fit$lrt,exp_df=df,exp_q_bh=bh,exp_q_dcov=dc$q_dcov,native_lrt=original_lrt),
            list(snapshot=fit$snapshot,raw=pool$Y_hard[cells],normalised=y,start=st,end=en,
                 tech=if (has_tech) r$W_tech,diagonal=if (is.null(r$W_tech)) numeric(g*n) else r$w_diag,
                 offset=fit_var,n=n))
    }
    ans
}

.read_quant <- function(x) {
    if (is.data.frame(x)) x else utils::read.delim(x, check.names = FALSE, quote = "",
                                                   stringsAsFactors = FALSE)
}
.as_input <- function(y,id) {
    storage.mode(y) <- "double"
    y[!is.finite(y) | y <= 0] <- NA_real_
    ok <- !is.na(id) & nzchar(trimws(id)) & rowSums(is.finite(y)) > 0
    if (!any(ok)) stop("No protein rows with positive intensities")
    list(Y = .Call("iceman_intensity_log2", y[ok,,drop = FALSE], PACKAGE = "iceman"),
         protein_id = as.character(id[ok]))
}
iceman_from_maxquant <- function(x, samples = NULL, protein = NULL) {
    x <- .read_quant(x)
    for (key in intersect(c("Reverse","Potential contaminant",
                            "Contaminant"),names(x)))
        x <- x[!x[[key]] %in% "+",,drop = FALSE]
    if (is.null(protein)) protein <- if ("Proteins" %in% names(x)) "Proteins" else "Leading razor protein"
    if (is.null(samples)) samples <- grep("^Intensity[ .]",names(x),value=TRUE)
    stopifnot(protein %in% names(x), length(samples) >= 2)
    .as_input(as.matrix(x[,samples,drop=FALSE]),x[[protein]])
}
iceman_from_diann <- function(x, samples = NULL, protein = "Protein.Group",
                              quantity = "Precursor.Quantity", max_q = .01,
                              pg_q_max = .01) {
    x <- .read_quant(x)
    stopifnot(protein %in% names(x))
    if ("Decoy" %in% names(x)) {
        dec <- suppressWarnings(as.numeric(x$Decoy))
        x <- x[is.na(dec) | dec == 0,,drop = FALSE]
    }
    if (!is.null(max_q) && "Q.Value" %in% names(x)) {
        qv <- suppressWarnings(as.numeric(x$Q.Value))
        x <- x[!is.na(qv) & qv <= max_q,,drop = FALSE]
    }
    if (!is.null(pg_q_max)) {
        if ("Global.PG.Q.Value" %in% names(x)) {
            pgq <- suppressWarnings(as.numeric(x$Global.PG.Q.Value))
            x <- x[!is.na(pgq) & pgq <= pg_q_max,,drop = FALSE]
        } else if ("Lib.PG.Q.Value" %in% names(x)) {
            pgq <- suppressWarnings(as.numeric(x$Lib.PG.Q.Value))
            x <- x[!is.na(pgq) & pgq <= pg_q_max,,drop = FALSE]
        }
    }
    if (!all(c("Run","Precursor.Id",quantity) %in% names(x))) {
        meta_cols <- c(protein, "Protein.Group", "Protein.Ids", "Protein.Names",
                       "Genes", "First.Protein.Description", "Proteotypic",
                       "Stripped.Sequence", "Modified.Sequence",
                       "Precursor.Charge", "Precursor.Id", "Precursor.Mz",
                       "RT", "iRT", "IM", "Predicted.RT", "Predicted.IM",
                       "Q.Value", "Global.Q.Value", "PG.Q.Value",
                       "Global.PG.Q.Value", "Lib.Q.Value", "Lib.PG.Q.Value",
                       "PEP", "CScore", "Decoy")
        if (is.null(samples)) samples <- setdiff(names(x)[vapply(x,is.numeric,logical(1))], meta_cols)
        stopifnot(length(samples) >= 2)
        return(.as_input(as.matrix(x[,samples,drop=FALSE]),x[[protein]]))
    }
    if (is.null(samples)) samples <- unique(x$Run)
    x <- x[x$Run %in% samples,,drop=FALSE]
    key <- interaction(x[[protein]],x$Precursor.Id,drop=TRUE)
    i <- match(key,unique(key))
    j <- match(x$Run,samples)
    if (anyNA(i) || anyNA(j) || anyDuplicated(cbind(i,j))) stop("Expected one quantity per precursor and run")
    y <- matrix(NA_real_,length(unique(i)),length(samples),dimnames=list(NULL,samples))
    y[cbind(i,j)] <- as.double(x[[quantity]])
    .as_input(y,x[[protein]][!duplicated(i)])
}

iceman_lmm <- function(y, design, cluster_id, limit = 0, prior = c(0,0),
                       penalty = 1, order = 0L) {
    n <- length(y)
    stopifnot(n >= 3, is.numeric(y), is.null(dim(y)), any(is.finite(y)),
              length(limit) == 1, is.finite(limit), all(y >= limit | is.na(y)),
              is.matrix(design), is.numeric(design), nrow(design) == n,
              ncol(design) == 3, all(design[,1] == 1), length(cluster_id) == n,
              is.null(dim(cluster_id)), !anyNA(cluster_id), length(prior) == 2,
              penalty >= 0, length(order) == 1, order %in% c(0,32,64))
    if (qr(design)$rank != 3L || qr(design[is.finite(y),,drop=FALSE])$rank != 3L)
        stop("Design must have rank 3 overall and among uncensored visits")
    id <- match(cluster_id,unique(cluster_id))
    counts <- tabulate(id)
    if (length(counts) < 2L || max(counts) < 2L)
        stop("Need at least two clusters and repeated visits in at least one cluster")
    fit <- .Call("ice_lmm", id, .flat(design), as.double(y-limit), as.double(prior),
                 penalty, order, PACKAGE="iceman")
    fit$theta[1] <- fit$theta[1]+limit
    fit$contrasts <- as.data.frame(matrix(fit$contrasts,2,3,byrow=TRUE,
        dimnames=list(c("treatment","time"),c("estimate","se","df"))))
    fit
}
