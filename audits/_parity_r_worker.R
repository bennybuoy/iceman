#!/usr/bin/env Rscript
suppressPackageStartupMessages({
  library(iceman)
})

cat("R iceman version:", iceman_version(), "\n")

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1L) stop("Usage: Rscript _parity_r_worker.R <work_dir>")
ROOT <- args[1]
FIX_DIR <- file.path(ROOT, "b1_fixtures")
R_DIR <- file.path(ROOT, "b1_r_out")
dir.create(R_DIR, recursive = TRUE, showWarnings = FALSE)

# Minimal zero-dependency JSON parser via Python? No, write tiny R reader OR use jsonlite if available!
has_jsonlite <- requireNamespace("jsonlite", quietly = TRUE)
if (!has_jsonlite) stop("Need jsonlite")

read_bundle <- function(folder) {
  meta <- jsonlite::fromJSON(file.path(folder, "meta.json"), simplifyVector = FALSE)
  res <- list(scalars = meta$scalars)
  for (nm in names(meta$arrays)) {
    info <- meta$arrays[[nm]]
    if (is.null(info)) {
      res[[nm]] <- NULL
      next
    }
    shape <- unlist(info$shape)
    fpath <- file.path(folder, info$file)
    if (info$dtype == "str") {
      v <- unlist(jsonlite::fromJSON(fpath))
      if (length(shape) == 2L) {
        res[[nm]] <- matrix(v, nrow = shape[1], ncol = shape[2], byrow = TRUE)
      } else {
        res[[nm]] <- as.character(v)
      }
    } else if (info$dtype == "f64") {
      n_el <- prod(shape)
      con <- file(fpath, "rb")
      v <- readBin(con, what = "double", n = n_el, size = 8L, endian = "little")
      close(con)
      if (length(shape) == 2L) {
        res[[nm]] <- matrix(v, nrow = shape[1], ncol = shape[2], byrow = TRUE)
      } else {
        res[[nm]] <- v
      }
    } else if (info$dtype %in% c("i32", "bool")) {
      n_el <- prod(shape)
      con <- file(fpath, "rb")
      v <- readBin(con, what = "integer", n = n_el, size = 4L, endian = "little")
      close(con)
      if (info$dtype == "bool") v <- as.logical(v)
      if (length(shape) == 2L) {
        res[[nm]] <- matrix(v, nrow = shape[1], ncol = shape[2], byrow = TRUE)
      } else {
        res[[nm]] <- v
      }
    }
  }
  res
}

save_bin <- function(folder, name, x) {
  if (is.null(x)) return(NULL)
  if (is.character(x) || is.factor(x)) {
    v <- as.character(x)
    shp <- if (is.matrix(x)) dim(x) else length(v)
    fpath <- file.path(folder, paste0(name, ".json"))
    jsonlite::write_json(as.list(v), fpath, auto_unbox = TRUE)
    return(list(file = basename(fpath), dtype = "str", shape = as.list(shp)))
  }
  if (is.logical(x)) {
    shp <- if (is.matrix(x)) dim(x) else length(x)
    v <- if (is.matrix(x)) as.integer(t(x)) else as.integer(x)
    fpath <- file.path(folder, paste0(name, ".bin"))
    con <- file(fpath, "wb")
    writeBin(as.integer(v), con, size = 4L, endian = "little")
    close(con)
    return(list(file = basename(fpath), dtype = "i32", shape = as.list(shp)))
  }
  shp <- if (is.matrix(x)) dim(x) else length(x)
  v <- if (is.matrix(x)) as.double(t(x)) else as.double(x)
  fpath <- file.path(folder, paste0(name, ".bin"))
  con <- file(fpath, "wb")
  writeBin(v, con, size = 8L, endian = "little")
  close(con)
  list(file = basename(fpath), dtype = "f64", shape = as.list(shp))
}

save_out <- function(tag, df = NULL, arrays = list(), scalars = list()) {
  out_dir <- file.path(R_DIR, tag)
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  arr_meta <- list()
  if (!is.null(df)) {
    for (col in names(df)) {
      arr_meta[[paste0("col__", col)]] <- save_bin(out_dir, paste0("col__", col), df[[col]])
    }
  }
  for (nm in names(arrays)) {
    if (!is.null(arrays[[nm]])) {
      arr_meta[[nm]] <- save_bin(out_dir, nm, arrays[[nm]])
    }
  }
  if (length(scalars) == 0L) scalars <- structure(list(), names = character(0))
  meta <- list(arrays = arr_meta, scalars = scalars)
  jsonlite::write_json(meta, file.path(out_dir, "meta.json"), auto_unbox = TRUE, na = "null", digits = NA, pretty = TRUE)
}

# 1a. de (csva="off")
b <- read_bundle(file.path(FIX_DIR, "1a_de_csva_off"))
ans <- iceman_de(b$Y, b$protein_ids, grp = b$grp, csva = "off")
d <- attr(ans, "diag")
save_out("1a_de_csva_off", df = ans, scalars = list(
  kappa_hat = as.double(d$kappa_hat),
  load_shock_active = as.logical(d$load_shock_active)
))

# 1b. de (csva="auto")
b <- read_bundle(file.path(FIX_DIR, "1b_de_csva_auto"))
ans <- iceman_de(b$Y, b$protein_ids, grp = b$grp, csva = "auto")
d <- attr(ans, "diag")
save_out("1b_de_csva_auto", df = ans, arrays = list(
  csva_factors = d$csva_factors
), scalars = list(
  csva_k_hat = as.integer(d$csva_k_hat),
  csva_omega_alpha = as.double(d$csva_omega_alpha),
  csva_joint_r2 = as.double(d$csva_joint_r2),
  csva_attenuation = as.double(d$csva_signal_attenuation_ratio),
  csva_warning = as.character(d$csva_warning)
))

# 1c. de (load_shock_guard="auto")
b <- read_bundle(file.path(FIX_DIR, "1c_de_load_shock_auto"))
ans <- iceman_de(b$Y, b$protein_ids, grp = b$grp, load_shock_guard = "auto",
                 rt = b$rt, im = b$im, charge = b$charge)
d <- attr(ans, "diag")
save_out("1c_de_load_shock_auto", df = ans, scalars = list(
  load_shock_warning = as.logical(d$load_shock_warning),
  load_shock_active = as.logical(d$load_shock_active),
  load_shock_c = as.double(d$load_shock_c),
  load_shock_edf_factor = as.double(d$load_shock_edf_factor)
))

# 1d. de (control_mask + anchor_factors=TRUE)
b <- read_bundle(file.path(FIX_DIR, "1d_de_control_mask_anchor"))
ans <- iceman_de(b$Y, b$protein_ids, grp = b$grp,
                 control_mask = as.logical(b$control_mask), anchor_factors = TRUE)
d <- attr(ans, "diag")
save_out("1d_de_control_mask_anchor", df = ans, arrays = list(
  csva_factors = d$csva_factors
), scalars = list(
  csva_k_hat = as.integer(d$csva_k_hat),
  csva_mode = as.character(d$csva_mode),
  csva_omega_alpha = as.double(d$csva_omega_alpha),
  csva_joint_r2 = as.double(d$csva_joint_r2)
))

# 1e. de (multi-covariate design_matrix + contrast)
b <- read_bundle(file.path(FIX_DIR, "1e_de_multi_cov_design"))
ans <- iceman_de(b$Y, b$protein_ids, design_matrix = b$design_matrix, contrast = b$contrast)
d <- attr(ans, "diag")
save_out("1e_de_multi_cov_design", df = ans, scalars = list(
  ortho_multi = as.logical(d$ortho_multi),
  r_aux = as.integer(d$r_aux),
  max_beta_norm = as.double(d$max_beta_norm)
))

# 2a-2d. csva
run_csva <- function(tag, ...) {
  b <- read_bundle(file.path(FIX_DIR, tag))
  res <- iceman_csva(b$Y, b$X, b$c, protein_ids = b$protein_ids, ...)
  d <- res$diag
  save_out(tag, df = res$df, arrays = list(
    factors = d$factors, dpc = d$dpc, r2_x = d$r2_x, alpha = d$alpha, V_alpha = d$V_alpha
  ), scalars = list(
    k_hat = as.integer(d$k_hat),
    omega_alpha = as.double(d$omega_alpha),
    T2_alpha = as.double(d$T2_alpha),
    modal_frac = as.double(d$modal_frac),
    guard_triggered = as.logical(d$guard_triggered),
    screen = as.integer(d$screen),
    core = as.integer(d$core),
    lambda1 = as.double(d$lambda1),
    MP1 = as.double(d$MP1),
    joint_r2 = as.double(d$joint_r2),
    signal_attenuation_ratio = as.double(d$signal_attenuation_ratio),
    absorption_risk = as.logical(d$absorption_risk),
    warning = as.character(d$warning)
  ))
}
run_csva("2a_csva_auto", mode = "auto")
b_cm <- read_bundle(file.path(FIX_DIR, "2b_csva_control_mask"))
run_csva("2b_csva_control_mask", mode = "auto", control_mask = as.logical(b_cm$control_mask))
run_csva("2c_csva_anchor_factors", mode = "auto", control_mask = as.logical(b_cm$control_mask), anchor_factors = TRUE)
run_csva("2d_csva_kmax0", mode = "auto", k_max = 0L)

# 3a. ns_basis
b <- read_bundle(file.path(FIX_DIR, "3a_ns_basis"))
B_auto <- iceman_ns_basis(b$x, df = 4L)
B_custom <- iceman_ns_basis(b$x, knots = b$knots, boundary_knots = b$bknots)
save_out("3a_ns_basis", arrays = list(B_auto = B_auto, B_custom = B_custom))

# 3b, 3c, 3d. fit_unified
for (tag in c("3b_unified_kmax0_multidf", "3c_unified_kmax2_multidf", "3d_unified_kmax2_anchored")) {
  b <- read_bundle(file.path(FIX_DIR, tag))
  cm <- if (!is.null(b$control_mask)) as.logical(b$control_mask) else NULL
  res <- iceman_fit_unified(
    b$Y, b$X, b$patient, b$plate, contrast = b$contrast,
    k_max = as.integer(b$scalars$k_max),
    limit = as.double(b$scalars$limit),
    noise = as.double(b$scalars$noise),
    control_mask = cm,
    anchor_factors = as.logical(b$scalars$anchor_factors)
  )
  save_out(tag, arrays = list(
    beta = res$beta, se = res$se, stat = res$stat, p = res$p, q_bh = res$q_bh,
    sigma2_re = res$sigma2_re, status = as.integer(res$status),
    alpha_c = res$alpha_c, omega = res$omega, df_test = res$df_test,
    joint_r2 = res$joint_r2, signal_attenuation_ratio = res$signal_attenuation_ratio,
    absorption_risk = as.integer(res$absorption_risk),
    irls_fallback = as.integer(res$irls_fallback)
  ), scalars = list(df = as.integer(res$df), k_used = as.integer(res$k_used), warning = as.character(res$warning)))
}

# 4a & 4b. survival
b <- read_bundle(file.path(FIX_DIR, "4a_survival_uncensored"))
res <- iceman_survival(b$Y, b$time, b$status, X = b$X, family = "auto")
save_out("4a_survival_uncensored", arrays = list(
  beta = res$beta, se = res$se, r_firth = res$r_firth, lrt = res$lrt,
  df = res$df, p = res$p, q_bh = res$q_bh, d_obs = res$d_obs,
  d_eff = res$d_eff, status = as.integer(res$status), refined = as.integer(res$refined)
), scalars = list(family = as.character(res$family)))

b <- read_bundle(file.path(FIX_DIR, "4b_survival_mnar"))
res <- iceman_survival(b$Y, b$time, b$status, X = b$X,
                       beta0 = as.double(b$scalars$beta0),
                       beta1 = as.double(b$scalars$beta1),
                       ceiling = as.double(b$scalars$ceiling), family = "auto")
save_out("4b_survival_mnar", arrays = list(
  beta = res$beta, se = res$se, r_firth = res$r_firth, lrt = res$lrt,
  df = res$df, p = res$p, q_bh = res$q_bh, d_obs = res$d_obs,
  d_eff = res$d_eff, status = as.integer(res$status), refined = as.integer(res$refined)
), scalars = list(family = as.character(res$family)))

# 5a & 5b. lmm
for (tag in c("5a_lmm_uncensored", "5b_lmm_censored")) {
  b <- read_bundle(file.path(FIX_DIR, tag))
  res <- iceman_lmm(b$y, b$design, b$cluster_id, limit = as.double(b$scalars$limit))
  save_out(tag, df = res$contrasts, arrays = list(theta = res$theta), scalars = list(order = as.integer(res$order)))
}

# 6a & 6b. glmm
b <- read_bundle(file.path(FIX_DIR, "6a_glmm_single_dpc"))
res <- iceman_glmm(b$Y, b$X, b$c, b$cluster_id, topology = "single", protein_ids = b$protein_ids)
save_out("6a_glmm_single_dpc", df = res$df, arrays = list(
  prior_cov = res$diag$prior_cov, dpc = res$diag$dpc, iterations = res$diag$iterations
), scalars = list(masked = as.integer(res$diag$masked), eligible = as.integer(res$diag$eligible), bins = as.integer(res$diag$bins)))

b <- read_bundle(file.path(FIX_DIR, "6b_glmm_crossed_limit"))
res <- iceman_glmm(b$Y, b$X, b$c, b$cluster_id, batch_id = b$batch_id,
                   topology = "crossed", limit = as.double(b$scalars$limit), protein_ids = b$protein_ids)
save_out("6b_glmm_crossed_limit", df = res$df, arrays = list(
  prior_cov = res$diag$prior_cov, iterations = res$diag$iterations
), scalars = list(masked = as.integer(res$diag$masked), eligible = as.integer(res$diag$eligible)))

# 7a. glmm_precursor
b <- read_bundle(file.path(FIX_DIR, "7a_glmm_precursor"))
res <- iceman_glmm_precursor(b$Y, b$protein_ids, b$X, b$c, b$cluster_ids, Z = b$Z)
save_out("7a_glmm_precursor", df = res$table, scalars = list(
  masked = as.integer(res$diagnostics$masked),
  reduction_flags = as.integer(res$diagnostics$reduction_flags),
  excluded_cells = as.integer(res$diagnostics$excluded_cells)
))

# 8a & 8b. omnibus
b <- read_bundle(file.path(FIX_DIR, "8a_omnibus_summary"))
ans <- iceman_omnibus(b$Y, b$X, contrast_matrix = b$L)
d <- attr(ans, "diagnostics")
save_out("8a_omnibus_summary", df = ans, scalars = list(
  rank = as.integer(attr(ans, "rank")),
  s0_sq = as.double(d$s0_sq), d0 = as.double(d$d0), curve_code = as.integer(d$curve_code)
))

b <- read_bundle(file.path(FIX_DIR, "8b_omnibus_precursor"))
ans <- iceman_omnibus(b$Y, b$X, contrast_matrix = b$L, protein_ids = b$protein_ids)
d <- attr(ans, "diagnostics")
save_out("8b_omnibus_precursor", df = ans, arrays = list(
  s0_sq = d$s0_sq, d0 = d$d0, df_rep = d$df_rep
), scalars = list(rank = as.integer(attr(ans, "rank"))))

# 9a & 9b. ptm
for (tag in c("9a_ptm_joint_true", "9b_ptm_joint_false")) {
  b <- read_bundle(file.path(FIX_DIR, tag))
  jflag <- as.logical(b$scalars$joint)
  ans <- iceman_ptm(b$Y_site, b$site_ids, grp = b$grp, Y_global = b$Y_global,
                    global_protein_ids = b$global_protein_ids,
                    host_protein_ids = b$host_protein_ids, joint = jflag)
  d <- attr(ans, "diag")
  save_out(tag, df = ans, scalars = list(
    joint = jflag,
    lambda_sh = if (!is.null(d$lambda_sh)) as.double(d$lambda_sh) else NaN,
    n_hc2_raised = if (!is.null(d$n_hc2_raised)) as.integer(d$n_hc2_raised) else -1L
  ))
}

# 10a. tmt rollup + IsoPure de
b <- read_bundle(file.path(FIX_DIR, "10a_tmt_isopure"))
roll <- iceman_rollup_tmt_psms(b$reporters, b$protein_ids, b$feature_ids,
                               b$isolation_interference, plex_codes = b$plex_codes,
                               rt = b$rt, sn = b$sn)
ans <- iceman_de(roll$Y, roll$protein_id, grp = b$grp,
                 isolation_interference = roll$isolation_interference,
                 plex_codes = roll$plex_codes)
d <- attr(ans, "diag")
prof <- roll$isolation_interference
save_out("10a_tmt_isopure", df = ans, arrays = list(
  roll_Y = roll$Y, roll_protein_ids = roll$protein_id,
  roll_iota = prof$iota, roll_background = prof$background,
  roll_omega = prof$omega, roll_scale = prof$scale,
  roll_mode = prof$mode, roll_floor = prof$estimated_floor
), scalars = list(
  roll_rho = as.double(prof$rho),
  roll_kappa = as.double(prof$estimated_kappa),
  de_kappa_hat = as.double(d$kappa_hat),
  de_iso_rho = as.double(d$iso_rho)
))

# 11a. bridge_tmt
b <- read_bundle(file.path(FIX_DIR, "11a_bridge_tmt"))
ans <- iceman_bridge_tmt(b$Y, b$X, b$c, b$plex_codes, b$is_bridge)
d <- attr(ans, "diag")
save_out("11a_bridge_tmt", df = ans, arrays = list(
  dpc = d$dpc, ms1_missing = d$ms1_missing, reporter_missing = d$reporter_missing
), scalars = list(n_clinical = as.integer(d$n_clinical)))

cat("Battery 1 Native R complete!\n")
