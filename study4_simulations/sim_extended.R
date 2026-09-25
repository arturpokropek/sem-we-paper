#!/usr/bin/env Rscript
# Paper guide: Study 2a; Table 5; Figure 4; Appendix C.2
# Purpose: Retrain at seven corpus sizes, summarize stability and compare empirical/analytic intervals.
# Inputs / outputs: Synthetic tokenized corpus -> output/sim2a_extended_results.csv and sim2c_extended_results.csv.

# Study 2a: subsample documents, retrain word2vec, rebuild centered cosine,
# and refit SEM-WE at seven corpus sizes (125 through 8400 documents).
# Study 2c: compare empirical intervals with analytic intervals evaluated
# at the document count and at the simulation-derived effective N.
# Writes sim2a_extended_results.csv and sim2c_extended_results.csv to OUT_DIR.

suppressMessages({library(word2vec); library(lavaan); library(jsonlite)})
set.seed(20260620)
ROOT <- Sys.getenv("SEMWE_ROOT", unset = getwd())
source(file.path(ROOT, "config.R"))

corpus <- readLines(PATH_CORPUS_EN, warn = FALSE)
ind    <- fromJSON(PATH_IND_EN)
CMAP   <- c(pro_env = "PE", accept_mig = "AM", trust_vaccines = "TV")
tok    <- function(p) gsub(" ", "X", p)
centered_cosine <- function(emb) {
  z <- t(scale(t(emb), center = TRUE, scale = FALSE))
  z <- z / sqrt(rowSums(z^2)); tcrossprod(z)
}

# Fit SEM-WE on a set of lines; return standardized betas, their analytic SEs at the
# supplied nobs, and R2.  nobs only affects the SEs, not the point estimates.
fit_semwe <- function(lines, nobs, d = 100) {
  m <- word2vec(x = lines, type = "skip-gram", dim = d, window = 5,
                iter = 20, min_count = 1, threads = 1L)
  vars <- list(); emb_rows <- list()
  for (con in names(CMAP)) {
    E <- predict(m, tok(ind[[con]]$PRO), type = "embedding")
    E <- E[!is.na(rowSums(E)), , drop = FALSE]
    if (nrow(E) < 3) return(NULL)
    nm <- paste0(CMAP[con], "_", seq_len(nrow(E))); rownames(E) <- nm
    vars[[CMAP[con]]] <- nm; emb_rows[[con]] <- E
  }
  S <- centered_cosine(do.call(rbind, emb_rows))
  meas <- paste(sapply(names(vars), function(c)
                 sprintf("%s =~ %s", c, paste(vars[[c]], collapse = " + "))), collapse = "\n")
  model <- paste(meas, "TV ~ PE + AM", "PE ~~ AM", sep = "\n")
  fit <- tryCatch(sem(model, sample.cov = S, sample.nobs = nobs, std.lv = TRUE, warn = FALSE),
                  error = function(e) NULL)
  if (is.null(fit) || !lavInspect(fit, "converged")) return(NULL)
  ps <- standardizedSolution(fit); b <- ps[ps$op == "~", ]
  r2 <- 1 - ps$est.std[ps$lhs == "TV" & ps$op == "~~" & ps$rhs == "TV"]
  c(beta_pe = b$est.std[b$rhs == "PE"], se_pe = b$se[b$rhs == "PE"],
    beta_am = b$est.std[b$rhs == "AM"], se_am = b$se[b$rhs == "AM"], R2 = r2)
}

run_cells <- function(n, reps) {
  M <- matrix(NA_real_, reps, 5,
              dimnames = list(NULL, c("beta_pe","se_pe","beta_am","se_am","R2")))
  ok <- 0
  for (r in 1:reps) {
    # No replacement: smaller samples vary composition; full-size samples keep
    # all documents, leaving embedding training as the source of variation.
    idx <- if (n >= length(corpus)) seq_along(corpus) else sample(length(corpus), n)
    res <- tryCatch(fit_semwe(corpus[idx], nobs = n), error = function(e) NULL)
    if (!is.null(res)) { ok <- ok + 1; M[r, ] <- res }
  }
  list(M = M[seq_len(nrow(M)), , drop = FALSE], ok = ok)
}

## ---- 2a: small sizes (20 reps) + large sizes (40 reps, reused for 2c) ----
SMALL <- c(125, 250, 500); LARGE <- c(1000, 2000, 4000, 8400)
REPS_SMALL <- 20; REPS_LARGE <- 40

a_rows <- list(); c_rows <- list()

collect2a <- function(n, ok, M) data.frame(
  n_docs = n, reps_ok = ok,
  beta_pe_mean = round(mean(M[,"beta_pe"], na.rm = TRUE), 3),
  beta_pe_sd   = round(sd(M[,"beta_pe"],   na.rm = TRUE), 3),
  beta_am_mean = round(mean(M[,"beta_am"], na.rm = TRUE), 3),
  beta_am_sd   = round(sd(M[,"beta_am"],   na.rm = TRUE), 3),
  R2_mean      = round(mean(M[,"R2"],      na.rm = TRUE), 3))

for (n in SMALL) {
  cat(sprintf("[2a small] n=%d ...\n", n)); flush.console()
  rc <- run_cells(n, REPS_SMALL)
  a_rows[[length(a_rows)+1]] <- collect2a(n, rc$ok, rc$M)
}

for (n in LARGE) {
  cat(sprintf("[2a/2c large] n=%d ...\n", n)); flush.console()
  rc <- run_cells(n, REPS_LARGE); M <- rc$M
  a_rows[[length(a_rows)+1]] <- collect2a(n, rc$ok, M)
  # ---- 2c interval-width comparison for this size ----
  for (path in c("pe","am")) {
    b  <- M[, paste0("beta_", path)]
    se <- M[, paste0("se_", path)]
    bmean <- mean(b, na.rm = TRUE); sdemp <- sd(b, na.rm = TRUE)
    se_nd <- mean(se, na.rm = TRUE)                 # analytic SE at nobs = n_docs
    Neff  <- n * (se_nd / sdemp)^2                  # simulation-derived effective N
    se_ne <- se_nd * sqrt(n / Neff)                 # analytic SE at nobs = N_eff (= sdemp)
    qs    <- quantile(b, c(.025, .975), na.rm = TRUE)
    c_rows[[length(c_rows)+1]] <- data.frame(
      n_docs = n, path = path, reps_ok = rc$ok,
      beta_mean = round(bmean, 3),
      emp_sd    = round(sdemp, 3),
      emp_lo    = round(qs[1], 3), emp_hi = round(qs[2], 3),
      se_analytic_ndocs = round(se_nd, 4),
      ci_ndocs_lo = round(bmean - 1.96*se_nd, 3), ci_ndocs_hi = round(bmean + 1.96*se_nd, 3),
      too_narrow_factor = round(sdemp / se_nd, 1),
      N_eff = round(Neff),
      se_analytic_Neff = round(se_ne, 4),
      ci_Neff_lo = round(bmean - 1.96*se_ne, 3), ci_Neff_hi = round(bmean + 1.96*se_ne, 3))
  }
}

a <- do.call(rbind, a_rows); cc <- do.call(rbind, c_rows)
write.csv(a,  file.path(OUT_DIR, "sim2a_extended_results.csv"), row.names = FALSE)
write.csv(cc, file.path(OUT_DIR, "sim2c_extended_results.csv"), row.names = FALSE)
cat("\n=== Study 2a (extended) ===\n"); print(a, row.names = FALSE)
cat("\n=== Study 2c (extended) ===\n"); print(cc, row.names = FALSE)
cat("\nDONE\n")
