# Paper guide: Study 2b; Table 6; Appendix C.3
# Purpose: Retain simulation draws and bootstrap them to estimate effective-N confidence limits.
# Inputs / outputs: Synthetic corpus -> 12 cells x 40 retrains, raw draws JSON and table6_neff_ci.csv.

# =============================================================================
# 07_table6_neff_ci.R
#
# Table 6 (Study 2b) reports Neff = N_REF * (mean analytic SE / empirical SD)^2
# per (n_docs, d) cell, from 40 retrains per cell (same procedure as
# study4_simulations/sim2b_extended.R). This script runs the 12-cell grid, keeps
# the 40 raw per-replicate draws of each cell, and bootstrap-resamples them (no
# extra retraining) to get a percentile CI on Neff itself.
#
# The complete grid requires 480 single-threaded word2vec training runs.
#
# Usage: Rscript 07_table6_neff_ci.R [ROOT] [OUT_JSON]
# =============================================================================

suppressPackageStartupMessages({library(word2vec); library(lavaan); library(jsonlite)})

args <- commandArgs(trailingOnly = TRUE)
ROOT <- if (length(args) >= 1) args[1] else
  normalizePath(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "..", ".."))
source(file.path(ROOT, "config.R"))
OUT_JSON <- if (length(args) >= 2) args[2] else file.path(OUT_DIR, "table6_neff_ci.json")

set.seed(20260621)

corpus <- readLines(PATH_CORPUS_EN, warn = FALSE)
ind    <- fromJSON(PATH_IND_EN)

N_REF <- 1000; REPS <- 40; SIZES <- c(1000, 2000, 4000, 8400); DIMS <- c(50, 100, 300)
N_BOOT <- 2000  # bootstrap resamples of the 40 raw draws per cell -- free, no retraining

one <- function(lines, d) {
  m <- word2vec(x = lines, type = "skip-gram", dim = d, window = 5, iter = 20, min_count = 1, threads = 1L)
  V <- nrow(as.matrix(m))
  vars <- list(); rows <- list()
  for (con in names(CMAP)) {
    E <- predict(m, tok(ind[[con]]$PRO), type = "embedding")
    E <- E[!is.na(rowSums(E)), , drop = FALSE]
    if (nrow(E) < 3) return(NULL)
    nm <- paste0(CMAP[con], "_", seq_len(nrow(E))); rownames(E) <- nm
    vars[[CMAP[con]]] <- nm; rows[[con]] <- E
  }
  S <- centered_cosine(do.call(rbind, rows))
  meas <- paste(sapply(names(vars), function(c) sprintf("%s =~ %s", c, paste(vars[[c]], collapse = " + "))), collapse = "\n")
  mod  <- paste(meas, "TV ~ PE + AM", "PE ~~ AM", sep = "\n")
  f <- tryCatch(sem(mod, sample.cov = S, sample.nobs = N_REF, std.lv = TRUE, warn = FALSE), error = function(e) NULL)
  if (is.null(f) || !lavInspect(f, "converged")) return(NULL)
  b <- standardizedSolution(f); b <- b[b$op == "~", ]
  list(V = V, bpe = b$est.std[b$rhs == "PE"], bam = b$est.std[b$rhs == "AM"],
       spe = b$se[b$rhs == "PE"], sam = b$se[b$rhs == "AM"])
}

neff_from_draws <- function(spe, sd_pe) N_REF * (mean(spe) / sd_pe)^2

bootstrap_neff_ci <- function(bpe, spe) {
  boots <- replicate(N_BOOT, {
    idx <- sample(length(bpe), length(bpe), replace = TRUE)
    sd_b <- sd(bpe[idx])
    if (sd_b <= 0 || !is.finite(sd_b)) return(NA_real_)
    neff_from_draws(spe[idx], sd_b)
  })
  boots <- boots[is.finite(boots)]
  c(lo = unname(quantile(boots, 0.025)), hi = unname(quantile(boots, 0.975)))
}

rows <- list(); cell_draws <- list()
t0 <- Sys.time()
for (n in SIZES) for (d in DIMS) {
  cell_id <- sprintf("n%d_d%d", n, d)
  message(sprintf("[Table 6] n=%d d=%d ... (elapsed so far: %.0fs)", n, d,
                   as.numeric(difftime(Sys.time(), t0, units = "secs"))))
  bpe <- bam <- spe <- sam <- Vv <- numeric(0); ok <- 0
  for (r in 1:REPS) {
    idx <- if (n >= length(corpus)) seq_along(corpus) else sample(length(corpus), n)
    res <- tryCatch(one(corpus[idx], d), error = function(e) NULL)
    if (is.null(res)) next
    ok <- ok + 1; bpe <- c(bpe, res$bpe); bam <- c(bam, res$bam)
    spe <- c(spe, res$spe); sam <- c(sam, res$sam); Vv <- c(Vv, res$V)
  }
  sd_pe <- sd(bpe); sd_am <- sd(bam)
  neff_pe <- neff_from_draws(spe, sd_pe); neff_am <- neff_from_draws(sam, sd_am)
  ci_pe <- bootstrap_neff_ci(bpe, spe); ci_am <- bootstrap_neff_ci(bam, sam)

  cell_draws[[cell_id]] <- list(n_docs = n, d = d, bpe = bpe, bam = bam, spe = spe, sam = sam)
  rows[[length(rows) + 1]] <- data.frame(
    n_docs = n, d = d, reps = ok, V = round(mean(Vv)),
    sd_pe = round(sd_pe, 3), sd_am = round(sd_am, 3),
    Neff_pe = round(neff_pe), Neff_pe_ci_lo = round(ci_pe["lo"]), Neff_pe_ci_hi = round(ci_pe["hi"]),
    Neff_am = round(neff_am), Neff_am_ci_lo = round(ci_am["lo"]), Neff_am_ci_hi = round(ci_am["hi"]))
  cat(sprintf("    reps_ok=%d  SD_pe=%.3f SD_am=%.3f  Neff_pe=%d [%d,%d]  Neff_am=%d [%d,%d]\n",
              ok, sd_pe, sd_am, round(neff_pe), round(ci_pe["lo"]), round(ci_pe["hi"]),
              round(neff_am), round(ci_am["lo"]), round(ci_am["hi"])))
}

res <- do.call(rbind, rows)
write.csv(res, file.path(OUT_DIR, "table6_neff_ci.csv"), row.names = FALSE)
write_json(list(table = res, raw_draws = cell_draws,
                elapsed_seconds = as.numeric(difftime(Sys.time(), t0, units = "secs")),
                meta = list(generated_by = "07_table6_neff_ci.R", N_REF = N_REF, REPS = REPS, N_BOOT = N_BOOT)),
           OUT_JSON, pretty = TRUE, auto_unbox = TRUE, digits = 6)

cat("\n=== Table 6 with Neff bootstrap CI ===\n"); print(res, row.names = FALSE)
cat("\nWrote", OUT_JSON, "\n")
