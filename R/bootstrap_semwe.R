#!/usr/bin/env Rscript
# Paper guide: Tables 2 and 7; Appendix C.1
# Purpose: Resample documents with replacement, retrain vectors, rebuild S and refit fixed indicators.
# Inputs / outputs: 120 retrains per available corpus -> bootstrap_semwe_results.csv; Polish tokenized text is restricted.

###############################################################################
# bootstrap_semwe.R  —  document bootstrap for SEM-WE standard errors / CIs
# -----------------------------------------------------------------------------
# Full-pipeline bootstrap: documents are resampled WITH replacement, word2vec
# is retrained on the resampled corpus, the centered cosine matrix S is rebuilt
# and SEM-WE is refit; the betas are collected across B replicates. Percentile
# 95% CIs and bootstrap SEs are stored for the synthetic and Polish concat corpora.
# For the Table 2 interval export, see pipeline/04_table2_m6_bootstrap.R;
# for Polish long-response intervals, see bootstrap_semwe_long.R.
#
# SLOW (B = 120 word2vec retrains per corpus, several hours). The bundled
# results are in output/bootstrap_semwe_results.csv; this script regenerates
# them from scratch. Note: word2vec retraining is not byte-deterministic, so a
# rerun reproduces the intervals up to Monte Carlo error.
# Corpora:
#   Study 1 (synthetic)     — runs from the bundled tokenized corpus.
#   Example 1 (Polish concat) — needs study2_polish/cache/corpus_ngram.txt,
#     which is NOT bundled (tokenized raw survey responses, not redistributable;
#     see study2_polish/data/README.txt). The block is skipped if absent.
###############################################################################

## Repository root (run from root, or export SEMWE_ROOT)
ROOT <- Sys.getenv("SEMWE_ROOT", unset = getwd())
## =============================
source(file.path(ROOT, "config.R"))

suppressMessages({library(word2vec); library(lavaan); library(jsonlite)})
set.seed(20260614)
B <- 120; DIM <- 100

fit_once <- function(lines, ind, d = DIM) {
  m <- word2vec(x = lines, type = "skip-gram", dim = d, window = 5, iter = 20,
                min_count = 1, threads = 1L)
  vars <- list(); rows <- list()
  for (con in names(CMAP)) {
    phr <- unlist(ind[[con]]$PRO); if (length(phr) == 0) return(NULL)
    E <- predict(m, tok(phr), type = "embedding"); E <- E[!is.na(rowSums(E)), , drop = FALSE]
    if (nrow(E) < 3) return(NULL)
    nm <- paste0(CMAP[con], "_", seq_len(nrow(E))); rownames(E) <- nm
    vars[[CMAP[con]]] <- nm; rows[[con]] <- E
  }
  S <- centered_cosine(do.call(rbind, rows))
  meas <- paste(sapply(names(vars), function(c)
    sprintf("%s =~ %s", c, paste(vars[[c]], collapse = " + "))), collapse = "\n")
  f <- tryCatch(sem(paste(meas, "TV ~ PE + AM", "PE ~~ AM", sep = "\n"),
                    sample.cov = S, sample.nobs = 100, std.lv = TRUE, warn = FALSE),
                error = function(e) NULL)
  if (is.null(f) || !lavInspect(f, "converged")) return(NULL)
  ps <- standardizedSolution(f); b <- ps[ps$op == "~", ]
  r2 <- 1 - ps$est.std[ps$lhs == "TV" & ps$op == "~~" & ps$rhs == "TV"]
  c(bpe = b$est.std[b$rhs == "PE"], bam = b$est.std[b$rhs == "AM"], R2 = r2)
}

datasets <- list(
  list(name = "Study 1 (synthetic)",
       corpus = PATH_CORPUS_EN, ind = PATH_IND_EN),
  list(name = "Empirical 1 (Polish concat)",
       corpus = PATH_CORPUS_PL, ind = PATH_IND_PL))

out <- list()
for (ds in datasets) {
  if (!file.exists(ds$corpus)) {
    message("SKIP ", ds$name, ": tokenized corpus not present (", ds$corpus, ")")
    next
  }
  corpus <- readLines(ds$corpus, warn = FALSE)
  ind <- fromJSON(ds$ind, simplifyVector = FALSE)
  n <- length(corpus)
  M <- matrix(NA_real_, B, 3, dimnames = list(NULL, c("bpe", "bam", "R2"))); ok <- 0
  for (b in 1:B) {
    idx <- sample(n, n, replace = TRUE)              # bootstrap: WITH replacement
    r <- tryCatch(fit_once(corpus[idx], ind), error = function(e) NULL)
    if (!is.null(r)) { ok <- ok + 1; M[b, ] <- r }
    if (b %% 20 == 0) cat(sprintf("  %s: %d/%d (ok %d)\n", ds$name, b, B, ok), flush = TRUE)
  }
  q <- function(x, p) quantile(x, p, na.rm = TRUE)
  out[[length(out) + 1]] <- data.frame(dataset = ds$name, B_ok = ok,
    bpe = round(mean(M[, "bpe"], na.rm = TRUE), 3), bpe_se = round(sd(M[, "bpe"], na.rm = TRUE), 3),
    bpe_lo = round(q(M[, "bpe"], .025), 3), bpe_hi = round(q(M[, "bpe"], .975), 3),
    bam = round(mean(M[, "bam"], na.rm = TRUE), 3), bam_se = round(sd(M[, "bam"], na.rm = TRUE), 3),
    bam_lo = round(q(M[, "bam"], .025), 3), bam_hi = round(q(M[, "bam"], .975), 3),
    R2 = round(mean(M[, "R2"], na.rm = TRUE), 3))
  cat(sprintf("DONE %s (ok %d/%d): beta_pe %.3f [%.3f,%.3f]  beta_am %.3f [%.3f,%.3f]\n",
    ds$name, ok, B,
    out[[length(out)]]$bpe, out[[length(out)]]$bpe_lo, out[[length(out)]]$bpe_hi,
    out[[length(out)]]$bam, out[[length(out)]]$bam_lo, out[[length(out)]]$bam_hi))
}
res <- do.call(rbind, out)
write.csv(res, file.path(OUT_DIR, "bootstrap_semwe_results.csv"), row.names = FALSE)
print(res, row.names = FALSE)
cat("\nDocument bootstrap (with replacement), B=", B, ", dim=", DIM,
    ". Results summarize the corpora and configuration used in this script.\n", sep = "")
