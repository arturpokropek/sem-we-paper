# Paper guide: Study 3; Table 7; Appendix C.1
# Purpose: Compare document and respondent-cluster bootstraps for long-mode Polish text.
# Inputs / outputs: Restricted tokenized long text, long indicator pools, optionally respondent IDs -> bootstrap_semwe_long_<threshold>.csv.

#!/usr/bin/env Rscript
###############################################################################
# bootstrap_semwe_long.R  --  document bootstrap for SEM-WE (Study 3, LONG mode)
# -----------------------------------------------------------------------------
# Long-mode counterpart of R/bootstrap_semwe.R. Study 3 (Polish open-ended
# survey) has two modes:
#   concat : 592 documents  (one per respondent; 3 answers concatenated)
#   long   : 1,776 documents (one per open-ended answer; 3 per respondent)
#
# Procedure (identical to the concat bootstrap): resample documents with
# replacement, retrain word2vec on the resampled corpus, rebuild the centered
# cosine matrix S, refit the SEM, collect the standardized paths across B
# replicates, report percentile 95% CIs and bootstrap SEs. The 'doc' scheme is
# the one reported in the article; the 'person' scheme (cluster bootstrap that
# resamples respondents and keeps all three of their documents) is a robustness
# check.
#
# The bundled results are in output/bootstrap_semwe_long_satisfactory.csv (run
# log: output/bootstrap_semwe_long_run.log). Rerunning needs the tokenized long
# corpus and the raw long-mode data, which are NOT bundled (survey responses are
# not redistributable; see study2_polish/data/README.txt). word2vec retraining is
# not byte-deterministic, so a rerun reproduces the intervals up to Monte Carlo
# error.
#
# Usage:  Rscript bootstrap_semwe_long.R [B] [THRESHOLD]
#   B         number of replicates            (default 120)
#   THRESHOLD "satisfactory" or "very_good"   (default satisfactory)
###############################################################################

## ==== SET ONE PATH ====
ROOT <- Sys.getenv("SEMWE_ROOT", unset = getwd())
## =============================
source(file.path(ROOT, "config.R"))

args      <- commandArgs(trailingOnly = TRUE)
B         <- if (length(args) >= 1) as.integer(args[1]) else 120L
THRESHOLD <- if (length(args) >= 2) args[2] else "satisfactory"

suppressMessages({library(word2vec); library(lavaan); library(jsonlite)})
set.seed(20260614)
DIM <- 100

PATH_CORPUS <- file.path(DIR_S2_CACHE, "corpus_ngram_long.txt")   # NOT bundled (tokenized raw responses)
PATH_IND    <- file.path(DIR_S2_CACHE, sprintf("indicators_%s_long.json", THRESHOLD))
PATH_LONG   <- file.path(ROOT, "study2_polish", "data", "survey2_grupa1_long.csv")   # NOT bundled (raw responses)

# --- one full-pipeline fit (PRO indicators only, as in model A1/M6) ----------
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

# --- inputs -------------------------------------------------------------------
if (!all(file.exists(PATH_CORPUS, PATH_IND)))
  stop("Missing input. The tokenized long corpus and the raw long-mode data are not bundled ",
       "(survey responses are not redistributable; see study2_polish/data/README.txt). ",
       "The bundled results are in output/bootstrap_semwe_long_", THRESHOLD, ".csv.")
corpus <- readLines(PATH_CORPUS, warn = FALSE, encoding = "UTF-8")
ind    <- fromJSON(PATH_IND, simplifyVector = FALSE)
n      <- length(corpus)

person <- NULL
if (file.exists(PATH_LONG)) {
  raw <- read.csv2(PATH_LONG, fileEncoding = "UTF-8", stringsAsFactors = FALSE)
  if (nrow(raw) == n) person <- as.character(raw$person_id) else
    message("NOTE: survey2_grupa1_long.csv has ", nrow(raw),
            " rows but the corpus has ", n, " lines; person bootstrap skipped.")
}
cat(sprintf("Long corpus: %d documents, %s respondents, threshold = %s, B = %d\n",
            n, if (is.null(person)) "?" else length(unique(person)), THRESHOLD, B))

# --- point estimate on the full corpus (single retrain, for reference) --------
p0 <- fit_once(corpus, ind)
if (!is.null(p0))
  cat(sprintf("Single retrain on the full corpus: beta_pe %.3f  beta_am %.3f  R2 %.3f\n",
              p0["bpe"], p0["bam"], p0["R2"]))

# --- bootstrap ----------------------------------------------------------------
run_boot <- function(scheme) {
  M <- matrix(NA_real_, B, 3, dimnames = list(NULL, c("bpe", "bam", "R2"))); ok <- 0
  idx_by_person <- if (!is.null(person)) split(seq_len(n), person) else NULL
  for (b in 1:B) {
    idx <- if (scheme == "doc") sample(n, n, replace = TRUE)
           else unlist(idx_by_person[sample(length(idx_by_person),
                                            length(idx_by_person), replace = TRUE)],
                       use.names = FALSE)
    r <- tryCatch(fit_once(corpus[idx], ind), error = function(e) NULL)
    if (!is.null(r)) { ok <- ok + 1; M[b, ] <- r }
    if (b %% 10 == 0) cat(sprintf("  %s: %d/%d (ok %d)\n", scheme, b, B, ok), flush = TRUE)
  }
  q <- function(x, p) quantile(x, p, na.rm = TRUE)
  data.frame(dataset = sprintf("Study 3 (Polish long, %s)", THRESHOLD),
    scheme = scheme, B_ok = ok,
    bpe = round(mean(M[, "bpe"], na.rm = TRUE), 3), bpe_se = round(sd(M[, "bpe"], na.rm = TRUE), 3),
    bpe_lo = round(q(M[, "bpe"], .025), 3), bpe_hi = round(q(M[, "bpe"], .975), 3),
    bam = round(mean(M[, "bam"], na.rm = TRUE), 3), bam_se = round(sd(M[, "bam"], na.rm = TRUE), 3),
    bam_lo = round(q(M[, "bam"], .025), 3), bam_hi = round(q(M[, "bam"], .975), 3),
    R2 = round(mean(M[, "R2"], na.rm = TRUE), 3))
}

schemes <- if (is.null(person)) "doc" else c("doc", "person")
res <- do.call(rbind, lapply(schemes, run_boot))
write.csv(res, file.path(OUT_DIR, sprintf("bootstrap_semwe_long_%s.csv", THRESHOLD)),
          row.names = FALSE)
print(res, row.names = FALSE)
cat("\nB =", B, ", dim =", DIM,
    ". 'doc' resamples documents (paper's scheme); 'person' resamples respondents.\n")
