# Paper guide: Study 1; Table 2; Appendix C.1
# Purpose: Resample synthetic documents, retrain embeddings and summarize M6 uncertainty.
# Inputs / outputs: Bundled synthetic text and fixed indicators -> summary JSON and per-replicate CSV; optional third argument sets B.

# =============================================================================
# 04_table2_m6_bootstrap.R
#
# Compute the M6 (SEM-WE) percentile interval using the document bootstrap
# described in the manuscript's Estimation and Inference section. Retraining
# captures embedding variability that a fixed-matrix analytic SE omits.
# For Table 2 (synthetic corpus, satisfactory threshold, N = 8,400),
# resample documents with replacement, retrain word2vec
# from scratch on the resample, rebuild the indicator correlation matrix, refit
# the same structural model used for M6's point estimate, and take the
# 2.5/97.5 percentiles across B replicates as the CI.
#
# Each replicate trains word2vec with one thread; runtime scales with B.
#
# Usage: Rscript 04_table2_m6_bootstrap.R [ROOT] [OUT_JSON] [B]
# =============================================================================

suppressPackageStartupMessages({
  library(tidyverse); library(word2vec); library(lavaan); library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
ROOT <- if (length(args) >= 1) args[1] else
  normalizePath(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "..", ".."))
source(file.path(ROOT, "config.R"))
OUT_JSON <- if (length(args) >= 2) args[2] else file.path(OUT_DIR, "table2_m6_bootstrap.json")
B        <- if (length(args) >= 3) as.integer(args[3]) else 120L
N_EFF    <- 2400  # effective-N calibration value for the fit indices (Study 2b)

set.seed(20260811)

ind <- fromJSON(PATH_IND_EN)

message("[1/3] Loading text and rebuilding the tokenized corpus...")

corpus <- tryCatch({
  suppressMessages(library(tidytext))
  df1 <- read_csv2(PATH_TWEETS_EN, locale = locale(encoding = "UTF-8"), show_col_types = FALSE) %>%
    mutate(text_clean = tweet %>% str_to_lower() %>%
             str_replace_all("https?://\\S+", " ") %>%
             str_replace_all("@\\w+", " ") %>%
             str_replace_all("#(\\w+)", " \\1 ") %>%
             str_replace_all("[^[:alpha:] ]", " ") %>%
             str_squish()) %>%
    filter(!is.na(tweet), nchar(tweet) > 0)
  sw <- tidytext::stop_words %>% filter(lexicon == "snowball") %>% pull(word)
  df1$text_clean <- sapply(df1$text_clean, function(txt) {
    words <- unlist(strsplit(txt, " "))
    paste(words[!words %in% sw & !words %in% c("s", "t")], collapse = " ")
  })
  all_ind <- unique(unlist(lapply(ind, function(x) c(x$PRO, x$ANTI))))
  for (ng in all_ind[grepl(" ", all_ind)])
    df1$text_clean <- str_replace_all(df1$text_clean, fixed(ng), gsub(" ", "X", ng))
  df1$text_clean
}, error = function(e) {
  message("  falling back to cached corpus_ngram.txt: ", e$message)
  readLines(PATH_CORPUS_EN, warn = FALSE, encoding = "UTF-8")
})
N_DOC <- length(corpus)
message("  N documents: ", N_DOC)

# ----- One bootstrap replicate: resample-with-replacement -> retrain -> refit ------

fit_m6_once <- function(lines) {
  m <- word2vec(x = lines, type = "skip-gram", dim = 100, window = 5,
                iter = 20, min_count = 1, threads = 1L)
  vars <- list(); rows <- list()
  for (con in names(CMAP)) {
    E <- predict(m, tok(ind[[con]]$PRO), type = "embedding")
    E <- E[!is.na(rowSums(E)), , drop = FALSE]
    if (nrow(E) < 3) return(NULL)
    nm <- paste0(CMAP[con], "_", seq_len(nrow(E))); rownames(E) <- nm
    vars[[CMAP[con]]] <- nm; rows[[con]] <- E
  }
  S <- centered_cosine(do.call(rbind, rows))
  meas <- paste(sapply(names(vars), function(c)
    sprintf("%s =~ %s", c, paste(vars[[c]], collapse = " + "))), collapse = "\n")
  fit <- tryCatch(
    sem(paste(meas, "TV ~ PE + AM", "PE ~~ AM", sep = "\n"),
        sample.cov = S, sample.nobs = N_EFF, std.lv = TRUE, warn = FALSE),
    error = function(e) NULL)
  if (is.null(fit) || !lavInspect(fit, "converged")) return(NULL)
  ss <- standardizedSolution(fit); b <- ss[ss$op == "~", ]
  r2 <- 1 - ss$est.std[ss$lhs == "TV" & ss$op == "~~" & ss$rhs == "TV"]
  c(beta_pe = b$est.std[b$rhs == "PE"], beta_am = b$est.std[b$rhs == "AM"], R2 = unname(r2))
}

message(sprintf("[2/3] Running B = %d document-bootstrap replicates at N = %d (single-threaded, slow)...", B, N_DOC))

t0 <- Sys.time()
M <- matrix(NA_real_, B, 3, dimnames = list(NULL, c("beta_pe", "beta_am", "R2")))
ok <- 0
for (r in seq_len(B)) {
  idx <- sample(N_DOC, N_DOC, replace = TRUE)
  res <- tryCatch(fit_m6_once(corpus[idx]), error = function(e) NULL)
  if (!is.null(res)) { ok <- ok + 1; M[r, ] <- res }
  if (r %% 10 == 0 || r == B) {
    elapsed <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
    message(sprintf("  rep %3d/%d  (ok=%d)  elapsed=%.0fs  avg=%.1fs/rep  est.remaining=%.0fs",
                     r, B, ok, elapsed, elapsed / r, elapsed / r * (B - r)))
  }
}

message("[3/3] Summarizing bootstrap distribution...")

M_ok <- M[stats::complete.cases(M), , drop = FALSE]
point <- fit_m6_once(corpus)  # full-sample (non-bootstrapped) point estimate, for reference
summary_stats <- function(x) list(
  mean = mean(x), sd = sd(x),
  ci_lower = unname(quantile(x, 0.025)), ci_upper = unname(quantile(x, 0.975)))

result <- list(
  B_requested = B, B_converged = nrow(M_ok), N_doc = N_DOC, N_eff_used_for_point_estimate = N_EFF,
  point_estimate_full_sample = as.list(point),
  bootstrap = list(beta_pe = summary_stats(M_ok[, "beta_pe"]),
                    beta_am = summary_stats(M_ok[, "beta_am"]),
                    R2      = summary_stats(M_ok[, "R2"])),
  replicates = as.data.frame(M_ok),
  elapsed_seconds = as.numeric(difftime(Sys.time(), t0, units = "secs")),
  meta = list(generated_by = "04_table2_m6_bootstrap.R", seed = 20260811)
)

cat(sprintf("\nFull-sample point estimate: beta_pe=%.3f beta_am=%.3f R2=%.3f\n",
            point["beta_pe"], point["beta_am"], point["R2"]))
cat(sprintf("Bootstrap (B=%d, %d converged): beta_pe=%.3f [%.3f, %.3f]  beta_am=%.3f [%.3f, %.3f]\n",
            B, nrow(M_ok),
            result$bootstrap$beta_pe$mean, result$bootstrap$beta_pe$ci_lower, result$bootstrap$beta_pe$ci_upper,
            result$bootstrap$beta_am$mean, result$bootstrap$beta_am$ci_lower, result$bootstrap$beta_am$ci_upper))

write_json(result, OUT_JSON, pretty = TRUE, auto_unbox = TRUE, digits = 6)
write_csv(as.data.frame(M), sub("\\.json$", "_replicates.csv", OUT_JSON))
cat("\nWrote", OUT_JSON, "\n")
