#!/usr/bin/env Rscript
# Paper guide: Studies 1 and 3; Tables 2, 7 and 8; Appendix G.3
# Purpose: Check score consistency and estimate paths using the supplied frontier-model scores.
# Inputs / outputs: Bundled scores_example*_opus.csv -> m5_results.csv and m5_validation.md.

###############################################################################
# m5_opus_pathmodel.R  —  M5 (frontier LLM) validation + path model
# -----------------------------------------------------------------------------
# Validates the frontier-model annotation (claude-opus-4-8, produced by
# annotation/annotate_opus.py) against the ground-truth ratings and fits the
# path model TV ~ PE + AM on the per-unit scores. Same design as M4
# (m4_pathmodel.R) for direct comparability.
#
# No API call is made here: the script reads the cached raw scores bundled in
# study3_m4_annotation/data/scores_example{1,2}_opus.csv.
#
# Outputs: output/m5_results.csv + output/m5_validation.md
###############################################################################

## Repository root (run from root, or export SEMWE_ROOT)
ROOT <- Sys.getenv("SEMWE_ROOT", unset = getwd())
## =============================
source(file.path(ROOT, "config.R"))

suppressMessages({library(tidyverse); library(lavaan)})

FRONTIER_MODEL <- "claude-opus-4-8"    # frontier model used for the bundled scores

# ---- helper functions (identical to m4_pathmodel.R) --------------------------
qwkappa <- function(a, b, K = 5) {     # quadratically weighted Cohen's kappa
  ok <- !is.na(a) & !is.na(b); a <- a[ok]; b <- b[ok]
  if (length(a) < 5 || sd(a) == 0 || sd(b) == 0) return(NA_real_)
  O <- matrix(0, K, K)
  for (i in seq_along(a)) O[a[i], b[i]] <- O[a[i], b[i]] + 1
  W <- outer(1:K, 1:K, function(i, j) (i - j)^2 / (K - 1)^2)
  E <- outer(rowSums(O), colSums(O)) / sum(O)
  1 - sum(W * O) / sum(W * E)
}

validate <- function(d) {              # d: score, truth (both 1-5, NA allowed)
  ok <- !is.na(d$score) & !is.na(d$truth)
  tibble(n = sum(ok),
         pct_uncertain = round(mean(is.na(d$score)) * 100, 1),
         pearson_r = round(cor(d$score[ok], d$truth[ok]), 3),
         spearman  = round(cor(d$score[ok], d$truth[ok], method = "spearman"), 3),
         qw_kappa  = round(qwkappa(d$score[ok], d$truth[ok]), 3),
         accuracy  = round(mean(d$score[ok] == d$truth[ok]), 3),
         within1   = round(mean(abs(d$score[ok] - d$truth[ok]) <= 1), 3))
}

fit_path <- function(wide, label) {    # path TV ~ PE + AM, standardized, FIML
  d <- wide %>% select(PE, AM, TV)
  d <- d[rowSums(!is.na(d)) >= 2, ]    # keep rows with >=2 constructs (FIML uses them)
  if (sum(complete.cases(d)) < 30)
    return(tibble(model = label, beta_pe = NA, beta_am = NA, R2 = NA, n_obs = sum(complete.cases(d))))
  d <- as.data.frame(scale(d, center = colMeans(d, na.rm = TRUE),
                           scale = apply(d, 2, sd, na.rm = TRUE)))
  fit <- sem("TV ~ PE + AM\n PE ~~ AM", data = d, missing = "ml", fixed.x = FALSE)
  pe  <- standardizedSolution(fit); b <- pe %>% filter(op == "~")
  r2  <- 1 - (pe %>% filter(lhs == "TV", op == "~~", rhs == "TV") %>% pull(est.std))
  tibble(model = label,
         beta_pe = round(b$est.std[b$rhs == "PE"], 3), p_pe = round(b$pvalue[b$rhs == "PE"], 4),
         beta_am = round(b$est.std[b$rhs == "AM"], 3), p_am = round(b$pvalue[b$rhs == "AM"], 4),
         R2 = round(r2, 3), n_obs = nrow(d))
}


to_wide <- function(scores) {          # one row per person, columns PE/AM/TV
  scores %>% mutate(score = suppressWarnings(as.integer(score))) %>%
    select(person_id, construct, score) %>%
    distinct(person_id, construct, .keep_all = TRUE) %>%
    pivot_wider(names_from = construct, values_from = score)
}

process <- function(path, ex_label) {
  if (!file.exists(path)) { message("MISSING file: ", path); return(NULL) }
  s <- read_csv(path, show_col_types = FALSE) %>%
       mutate(score = suppressWarnings(as.integer(score)),
              truth = suppressWarnings(as.integer(truth)))
  val  <- s %>% group_by(construct) %>% group_modify(~ validate(.x)) %>%
          ungroup() %>% mutate(example = ex_label, .before = 1)
  wide <- to_wide(s)
  pm   <- fit_path(wide, sprintf("M5: LLM annotation, frontier %s (%s)", FRONTIER_MODEL, ex_label))
  list(val = val, path = pm)
}

# ---- run ---------------------------------------------------------------------
r1 <- process(PATH_SCORES_EX1_OPUS, "Example 1 (synthetic, EN)")
r2 <- process(PATH_SCORES_EX2_OPUS, "Example 2 (Polish)")

val_all  <- bind_rows(r1$val, r2$val)
path_all <- bind_rows(r1$path, r2$path)

write_csv(path_all, file.path(OUT_DIR, "m5_results.csv"))

sink(file.path(OUT_DIR, "m5_validation.md"))
cat(sprintf("# M5 — validation of the frontier LLM annotation (%s, temperature 0)\n\n", FRONTIER_MODEL))
cat("Same prompt codebook and documents as M4 (see annotation/codebook.md); ",
    "scores read from the bundled raw files, no API call.\n\n", sep = "")
cat("| Example | Construct | n | % uncertain | Pearson r | Spearman | QW-kappa | Accuracy | within±1 |\n")
cat("|---|---|---|---|---|---|---|---|---|\n")
for (i in seq_len(nrow(val_all))) with(val_all[i, ],
  cat(sprintf("| %s | %s | %d | %s | %s | %s | %s | %s | %s |\n",
      example, construct, n, pct_uncertain, pearson_r, spearman, qw_kappa, accuracy, within1)))
cat("\n## Path coefficients on the LLM scores (TV ~ PE + AM, standardized)\n\n")
cat("| Model | beta_pe | beta_am | R2 | n |\n|---|---|---|---|---|\n")
for (i in seq_len(nrow(path_all))) with(path_all[i, ],
  cat(sprintf("| %s | %s | %s | %s | %s |\n", model, beta_pe, beta_am, R2, n_obs)))
sink()

message("=== M5 validation ===");  print(val_all,  width = Inf)
message("=== M5 path rows ===");   print(path_all, width = Inf)
message("Wrote output/m5_results.csv and output/m5_validation.md")
