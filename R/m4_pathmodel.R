#!/usr/bin/env Rscript
# Paper guide: Studies 1 and 3; Tables 2, 7 and 8; Appendix G.3
# Purpose: Validate local-model scores against ratings before fitting the person-level path model.
# Inputs / outputs: Bundled scores_example*.csv -> m4_results.csv and m4_validation.md.

###############################################################################
# m4_pathmodel.R  —  validation of the LLM annotation (M4) + path model
# -----------------------------------------------------------------------------
# Checks how well the local LLM rated the attitudes (r, rho, weighted kappa,
# accuracy), then fits the path model TV ~ PE + AM on per-person LLM scores
# (the analogue of the reference model from the survey/personas).
# M5 (the frontier model) is implemented separately in m5_opus_pathmodel.R
# (no paid API call).
#
# Reads the bundled scores_example*.csv files; no annotation run is required.
# Writes:
#   output/m4_results.csv      — M4 path rows, both examples
#   output/m4_validation.md    — validation table
###############################################################################

## Repository root (run from root, or export SEMWE_ROOT)
ROOT <- Sys.getenv("SEMWE_ROOT", unset = getwd())
## =============================
source(file.path(ROOT, "config.R"))

suppressMessages({library(tidyverse); library(lavaan)})

FRONTIER_MODEL <- "claude-opus-4-8"    # frontier model used for the reported M5 run

# ---- helper functions ------------------------------------------------------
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

# Scale using available values, then let FIML use incomplete response patterns.
# Complete-case counts and retained-row counts answer different questions.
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

crosstab_md <- function(s, ex_label) { # cross-tabulation: truth (rows) x LLM (columns)
  out <- sprintf("\n### Cross-tabulations (truth rows x LLM columns) — %s\n", ex_label)
  for (con in c("PE", "AM", "TV")) {
    d <- s %>% filter(construct == con, !is.na(score), !is.na(truth))
    if (nrow(d) == 0) next
    M <- table(factor(d$truth, 1:5), factor(d$score, 1:5))
    out <- paste0(out, sprintf("\n**%s** (n=%d)\n\n| truth\\\\LLM | 1 | 2 | 3 | 4 | 5 | n | diag%% |\n|---|---|---|---|---|---|---|---|\n", con, nrow(d)))
    for (i in 1:5) {
      rt <- sum(M[i, ]); dg <- if (rt) round(100 * M[i, i] / rt) else 0
      out <- paste0(out, sprintf("| %d | %d | %d | %d | %d | %d | %d | %d%% |\n",
                                 i, M[i,1], M[i,2], M[i,3], M[i,4], M[i,5], rt, dg))
    }
  }
  out
}

# One topic-matched score is expected per person and construct. distinct()
# keeps the first duplicate.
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
  pm   <- fit_path(wide, sprintf("M4: LLM annotation, local (%s)", ex_label))
  list(val = val, path = pm, n_persons = nrow(wide), ct = crosstab_md(s, ex_label))
}

# ---- run -------------------------------------------------------------------
r1 <- process(PATH_SCORES_EX1, "Example 1 (synthetic, EN)")
r2 <- process(PATH_SCORES_EX2, "Example 2 (Polish)")

val_all  <- bind_rows(r1$val, r2$val)
path_all <- bind_rows(r1$path, r2$path)


write_csv(path_all, file.path(OUT_DIR, "m4_results.csv"))

sink(file.path(OUT_DIR, "m4_validation.md"))
cat("# M4 — validation of the local LLM annotation (temperature 0)\n\n")
cat("Per-document LLM scores vs the reference truth (Example 1: persona rating; ",
    "Example 2: Likert item from the panel), per construct.\n\n", sep = "")
cat("| Example | Construct | n | % uncertain | Pearson r | Spearman | QW-kappa | Accuracy | within±1 |\n")
cat("|---|---|---|---|---|---|---|---|---|\n")
for (i in seq_len(nrow(val_all))) with(val_all[i, ],
  cat(sprintf("| %s | %s | %d | %s | %s | %s | %s | %s | %s |\n",
      example, construct, n, pct_uncertain, pearson_r, spearman, qw_kappa, accuracy, within1)))
cat("\n## Path coefficients on the LLM scores (TV ~ PE + AM, standardized)\n\n")
cat("| Model | beta_pe | beta_am | R2 | n |\n|---|---|---|---|---|\n")
for (i in seq_len(nrow(path_all))) with(path_all[i, ],
  cat(sprintf("| %s | %s | %s | %s | %s |\n", model, beta_pe, beta_am, R2, n_obs)))
if (!is.null(r1)) cat(r1$ct)
if (!is.null(r2)) cat(r2$ct)
sink()

message("=== M4 validation ===");  print(val_all,  width = Inf)
message("=== M4/M5 path rows ==="); print(path_all, width = Inf)
message("Wrote output/m4_results.csv and output/m4_validation.md")
