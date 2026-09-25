#!/usr/bin/env Rscript
# Paper guide: Study 4; Table 9; Appendix F.6
# Purpose: Aggregate signed tweet stances to authors and fit ordinal and continuous path models.
# Inputs / outputs: Bundled human/LLM/BERT label files -> example3_results.csv; no raw text or checkpoint needed.

###############################################################################
# example3_twitter_sem.R  —  illustrative study with real Twitter data (Example 3)
# -----------------------------------------------------------------------------
# Bundled derived human, LLM and BERT labels support both estimation tracks.
# Schema: study5_twitter/data/TEMPLATE_README.txt. Raw tweet text is not needed.
#
# Plan: each rating source -> 3x3 construct correlation matrix -> the same
#       structural model  TV ~ PE + AM  in lavaan.
#   - ordinal codings (Human, LLM) -> POLYCHORIC matrix (Track A, WLSMV),
#   - additionally user-level net-stance -> linear SEM (Track B, robustness check).
#
# Run:     Rscript example3_twitter_sem.R
# Output:  output/example3_results.csv
###############################################################################

## Repository root (run from root, or export SEMWE_ROOT)
ROOT <- Sys.getenv("SEMWE_ROOT", unset = getwd())
## =============================
source(file.path(ROOT, "config.R"))

suppressMessages({library(tidyverse); library(lavaan)})

H <- PATH_TW_HUMAN
L <- PATH_TW_LLM
B <- PATH_TW_BERT

# A file counts as an "empty template" if it does not exist or has only a header (0 data rows).
has_data <- function(path) {
  if (!file.exists(path)) return(FALSE)
  nrow(suppressWarnings(read_csv(path, show_col_types = FALSE, progress = FALSE))) > 0
}
if (!has_data(H) && !has_data(L) && !has_data(B)) {
  message("Example 3: no data in:\n  ", H, "\n  ", L, "\n  ", B,
          "\nAdd rows following study5_twitter/data/TEMPLATE_README.txt and rerun. Exiting.")
  quit(save = "no", status = 0)
}

STRUCT <- "TV ~ PE + AM\n PE ~~ AM"   # structural model — the same in all examples

# ---- Track A: ordinal stance -> polychoric matrix -> SEM (WLSMV) ----
fit_polychoric_sem <- function(df, label) {
  wide <- df %>%
    mutate(stance = as.integer(stance)) %>%
    group_by(user_id, construct) %>%                              # aggregate tweet -> user
    summarise(stance = round(mean(stance, na.rm = TRUE)), .groups = "drop") %>%
    pivot_wider(names_from = construct, values_from = stance) %>%
    select(user_id, PE, AM, TV)
  d <- wide %>% select(PE, AM, TV) %>%
       mutate(across(everything(), ~ ordered(.)))                 # ordered -> lavaan uses polychorics + WLSMV
  fit <- sem(STRUCT, data = as.data.frame(d), ordered = c("PE", "AM", "TV"),
             estimator = "WLSMV", missing = "pairwise")
  ps <- standardizedSolution(fit); b <- ps %>% filter(op == "~")
  r2 <- 1 - (ps %>% filter(lhs == "TV", op == "~~", rhs == "TV") %>% pull(est.std))
  tibble(model = label, route = "polychoric->WLSMV",
         beta_pe = round(b$est.std[b$rhs == "PE"], 3),
         beta_am = round(b$est.std[b$rhs == "AM"], 3),
         R2 = round(r2, 3), n_obs = nrow(wide))
}

# ---- Track B: user-level net-stance -> linear SEM (robustness check) ----
fit_netstance_sem <- function(df, label) {
  wide <- df %>%
    mutate(stance = as.integer(stance)) %>%
    group_by(user_id, construct) %>%
    summarise(net = mean(stance, na.rm = TRUE), .groups = "drop") %>%   # continuous net-stance
    pivot_wider(names_from = construct, values_from = net) %>%
    select(PE, AM, TV)
  d <- as.data.frame(scale(wide))
  fit <- sem(STRUCT, data = d, missing = "ml", fixed.x = FALSE)
  ps <- standardizedSolution(fit); b <- ps %>% filter(op == "~")
  r2 <- 1 - (ps %>% filter(lhs == "TV", op == "~~", rhs == "TV") %>% pull(est.std))
  tibble(model = label, route = "net-stance->linear",
         beta_pe = round(b$est.std[b$rhs == "PE"], 3),
         beta_am = round(b$est.std[b$rhs == "AM"], 3),
         R2 = round(r2, 3), n_obs = nrow(wide))
}


# ---- run -------------------------------------------------------------------
res <- list()
if (has_data(H)) { h <- read_csv(H, show_col_types = FALSE)
  res <- c(res, list(fit_polychoric_sem(h, "M0: Human (polychoric)"),
                     fit_netstance_sem(h,  "M0: Human (net-stance)"))) }
if (has_data(L)) { l <- read_csv(L, show_col_types = FALSE)
  res <- c(res, list(fit_polychoric_sem(l, "M4: LLM (polychoric)"),
                     fit_netstance_sem(l,  "M4: LLM (net-stance)"))) }
if (has_data(B)) { b <- read_csv(B, show_col_types = FALSE)
  res <- c(res, list(fit_polychoric_sem(b, "BERT (polychoric)"),
                     fit_netstance_sem(b,  "BERT (net-stance)"))) }

out <- bind_rows(res)
write_csv(out, file.path(OUT_DIR, "example3_results.csv"))
print(out, width = Inf)
message("Tweet-matched agreement: use twitter_analysis/agreement_table13.py (restricted inputs required).")
message("Example 3 results written to output/example3_results.csv")
