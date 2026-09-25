#!/usr/bin/env Rscript
# Paper guide: Study 3; Appendix E
# Purpose: Select GRUPA 1, map survey items, filter complete ratings and usable text, create long/concat inputs.
# Inputs / outputs: Restricted SPSS file -> two restricted CSV files under study2_polish/data/.

###############################################################################
# extract_survey2_grupa1.R  —  from raw SPSS to analysis CSVs (Study 3 / Polish survey)
# -----------------------------------------------------------------------------
# Extracts the GRUPA 1 subsample from the raw .sav file (592 respondents with a
# complete set of 3 open-ended responses) and writes the two formats used by
# the rest of the pipeline:
#   - long   : 3 documents per person (as in the synthetic corpus),
#   - concat : 1 document per person (3 responses concatenated).
# Along the way it prints text-length descriptives and a reference path model
# on the survey items.
#
# Requires the restricted SPSS input; the resulting text CSVs are not bundled.
# Run from the repository root: Rscript R/extract_survey2_grupa1.R
###############################################################################

## Repository root (run from root, or export SEMWE_ROOT)
ROOT <- Sys.getenv("SEMWE_ROOT", unset = getwd())
## =============================
source(file.path(ROOT, "config.R"))

suppressPackageStartupMessages({library(haven); library(dplyr); library(tidyr); library(readr); library(lavaan)})

df <- read_sav(PATH_PL_SAV)

g1 <- df %>%
  filter(GRUPA == 1) %>%
  select(person_id = id,
         pro_env        = P12_3,    # 1-5 Likert items = attitude reference
         accept_mig     = P12_5,
         trust_vaccines = P12_6,
         text_pe = A21,             # open-ended responses: climate / immigration / vaccines
         text_am = A23,
         text_tv = A25) %>%
  mutate(across(c(pro_env, accept_mig, trust_vaccines), as.numeric)) %>%
  mutate(across(starts_with("text_"), trimws)) %>%
  filter(!is.na(pro_env), !is.na(accept_mig), !is.na(trust_vaccines),
         nchar(text_pe) > 10, nchar(text_am) > 10, nchar(text_tv) > 10)

cat("After filtering: ", nrow(g1), " respondents\n\n")
cat("Text lengths (characters):\n")
for (v in c("text_pe", "text_am", "text_tv"))
  cat(sprintf("  %s: mean=%.0f, range %d-%d\n",
              v, mean(nchar(g1[[v]])), min(nchar(g1[[v]])), max(nchar(g1[[v]]))))

cat("\nReference path model on the GRUPA 1 survey items:\n")
d   <- g1 %>% select(pro_env, accept_mig, trust_vaccines) %>% mutate(across(everything(), ~ as.numeric(scale(.))))
fit <- sem("trust_vaccines ~ b1*pro_env + b2*accept_mig\n pro_env ~~ accept_mig", data = d, estimator = "ML")
p   <- parameterEstimates(fit, standardized = TRUE)
b1  <- p[p$lhs=="trust_vaccines" & p$rhs=="pro_env"    & p$op=="~", ]
b2  <- p[p$lhs=="trust_vaccines" & p$rhs=="accept_mig" & p$op=="~", ]
cat(sprintf("  PE -> TV: beta = %+.3f (p=%.4f)\n", b1$std.all, b1$pvalue))
cat(sprintf("  AM -> TV: beta = %+.3f (p=%.4f)\n", b2$std.all, b2$pvalue))
cat(sprintf("  R^2 = %.3f, n = %d\n", lavInspect(fit, "rsquare")["trust_vaccines"], nrow(d)))

# long format: 3 documents per person
long_df <- g1 %>%
  select(person_id, pro_env, accept_mig, trust_vaccines, text_pe, text_am, text_tv) %>%
  pivot_longer(cols = starts_with("text_"), names_to = "topic", values_to = "tweet") %>%
  mutate(topic = sub("text_", "", topic))
write_csv2(long_df, PATH_PL_LONG)
cat(sprintf("\nWrote long: %d rows (= %d persons x 3 topics) -> %s\n",
            nrow(long_df), n_distinct(long_df$person_id), PATH_PL_LONG))

# concat format: 1 document per person
wide_df <- g1 %>%
  mutate(tweet = paste(text_pe, text_am, text_tv, sep = "  ")) %>%
  select(person_id, pro_env, accept_mig, trust_vaccines, tweet) %>%
  mutate(topic = "concatenated")
write_csv2(wide_df, PATH_PL_CONCAT)
cat(sprintf("Wrote concat: %d rows (1 per person) -> %s\n", nrow(wide_df), PATH_PL_CONCAT))
