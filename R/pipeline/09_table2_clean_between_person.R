# Paper guide: Study 1; Table 2; Appendix D
# Purpose: Verify constant within-person attitudes and fit the benchmark on unique personas.
# Inputs / outputs: Synthetic corpus -> table2_clean_between_person.json.

# =============================================================================
# 09_table2_clean_between_person.R
#
# Compute the persona-attitude benchmark reported in Table 2.
# Each persona contributes three posts with identical attitude ratings.
# Retain one record per persona and fit the standardized path model
# on the 2,800 independent personas, including standard errors and
# 95% confidence intervals.
#
# Verify the repeated ratings before fitting: the independent observation
# is a persona, not each of its three posts.
#
# Usage: Rscript 09_table2_clean_between_person.R
# =============================================================================

suppressPackageStartupMessages({library(tidyverse); library(lavaan)})

ROOT <- Sys.getenv("SEMWE_ROOT", unset = getwd())
source(file.path(ROOT, "config.R"))

df <- read_csv2(PATH_TWEETS_EN, locale = locale(encoding = "UTF-8"), show_col_types = FALSE) %>%
  mutate(
    trust_vaccines = suppressWarnings(as.numeric(trust_vaccines)),
    pro_env        = suppressWarnings(as.numeric(pro_env)),
    accept_mig     = suppressWarnings(as.numeric(accept_mig))
  )

cat("Total rows (posts):", nrow(df), "\n")
cat("Unique persons:", n_distinct(df$person_id), "\n")

persons <- df %>% distinct(person_id, .keep_all = TRUE) %>%
  select(person_id, trust_vaccines, pro_env, accept_mig)
cat("Rows after dedup to one-per-person:", nrow(persons), "\n\n")

# Check that each persona's three posts carry the same attitude ratings.
check <- df %>% group_by(person_id) %>%
  summarise(sd_tv = sd(trust_vaccines), sd_pe = sd(pro_env), sd_am = sd(accept_mig), n = n())
cat("Max within-person SD across all three attitudes (should be 0):",
    max(check$sd_tv, check$sd_pe, check$sd_am, na.rm = TRUE), "\n")
cat("Median posts per person:", median(check$n), "\n\n")

# --- single-level benchmark on the 2,800 unique personas -------------------
d <- persons %>% drop_na(trust_vaccines, pro_env, accept_mig)
for (v in c("trust_vaccines", "pro_env", "accept_mig")) d[[v]] <- as.numeric(scale(d[[v]]))

fit <- sem("trust_vaccines ~ b1*pro_env + b2*accept_mig\n pro_env ~~ accept_mig",
           data = d, estimator = "ML")
ss <- standardizedSolution(fit, ci = TRUE, level = 0.95)
b1 <- ss[ss$lhs == "trust_vaccines" & ss$rhs == "pro_env" & ss$op == "~", ]
b2 <- ss[ss$lhs == "trust_vaccines" & ss$rhs == "accept_mig" & ss$op == "~", ]
r2 <- unname(lavInspect(fit, "rsquare")["trust_vaccines"])

cat(sprintf("Persona-attitude benchmark on %d unique personas:\n", nrow(d)))
cat(sprintf("  beta_pe = %.4f [%.4f, %.4f]  se=%.4f  p=%.4g\n",
            b1$est.std, b1$ci.lower, b1$ci.upper, b1$se, b1$pvalue))
cat(sprintf("  beta_am = %.4f [%.4f, %.4f]  se=%.4f  p=%.4g\n",
            b2$est.std, b2$ci.lower, b2$ci.upper, b2$se, b2$pvalue))
cat(sprintf("  R2 = %.4f\n\n", r2))

library(jsonlite)
out <- list(
  n_posts = nrow(df), n_persons = nrow(persons), n_used = nrow(d),
  max_within_person_sd = max(check$sd_tv, check$sd_pe, check$sd_am, na.rm = TRUE),
  clean_between_person = list(
    beta_pe = b1$est.std, se_pe = b1$se, ci_pe = c(b1$ci.lower, b1$ci.upper), p_pe = b1$pvalue,
    beta_am = b2$est.std, se_am = b2$se, ci_am = c(b2$ci.lower, b2$ci.upper), p_am = b2$pvalue,
    R2 = r2),
  meta = list(generated_by = "09_table2_clean_between_person.R")
)
write_json(out, file.path(OUT_DIR, "table2_clean_between_person.json"), pretty = TRUE, auto_unbox = TRUE, digits = 6)
cat("\nWrote", file.path(OUT_DIR, "table2_clean_between_person.json"), "\n")
