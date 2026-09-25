# Paper guide: Study 2b; Equations 7-8; Appendix C.4
# Purpose: Fit fixed and free log-scale effective-N approximations and report calibration diagnostics.
# Inputs / outputs: Bundled output/table6_neff_ci.csv -> equation4_refit.json.

# =============================================================================
# 11_effective_n_calibration.R
#
# The effective-N approximation (Neff = n^1.5 * d^0.5 / C) is a
# closed-form summary of the Study 2b grid (Table 6). This script refits it to
# Table 6 (output/table6_neff_ci.csv): the constant C for the fixed exponents
# (3/2, 1/2) with its fit quality (log-scale R2), and the free-exponent fit
# (exponents on n and d).
#
# Both paths (PE, AM) are pooled into one fit (a single pair of exponents, not
# separate per path).
#
# Also reports the free-exponent fit's own implied constant (C_free =
# exp(-intercept)) and its collinearity with the exponent estimates: freeing
# the exponents also frees this constant away from 3000, and the two trade
# off strongly because the fit extrapolates to n=1, d=1, well outside the
# grid's range.
#
# Usage: Rscript 11_effective_n_calibration.R
# =============================================================================

ROOT <- Sys.getenv("SEMWE_ROOT", unset = getwd())
source(file.path(ROOT, "config.R"))
d <- read.csv(file.path(ROOT, "output", "table6_neff_ci.csv"))

long <- rbind(
  data.frame(n = d$n_docs, d = d$d, Neff = d$Neff_pe, path = "PE"),
  data.frame(n = d$n_docs, d = d$d, Neff = d$Neff_am, path = "AM")
)
long$logNeff <- log(long$Neff)
long$logn <- log(long$n)
long$logd <- log(long$d)

# ---- Fixed-exponent model (before the document-count cap): Neff = n^1.5 d^0.5 / C
fixed_offset <- 1.5 * long$logn + 0.5 * long$logd - long$logNeff
C_hat <- exp(mean(fixed_offset))
pred_fixed <- 1.5 * long$logn + 0.5 * long$logd - log(C_hat)
r2_fixed <- 1 - sum((long$logNeff - pred_fixed)^2) / sum((long$logNeff - mean(long$logNeff))^2)

cat(sprintf("Fixed-exponent (3/2, 1/2) fit:\n  C = %.1f\n  R2 (log scale) = %.3f\n\n",
            C_hat, r2_fixed))

# ---- Free-exponent model: log(Neff) = a*log(n) + b*log(d) + intercept
fit_free <- lm(logNeff ~ logn + logd, data = long)
r2_free <- summary(fit_free)$r.squared
se_free <- summary(fit_free)$coefficients[, "Std. Error"]

cat("Free-exponent fit:\n")
print(summary(fit_free)$coefficients)
cat(sprintf("\n  exponent on n = %.2f +/- %.2f SE (fixed-exponent comparison: 3/2)\n",
            coef(fit_free)["logn"], se_free["logn"]))
cat(sprintf("  exponent on d = %.2f +/- %.2f SE (fixed-exponent comparison: 1/2)\n",
            coef(fit_free)["logd"], se_free["logd"]))
cat(sprintf("  R2 (log scale) = %.3f (free-exponent diagnostic)\n", r2_free))
cat(sprintf("  n exponent within 1 SE of 3/2? %s\n", abs(coef(fit_free)["logn"] - 1.5) <= se_free["logn"]))
cat(sprintf("  d exponent within 1 SE of 1/2? %s\n", abs(coef(fit_free)["logd"] - 0.5) <= se_free["logd"]))

# ---- Free-exponent model's own implied constant.
# log(Neff) = a*logn + b*logd + intercept  <=>  Neff = n^a * d^b / C_free, with C_free = exp(-intercept).
# Freeing the exponents also estimates the normalizing constant rather than fixing it at 3000.
intercept_free <- unname(coef(fit_free)["(Intercept)"])
C_free <- exp(-intercept_free)
cat(sprintf("  implied constant of the free-exponent fit (C_free = exp(-intercept)): %.1f (fixed-exponent C = %.1f)\n",
            C_free, C_hat))

# This constant is not treated as an alternative to 3000: the fit extrapolates to n=1, d=1
# (log(n)=0, log(d)=0), far outside the grid's actual range (n: 1,000-8,400), so the intercept and
# exponent estimates trade off strongly against each other. The correlations below
# quantify this dependence.
vc <- vcov(fit_free)
corr_intercept_logn <- vc["(Intercept)", "logn"] / sqrt(vc["(Intercept)", "(Intercept)"] * vc["logn", "logn"])
corr_intercept_logd <- vc["(Intercept)", "logd"] / sqrt(vc["(Intercept)", "(Intercept)"] * vc["logd", "logd"])
cat(sprintf("  corr(intercept, n-exponent) = %.2f, corr(intercept, d-exponent) = %.2f -- the grid's log(n) range is [%.1f, %.1f] (n = %d-%d), so the fit extrapolates to n=1, d=1 to obtain C_free\n",
            corr_intercept_logn, corr_intercept_logd, min(long$logn), max(long$logn), min(long$n), max(long$n)))

# ---- Headline citation check (n=8400, d=100)
row_8400_100 <- d[d$n_docs == 8400 & d$d == 100, ]
cat(sprintf("\nAt n=8,400, d=100: Neff_PE = %d, Neff_AM = %d (Table 6: 3,652 / 3,521)\n",
            row_8400_100$Neff_pe, row_8400_100$Neff_am))

# ---- Vocabulary range cited in Appendix C.4
cat(sprintf("Vocabulary range across the grid: %d-%d (Table 6: 3,456-7,828)\n",
            min(d$V), max(d$V)))

out <- list(
  C_hat = round(C_hat, 1),
  r2_fixed = round(r2_fixed, 3),
  free_exponent_n = round(unname(coef(fit_free)["logn"]), 2),
  free_exponent_d = round(unname(coef(fit_free)["logd"]), 2),
  r2_free = round(r2_free, 3),
  C_free = round(C_free, 1),
  corr_intercept_n_exponent = round(corr_intercept_logn, 2),
  corr_intercept_d_exponent = round(corr_intercept_logd, 2),
  neff_pe_8400_100 = row_8400_100$Neff_pe,
  neff_am_8400_100 = row_8400_100$Neff_am,
  vocab_min = min(d$V), vocab_max = max(d$V),
  meta = list(generated_by = "11_effective_n_calibration.R", source = "output/table6_neff_ci.csv")
)
jsonlite::write_json(out, file.path(OUT_DIR, "equation4_refit.json"),
                      pretty = TRUE, auto_unbox = TRUE, digits = 6)
cat("\nWrote output/equation4_refit.json\n")
