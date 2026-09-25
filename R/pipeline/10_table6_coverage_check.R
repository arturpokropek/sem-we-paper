# Paper guide: Study 2b; Appendix C.3
# Purpose: Measure the fraction of retrains within 1.96 empirical SDs of each cell mean.
# Inputs / outputs: Bundled output/table6_neff_ci.json raw draws -> table6_coverage_check.csv.

# =============================================================================
# 10_table6_coverage_check.R
#
# Check the coefficient distributions from the 40 retrains per cell in
# 07_table6_neff_ci.R. For each cell and path, count estimates within
# 1.96 empirical SDs of the cell mean. Equivalently, count intervals centered
# on each estimate that contain that mean.
#
# The mean and SD use the same draws being checked. This is a descriptive
# distribution check, not confidence-interval coverage of a known population
# parameter or a validation of the tail assumptions used by SEM fit indices.
# It uses empirical SDs rather than the per-retrain analytic SEs at N_ref=1000.
#
# Usage: Rscript 10_table6_coverage_check.R
# =============================================================================

suppressPackageStartupMessages({library(jsonlite)})

ROOT <- Sys.getenv("SEMWE_ROOT", unset = getwd())
source(file.path(ROOT, "config.R"))
raw <- fromJSON(file.path(ROOT, "output", "table6_neff_ci.json"), simplifyVector = FALSE)$raw_draws

coverage_at_95 <- function(x) {
  n <- length(x)
  m <- mean(unlist(x)); s <- sd(unlist(x))
  lo <- m - 1.96 * s; hi <- m + 1.96 * s
  mean(sapply(x, function(v) v >= lo & v <= hi))
}

rows <- list()
for (key in names(raw)) {
  cell <- raw[[key]]
  cov_pe <- coverage_at_95(cell$bpe)
  cov_am <- coverage_at_95(cell$bam)
  rows[[length(rows) + 1]] <- data.frame(
    n_docs = cell$n_docs, d = cell$d,
    coverage_pe = round(cov_pe, 3), coverage_am = round(cov_am, 3))
  cat(sprintf("  n=%5d d=%3d  coverage_PE=%.0f%%  coverage_AM=%.0f%%\n",
              cell$n_docs, cell$d, 100 * cov_pe, 100 * cov_am))
}
res <- do.call(rbind, rows)
res <- res[order(res$n_docs, res$d), ]

B <- length(raw[[1]]$bpe)  # 40
se_at_95 <- sqrt(0.95 * 0.05 / B)
cat(sprintf("\nB = %d retrains/cell. SE of a 95%%-nominal coverage estimate at this B: %.3f\n", B, se_at_95))
cat(sprintf("Range across all cells: PE [%.0f%%, %.0f%%], AM [%.0f%%, %.0f%%]\n",
            100 * min(res$coverage_pe), 100 * max(res$coverage_pe),
            100 * min(res$coverage_am), 100 * max(res$coverage_am)))

write.csv(res, file.path(OUT_DIR, "table6_coverage_check.csv"), row.names = FALSE)
cat("\nWrote", file.path(OUT_DIR, "table6_coverage_check.csv"), "\n")
