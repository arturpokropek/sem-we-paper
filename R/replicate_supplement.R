#!/usr/bin/env Rscript
# Paper guide: Tables 3, 4, 8 and 9
# Purpose: Convenience wrapper for geometry, M4, M5 and X structural analyses.
# Inputs / outputs: Sources four scripts; slow simulations and bootstrap remain commented out.
# Each analysis can also be run separately to inspect its output and warnings.

###############################################################################
# replicate_supplement.R  —  replication of the supplementary analyses
# -----------------------------------------------------------------------------
# Runs the analyses below in sequence. Simulation and bootstrap calls are
# commented out because they retrain embeddings; uncomment them to run.
#
# Run from the repository root: Rscript R/replicate_supplement.R
###############################################################################

## Repository root (run from root, or export SEMWE_ROOT)
ROOT <- Sys.getenv("SEMWE_ROOT", unset = getwd())
## =============================
source(file.path(ROOT, "config.R"))

run <- function(relpath) {                       # run a script in a separate environment
  f <- file.path(ROOT, relpath)
  cat("\n#####  ", relpath, "  #####\n")
  source(f, local = new.env())
}

## 1. Within-pole and between-pole similarity diagnostics (Tables 3 and 4) ----
run("R/mechanism_diagnostic.R")                  # fast (uses the cached embedding)

## 2. M4 validation (r / weighted kappa / accuracy) + path model on LLM scores ----
run("R/m4_pathmodel.R")                          # requires study3_m4_annotation/data/scores_example*.csv

## 3. M5 (frontier LLM) validation + path model from the bundled Opus scores ----
run("R/m5_opus_pathmodel.R")                     # no API call; reads scores_example*_opus.csv

## 4. Example 3 (real Twitter) — polychoric -> SEM skeleton ----
run("R/example3_twitter_sem.R")                  # uses bundled derived stance labels

## 5. Study 2a — end-to-end simulation (resample corpus -> retrain w2v -> SEM) ----
#    Retrains across seven corpus sizes; uncomment to compute from scratch.
# run("study4_simulations/sim_extended.R")

## 6. Study 2b — empirical effective sample size ----
#    Runs 40 retrains per cell across 12 cells; uncomment to compute from scratch.
# run("study4_simulations/sim2b_extended.R")

## 7. Document bootstrap for SEM-WE SEs / 95% CIs (Tables with intervals) ----
#    VERY SLOW (B = 120 word2vec retrains per corpus, several hours). The bundled
#    results are in output/bootstrap_semwe_results.csv. Uncomment to regenerate.
# run("R/bootstrap_semwe.R")

cat("\nSupplement replication finished. Simulation and bootstrap blocks (5-7) are\n",
    "disabled by default; uncomment to regenerate from scratch. Results are written\n",
    "to output/.\n", sep = "")
