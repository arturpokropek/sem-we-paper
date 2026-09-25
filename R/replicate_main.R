#!/usr/bin/env Rscript
# Paper guide: Studies 1 and 3; Tables 2 and 7
# Purpose: Read precomputed M1-M6 results, then refit synthetic M6 from cached vectors.
# Inputs / outputs: Bundled caches -> printed comparison tables and live synthetic coefficients.
# Reading note: The Polish rows are read from tables instead of refitting.

###############################################################################
# replicate_main.R  —  MAIN replication (results reported in the article text)
# -----------------------------------------------------------------------------
# Reproduces the main M1-M6 model ladder for Study 1 (synthetic corpus) and
# Empirical Example 1 (Polish Survey2), then refits SEM-WE (M6) live from the
# cached word2vec model. It reads precomputed results — fast and byte-for-byte
# reproducible. The heavier steps (indicator selection, simulations) are in
# replicate_supplement.R.
#
# Run:       Rscript replicate_main.R
# Packages:  tidyverse, lavaan, word2vec, jsonlite
###############################################################################

## Repository root (run from root, or export SEMWE_ROOT)
ROOT <- Sys.getenv("SEMWE_ROOT", unset = getwd())
## ========================================================
source(file.path(ROOT, "config.R"))

suppressMessages({library(tidyverse); library(lavaan); library(word2vec); library(jsonlite)})

## ---------------------------------------------------------------------------
## 1. M1-M6 ladder from the precomputed pipeline results
## ---------------------------------------------------------------------------
# Read and relabel precomputed M1-M3 and M6 results from the SEM pipeline.
# The M4 results are produced by m4_pathmodel.R.
relabel <- function(d) d %>% mutate(M = recode(model,
  "A2c: count + stance"                   = "M1 Dictionary stance count",
  "A2b: cosine + PRO-only"                = "M2 DDR PRO-only",
  "A2a: cosine + stance"                  = "M3 DDR stance contrast",
  "A1: SEM-WE matrix (Pokropek extended)" = "M6 SEM-WE",
  "A1: SEM-WE matrix"                     = "M6 SEM-WE", .default = NA_character_))

study1 <- read_csv(PATH_SEM_EN, show_col_types = FALSE) %>%
  filter(level == "single") %>% relabel() %>% filter(!is.na(M)) %>%
  select(M, beta_pe, beta_am, R2)
emp1 <- read_csv(PATH_SEM_PL, show_col_types = FALSE) %>%
  filter(level == "single") %>% relabel() %>% filter(!is.na(M)) %>%
  select(M, beta_pe, beta_am, R2)
emp1_long <- read_csv(PATH_SEM_PL_LONG, show_col_types = FALSE) %>%
  filter(level == "single") %>% relabel() %>% filter(!is.na(M)) %>%
  select(M, beta_pe, beta_am, R2)
# Read the supplied M4/M5 result files. Running the path-model scripts writes
# to OUT_DIR; this table continues to read PATH_M4_RESULTS and PATH_M5_RESULTS.
m4 <- read_csv(PATH_M4_RESULTS, show_col_types = FALSE)   # M4 rows
if (file.exists(PATH_M5_RESULTS)) {                       # real M5 rows (frontier LLM)
  m4 <- bind_rows(m4 %>% filter(!grepl("PLACEHOLDER", model)),
                  read_csv(PATH_M5_RESULTS, show_col_types = FALSE))
}

cat("=== Study 1 (synthetic) — main ladder ===\n"); print(study1)
cat("\n=== Empirical Example 1 (Polish, concat) — main ladder ===\n"); print(emp1)
cat("\n=== Empirical Example 1 (Polish, long) — main ladder (precomputed; raw long data not redistributable) ===\n")
print(emp1_long)
cat("\n=== M4 / M5 rows ===\n"); print(m4)

## ---------------------------------------------------------------------------
## 2. SEM-WE (M6) computed live from the cached embedding — one algebraic fact
## ---------------------------------------------------------------------------
w2v <- read.word2vec(PATH_W2V_EN)        # canonical model (see cache_README.txt)
ind <- fromJSON(PATH_IND_EN)             # selected PRO/ANTI indicators

vars <- list(); rows <- list()
for (con in names(CMAP)) {                       # take the PRO indicators of each construct
  E <- predict(w2v, tok(ind[[con]]$PRO), type = "embedding")
  E <- E[!is.na(rowSums(E)), , drop = FALSE]
  nm <- paste0(CMAP[con], "_", seq_len(nrow(E))); rownames(E) <- nm
  vars[[CMAP[con]]] <- nm; rows[[con]] <- E
}
# Rows are indicator words, columns are embedding coordinates.
S <- centered_cosine(do.call(rbind, rows))       # K x K matrix = indicator correlation matrix
meas <- paste(sapply(names(vars),
        \(c) sprintf("%s =~ %s", c, paste(vars[[c]], collapse = " + "))), collapse = "\n")
fit <- sem(paste(meas, "TV ~ PE + AM", "PE ~~ AM", sep = "\n"),
           sample.cov = S, sample.nobs = 100, std.lv = TRUE)  
b <- standardizedSolution(fit) %>% filter(op == "~")
cat(sprintf("\n=== SEM-WE (M6) live from cached S:  beta_pe=%.3f  beta_am=%.3f ===\n",
            b$est.std[b$rhs == "PE"], b$est.std[b$rhs == "AM"]))
cat("\nNOTE: standardized point estimates do not use a document sample size;\n",
    "CFI/TLI/RMSEA depend on the supplied N. Standard errors need resampling (documents /\n",
    "repeated word2vec training) — see replicate_supplement.R, Study 2b.\n", sep = "")
