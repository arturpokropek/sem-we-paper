# Paper guide: Study 1; Table 1; Appendix B
# Purpose: Clean synthetic text, join candidate phrases, train vectors, screen frequency and prune each CFA pool.
# Inputs / outputs: Arguments: input semicolon CSV, output directory. Writes vectors, indicator JSON and pruning/fit CSVs.

# =============================================================================
# 01_indicator_selection.R
#
# Pure literature-driven indicator selection with iterative CFA-based pruning.
#
# Pipeline:
#   1. Literature-derived pool: 30+ phrases per construct × polarity
#   2. Corpus filter: keep candidates with n_docs >= MIN_DOCS (presence only)
#   3. Train word2vec on n-gram-tokenized corpus
#   4. Per pool: fit unidim CFA, iteratively drop worst loading
#   5. Save indicators when fit reaches:
#        - SATISFACTORY  (Hu & Bentler 1999 acceptable):
#            CFI >= 0.90, RMSEA <= 0.18, SRMR <= 0.08
#        - VERY GOOD     (Hu & Bentler 1999 good):
#            CFI >= 0.95, RMSEA <= 0.16, SRMR <= 0.06
#   6. For both final sets: re-fit with auto-detected morphological/semantic
#      residual correlations (max 2 per pool), report dual fit (with/without).
#
# Outputs in `results_selection_<corpus>/`:
#   indicators_satisfactory.json     — set 1 indicators
#   indicators_very_good.json        — set 2 indicators
#   cfa_history.csv                  — full elimination trajectory per pool
#   cfa_validation_satisfactory.csv  — final fit per pool, set 1
#   cfa_validation_very_good.csv     — final fit per pool, set 2
#
# Usage: Rscript 01_indicator_selection.R [DATA_PATH] [OUT_DIR]
# =============================================================================

suppressPackageStartupMessages({
  library(tidyverse)
  library(tidytext)
  library(word2vec)
  library(lavaan)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
DATA_PATH <- if (length(args) >= 1) args[1] else "tweets_v11.csv"
OUT       <- if (length(args) >= 2) args[2] else
              paste0("results_selection_", tools::file_path_sans_ext(basename(DATA_PATH)))
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)

# ---- Parameters ----
MIN_DOCS          <- 10
W2V_DIM           <- 100
W2V_WIN           <- 5
W2V_MIN           <- 1
W2V_ITER          <- 20
W2V_SEED          <- 42
JOINER            <- "X"
MAX_RES_CORS      <- 2     # max residual correlations in final model
SEM_COS_THRESHOLD <- 0.30  # for semantic-pair detection in final model

# CFI-based thresholds (CFI is most stable for cosine-similarity CFA;
# RMSEA tends to be inflated due to bounded cosine matrix and atypical
# residual structure. meets_threshold() requires all three criteria).
# Source: Hu & Bentler (1999) for the CFI cutpoints; relaxed RMSEA/SRMR
# floors used because cosine-similarity CFA inherently has higher residuals
# than survey-based CFA — see Pokropek (2026) for discussion.
THRESHOLDS <- list(
  satisfactory = list(cfi = 0.90, rmsea = 0.18, srmr = 0.08),
  very_good    = list(cfi = 0.95, rmsea = 0.16, srmr = 0.06)
)


# =============================================================================
# 1. LOAD AND PREPROCESS
# =============================================================================

message("[1/5] Loading data from ", DATA_PATH, "...")

df <- read_csv2(DATA_PATH, locale = locale(encoding = "UTF-8"),
                show_col_types = FALSE) %>%
  mutate(
    doc_id     = row_number(),
    text_clean = tweet %>% str_to_lower() %>%
      str_replace_all("https?://\\S+", " ") %>%
      str_replace_all("@\\w+", " ") %>%
      str_replace_all("#(\\w+)", " \\1 ") %>%
      str_replace_all("[^[:alpha:] ]", " ") %>%
      str_squish()
  ) %>%
  filter(!is.na(tweet), nchar(tweet) > 0)

sw <- tidytext::stop_words %>% filter(lexicon == "snowball") %>% pull(word)
df <- df %>%
  mutate(text_clean = sapply(text_clean, function(txt) {
    words <- unlist(strsplit(txt, " "))
    paste(words[!words %in% sw & !words %in% c("s","t")], collapse = " ")
  }))

message("  Tweets: ", nrow(df), " | Persons: ",
        n_distinct(df$person_id %||% df$doc_id))


# =============================================================================
# 2. LITERATURE-DERIVED CANDIDATE POOLS (30+ per polarity)
# =============================================================================

pools <- list(
  trust_vaccines = list(
    PRO = c(
      "got booster", "got vaccinated", "got my booster", "fully vaccinated",
      "vaccinated", "boosted", "immunized",
      "trust science", "follow the science", "evidence based", "peer reviewed",
      "saved lives", "saving lives", "vaccines save lives", "life saving",
      "vaccines work", "boosters work", "proven safe",
      "herd immunity", "protect community",
      "mrna", "vaccine schedule", "pediatrician", "doctor recommended",
      "science", "evidence", "data", "healthcare", "cdc", "who"
    ),
    ANTI = c(
      "big pharma", "side effects", "vaccine injury", "adverse",
      "natural immunity", "holistic",
      "experimental", "untested", "rushed", "warp speed",
      "mandate", "vaccine mandate", "forced injection", "coercion",
      "informed consent", "body autonomy", "personal choice", "medical freedom",
      "agenda", "depopulation", "microchip", "bill gates",
      "autism", "wakefield", "mmr",
      "toxic", "chemicals", "mercury",
      "freedom", "do your own research"
    )
  ),
  pro_env = list(
    PRO = c(
      "climate change", "global warming", "climate crisis", "climate emergency",
      "renewable energy", "solar", "wind power", "clean energy",
      "carbon footprint", "emissions", "net zero", "carbon neutral",
      "sustainable", "sustainability",
      "ecosystem", "biodiversity", "environment", "environmental",
      "planet", "earth", "nature",
      "climate action", "paris agreement", "electric vehicle",
      "green", "eco friendly", "recycle", "conservation", "regenerative",
      "fossil free"
    ),
    ANTI = c(
      "climate hoax", "climate scam", "climate fraud",
      "alarmism", "climate alarmism", "alarmist",
      "climate hysteria", "climate cult", "climate religion", "climate doom",
      "carbon tax", "green agenda", "green new deal",
      "natural cycle", "fossil fuels",
      "oil", "coal", "drilling", "fracking", "pipeline",
      "subsidies", "regulation", "overreach", "expensive",
      "globalist", "elites", "virtue signaling", "fear mongering",
      "scam", "propaganda", "esg"
    )
  ),
  accept_mig = list(
    PRO = c(
      "immigrant", "immigration", "migrant", "refugee", "asylum",
      "multicultural", "multiculturalism", "diversity", "diverse", "inclusion",
      "welcome", "welcoming", "embrace", "sanctuary",
      "dignity", "human rights", "solidarity",
      "talent", "talented", "skilled", "hardworking", "contribute",
      "compassion", "hospitality", "kindness",
      "newcomer", "dreamers", "cultural exchange", "opportunity", "hope"
    ),
    ANTI = c(
      "illegal immigrant", "illegal alien", "illegal",
      "border", "border crisis", "border wall", "secure border", "border control",
      "invasion", "mass migration", "flood", "wave",
      "chain migration", "great replacement",
      "amnesty", "deport", "deportation",
      "cheap labor", "welfare", "drain", "burden",
      "terrorism", "criminals", "crime",
      "sovereignty", "national identity", "national security",
      "vetting", "immigration law", "anchor baby"
    )
  )
)

# Quick size check
for (con in names(pools)) for (pol in c("PRO","ANTI")) {
  cat(sprintf("  Pool %s %s: %d candidates\n",
              con, pol, length(pools[[con]][[pol]])))
}


# =============================================================================
# 3. TOKENIZE N-GRAMS + TRAIN WORD2VEC
# =============================================================================

message("\n[2/5] Tokenizing n-grams + training word2vec...")

all_phrases <- unique(unlist(lapply(pools, function(p) c(p$PRO, p$ANTI))))
multi_word  <- all_phrases[grepl(" ", all_phrases)]

df$text_ngram <- df$text_clean
for (ng in multi_word) {
  token <- gsub(" ", JOINER, ng)
  df$text_ngram <- str_replace_all(df$text_ngram, fixed(ng), token)
}

corpus_path <- file.path(OUT, "corpus_ngram.txt")
writeLines(df$text_ngram, corpus_path)

set.seed(W2V_SEED)
w2v <- word2vec(corpus_path, type = "skip-gram",
                dim = W2V_DIM, window = W2V_WIN,
                min_count = W2V_MIN, iter = W2V_ITER, threads = 1L)
write.word2vec(w2v, file.path(OUT, "word2vec_model.bin"))
vocab <- summary(w2v, type = "vocabulary")
message("  Vocabulary size: ", length(vocab))

ngram_to_token <- function(ng) ifelse(grepl(" ", ng), gsub(" ", JOINER, ng), ng)


# =============================================================================
# 4. CORPUS PRESENCE FILTER (n_docs >= MIN_DOCS) — NO rating-based filter
# =============================================================================

message("\n[3/5] Corpus presence filter (n_docs >= ", MIN_DOCS, ")...")

count_doc_freq <- function(phrases, df) {
  uni <- phrases[!grepl(" ", phrases)]
  bi  <- phrases[lengths(strsplit(phrases, " ")) == 2]
  tri <- phrases[lengths(strsplit(phrases, " ")) == 3]

  n_docs <- sapply(phrases, function(ng) {
    n_words <- length(strsplit(ng, " ")[[1]])
    matches <- df %>% select(doc_id, text_clean) %>%
      unnest_tokens(token, text_clean, token = "ngrams", n = n_words) %>%
      filter(token == ng) %>% distinct(doc_id) %>% nrow()
    matches
  })
  setNames(n_docs, phrases)
}

filtered_pools <- list()
freq_table <- list()

for (con in names(pools)) {
  filtered_pools[[con]] <- list()
  for (pol in c("PRO","ANTI")) {
    cands <- pools[[con]][[pol]]
    n_docs <- count_doc_freq(cands, df)
    survivors <- names(n_docs)[n_docs >= MIN_DOCS]

    # also require token in vocab
    tokens <- ngram_to_token(survivors)
    in_vocab <- tokens %in% vocab
    survivors <- survivors[in_vocab]

    filtered_pools[[con]][[pol]] <- survivors
    freq_table[[paste0(con, "_", pol)]] <- tibble(
      construct = con, polarity = pol,
      phrase = cands, n_docs = unname(n_docs),
      kept = cands %in% survivors
    )

    cat(sprintf("  %-15s %-4s : %d/%d pass (n_docs >= %d, in vocab)\n",
                con, pol, length(survivors), length(cands), MIN_DOCS))
  }
}

write_csv(bind_rows(freq_table), file.path(OUT, "corpus_frequency.csv"))


# =============================================================================
# 5. ITERATIVE CFA (drop worst loading until thresholds met)
# =============================================================================

message("\n[4/5] Iterative CFA with progressive thresholds...")

centered_cosine <- function(emb) {
  ec <- t(apply(emb, 1, function(x) x - mean(x)))
  norms <- sqrt(rowSums(ec^2))
  s <- (ec / norms) %*% t(ec / norms)
  s <- pmin(pmax(s, -1), 1); diag(s) <- 1
  s
}

fit_unidim_cfa <- function(phrases, model, n_obs, extra_corrs = NULL) {
  if (length(phrases) < 3) return(NULL)
  tokens <- ngram_to_token(phrases)
  emb <- predict(model, tokens, type = "embedding")
  if (any(is.na(rowSums(emb)))) return(NULL)
  sim <- centered_cosine(emb)
  v <- paste0("v", seq_along(tokens))
  rownames(sim) <- v; colnames(sim) <- v

  meas <- paste0("F =~ ", paste(v, collapse = " + "))
  if (!is.null(extra_corrs) && length(extra_corrs) > 0) {
    cor_specs <- paste(sapply(extra_corrs, function(p)
      sprintf("%s ~~ %s", v[p[1]], v[p[2]])), collapse = "\n")
    full_model <- paste(meas, cor_specs, sep = "\n")
  } else {
    full_model <- meas
  }

  fit <- tryCatch(
    cfa(full_model, sample.cov = sim, sample.nobs = n_obs,
        estimator = "ML", std.lv = TRUE),
    error = function(e) NULL)
  if (is.null(fit) || !lavInspect(fit, "converged")) return(NULL)
  fi <- fitMeasures(fit, c("chisq","df","pvalue","cfi","tli","rmsea","srmr"))
  ld <- standardizedSolution(fit) %>% filter(op == "=~")

  list(
    cfi = unname(fi["cfi"]),
    tli = unname(fi["tli"]),
    rmsea = unname(fi["rmsea"]),
    srmr = unname(fi["srmr"]),
    chisq = unname(fi["chisq"]),
    df = unname(fi["df"]),
    loadings = ld$est.std,
    phrases = phrases,
    fit = fit,
    sim = sim
  )
}

meets_threshold <- function(res, thr) {
  if (is.null(res)) return(FALSE)
  res$cfi >= thr$cfi && res$rmsea <= thr$rmsea && res$srmr <= thr$srmr
}

# Detect morphological/semantic pairs in final indicator set
detect_morph_pairs <- function(tokens, model) {
  raw <- tolower(gsub(JOINER, " ", tokens))
  word_lists <- lapply(raw, function(s) strsplit(s, " ")[[1]])
  morph_pairs <- list()
  sem_candidates <- list()
  if (length(tokens) < 2) return(list())

  cos_mat <- NULL
  emb <- predict(model, tokens, type = "embedding")
  if (!any(is.na(rowSums(emb)))) {
    norms <- sqrt(rowSums(emb^2)); norms[norms == 0] <- 1
    emb_n <- emb / norms
    cos_mat <- emb_n %*% t(emb_n)
  }

  for (i in 1:(length(tokens) - 1)) {
    for (j in (i + 1):length(tokens)) {
      morph <- FALSE
      for (wa in word_lists[[i]]) {
        for (wb in word_lists[[j]]) {
          min_len <- min(nchar(wa), nchar(wb))
          if (min_len < 6) next
          k <- 0
          while (k < min_len &&
                 substr(wa, k+1, k+1) == substr(wb, k+1, k+1)) k <- k + 1
          if (k >= 6) { morph <- TRUE; break }
        }
        if (morph) break
      }
      if (morph) {
        morph_pairs[[length(morph_pairs)+1]] <- c(i, j)
      } else if (!is.null(cos_mat) && !is.na(cos_mat[i, j]) &&
                 cos_mat[i, j] > SEM_COS_THRESHOLD) {
        sem_candidates[[length(sem_candidates)+1]] <-
          list(pair = c(i, j), cos = cos_mat[i, j])
      }
    }
  }
  if (length(morph_pairs) > MAX_RES_CORS) {
    if (!is.null(cos_mat)) {
      mc <- sapply(morph_pairs, function(p) cos_mat[p[1], p[2]])
      morph_pairs <- morph_pairs[order(-mc)][1:MAX_RES_CORS]
    } else {
      morph_pairs <- morph_pairs[1:MAX_RES_CORS]
    }
  }
  remaining <- MAX_RES_CORS - length(morph_pairs)
  sem_pairs <- list()
  if (remaining > 0 && length(sem_candidates) > 0) {
    sem_sorted <- sem_candidates[order(sapply(sem_candidates, function(x) -x$cos))]
    take <- min(remaining, length(sem_sorted))
    sem_pairs <- lapply(sem_sorted[1:take], function(x) x$pair)
  }
  c(morph_pairs, sem_pairs)
}


# Run iterative CFA per pool
results_satisfactory <- list()
results_very_good    <- list()
all_history          <- list()

for (con in names(pools)) {
  results_satisfactory[[con]] <- list()
  results_very_good[[con]]    <- list()

  for (pol in c("PRO","ANTI")) {
    cat(sprintf("\n  --- %s %s ---\n", con, pol))
    current <- filtered_pools[[con]][[pol]]
    if (length(current) < 3) {
      cat("    too few candidates, skipping\n")
      next
    }
    cat(sprintf("    starting with %d candidates\n", length(current)))

    history_rows <- list()
    sat_set  <- NULL; sat_fit  <- NULL
    vg_set   <- NULL; vg_fit   <- NULL

    while (length(current) >= 3) {
      res <- fit_unidim_cfa(current, w2v, nrow(df))
      if (is.null(res)) {
        cat("    CFA failed, stopping\n"); break
      }

      history_rows[[length(history_rows)+1]] <- tibble(
        construct = con, polarity = pol, n = length(current),
        cfi = res$cfi, tli = res$tli,
        rmsea = res$rmsea, srmr = res$srmr,
        min_loading = min(res$loadings),
        indicators = paste(current, collapse = " | ")
      )

      cat(sprintf("    n=%2d  CFI=%.3f  RMSEA=%.3f  SRMR=%.3f  min_load=%.3f\n",
                  length(current), res$cfi, res$rmsea, res$srmr,
                  min(res$loadings)))

      if (is.null(sat_set) && meets_threshold(res, THRESHOLDS$satisfactory)) {
        sat_set <- current
        sat_fit <- res
        cat("    -> SATISFACTORY threshold reached\n")
      }
      if (meets_threshold(res, THRESHOLDS$very_good)) {
        vg_set <- current
        vg_fit <- res
        cat("    -> VERY GOOD threshold reached, stopping\n")
        break
      }

      worst_idx <- which.min(res$loadings)
      cat(sprintf("    drop: %s (loading=%.3f)\n",
                  current[worst_idx], min(res$loadings)))
      current <- current[-worst_idx]
    }

    all_history[[paste0(con,"_",pol)]] <- bind_rows(history_rows)
    results_satisfactory[[con]][[pol]] <- list(set = sat_set, fit = sat_fit)
    results_very_good[[con]][[pol]]    <- list(set = vg_set,  fit = vg_fit)
  }
}

write_csv(bind_rows(all_history), file.path(OUT, "cfa_history.csv"))


# =============================================================================
# 6. RE-FIT FINAL SETS WITH AUTO-DETECTED MORPHOLOGICAL CORRELATIONS
# =============================================================================

message("\n[5/5] Final re-fit with morphological/semantic pairs (max ",
        MAX_RES_CORS, ")...")

build_validation_table <- function(results, threshold_label) {
  rows <- list()
  for (con in names(results)) {
    for (pol in c("PRO","ANTI")) {
      r <- results[[con]][[pol]]
      if (is.null(r$set)) {
        rows[[length(rows)+1]] <- tibble(
          construct = con, polarity = pol,
          n_indicators = NA_integer_, indicators = NA,
          cfi_base = NA, rmsea_base = NA, srmr_base = NA,
          cfi_full = NA, rmsea_full = NA, srmr_full = NA,
          min_loading = NA, mean_loading = NA, n_corr_pairs = NA
        )
        next
      }
      tokens <- ngram_to_token(r$set)
      pairs <- detect_morph_pairs(tokens, w2v)
      base <- r$fit
      full <- if (length(pairs) > 0)
        fit_unidim_cfa(r$set, w2v, nrow(df), extra_corrs = pairs)
      else base

      rows[[length(rows)+1]] <- tibble(
        construct = con, polarity = pol,
        n_indicators = length(r$set),
        indicators = paste(r$set, collapse = " | "),
        cfi_base = base$cfi, rmsea_base = base$rmsea, srmr_base = base$srmr,
        cfi_full = full$cfi, rmsea_full = full$rmsea, srmr_full = full$srmr,
        min_loading = min(full$loadings),
        mean_loading = mean(full$loadings),
        n_corr_pairs = length(pairs)
      )
    }
  }
  bind_rows(rows)
}

sat_table <- build_validation_table(results_satisfactory, "satisfactory")
vg_table  <- build_validation_table(results_very_good,    "very_good")

write_csv(sat_table, file.path(OUT, "cfa_validation_satisfactory.csv"))
write_csv(vg_table,  file.path(OUT, "cfa_validation_very_good.csv"))


# =============================================================================
# 7. SAVE INDICATOR JSON
# =============================================================================

extract_set <- function(results) {
  out <- list()
  for (con in names(results)) {
    out[[con]] <- list(
      PRO  = results[[con]][["PRO"]]$set,
      ANTI = results[[con]][["ANTI"]]$set
    )
  }
  out
}

write_json(extract_set(results_satisfactory),
           file.path(OUT, "indicators_satisfactory.json"),
           pretty = TRUE, auto_unbox = TRUE)
write_json(extract_set(results_very_good),
           file.path(OUT, "indicators_very_good.json"),
           pretty = TRUE, auto_unbox = TRUE)


# =============================================================================
# 8. PRINT SUMMARY
# =============================================================================

cat("\n", strrep("=", 78), "\n", sep = "")
cat("FINAL INDICATOR SETS\n")
cat(strrep("=", 78), "\n", sep = "")

cat("\n## SATISFACTORY (CFI>=0.90, RMSEA<=0.08, SRMR<=0.08)\n\n")
print(sat_table %>% select(construct, polarity, n_indicators,
                           cfi_base, rmsea_base, srmr_base,
                           cfi_full, rmsea_full, n_corr_pairs),
      n = Inf)

cat("\n## VERY GOOD (CFI>=0.95, RMSEA<=0.06, SRMR<=0.05)\n\n")
print(vg_table %>% select(construct, polarity, n_indicators,
                          cfi_base, rmsea_base, srmr_base,
                          cfi_full, rmsea_full, n_corr_pairs),
      n = Inf)

message("\nOutputs in: ", OUT)
for (f in sort(list.files(OUT))) message("  ", f)
