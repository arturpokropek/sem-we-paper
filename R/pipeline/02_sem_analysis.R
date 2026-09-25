# Paper guide: Study 1; Table 2
# Purpose: Compare word-level SEM with document counts, centroids and additional sensitivity models.
# Inputs / outputs: Arguments: input CSV, indicator JSON, output directory. Reuses word2vec beside indicator JSON if available.

# =============================================================================
# 02_sem_analysis.R
#
# Main analysis script for SEM-WE paper. Assumes indicators are fixed
# (loaded from indicators.json produced by 01_indicator_selection.R).
#
# Implements 7 method variants + multilevel re-estimation:
#
#   A1  — SEM-WE matrix (Pokropek extended): word-level SEM on the selected indicators' cosine matrix
#   A2a — cosine + stance: cos(doc, c_PRO) - cos(doc, c_ANTI), single indicator
#   A2b — cosine + PRO-only: cos(doc, c_PRO), single indicator
#   A2c — count + stance: prop(PRO) - prop(ANTI), single indicator
#   A2d — count + PRO-only: prop(PRO), single indicator
#   A3a — doc-centroid SEM: cos(doc_centroid, w_i) for the selected PRO indicators, full meas. model
#   A3b — per-token mean SEM: mean over tokens of cos(token, w_i), full meas. model
#
#   Multilevel: A2 (×4) + A3 (×2) re-estimated with cluster = "person_id"
#
# Benchmarks:
#   - Reference SEM on LLM ratings (synthetic ground truth)
#   - Survey Pokropek (β_pe=0.179, β_am=0.327, R²=0.180)
#
# Usage: Rscript 02_sem_analysis.R [DATA_PATH] [INDICATORS_PATH]
# =============================================================================

suppressPackageStartupMessages({
  library(tidyverse)
  library(tidytext)
  library(word2vec)
  library(lavaan)
  library(jsonlite)
  library(semTools)
})

args <- commandArgs(trailingOnly = TRUE)
DATA_PATH       <- if (length(args) >= 1) args[1] else "tweets_v5.csv"
INDICATORS_PATH <- if (length(args) >= 2) args[2] else
  paste0("results_selection_", tools::file_path_sans_ext(basename(DATA_PATH)),
         "/indicators.json")
OUT <- if (length(args) >= 3) args[3] else
  paste0("results_sem_", tools::file_path_sans_ext(basename(DATA_PATH)))
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)

# ----- Parameters -----
W2V_DIM   <- 100
W2V_WIN   <- 5
W2V_MIN   <- 1
W2V_ITER  <- 20
W2V_SEED  <- 42
JOINER    <- "X"

# Survey benchmark (Pokropek, Polish Survey2 N=1736)
SURVEY <- list(beta_pe = 0.179, beta_am = 0.327, R2 = 0.180)


# =============================================================================
# 1. LOAD AND PREPROCESS
# =============================================================================

message("[1/9] Loading data + indicators...")

if (!file.exists(DATA_PATH))
  stop("Data file not found: ", DATA_PATH)
if (!file.exists(INDICATORS_PATH))
  stop("Indicators file not found: ", INDICATORS_PATH,
       "\nRun 01_indicator_selection.R first.")

df <- read_csv2(DATA_PATH,
                locale = locale(encoding = "UTF-8"),
                show_col_types = FALSE) %>%
  mutate(
    doc_id         = row_number(),
    trust_vaccines = suppressWarnings(as.numeric(trust_vaccines)),
    pro_env        = suppressWarnings(as.numeric(pro_env)),
    accept_mig     = suppressWarnings(as.numeric(accept_mig)),
    text_clean = tweet %>%
      str_to_lower() %>%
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
    paste(words[!words %in% sw & !words %in% c("s", "t")], collapse = " ")
  }))

indicators <- fromJSON(INDICATORS_PATH, simplifyVector = FALSE)
constructs <- names(indicators)

message(sprintf("  N tweets: %d, N persons: %d, constructs: %s",
                nrow(df), n_distinct(df$person_id),
                paste(constructs, collapse = ", ")))


# =============================================================================
# 2. TOKENIZE N-GRAMS + RETRAIN WORD2VEC
# =============================================================================

message("\n[2/9] Tokenizing n-grams + training word2vec...")

all_indicators <- unique(unlist(lapply(indicators,
                                       function(x) c(x$PRO, x$ANTI))))
multi_word <- all_indicators[grepl(" ", all_indicators)]

df$text_ngram <- df$text_clean
for (ng in multi_word) {
  token <- gsub(" ", JOINER, ng)
  df$text_ngram <- str_replace_all(df$text_ngram, fixed(ng), token)
}

corpus_path <- file.path(OUT, "corpus_ngram.txt")
writeLines(df$text_ngram, corpus_path)

# Reuse the embedding saved during indicator selection when available.
# Fixed indicators and fixed vectors preserve the input similarity matrix;
# retraining can change that matrix and the resulting SEM estimates.
indicators_dir <- dirname(INDICATORS_PATH)
w2v_cached    <- file.path(indicators_dir, "word2vec_model.bin")

if (file.exists(w2v_cached)) {
  message("  Loading cached word2vec model from indicator-selection run: ", w2v_cached)
  w2v <- read.word2vec(w2v_cached)
  # also save a copy in OUT for self-containment
  file.copy(w2v_cached, file.path(OUT, "word2vec_model.bin"), overwrite = TRUE)
} else {
  message("  No cached word2vec found at ", w2v_cached,
          " — training fresh (results will not be byte-reproducible across runs).")
  set.seed(W2V_SEED)
  w2v <- word2vec(
    x = corpus_path, type = "skip-gram",
    dim = W2V_DIM, window = W2V_WIN,
    min_count = W2V_MIN, iter = W2V_ITER, threads = 1L
  )
  write.word2vec(w2v, file.path(OUT, "word2vec_model.bin"))
}
vocab <- summary(w2v, type = "vocabulary")
message("  Vocabulary size: ", length(vocab))

ngram_to_token <- function(ng) ifelse(grepl(" ", ng), gsub(" ", JOINER, ng), ng)


# =============================================================================
# 3. EMBEDDINGS FOR INDICATORS
# =============================================================================

message("\n[3/9] Computing embeddings for indicators...")

embeddings <- list()
for (con in constructs) {
  for (pol in c("PRO", "ANTI")) {
    ngrams <- unlist(indicators[[con]][[pol]])
    tokens <- ngram_to_token(ngrams)
    emb    <- predict(w2v, tokens, type = "embedding")
    valid  <- !is.na(rowSums(emb))
    if (sum(valid) < length(tokens)) {
      missing <- ngrams[!valid]
      warning(sprintf("Missing embeddings for %s %s: %s",
                      con, pol, paste(missing, collapse = ", ")))
    }
    rownames(emb) <- ngrams
    embeddings[[paste0(con, "_", pol)]] <- emb[valid, , drop = FALSE]
  }
}


# =============================================================================
# 4. FINAL CFA SANITY CHECK ON PRO AND ANTI MATRICES
# =============================================================================

message("\n[4/9] Final CFA sanity check (PRO and ANTI per construct)...")

centered_cosine <- function(emb) {
  ec <- t(apply(emb, 1, function(x) x - mean(x)))
  norms <- sqrt(rowSums(ec^2))
  s <- (ec / norms) %*% t(ec / norms)
  s <- pmin(pmax(s, -1), 1); diag(s) <- 1
  s
}

run_cfa_one_factor <- function(emb, n_obs) {
  if (nrow(emb) < 3) return(NULL)
  sim <- centered_cosine(emb)
  v <- paste0("v", seq_len(nrow(emb)))
  rownames(sim) <- v; colnames(sim) <- v
  fit <- tryCatch(
    cfa(paste0("F =~ ", paste(v, collapse = " + ")),
        sample.cov = sim, sample.nobs = n_obs,
        estimator = "ML", std.lv = TRUE),
    error = function(e) NULL)
  if (is.null(fit) || !lavInspect(fit, "converged")) return(NULL)
  fi <- fitMeasures(fit, c("chisq","df","pvalue","cfi","tli","rmsea","srmr"))
  ld <- standardizedSolution(fit)$est.std[standardizedSolution(fit)$op == "=~"]
  list(fit = fit, sim = sim, fi = fi, loadings = ld)
}

sanity_rows <- list()
for (con in constructs) {
  for (pol in c("PRO", "ANTI")) {
    emb <- embeddings[[paste0(con, "_", pol)]]
    res <- run_cfa_one_factor(emb, nrow(df))
    if (is.null(res)) {
      cat(sprintf("  %s %s: CFA skipped (n=%d indicators)\n",
                  con, pol, nrow(emb)))
      next
    }
    cat(sprintf("  %-15s %-4s  CFI=%.3f  RMSEA=%.3f  SRMR=%.3f  min_load=%.3f\n",
                con, pol, res$fi["cfi"], res$fi["rmsea"], res$fi["srmr"],
                min(res$loadings)))
    sanity_rows[[paste0(con, "_", pol)]] <- tibble(
      construct = con, polarity = pol,
      cfi   = unname(res$fi["cfi"]),
      tli   = unname(res$fi["tli"]),
      rmsea = unname(res$fi["rmsea"]),
      srmr  = unname(res$fi["srmr"]),
      min_loading  = min(res$loadings),
      mean_loading = mean(res$loadings)
    )
  }
}
write_csv(bind_rows(sanity_rows), file.path(OUT, "cfa_sanity_check.csv"))


# =============================================================================
# 5. REFERENCE SEMs (LLM ratings)
# =============================================================================

message("\n[5/9] Reference SEMs on LLM-assigned ratings...")

run_path_model <- function(data, tv, pe, am, label, cluster_var = NULL) {
  d <- data %>%
    select(all_of(c(tv, pe, am, cluster_var))) %>%
    drop_na(all_of(c(tv, pe, am)))
  d_scaled <- d
  for (v in c(tv, pe, am)) d_scaled[[v]] <- as.numeric(scale(d_scaled[[v]]))

  if (is.null(cluster_var)) {
    fit <- sem(sprintf("%s ~ b1*%s + b2*%s\n %s ~~ %s", tv, pe, am, pe, am),
               data = d_scaled, estimator = "ML")
    p   <- parameterEstimates(fit, standardized = TRUE)
    b1  <- p[p$lhs == tv & p$rhs == pe & p$op == "~", ]
    b2  <- p[p$lhs == tv & p$rhs == am & p$op == "~", ]
    r2  <- lavInspect(fit, "rsquare")[tv]
    list(label = label, fit = fit, b1 = b1, b2 = b2, r2 = unname(r2),
         n_obs = nrow(d_scaled), level = "single")
  } else {
    # Two-level path model
    model <- sprintf(
      "level: 1\n  %s ~ b1w*%s + b2w*%s\n  %s ~~ %s\nlevel: 2\n  %s ~ b1b*%s + b2b*%s\n  %s ~~ %s",
      tv, pe, am, pe, am, tv, pe, am, pe, am)
    fit <- tryCatch(
      sem(model, data = d_scaled, cluster = cluster_var, estimator = "MLR"),
      error = function(e) { message("  multilevel error: ", e$message); NULL })
    if (is.null(fit)) return(NULL)
    p  <- parameterEstimates(fit, standardized = TRUE)
    b1w <- p[p$lhs == tv & p$rhs == pe & p$op == "~" & p$level == 1, ]
    b2w <- p[p$lhs == tv & p$rhs == am & p$op == "~" & p$level == 1, ]
    b1b <- p[p$lhs == tv & p$rhs == pe & p$op == "~" & p$level == 2, ]
    b2b <- p[p$lhs == tv & p$rhs == am & p$op == "~" & p$level == 2, ]
    list(label = label, fit = fit,
         b1_within = b1w, b2_within = b2w,
         b1_between = b1b, b2_between = b2b,
         n_obs = nrow(d_scaled), n_clusters = n_distinct(d_scaled[[cluster_var]]),
         level = "multilevel")
  }
}

ref_single <- run_path_model(df, "trust_vaccines", "pro_env", "accept_mig",
                             "Reference: LLM ratings (single-level)")

# trust_vaccines/pro_env/accept_mig have exactly zero within-person variance
# by design (Appendix D: each persona's 3 posts carry one fixed attitude
# triple), so a two-level model clustered by person_id is degenerate at level
# 1 and no within-person coefficient is estimable. The between-person
# quantity is computed as an ordinary regression on the deduplicated
# persona-level data. It gives the same point estimate as the pooled
# regression (each persona contributes 3 identical rows, so pooling cannot
# move the OLS point estimate), with a valid SE/CI because it is a
# single-level fit on independent units.
persons_dedup <- df %>% distinct(person_id, .keep_all = TRUE)
ref_between <- run_path_model(persons_dedup, "trust_vaccines", "pro_env", "accept_mig",
                              "Reference: LLM ratings (between-person)")

cat(sprintf("  Single-level (pooled): PE→TV β=%+.3f  AM→TV β=%+.3f  R²=%.3f\n",
            ref_single$b1$std.all, ref_single$b2$std.all, ref_single$r2))
if (!is.null(ref_between)) {
  cat(sprintf("  Between-person (clean, N=%d personas): PE→TV β=%+.3f  AM→TV β=%+.3f  R²=%.3f\n",
              ref_between$n_obs, ref_between$b1$std.all, ref_between$b2$std.all, ref_between$r2))
}


# =============================================================================
# 6. APPROACH 1 — SEM-WE matrix (Pokropek extended)
# =============================================================================

message("\n[6/9] A1: SEM-WE on the PRO similarity matrix...")

build_block_matrix <- function(embeddings_pro, constructs, w2v) {
  all_emb <- do.call(rbind, lapply(constructs, function(con) {
    embeddings_pro[[paste0(con, "_PRO")]]
  }))
  centered_cosine(all_emb)
}

a1_sem <- function() {
  big_sim <- build_block_matrix(embeddings, constructs)
  n_per_con <- sapply(constructs,
                      function(con) nrow(embeddings[[paste0(con, "_PRO")]]))
  if (any(n_per_con < 5))
    warning("A1: not all constructs have 5 PRO indicators — using all available")

  v <- paste0("v", seq_len(nrow(big_sim)))
  rownames(big_sim) <- v; colnames(big_sim) <- v
  idx_starts <- cumsum(c(1, head(n_per_con, -1)))
  idx_ends   <- cumsum(n_per_con)
  block_vars <- mapply(function(s, e) v[s:e],
                       idx_starts, idx_ends, SIMPLIFY = FALSE)
  names(block_vars) <- constructs

  meas <- paste(sapply(constructs, function(con) {
    sprintf("%s =~ %s", con, paste(block_vars[[con]], collapse = " + "))
  }), collapse = "\n")
  struct <- "trust_vaccines ~ pro_env + accept_mig\npro_env ~~ accept_mig"
  model <- paste(meas, struct, sep = "\n")

  fit <- sem(model, sample.cov = big_sim, sample.nobs = nrow(df),
             estimator = "ML", std.lv = TRUE)
  list(fit = fit, sim = big_sim, model = model, n_obs = nrow(df))
}

a1 <- tryCatch(a1_sem(), error = function(e) {
  message("  A1 failed: ", e$message); NULL
})
if (!is.null(a1)) {
  fi <- fitMeasures(a1$fit, c("cfi","tli","rmsea","srmr"))
  p  <- parameterEstimates(a1$fit, standardized = TRUE)
  b1 <- p[p$lhs == "trust_vaccines" & p$rhs == "pro_env" & p$op == "~", ]
  b2 <- p[p$lhs == "trust_vaccines" & p$rhs == "accept_mig" & p$op == "~", ]
  r2 <- lavInspect(a1$fit, "rsquare")["trust_vaccines"]
  cat(sprintf("  A1: PE→TV β=%+.3f  AM→TV β=%+.3f  R²=%.3f  CFI=%.3f  RMSEA=%.3f\n",
              b1$std.all, b2$std.all, r2, fi["cfi"], fi["rmsea"]))
}


# =============================================================================
# 7. APPROACH 2 — Document-level scoring (4 variants)
# =============================================================================

message("\n[7/9] A2: doc-level scoring (4 variants)...")

# Helper: doc embedding = mean of token embeddings
compute_doc_embedding <- function(text_ngram, w2v) {
  words <- unlist(strsplit(text_ngram, "\\s+"))
  words <- words[nchar(words) > 1]
  if (length(words) == 0) return(rep(NA_real_, W2V_DIM))
  emb <- predict(w2v, words, type = "embedding")
  emb <- emb[!is.na(rowSums(emb)), , drop = FALSE]
  if (nrow(emb) == 0) return(rep(NA_real_, W2V_DIM))
  colMeans(emb)
}

doc_emb_mat <- t(sapply(df$text_ngram, compute_doc_embedding, w2v = w2v))
rownames(doc_emb_mat) <- NULL

cosine_to_centroid <- function(doc_emb_mat, centroid) {
  c_c <- centroid - mean(centroid)
  norm_c <- sqrt(sum(c_c^2))
  if (norm_c == 0) return(rep(NA_real_, nrow(doc_emb_mat)))
  doc_c <- t(apply(doc_emb_mat, 1, function(x) x - mean(x)))
  norms <- sqrt(rowSums(doc_c^2))
  sims <- as.numeric(doc_c %*% c_c) / (norms * norm_c)
  sims[!is.finite(sims)] <- NA_real_
  sims
}

# A2a + A2b: cosine-based
for (con in constructs) {
  pro_centroid  <- colMeans(embeddings[[paste0(con, "_PRO")]])
  anti_centroid <- if (nrow(embeddings[[paste0(con, "_ANTI")]]) > 0)
    colMeans(embeddings[[paste0(con, "_ANTI")]]) else NULL

  cos_pro  <- cosine_to_centroid(doc_emb_mat, pro_centroid)
  df[[paste0("a2b_", con)]] <- cos_pro  # PRO-only cosine

  if (!is.null(anti_centroid)) {
    cos_anti <- cosine_to_centroid(doc_emb_mat, anti_centroid)
    df[[paste0("a2a_", con)]] <- cos_pro - cos_anti  # stance cosine
  } else {
    df[[paste0("a2a_", con)]] <- cos_pro
  }
}

# A2c + A2d: count-based
all_indicator_ngrams <- unique(unlist(lapply(indicators,
                                             function(x) c(x$PRO, x$ANTI))))
uni <- all_indicator_ngrams[!grepl(" ", all_indicator_ngrams)]
bi  <- all_indicator_ngrams[lengths(strsplit(all_indicator_ngrams, " ")) == 2]
tri <- all_indicator_ngrams[lengths(strsplit(all_indicator_ngrams, " ")) == 3]

presence <- bind_rows(
  if (length(uni)) df %>% select(doc_id, text_clean) %>%
    unnest_tokens(ngram, text_clean, token = "ngrams", n = 1) %>%
    filter(ngram %in% uni) %>% distinct(doc_id, ngram) else tibble(),
  if (length(bi))  df %>% select(doc_id, text_clean) %>%
    unnest_tokens(ngram, text_clean, token = "ngrams", n = 2) %>%
    filter(ngram %in% bi) %>% distinct(doc_id, ngram) else tibble(),
  if (length(tri)) df %>% select(doc_id, text_clean) %>%
    unnest_tokens(ngram, text_clean, token = "ngrams", n = 3) %>%
    filter(ngram %in% tri) %>% distinct(doc_id, ngram) else tibble()
)

prop_in_doc <- function(target_ngrams) {
  if (length(target_ngrams) == 0) return(rep(0, nrow(df)))
  pres <- presence %>% filter(ngram %in% target_ngrams) %>%
    distinct(doc_id) %>% pull(doc_id)
  count_per_doc <- presence %>% filter(ngram %in% target_ngrams) %>%
    distinct(doc_id, ngram) %>% count(doc_id)
  res <- rep(0, nrow(df))
  res[count_per_doc$doc_id] <- count_per_doc$n / length(target_ngrams)
  res
}

for (con in constructs) {
  pro  <- unlist(indicators[[con]]$PRO)
  anti <- unlist(indicators[[con]]$ANTI)
  prop_pro  <- prop_in_doc(pro)
  prop_anti <- prop_in_doc(anti)
  df[[paste0("a2c_", con)]] <- prop_pro - prop_anti  # stance count
  df[[paste0("a2d_", con)]] <- prop_pro              # PRO-only count
}

run_a2_sem <- function(prefix, label) {
  res <- run_path_model(df,
    paste0(prefix, "_trust_vaccines"),
    paste0(prefix, "_pro_env"),
    paste0(prefix, "_accept_mig"),
    label)
  res
}

a2_results <- list(
  a2a = run_a2_sem("a2a", "A2a: cosine + stance"),
  a2b = run_a2_sem("a2b", "A2b: cosine + PRO-only"),
  a2c = run_a2_sem("a2c", "A2c: count + stance"),
  a2d = run_a2_sem("a2d", "A2d: count + PRO-only")
)
for (key in names(a2_results)) {
  r <- a2_results[[key]]
  cat(sprintf("  %-30s β_pe=%+.3f β_am=%+.3f R²=%.3f\n",
              r$label, r$b1$std.all, r$b2$std.all, r$r2))
}


# =============================================================================
# 8. APPROACH 3 — Document-level multi-indicator SEM (2 variants)
# =============================================================================

message("\n[8/9] A3: doc-level multi-indicator SEM (2 variants)...")

a3_indicator_cosines <- function(doc_emb_mat, indicator_emb_mat, mode = "centroid",
                                 df, w2v) {
  # mode "centroid": cos(doc_centroid, indicator_i)
  # mode "per_token_mean": mean over tokens of cos(token, indicator_i)
  if (mode == "centroid") {
    centered_emb <- t(apply(indicator_emb_mat, 1, function(x) x - mean(x)))
    norms_ind <- sqrt(rowSums(centered_emb^2))

    sapply(seq_len(nrow(indicator_emb_mat)), function(i) {
      cosine_to_centroid(doc_emb_mat, indicator_emb_mat[i, ])
    })
  } else if (mode == "per_token_mean") {
    centered_ind <- t(apply(indicator_emb_mat, 1, function(x) x - mean(x)))
    norms_ind <- sqrt(rowSums(centered_ind^2))

    out <- matrix(NA_real_, nrow = nrow(df), ncol = nrow(indicator_emb_mat))
    for (d in seq_len(nrow(df))) {
      words <- unlist(strsplit(df$text_ngram[d], "\\s+"))
      words <- words[nchar(words) > 1]
      if (length(words) == 0) next
      tok_emb <- predict(w2v, words, type = "embedding")
      tok_emb <- tok_emb[!is.na(rowSums(tok_emb)), , drop = FALSE]
      if (nrow(tok_emb) == 0) next
      tok_c <- t(apply(tok_emb, 1, function(x) x - mean(x)))
      tok_norms <- sqrt(rowSums(tok_c^2))
      valid <- tok_norms > 0
      if (!any(valid)) next
      tok_c <- tok_c[valid, , drop = FALSE]
      tok_norms <- tok_norms[valid]

      sim_mat <- (tok_c %*% t(centered_ind)) /
                 outer(tok_norms, norms_ind)
      out[d, ] <- colMeans(sim_mat, na.rm = TRUE)
    }
    out
  }
}

build_a3_data <- function(mode) {
  all_pro_emb <- do.call(rbind, lapply(constructs, function(con) {
    embeddings[[paste0(con, "_PRO")]]
  }))
  cosines <- a3_indicator_cosines(doc_emb_mat, all_pro_emb, mode, df, w2v)
  colnames(cosines) <- paste0("v", seq_len(ncol(cosines)))
  out <- as.data.frame(cosines)
  out$person_id <- df$person_id
  out
}

run_a3_sem <- function(mode, label) {
  d <- build_a3_data(mode)
  d_complete <- d %>% drop_na(starts_with("v"))
  if (nrow(d_complete) < 50) {
    message("  A3 ", label, ": too few complete cases (", nrow(d_complete), ")")
    return(NULL)
  }

  n_per_con <- sapply(constructs, function(con)
    nrow(embeddings[[paste0(con, "_PRO")]]))
  idx_starts <- cumsum(c(1, head(n_per_con, -1)))
  idx_ends   <- cumsum(n_per_con)
  block_vars <- mapply(function(s, e) paste0("v", s:e),
                       idx_starts, idx_ends, SIMPLIFY = FALSE)
  names(block_vars) <- constructs

  meas <- paste(sapply(constructs, function(con) {
    sprintf("%s =~ %s", con, paste(block_vars[[con]], collapse = " + "))
  }), collapse = "\n")
  struct <- "trust_vaccines ~ pro_env + accept_mig\npro_env ~~ accept_mig"
  model <- paste(meas, struct, sep = "\n")

  fit <- tryCatch(
    sem(model, data = d_complete, estimator = "ML", std.lv = TRUE),
    error = function(e) { message("  A3 ", label, " failed: ", e$message); NULL })
  if (is.null(fit)) return(NULL)

  fi <- fitMeasures(fit, c("cfi","tli","rmsea","srmr"))
  p  <- parameterEstimates(fit, standardized = TRUE)
  b1 <- p[p$lhs == "trust_vaccines" & p$rhs == "pro_env" & p$op == "~", ]
  b2 <- p[p$lhs == "trust_vaccines" & p$rhs == "accept_mig" & p$op == "~", ]
  r2 <- lavInspect(fit, "rsquare")["trust_vaccines"]

  list(label = label, fit = fit, fi = fi,
       b1 = b1, b2 = b2, r2 = unname(r2),
       data = d_complete, model = model, n_obs = nrow(d_complete))
}

a3_results <- list(
  a3a = run_a3_sem("centroid", "A3a: doc-centroid"),
  a3b = run_a3_sem("per_token_mean", "A3b: per-token mean")
)
for (key in names(a3_results)) {
  r <- a3_results[[key]]
  if (!is.null(r)) {
    cat(sprintf("  %-30s β_pe=%+.3f β_am=%+.3f R²=%.3f CFI=%.3f\n",
                r$label, r$b1$std.all, r$b2$std.all, r$r2, r$fi["cfi"]))
  }
}


# =============================================================================
# 9. MULTILEVEL RE-ESTIMATION FOR A2 + A3
# =============================================================================

message("\n[9/9] Multilevel re-estimation for A2 + A3...")

a2_multilevel <- list()
for (key in names(a2_results)) {
  prefix <- key
  res <- tryCatch(
    run_path_model(df,
                   paste0(prefix, "_trust_vaccines"),
                   paste0(prefix, "_pro_env"),
                   paste0(prefix, "_accept_mig"),
                   paste0(a2_results[[key]]$label, " (multilevel)"),
                   cluster_var = "person_id"),
    error = function(e) {
      message("  ", key, " multilevel failed: ", e$message); NULL })
  a2_multilevel[[key]] <- res
  if (!is.null(res)) {
    cat(sprintf("  %s\n    within:  β_pe=%+.3f β_am=%+.3f\n    between: β_pe=%+.3f β_am=%+.3f\n",
                res$label,
                res$b1_within$std.all, res$b2_within$std.all,
                res$b1_between$std.all, res$b2_between$std.all))
  }
}

# A3 multilevel: more complex (latent variable model with cluster)
run_a3_multilevel <- function(mode, label) {
  d <- build_a3_data(mode)
  d_complete <- d %>% drop_na(starts_with("v"))

  n_per_con <- sapply(constructs, function(con)
    nrow(embeddings[[paste0(con, "_PRO")]]))
  idx_starts <- cumsum(c(1, head(n_per_con, -1)))
  idx_ends   <- cumsum(n_per_con)
  block_vars <- mapply(function(s, e) paste0("v", s:e),
                       idx_starts, idx_ends, SIMPLIFY = FALSE)
  names(block_vars) <- constructs

  build_lvl <- function() {
    meas <- paste(sapply(constructs, function(con) {
      sprintf("%s =~ %s", con, paste(block_vars[[con]], collapse = " + "))
    }), collapse = "\n  ")
    struct <- "trust_vaccines ~ pro_env + accept_mig\n  pro_env ~~ accept_mig"
    paste(meas, struct, sep = "\n  ")
  }

  model <- paste0("level: 1\n  ", build_lvl(),
                  "\nlevel: 2\n  ", build_lvl())

  fit <- tryCatch(
    sem(model, data = d_complete, cluster = "person_id",
        estimator = "MLR", std.lv = TRUE),
    error = function(e) {
      message("  A3 ", label, " multilevel failed: ", e$message); NULL })
  if (is.null(fit)) return(NULL)

  p <- parameterEstimates(fit, standardized = TRUE)
  b1w <- p[p$lhs == "trust_vaccines" & p$rhs == "pro_env" & p$op == "~" & p$level == 1, ]
  b2w <- p[p$lhs == "trust_vaccines" & p$rhs == "accept_mig" & p$op == "~" & p$level == 1, ]
  b1b <- p[p$lhs == "trust_vaccines" & p$rhs == "pro_env" & p$op == "~" & p$level == 2, ]
  b2b <- p[p$lhs == "trust_vaccines" & p$rhs == "accept_mig" & p$op == "~" & p$level == 2, ]

  list(label = label, fit = fit,
       b1_within = b1w, b2_within = b2w,
       b1_between = b1b, b2_between = b2b)
}

a3_multilevel <- list(
  a3a = run_a3_multilevel("centroid", "A3a multilevel"),
  a3b = run_a3_multilevel("per_token_mean", "A3b multilevel")
)
for (key in names(a3_multilevel)) {
  r <- a3_multilevel[[key]]
  if (!is.null(r)) {
    cat(sprintf("  %s\n    within:  β_pe=%+.3f β_am=%+.3f\n    between: β_pe=%+.3f β_am=%+.3f\n",
                r$label,
                r$b1_within$std.all, r$b2_within$std.all,
                r$b1_between$std.all, r$b2_between$std.all))
  }
}


# =============================================================================
# 10. COMPARISON TABLE
# =============================================================================

message("\n[10/10] Building comparison table...")

extract_row <- function(label, b1, b2, r2, n_obs, level = "single") {
  tibble(model = label,
         beta_pe = round(b1$std.all, 3), p_pe = round(b1$pvalue, 4),
         beta_am = round(b2$std.all, 3), p_am = round(b2$pvalue, 4),
         R2 = round(r2, 3), n_obs = n_obs, level = level)
}

rows <- list()

# Survey benchmark
rows[[length(rows) + 1]] <- tibble(
  model = "Survey Pokropek (N=1736)",
  beta_pe = SURVEY$beta_pe, p_pe = 0,
  beta_am = SURVEY$beta_am, p_am = 0,
  R2 = SURVEY$R2, n_obs = 1736, level = "single")

# Reference SEM (LLM ratings, single + multilevel)
rows[[length(rows) + 1]] <- extract_row("Reference: LLM ratings",
  ref_single$b1, ref_single$b2, ref_single$r2, ref_single$n_obs)

# Reference between-person (deduplicated regression; see the comment at
# ref_between's computation). No [WITHIN] row: not estimable, since there is
# zero within-person variance by design.
if (!is.null(ref_between)) {
  rows[[length(rows) + 1]] <- tibble(
    model = "Reference: LLM ratings [BETWEEN]",
    beta_pe = round(ref_between$b1$std.all, 3),
    p_pe = round(ref_between$b1$pvalue, 4),
    beta_am = round(ref_between$b2$std.all, 3),
    p_am = round(ref_between$b2$pvalue, 4),
    R2 = round(ref_between$r2, 3), n_obs = ref_between$n_obs, level = "between")
}

# A1
if (!is.null(a1)) {
  p <- parameterEstimates(a1$fit, standardized = TRUE)
  b1 <- p[p$lhs == "trust_vaccines" & p$rhs == "pro_env" & p$op == "~", ]
  b2 <- p[p$lhs == "trust_vaccines" & p$rhs == "accept_mig" & p$op == "~", ]
  r2 <- lavInspect(a1$fit, "rsquare")["trust_vaccines"]
  rows[[length(rows) + 1]] <- extract_row("A1: SEM-WE matrix (Pokropek extended)",
    b1, b2, unname(r2), a1$n_obs)
}

# A2 single-level
for (key in names(a2_results)) {
  r <- a2_results[[key]]
  if (!is.null(r))
    rows[[length(rows) + 1]] <- extract_row(r$label, r$b1, r$b2, r$r2, r$n_obs)
}

# A3 single-level
for (key in names(a3_results)) {
  r <- a3_results[[key]]
  if (!is.null(r))
    rows[[length(rows) + 1]] <- extract_row(r$label, r$b1, r$b2, r$r2, r$n_obs)
}

# Multilevel — within only (between rarely interpretable for tweet-level scores)
for (key in names(a2_multilevel)) {
  r <- a2_multilevel[[key]]
  if (!is.null(r)) {
    rows[[length(rows) + 1]] <- tibble(
      model = paste0(r$label, " [WITHIN]"),
      beta_pe = round(r$b1_within$std.all, 3), p_pe = round(r$b1_within$pvalue, 4),
      beta_am = round(r$b2_within$std.all, 3), p_am = round(r$b2_within$pvalue, 4),
      R2 = NA, n_obs = r$n_obs, level = "within")
    rows[[length(rows) + 1]] <- tibble(
      model = paste0(r$label, " [BETWEEN]"),
      beta_pe = round(r$b1_between$std.all, 3), p_pe = round(r$b1_between$pvalue, 4),
      beta_am = round(r$b2_between$std.all, 3), p_am = round(r$b2_between$pvalue, 4),
      R2 = NA, n_obs = r$n_clusters, level = "between")
  }
}

for (key in names(a3_multilevel)) {
  r <- a3_multilevel[[key]]
  if (!is.null(r)) {
    rows[[length(rows) + 1]] <- tibble(
      model = paste0(r$label, " [WITHIN]"),
      beta_pe = round(r$b1_within$std.all, 3), p_pe = round(r$b1_within$pvalue, 4),
      beta_am = round(r$b2_within$std.all, 3), p_am = round(r$b2_within$pvalue, 4),
      R2 = NA, n_obs = NA, level = "within")
    rows[[length(rows) + 1]] <- tibble(
      model = paste0(r$label, " [BETWEEN]"),
      beta_pe = round(r$b1_between$std.all, 3), p_pe = round(r$b1_between$pvalue, 4),
      beta_am = round(r$b2_between$std.all, 3), p_am = round(r$b2_between$pvalue, 4),
      R2 = NA, n_obs = NA, level = "between")
  }
}

comparison <- bind_rows(rows)
write_csv(comparison, file.path(OUT, "model_comparison.csv"))

cat("\n", strrep("=", 78), "\n", sep = "")
cat("MODEL COMPARISON\n")
cat(strrep("=", 78), "\n", sep = "")
print(comparison, n = Inf, width = Inf)

# Save individual SEM parameters
saveRDS(list(ref_single = ref_single, ref_between = ref_between,
             a1 = a1, a2 = a2_results, a3 = a3_results,
             a2_multilevel = a2_multilevel, a3_multilevel = a3_multilevel),
        file.path(OUT, "all_models.rds"))

message("\nDone. Outputs in: ", OUT, "/")
for (f in sort(list.files(OUT))) message("  ", f)
