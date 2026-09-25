# Paper guide: Studies 3 and 4; Tables 7, 9 and G1-G2
# Purpose: Fit the same method ladder with Polish preprocessing and optional multilevel models.
# Inputs / outputs: Arguments: input CSV, indicator JSON, output directory. Uses the model beside indicator JSON.

# =============================================================================
# 02_sem_analysis_polish.R
#
# Polish-language SEM analysis for Example 2 (Survey2 Pokropek).
# Adaptation of 02_sem_analysis.R:
#   - Polish stopwords + regex keeping Polish characters
#   - Survey reference for N=592 GRUPA 1 subset
#   - Graceful skip when PE ANTI pool is empty
#   - Multilevel only when n_docs > n_persons (long mode)
#
# Usage: Rscript 02_sem_analysis_polish.R DATA_PATH INDICATORS_PATH OUT_DIR
# =============================================================================

suppressPackageStartupMessages({
  library(tidyverse)
  library(tidytext)
  library(word2vec)
  library(lavaan)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
DATA_PATH       <- args[1]
INDICATORS_PATH <- args[2]
OUT             <- args[3]
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)

W2V_DIM   <- 100
W2V_WIN   <- 5
W2V_MIN   <- 1
W2V_ITER  <- 20
W2V_SEED  <- 42
JOINER    <- "X"

# Polish Survey2 GRUPA 1 (N=592) — subset benchmark
SURVEY <- list(beta_pe = 0.200, beta_am = 0.318, R2 = 0.187, n = 592,
               label = "Survey Pokropek N=592 (GRUPA 1)")
SURVEY_FULL <- list(beta_pe = 0.179, beta_am = 0.327, R2 = 0.180, n = 1736,
                    label = "Survey Pokropek N=1736 (full)")

sw_pl <- c(
  "a","aby","ach","acz","aczkolwiek","aj","albo","ale","ależ","ani","aż",
  "bardziej","bardzo","bo","bowiem","by","byli","bynajmniej","być","był",
  "była","było","były","będzie","będą","cali","cała","cały","ci","cię",
  "ciebie","co","cokolwiek","coś","czasami","czasem","czemu","czy","czyli",
  "daleko","dla","dlaczego","dlatego","do","dobrze","dokąd","dość","dużo",
  "dwa","dwaj","dwie","dwoje","dziś","dzisiaj","gdy","gdyby","gdyż","gdzie",
  "gdziekolwiek","gdzieś","go","i","ich","ile","im","inna","inne","inny",
  "innych","iż","ja","ją","jak","jakaś","jakby","jaki","jakichś","jakie",
  "jakiś","jakiż","jakkolwiek","jako","jakoś","je","jeden","jedna","jedno",
  "jednak","jednakże","jego","jej","jemu","jest","jestem","jeszcze","jeśli",
  "jeżeli","już","ją","każdy","kiedy","kierunku","kilka","kimś","kto","ktokolwiek",
  "ktoś","która","które","którego","której","który","których","którym","którzy",
  "ku","lat","lecz","lub","ma","mają","mam","mi","mimo","między","mną","mnie",
  "mogą","moi","moim","moja","moje","może","możliwe","można","mój","mu","musi",
  "my","na","nad","nam","nami","nas","nasi","nasz","nasza","nasze","naszego",
  "naszych","natomiast","natychmiast","nawet","nią","nic","nich","nie","niech",
  "niego","niej","niemu","nigdy","nim","nimi","niż","no","nowe","np","nr","o",
  "obok","od","około","on","ona","one","oni","ono","oraz","oto","owszem","pan",
  "pana","pani","po","pod","podczas","pomimo","ponad","ponieważ","powinien",
  "powinna","powinni","powinno","poza","prawie","przecież","przed","przede",
  "przedtem","przez","przy","raz","razie","roku","również","sam","sama","są",
  "się","skąd","sobie","sobą","sposób","swoje","ta","tak","taka","taki","takie",
  "także","tam","te","tego","tej","tę","temu","ten","teraz","też","to","tobą",
  "tobie","toteż","trzeba","tu","tutaj","twoi","twoim","twoja","twoje","twym",
  "twój","ty","tych","tylko","tym","u","w","wam","wami","was","wasi","wasz",
  "wasza","wasze","we","według","wiele","wielu","więc","więcej","wszyscy",
  "wszystkich","wszystkie","wszystkim","wszystko","wtedy","wy","właśnie","z",
  "za","zapewne","zawsze","ze","zł","znowu","znów","został","żaden","żadna",
  "żadne","żadnych","że","żeby"
)


# =============================================================================
# 1. LOAD
# =============================================================================
message("[1/7] Loading data + indicators...")

df <- read_csv2(DATA_PATH, locale = locale(encoding = "UTF-8"),
                show_col_types = FALSE) %>%
  mutate(
    doc_id     = row_number(),
    trust_vaccines = suppressWarnings(as.numeric(trust_vaccines)),
    pro_env        = suppressWarnings(as.numeric(pro_env)),
    accept_mig     = suppressWarnings(as.numeric(accept_mig)),
    text_clean = tweet %>% str_to_lower() %>%
      str_replace_all("https?://\\S+", " ") %>%
      str_replace_all("@\\w+", " ") %>%
      str_replace_all("#(\\w+)", " \\1 ") %>%
      str_replace_all("[^\\p{L} ]", " ") %>%
      str_squish()
  ) %>%
  filter(!is.na(tweet), nchar(tweet) > 0) %>%
  mutate(text_clean = sapply(text_clean, function(txt) {
    words <- unlist(strsplit(txt, " "))
    paste(words[!words %in% sw_pl & nchar(words) > 1], collapse = " ")
  }))

indicators <- fromJSON(INDICATORS_PATH, simplifyVector = FALSE)
constructs <- names(indicators)

n_docs   <- nrow(df)
n_pers   <- n_distinct(df$person_id)
multilevel_possible <- n_docs > n_pers
message(sprintf("  N docs: %d, N persons: %d, multilevel applicable: %s",
                n_docs, n_pers, multilevel_possible))


# =============================================================================
# 2. WORD2VEC
# =============================================================================
message("\n[2/7] Tokenizing + training word2vec...")

all_indicators <- unique(unlist(lapply(indicators, function(x) c(x$PRO, x$ANTI))))
all_indicators <- all_indicators[!sapply(all_indicators, is.null)]
multi_word <- all_indicators[grepl(" ", all_indicators)]

df$text_ngram <- df$text_clean
for (ng in multi_word) {
  token <- gsub(" ", JOINER, ng)
  df$text_ngram <- str_replace_all(df$text_ngram, fixed(ng), token)
}

corpus_path <- file.path(OUT, "corpus_ngram.txt")
writeLines(df$text_ngram, corpus_path)

# Load cached word2vec from indicator-selection step for reproducibility
# (word2vec C++ has its own RNG independent of R's seed, so we cannot retrain
# byte-identically; we instead reuse the model trained during indicator selection).
indicators_dir <- dirname(INDICATORS_PATH)
w2v_cached    <- file.path(indicators_dir, "word2vec_model.bin")

if (file.exists(w2v_cached)) {
  message("  Loading cached word2vec model: ", w2v_cached)
  w2v <- read.word2vec(w2v_cached)
  file.copy(w2v_cached, file.path(OUT, "word2vec_model.bin"), overwrite = TRUE)
} else {
  message("  No cached word2vec found at ", w2v_cached, " — training fresh.")
  set.seed(W2V_SEED)
  w2v <- word2vec(corpus_path, type = "skip-gram",
                  dim = W2V_DIM, window = W2V_WIN,
                  min_count = W2V_MIN, iter = W2V_ITER, threads = 1L)
  write.word2vec(w2v, file.path(OUT, "word2vec_model.bin"))
}
vocab <- summary(w2v, type = "vocabulary")
message("  Vocabulary size: ", length(vocab))

ngram_to_token <- function(ng) ifelse(grepl(" ", ng), gsub(" ", JOINER, ng), ng)


# =============================================================================
# 3. EMBEDDINGS
# =============================================================================
message("\n[3/7] Embeddings for indicators...")

embeddings <- list()
for (con in constructs) {
  for (pol in c("PRO","ANTI")) {
    ngrams <- unlist(indicators[[con]][[pol]])
    if (length(ngrams) == 0) {
      embeddings[[paste0(con,"_",pol)]] <- matrix(NA_real_, nrow = 0, ncol = W2V_DIM)
      cat(sprintf("  %s %s: empty (skipped)\n", con, pol)); next
    }
    tokens <- ngram_to_token(ngrams)
    in_vocab <- tokens %in% vocab
    if (!all(in_vocab))
      cat(sprintf("  %s %s: missing tokens %s\n",
                  con, pol, paste(ngrams[!in_vocab], collapse=", ")))
    tokens <- tokens[in_vocab]; ngrams <- ngrams[in_vocab]
    if (length(tokens) == 0) {
      embeddings[[paste0(con,"_",pol)]] <- matrix(NA_real_, nrow = 0, ncol = W2V_DIM)
      next
    }
    emb <- predict(w2v, tokens, type = "embedding")
    valid <- !is.na(rowSums(emb))
    rownames(emb) <- ngrams
    embeddings[[paste0(con,"_",pol)]] <- emb[valid, , drop = FALSE]
    cat(sprintf("  %s %s: %d indicators\n", con, pol, sum(valid)))
  }
}

centered_cosine <- function(emb) {
  ec <- t(apply(emb, 1, function(x) x - mean(x)))
  norms <- sqrt(rowSums(ec^2))
  s <- (ec / norms) %*% t(ec / norms)
  s <- pmin(pmax(s, -1), 1); diag(s) <- 1
  s
}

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


# =============================================================================
# 4. PATH MODEL HELPER + REFERENCE (survey ratings)
# =============================================================================
message("\n[4/7] Reference SEM on survey ratings...")

run_path_model <- function(data, tv, pe, am, label, cluster_var = NULL) {
  d <- data %>% select(all_of(c(tv, pe, am, cluster_var))) %>%
    drop_na(all_of(c(tv, pe, am)))
  d_scaled <- d
  for (v in c(tv, pe, am)) d_scaled[[v]] <- as.numeric(scale(d_scaled[[v]]))

  if (is.null(cluster_var)) {
    fit <- tryCatch(
      sem(sprintf("%s ~ b1*%s + b2*%s\n %s ~~ %s", tv, pe, am, pe, am),
          data = d_scaled, estimator = "ML"),
      error = function(e) NULL)
    if (is.null(fit)) return(NULL)
    p <- parameterEstimates(fit, standardized = TRUE)
    b1 <- p[p$lhs == tv & p$rhs == pe & p$op == "~", ]
    b2 <- p[p$lhs == tv & p$rhs == am & p$op == "~", ]
    r2 <- lavInspect(fit, "rsquare")[tv]
    list(label=label, fit=fit, b1=b1, b2=b2, r2=unname(r2),
         n_obs=nrow(d_scaled), level="single")
  } else {
    model <- sprintf(
      "level: 1\n  %s ~ b1w*%s + b2w*%s\n  %s ~~ %s\nlevel: 2\n  %s ~ b1b*%s + b2b*%s\n  %s ~~ %s",
      tv, pe, am, pe, am, tv, pe, am, pe, am)
    fit <- tryCatch(
      sem(model, data=d_scaled, cluster=cluster_var, estimator="MLR"),
      error = function(e) NULL)
    if (is.null(fit)) return(NULL)
    p <- parameterEstimates(fit, standardized = TRUE)
    b1w <- p[p$lhs==tv & p$rhs==pe & p$op=="~" & p$level==1, ]
    b2w <- p[p$lhs==tv & p$rhs==am & p$op=="~" & p$level==1, ]
    b1b <- p[p$lhs==tv & p$rhs==pe & p$op=="~" & p$level==2, ]
    b2b <- p[p$lhs==tv & p$rhs==am & p$op=="~" & p$level==2, ]
    list(label=label, fit=fit, b1_within=b1w, b2_within=b2w,
         b1_between=b1b, b2_between=b2b,
         n_obs=nrow(d_scaled), n_clusters=n_distinct(d_scaled[[cluster_var]]),
         level="multilevel")
  }
}

ratings_df <- df %>% distinct(person_id, trust_vaccines, pro_env, accept_mig)
ref_ratings <- run_path_model(ratings_df, "trust_vaccines","pro_env","accept_mig",
                              "Survey ratings (N=592)")
cat(sprintf("  Survey N=%d ratings: PE→TV β=%+.3f  AM→TV β=%+.3f  R²=%.3f\n",
            ref_ratings$n_obs, ref_ratings$b1$std.all, ref_ratings$b2$std.all,
            ref_ratings$r2))


# =============================================================================
# 5. APPROACH 1 — SEM-WE matrix (PRO only, since PE ANTI may be empty)
# =============================================================================
message("\n[5/7] A1: SEM-WE on PRO similarity matrix...")

a1 <- tryCatch({
  pro_blocks <- lapply(constructs, function(con) embeddings[[paste0(con, "_PRO")]])
  n_per <- sapply(pro_blocks, nrow)
  if (any(n_per < 3)) stop("not all constructs have >=3 PRO indicators")
  big_emb <- do.call(rbind, pro_blocks)
  sim <- centered_cosine(big_emb)
  v <- paste0("v", seq_len(nrow(sim)))
  rownames(sim) <- v; colnames(sim) <- v
  starts <- cumsum(c(1, head(n_per, -1)))
  ends   <- cumsum(n_per)
  block_vars <- mapply(function(s,e) v[s:e], starts, ends, SIMPLIFY = FALSE)
  names(block_vars) <- constructs
  meas <- paste(sapply(constructs, function(con)
    sprintf("%s =~ %s", con, paste(block_vars[[con]], collapse=" + "))),
    collapse="\n")
  struct <- "trust_vaccines ~ pro_env + accept_mig\npro_env ~~ accept_mig"
  model <- paste(meas, struct, sep="\n")
  fit <- sem(model, sample.cov=sim, sample.nobs=n_docs,
             estimator="ML", std.lv=TRUE)
  list(fit=fit, sim=sim, model=model, n_obs=n_docs)
}, error = function(e) { message("  A1 failed: ", e$message); NULL })

if (!is.null(a1)) {
  fi <- fitMeasures(a1$fit, c("cfi","rmsea","srmr"))
  p <- parameterEstimates(a1$fit, standardized = TRUE)
  b1 <- p[p$lhs=="trust_vaccines" & p$rhs=="pro_env"    & p$op=="~", ]
  b2 <- p[p$lhs=="trust_vaccines" & p$rhs=="accept_mig" & p$op=="~", ]
  r2 <- lavInspect(a1$fit, "rsquare")["trust_vaccines"]
  cat(sprintf("  A1: PE→TV β=%+.3f  AM→TV β=%+.3f  R²=%.3f  CFI=%.3f  RMSEA=%.3f\n",
              b1$std.all, b2$std.all, r2, fi["cfi"], fi["rmsea"]))
}


# =============================================================================
# 6. APPROACH 2 (4 variants) + APPROACH 3 (2 variants)
# =============================================================================
message("\n[6/7] A2 + A3 doc-level...")

compute_doc_embedding <- function(text_ngram, w2v) {
  words <- unlist(strsplit(text_ngram, "\\s+"))
  words <- words[nchar(words) > 1]
  if (length(words) == 0) return(rep(NA_real_, W2V_DIM))
  emb <- predict(w2v, words, type = "embedding")
  emb <- emb[!is.na(rowSums(emb)), , drop=FALSE]
  if (nrow(emb) == 0) return(rep(NA_real_, W2V_DIM))
  colMeans(emb)
}
doc_emb_mat <- t(sapply(df$text_ngram, compute_doc_embedding, w2v=w2v))
rownames(doc_emb_mat) <- NULL

# A2a + A2b — cosine
for (con in constructs) {
  pro_emb <- embeddings[[paste0(con,"_PRO")]]
  anti_emb <- embeddings[[paste0(con,"_ANTI")]]
  if (nrow(pro_emb) == 0) {
    df[[paste0("a2a_", con)]] <- NA_real_
    df[[paste0("a2b_", con)]] <- NA_real_
    next
  }
  pro_centroid <- colMeans(pro_emb)
  cos_pro <- cosine_to_centroid(doc_emb_mat, pro_centroid)
  df[[paste0("a2b_", con)]] <- cos_pro
  if (nrow(anti_emb) > 0) {
    anti_centroid <- colMeans(anti_emb)
    cos_anti <- cosine_to_centroid(doc_emb_mat, anti_centroid)
    df[[paste0("a2a_", con)]] <- cos_pro - cos_anti
  } else {
    df[[paste0("a2a_", con)]] <- cos_pro
  }
}

# A2c + A2d — count proportions
all_inds <- unique(unlist(lapply(indicators, function(x) c(x$PRO, x$ANTI))))
all_inds <- all_inds[!sapply(all_inds, is.null)]
uni <- all_inds[!grepl(" ", all_inds)]
bi  <- all_inds[lengths(strsplit(all_inds, " ")) == 2]
tri <- all_inds[lengths(strsplit(all_inds, " ")) == 3]
presence <- bind_rows(
  if (length(uni)) df %>% select(doc_id, text_clean) %>%
    unnest_tokens(ngram, text_clean, token="ngrams", n=1) %>%
    filter(ngram %in% uni) %>% distinct(doc_id, ngram) else tibble(),
  if (length(bi))  df %>% select(doc_id, text_clean) %>%
    unnest_tokens(ngram, text_clean, token="ngrams", n=2) %>%
    filter(ngram %in% bi)  %>% distinct(doc_id, ngram) else tibble(),
  if (length(tri)) df %>% select(doc_id, text_clean) %>%
    unnest_tokens(ngram, text_clean, token="ngrams", n=3) %>%
    filter(ngram %in% tri) %>% distinct(doc_id, ngram) else tibble()
)
prop_in_doc <- function(target_ngrams) {
  if (length(target_ngrams) == 0) return(rep(0, n_docs))
  cnt <- presence %>% filter(ngram %in% target_ngrams) %>%
    distinct(doc_id, ngram) %>% count(doc_id)
  res <- rep(0, n_docs); res[cnt$doc_id] <- cnt$n / length(target_ngrams)
  res
}
for (con in constructs) {
  pro  <- unlist(indicators[[con]]$PRO)
  anti <- unlist(indicators[[con]]$ANTI)
  prop_pro  <- prop_in_doc(pro)
  prop_anti <- prop_in_doc(anti)
  df[[paste0("a2c_", con)]] <- prop_pro - prop_anti
  df[[paste0("a2d_", con)]] <- prop_pro
}

run_a2_sem <- function(prefix, label) {
  res <- run_path_model(df,
    paste0(prefix,"_trust_vaccines"),
    paste0(prefix,"_pro_env"),
    paste0(prefix,"_accept_mig"), label)
  res
}

a2_results <- list(
  a2a = run_a2_sem("a2a", "A2a: cosine + stance"),
  a2b = run_a2_sem("a2b", "A2b: cosine + PRO-only"),
  a2c = run_a2_sem("a2c", "A2c: count + stance"),
  a2d = run_a2_sem("a2d", "A2d: count + PRO-only"))

for (key in names(a2_results)) {
  r <- a2_results[[key]]
  if (!is.null(r))
    cat(sprintf("  %-30s β_pe=%+.3f β_am=%+.3f R²=%.3f\n",
                r$label, r$b1$std.all, r$b2$std.all, r$r2))
}

# A3
a3_indicator_cosines <- function(doc_emb_mat, indicator_emb_mat, mode, df, w2v) {
  if (mode == "centroid") {
    sapply(seq_len(nrow(indicator_emb_mat)), function(i)
      cosine_to_centroid(doc_emb_mat, indicator_emb_mat[i, ]))
  } else {
    centered_ind <- t(apply(indicator_emb_mat, 1, function(x) x - mean(x)))
    norms_ind <- sqrt(rowSums(centered_ind^2))
    out <- matrix(NA_real_, nrow=nrow(df), ncol=nrow(indicator_emb_mat))
    for (d in seq_len(nrow(df))) {
      words <- unlist(strsplit(df$text_ngram[d], "\\s+"))
      words <- words[nchar(words) > 1]
      if (length(words) == 0) next
      tok_emb <- predict(w2v, words, type="embedding")
      tok_emb <- tok_emb[!is.na(rowSums(tok_emb)), , drop=FALSE]
      if (nrow(tok_emb) == 0) next
      tok_c <- t(apply(tok_emb, 1, function(x) x - mean(x)))
      tok_norms <- sqrt(rowSums(tok_c^2))
      valid <- tok_norms > 0
      if (!any(valid)) next
      tok_c <- tok_c[valid, , drop=FALSE]
      tok_norms <- tok_norms[valid]
      sim_mat <- (tok_c %*% t(centered_ind)) / outer(tok_norms, norms_ind)
      out[d, ] <- colMeans(sim_mat, na.rm=TRUE)
    }
    out
  }
}

build_a3_data <- function(mode) {
  pro_blocks <- lapply(constructs, function(con) embeddings[[paste0(con,"_PRO")]])
  n_per <- sapply(pro_blocks, nrow)
  big_emb <- do.call(rbind, pro_blocks)
  cosines <- a3_indicator_cosines(doc_emb_mat, big_emb, mode, df, w2v)
  colnames(cosines) <- paste0("v", seq_len(ncol(cosines)))
  out <- as.data.frame(cosines)
  out$person_id <- df$person_id
  list(data = out, n_per_con = n_per)
}

run_a3_sem <- function(mode, label) {
  spec <- build_a3_data(mode)
  d <- spec$data %>% drop_na(starts_with("v"))
  if (nrow(d) < 50) { message("  A3 ", label, " skipped (n<50)"); return(NULL) }
  starts <- cumsum(c(1, head(spec$n_per_con, -1)))
  ends   <- cumsum(spec$n_per_con)
  block_vars <- mapply(function(s,e) paste0("v", s:e),
                       starts, ends, SIMPLIFY = FALSE)
  names(block_vars) <- constructs
  meas <- paste(sapply(constructs, function(con)
    sprintf("%s =~ %s", con, paste(block_vars[[con]], collapse=" + "))),
    collapse="\n")
  struct <- "trust_vaccines ~ pro_env + accept_mig\npro_env ~~ accept_mig"
  model <- paste(meas, struct, sep="\n")
  fit <- tryCatch(sem(model, data=d, estimator="ML", std.lv=TRUE),
                  error = function(e) { message("  A3 ", label, ": ", e$message); NULL })
  if (is.null(fit)) return(NULL)
  fi <- fitMeasures(fit, c("cfi","rmsea","srmr"))
  p <- parameterEstimates(fit, standardized = TRUE)
  b1 <- p[p$lhs=="trust_vaccines" & p$rhs=="pro_env"    & p$op=="~", ]
  b2 <- p[p$lhs=="trust_vaccines" & p$rhs=="accept_mig" & p$op=="~", ]
  r2 <- lavInspect(fit, "rsquare")["trust_vaccines"]
  list(label=label, fit=fit, fi=fi, b1=b1, b2=b2, r2=unname(r2),
       data=d, model=model, n_obs=nrow(d))
}

a3_results <- list(
  a3a = run_a3_sem("centroid",       "A3a: doc-centroid"),
  a3b = run_a3_sem("per_token_mean", "A3b: per-token mean"))
for (key in names(a3_results)) {
  r <- a3_results[[key]]
  if (!is.null(r))
    cat(sprintf("  %-30s β_pe=%+.3f β_am=%+.3f R²=%.3f CFI=%.3f\n",
                r$label, r$b1$std.all, r$b2$std.all, r$r2, r$fi["cfi"]))
}


# =============================================================================
# 7. MULTILEVEL (only when n_docs > n_pers — long mode)
# =============================================================================
a2_multi <- list(); a3_multi <- list()
if (multilevel_possible) {
  message("\n[7/7] Multilevel re-estimation (long mode)...")
  for (key in names(a2_results)) {
    r <- tryCatch(
      run_path_model(df,
        paste0(key,"_trust_vaccines"),
        paste0(key,"_pro_env"),
        paste0(key,"_accept_mig"),
        paste0(a2_results[[key]]$label, " (multilevel)"),
        cluster_var = "person_id"),
      error = function(e) NULL)
    a2_multi[[key]] <- r
    if (!is.null(r))
      cat(sprintf("  %s\n    within:  β_pe=%+.3f β_am=%+.3f\n    between: β_pe=%+.3f β_am=%+.3f\n",
                  r$label, r$b1_within$std.all, r$b2_within$std.all,
                  r$b1_between$std.all, r$b2_between$std.all))
  }
} else {
  message("\n[7/7] Multilevel skipped (n_docs == n_persons in concat mode)")
}


# =============================================================================
# 8. COMPARISON TABLE
# =============================================================================
message("\nBuilding comparison table...")

extract_row <- function(label, b1, b2, r2, n_obs, level="single") {
  tibble(model=label,
         beta_pe=round(b1$std.all,3), p_pe=round(b1$pvalue,4),
         beta_am=round(b2$std.all,3), p_am=round(b2$pvalue,4),
         R2=round(r2,3), n_obs=n_obs, level=level)
}

rows <- list()
rows[[length(rows)+1]] <- tibble(
  model = SURVEY_FULL$label, beta_pe=SURVEY_FULL$beta_pe, p_pe=0,
  beta_am=SURVEY_FULL$beta_am, p_am=0, R2=SURVEY_FULL$R2,
  n_obs=SURVEY_FULL$n, level="single")
rows[[length(rows)+1]] <- tibble(
  model = SURVEY$label, beta_pe=SURVEY$beta_pe, p_pe=0,
  beta_am=SURVEY$beta_am, p_am=0, R2=SURVEY$R2,
  n_obs=SURVEY$n, level="single")

if (!is.null(ref_ratings))
  rows[[length(rows)+1]] <- extract_row("Reference: survey ratings (re-estimated)",
    ref_ratings$b1, ref_ratings$b2, ref_ratings$r2, ref_ratings$n_obs)

if (!is.null(a1)) {
  p <- parameterEstimates(a1$fit, standardized = TRUE)
  b1 <- p[p$lhs=="trust_vaccines" & p$rhs=="pro_env"    & p$op=="~", ]
  b2 <- p[p$lhs=="trust_vaccines" & p$rhs=="accept_mig" & p$op=="~", ]
  r2 <- lavInspect(a1$fit, "rsquare")["trust_vaccines"]
  rows[[length(rows)+1]] <- extract_row("A1: SEM-WE matrix",
    b1, b2, unname(r2), a1$n_obs)
}

for (key in names(a2_results)) {
  r <- a2_results[[key]]
  if (!is.null(r))
    rows[[length(rows)+1]] <- extract_row(r$label, r$b1, r$b2, r$r2, r$n_obs)
}
for (key in names(a3_results)) {
  r <- a3_results[[key]]
  if (!is.null(r))
    rows[[length(rows)+1]] <- extract_row(r$label, r$b1, r$b2, r$r2, r$n_obs)
}

for (key in names(a2_multi)) {
  r <- a2_multi[[key]]
  if (!is.null(r)) {
    rows[[length(rows)+1]] <- tibble(
      model = paste0(r$label, " [WITHIN]"),
      beta_pe = round(r$b1_within$std.all,3), p_pe = round(r$b1_within$pvalue,4),
      beta_am = round(r$b2_within$std.all,3), p_am = round(r$b2_within$pvalue,4),
      R2 = NA, n_obs = r$n_obs, level = "within")
    rows[[length(rows)+1]] <- tibble(
      model = paste0(r$label, " [BETWEEN]"),
      beta_pe = round(r$b1_between$std.all,3), p_pe = round(r$b1_between$pvalue,4),
      beta_am = round(r$b2_between$std.all,3), p_am = round(r$b2_between$pvalue,4),
      R2 = NA, n_obs = r$n_clusters, level = "between")
  }
}

comparison <- bind_rows(rows)
write_csv(comparison, file.path(OUT, "model_comparison.csv"))

cat("\n", strrep("=", 78), "\n", sep="")
cat("MODEL COMPARISON\n")
cat(strrep("=", 78), "\n", sep="")
print(comparison, n = Inf, width = Inf)

saveRDS(list(ref_ratings=ref_ratings, a1=a1, a2=a2_results, a3=a3_results,
             a2_multi=a2_multi),
        file.path(OUT, "all_models.rds"))

message("\nDone. Outputs in: ", OUT)
