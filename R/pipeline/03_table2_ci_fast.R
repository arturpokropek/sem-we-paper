# Paper guide: Study 1; Table 2
# Purpose: Recompute standardized analytic intervals for the persona benchmark and M1-M5.
# Inputs / outputs: Synthetic text, fixed embeddings/indicators and annotation scores -> table2_ci_fast.json/csv.

# =============================================================================
# 03_table2_ci_fast.R
#
# Computes analytic 95% CIs for the persona benchmark and M1-M5 by
# calling standardizedSolution(fit, ci = TRUE) on the models fitted below.
# Embeddings are not retrained;
# the cached word2vec model (study1_synthetic/cache/word2vec_model.bin) is
# reused, so this runs in seconds.
#
# Covers: persona benchmark (one row per person), M1 (A2c), M2 (A2b), M3 (A2a),
# M4 (LLM local), M5 (LLM frontier). Does NOT cover M6 (SEM-WE) — that one
# needs the document bootstrap, see 04_table2_m6_bootstrap.R.
#
# Usage: Rscript 03_table2_ci_fast.R [ROOT] [OUT_JSON]
# =============================================================================

suppressPackageStartupMessages({
  library(tidyverse)
  library(tidytext)
  library(word2vec)
  library(lavaan)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
ROOT <- if (length(args) >= 1) args[1] else
  normalizePath(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "..", ".."))
source(file.path(ROOT, "config.R"))
OUT_JSON <- if (length(args) >= 2) args[2] else file.path(OUT_DIR, "table2_ci_fast.json")
OUT_CSV  <- sub("\\.json$", ".csv", OUT_JSON)

# ----- Load data + indicators (mirrors R/pipeline/02_sem_analysis.R) -----

message("[1/4] Loading data + cached word2vec + indicators...")

df <- read_csv2(PATH_TWEETS_EN, locale = locale(encoding = "UTF-8"), show_col_types = FALSE) %>%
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

indicators <- fromJSON(PATH_IND_EN, simplifyVector = FALSE)
constructs <- names(indicators)

all_indicators <- unique(unlist(lapply(indicators, function(x) c(x$PRO, x$ANTI))))
multi_word <- all_indicators[grepl(" ", all_indicators)]
df$text_ngram <- df$text_clean
for (ng in multi_word) {
  token <- gsub(" ", "X", ng)
  df$text_ngram <- str_replace_all(df$text_ngram, fixed(ng), token)
}

w2v <- read.word2vec(PATH_W2V_EN)
ngram_to_token <- function(ng) ifelse(grepl(" ", ng), gsub(" ", "X", ng), ng)

embeddings <- list()
for (con in constructs) for (pol in c("PRO", "ANTI")) {
  ngrams <- unlist(indicators[[con]][[pol]])
  tokens <- ngram_to_token(ngrams)
  emb    <- predict(w2v, tokens, type = "embedding")
  valid  <- !is.na(rowSums(emb))
  rownames(emb) <- ngrams
  embeddings[[paste0(con, "_", pol)]] <- emb[valid, , drop = FALSE]
}

# ----- A2 document scores (mirrors 02_sem_analysis.R section 7) -----

message("[2/4] Building A2 document-level scores...")

compute_doc_embedding <- function(text_ngram, w2v) {
  words <- unlist(strsplit(text_ngram, "\\s+")); words <- words[nchar(words) > 1]
  if (length(words) == 0) return(rep(NA_real_, 100))
  emb <- predict(w2v, words, type = "embedding")
  emb <- emb[!is.na(rowSums(emb)), , drop = FALSE]
  if (nrow(emb) == 0) return(rep(NA_real_, 100))
  colMeans(emb)
}
doc_emb_mat <- t(sapply(df$text_ngram, compute_doc_embedding, w2v = w2v))
rownames(doc_emb_mat) <- NULL

cosine_to_centroid <- function(doc_emb_mat, centroid) {
  c_c <- centroid - mean(centroid); norm_c <- sqrt(sum(c_c^2))
  if (norm_c == 0) return(rep(NA_real_, nrow(doc_emb_mat)))
  doc_c <- t(apply(doc_emb_mat, 1, function(x) x - mean(x)))
  norms <- sqrt(rowSums(doc_c^2))
  sims <- as.numeric(doc_c %*% c_c) / (norms * norm_c)
  sims[!is.finite(sims)] <- NA_real_
  sims
}
for (con in constructs) {
  pro_centroid  <- colMeans(embeddings[[paste0(con, "_PRO")]])
  anti_centroid <- if (nrow(embeddings[[paste0(con, "_ANTI")]]) > 0)
    colMeans(embeddings[[paste0(con, "_ANTI")]]) else NULL
  cos_pro  <- cosine_to_centroid(doc_emb_mat, pro_centroid)
  df[[paste0("a2b_", con)]] <- cos_pro
  if (!is.null(anti_centroid)) {
    cos_anti <- cosine_to_centroid(doc_emb_mat, anti_centroid)
    df[[paste0("a2a_", con)]] <- cos_pro - cos_anti
  } else df[[paste0("a2a_", con)]] <- cos_pro
}
all_indicator_ngrams <- unique(unlist(lapply(indicators, function(x) c(x$PRO, x$ANTI))))
uni <- all_indicator_ngrams[!grepl(" ", all_indicator_ngrams)]
bi  <- all_indicator_ngrams[lengths(strsplit(all_indicator_ngrams, " ")) == 2]
tri <- all_indicator_ngrams[lengths(strsplit(all_indicator_ngrams, " ")) == 3]
presence <- bind_rows(
  if (length(uni)) df %>% select(doc_id, text_clean) %>% unnest_tokens(ngram, text_clean, token = "ngrams", n = 1) %>% filter(ngram %in% uni) %>% distinct(doc_id, ngram) else tibble(),
  if (length(bi))  df %>% select(doc_id, text_clean) %>% unnest_tokens(ngram, text_clean, token = "ngrams", n = 2) %>% filter(ngram %in% bi) %>% distinct(doc_id, ngram) else tibble(),
  if (length(tri)) df %>% select(doc_id, text_clean) %>% unnest_tokens(ngram, text_clean, token = "ngrams", n = 3) %>% filter(ngram %in% tri) %>% distinct(doc_id, ngram) else tibble()
)
prop_in_doc <- function(target_ngrams) {
  if (length(target_ngrams) == 0) return(rep(0, nrow(df)))
  count_per_doc <- presence %>% filter(ngram %in% target_ngrams) %>% distinct(doc_id, ngram) %>% count(doc_id)
  res <- rep(0, nrow(df)); res[count_per_doc$doc_id] <- count_per_doc$n / length(target_ngrams)
  res
}
for (con in constructs) {
  pro  <- unlist(indicators[[con]]$PRO); anti <- unlist(indicators[[con]]$ANTI)
  prop_pro  <- prop_in_doc(pro); prop_anti <- prop_in_doc(anti)
  df[[paste0("a2c_", con)]] <- prop_pro - prop_anti
}

# ----- Path model fitter that keeps the standardized CI ---------------------

message("[3/4] Fitting benchmark + M1/M2/M3 path models with CIs...")

fit_path_ci <- function(data, tv, pe, am, label, cluster_var = NULL) {
  d <- data %>% select(all_of(c(tv, pe, am, cluster_var))) %>% drop_na(all_of(c(tv, pe, am)))
  for (v in c(tv, pe, am)) d[[v]] <- as.numeric(scale(d[[v]]))

  if (is.null(cluster_var)) {
    fit <- sem(sprintf("%s ~ %s + %s\n %s ~~ %s", tv, pe, am, pe, am), data = d, estimator = "ML")
    ss  <- standardizedSolution(fit, ci = TRUE, level = 0.95)
    b1  <- ss[ss$lhs == tv & ss$rhs == pe & ss$op == "~", ]
    b2  <- ss[ss$lhs == tv & ss$rhs == am & ss$op == "~", ]
    r2  <- unname(lavInspect(fit, "rsquare")[tv])
    list(rows = list(single = list(label = label, beta_pe = b1$est.std, se_pe = b1$se,
                                    ci_pe = c(b1$ci.lower, b1$ci.upper), p_pe = b1$pvalue,
                                    beta_am = b2$est.std, se_am = b2$se,
                                    ci_am = c(b2$ci.lower, b2$ci.upper), p_am = b2$pvalue,
                                    R2 = r2, n_obs = nrow(d))))
  } else {
    model <- sprintf("level: 1\n  %s ~ %s + %s\n  %s ~~ %s\nlevel: 2\n  %s ~ %s + %s\n  %s ~~ %s",
                      tv, pe, am, pe, am, tv, pe, am, pe, am)
    fit <- tryCatch(sem(model, data = d, cluster = cluster_var, estimator = "MLR"),
                     error = function(e) { message("  multilevel error: ", e$message); NULL })
    if (is.null(fit)) return(NULL)
    ss  <- standardizedSolution(fit, ci = TRUE, level = 0.95)
    b1w <- ss[ss$lhs == tv & ss$rhs == pe & ss$op == "~" & ss$level == 1, ]
    b2w <- ss[ss$lhs == tv & ss$rhs == am & ss$op == "~" & ss$level == 1, ]
    b1b <- ss[ss$lhs == tv & ss$rhs == pe & ss$op == "~" & ss$level == 2, ]
    b2b <- ss[ss$lhs == tv & ss$rhs == am & ss$op == "~" & ss$level == 2, ]
    list(rows = list(
      within  = list(label = paste0(label, " [WITHIN]"), beta_pe = b1w$est.std, se_pe = b1w$se,
                      ci_pe = c(b1w$ci.lower, b1w$ci.upper), p_pe = b1w$pvalue,
                      beta_am = b2w$est.std, se_am = b2w$se,
                      ci_am = c(b2w$ci.lower, b2w$ci.upper), p_am = b2w$pvalue,
                      R2 = NA, n_obs = nrow(d)),
      between = list(label = paste0(label, " [BETWEEN]"), beta_pe = b1b$est.std, se_pe = b1b$se,
                      ci_pe = c(b1b$ci.lower, b1b$ci.upper), p_pe = b1b$pvalue,
                      beta_am = b2b$est.std, se_am = b2b$se,
                      ci_am = c(b2b$ci.lower, b2b$ci.upper), p_am = b2b$pvalue,
                      R2 = NA, n_obs = n_distinct(d[[cluster_var]]))))
  }
}

results <- list()

# Each persona's three posts repeat the same attitude ratings (Appendix D).
# Fit the benchmark on one row per persona: treating all 8,400 rows as
# independent would underestimate the SE. There is no within-person rating
# variation to estimate in a two-level model.
persons_dedup <- df %>% distinct(person_id, .keep_all = TRUE)
ref_between <- fit_path_ci(persons_dedup, "trust_vaccines", "pro_env", "accept_mig",
                           "Reference: LLM ratings")
results[["benchmark_pooled"]] <- ref_between$rows$single

m3 <- fit_path_ci(df, "a2a_trust_vaccines", "a2a_pro_env", "a2a_accept_mig", "M3: embedding centroid, stance contrast")
results[["M3_a2a"]] <- m3$rows$single
m2 <- fit_path_ci(df, "a2b_trust_vaccines", "a2b_pro_env", "a2b_accept_mig", "M2: embedding centroid, pro-only")
results[["M2_a2b"]] <- m2$rows$single
m1 <- fit_path_ci(df, "a2c_trust_vaccines", "a2c_pro_env", "a2c_accept_mig", "M1: dictionary stance count")
results[["M1_a2c"]] <- m1$rows$single

# ----- M4/M5 LLM annotation path models -----

message("[4/4] Fitting M4/M5 LLM-annotation path models with CIs...")

fit_llm_path_ci <- function(path, label) {
  s <- read_csv(path, show_col_types = FALSE) %>%
    mutate(score = suppressWarnings(as.integer(score)), truth = suppressWarnings(as.integer(truth)))
  wide <- s %>% select(person_id, construct, score) %>%
    distinct(person_id, construct, .keep_all = TRUE) %>%
    pivot_wider(names_from = construct, values_from = score)
  d <- wide[, c("PE", "AM", "TV")]
  d <- d[rowSums(!is.na(d)) >= 2, ]
  d <- as.data.frame(scale(d, center = colMeans(d, na.rm = TRUE), scale = apply(d, 2, sd, na.rm = TRUE)))
  fit <- sem("TV ~ PE + AM\n PE ~~ AM", data = d, missing = "ml", fixed.x = FALSE)
  ss  <- standardizedSolution(fit, ci = TRUE, level = 0.95)
  b1  <- ss[ss$lhs == "TV" & ss$rhs == "PE" & ss$op == "~", ]
  b2  <- ss[ss$lhs == "TV" & ss$rhs == "AM" & ss$op == "~", ]
  r2  <- 1 - ss$est.std[ss$lhs == "TV" & ss$op == "~~" & ss$rhs == "TV"]
  list(label = label, beta_pe = b1$est.std, se_pe = b1$se, ci_pe = c(b1$ci.lower, b1$ci.upper), p_pe = b1$pvalue,
       beta_am = b2$est.std, se_am = b2$se, ci_am = c(b2$ci.lower, b2$ci.upper), p_am = b2$pvalue,
       R2 = r2, n_obs = nrow(d))
}
results[["M4_local"]]    <- fit_llm_path_ci(file.path(dirname(PATH_SCORES_EX1), "scores_example1.csv"), "M4: LLM annotation, local")
results[["M5_frontier"]] <- fit_llm_path_ci(file.path(dirname(PATH_SCORES_EX1), "scores_example1_opus.csv"), "M5: LLM annotation, frontier")

# ----- Write out -------------------------------------------------------------

for (nm in names(results)) {
  r <- results[[nm]]
  cat(sprintf("  %-18s beta_pe=%+.3f [%.3f, %.3f]  beta_am=%+.3f [%.3f, %.3f]\n",
              nm, r$beta_pe, r$ci_pe[1], r$ci_pe[2], r$beta_am, r$ci_am[1], r$ci_am[2]))
}

write_json(results, OUT_JSON, pretty = TRUE, auto_unbox = TRUE, digits = 6)

comparison <- bind_rows(lapply(names(results), function(nm) {
  r <- results[[nm]]
  tibble(row = nm, label = r$label,
         beta_pe = round(r$beta_pe, 3), se_pe = round(r$se_pe, 4),
         ci_pe_lo = round(r$ci_pe[1], 3), ci_pe_hi = round(r$ci_pe[2], 3), p_pe = round(r$p_pe, 4),
         beta_am = round(r$beta_am, 3), se_am = round(r$se_am, 4),
         ci_am_lo = round(r$ci_am[1], 3), ci_am_hi = round(r$ci_am[2], 3), p_am = round(r$p_am, 4),
         R2 = round(r$R2, 3), n_obs = r$n_obs)
}))
write_csv(comparison, OUT_CSV)

cat("\nWrote", OUT_JSON, "and", OUT_CSV, "\n")
