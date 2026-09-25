# Paper guide: Study 3; Tables 7-8
# Purpose: Calculate Polish document-baseline and annotation-path intervals.
# Inputs / outputs: Restricted long survey text, long-mode embedding/indicators and bundled scores -> table8_ci_fast.json/csv.

# =============================================================================
# 05_table8_ci_fast.R
#
# Computes analytic 95% CIs for the Study 3 document baselines:
# M1/M2/M3 (long mode) and M4/M5 (LLM annotation, per-respondent). The cached
# long-mode word2vec model (study2_polish/cache/word2vec_model_long_sat.bin)
# and indicators_satisfactory_long.json are reused to score the long-mode
# corpus and compute the Table 7 baseline estimates and intervals. M6 (SEM-WE) is NOT covered here -- it needs a
# document bootstrap with retraining, see R/bootstrap_semwe_long.R (repository-root path). The
# external survey benchmark is not estimated by this script.
#
# Usage: Rscript 05_table8_ci_fast.R [ROOT] [OUT_JSON]
# =============================================================================

suppressPackageStartupMessages({
  library(tidyverse); library(tidytext); library(word2vec); library(lavaan); library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
ROOT <- if (length(args) >= 1) args[1] else
  normalizePath(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "..", ".."))
source(file.path(ROOT, "config.R"))
# Keep the document format and measurement inputs aligned for Table 7.
PATH_IND_PL <- file.path(DIR_S2_CACHE, "indicators_satisfactory_long.json")
PATH_W2V_PL <- file.path(DIR_S2_CACHE, "word2vec_model_long_sat.bin")
OUT_JSON <- if (length(args) >= 2) args[2] else file.path(OUT_DIR, "table8_ci_fast.json")
OUT_CSV  <- sub("\\.json$", ".csv", OUT_JSON)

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

message("[1/3] Loading long-mode corpus + cached long-mode word2vec + indicators...")

df <- read_csv2(PATH_PL_LONG, locale = locale(encoding = "UTF-8"), show_col_types = FALSE) %>%
  mutate(
    doc_id = row_number(),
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

indicators <- fromJSON(PATH_IND_PL, simplifyVector = FALSE)
constructs <- names(indicators)
w2v <- read.word2vec(PATH_W2V_PL)
vocab <- summary(w2v, type = "vocabulary")
ngram_to_token <- function(ng) ifelse(grepl(" ", ng), gsub(" ", "X", ng), ng)

all_indicators <- unique(unlist(lapply(indicators, function(x) c(x$PRO, x$ANTI))))
all_indicators <- all_indicators[!sapply(all_indicators, is.null)]
multi_word <- all_indicators[grepl(" ", all_indicators)]
df$text_ngram <- df$text_clean
for (ng in multi_word) df$text_ngram <- str_replace_all(df$text_ngram, fixed(ng), gsub(" ", "X", ng))

embeddings <- list()
for (con in constructs) for (pol in c("PRO", "ANTI")) {
  ngrams <- unlist(indicators[[con]][[pol]])
  if (length(ngrams) == 0) { embeddings[[paste0(con, "_", pol)]] <- matrix(NA_real_, 0, 100); next }
  tokens <- ngram_to_token(ngrams)
  in_vocab <- tokens %in% vocab
  tokens <- tokens[in_vocab]; ngrams <- ngrams[in_vocab]
  if (length(tokens) == 0) { embeddings[[paste0(con, "_", pol)]] <- matrix(NA_real_, 0, 100); next }
  emb <- predict(w2v, tokens, type = "embedding")
  valid <- !is.na(rowSums(emb)); rownames(emb) <- ngrams
  embeddings[[paste0(con, "_", pol)]] <- emb[valid, , drop = FALSE]
}

cosine_to_centroid <- function(doc_emb_mat, centroid) {
  c_c <- centroid - mean(centroid); norm_c <- sqrt(sum(c_c^2))
  if (norm_c == 0) return(rep(NA_real_, nrow(doc_emb_mat)))
  doc_c <- t(apply(doc_emb_mat, 1, function(x) x - mean(x)))
  norms <- sqrt(rowSums(doc_c^2))
  sims <- as.numeric(doc_c %*% c_c) / (norms * norm_c)
  sims[!is.finite(sims)] <- NA_real_
  sims
}
compute_doc_embedding <- function(text_ngram, w2v) {
  words <- unlist(strsplit(text_ngram, "\\s+")); words <- words[nchar(words) > 1]
  if (length(words) == 0) return(rep(NA_real_, 100))
  emb <- predict(w2v, words, type = "embedding")
  emb <- emb[!is.na(rowSums(emb)), , drop = FALSE]
  if (nrow(emb) == 0) return(rep(NA_real_, 100))
  colMeans(emb)
}

message("[2/3] Building A2 (M1/M2/M3) document scores on the long corpus...")

doc_emb_mat <- t(sapply(df$text_ngram, compute_doc_embedding, w2v = w2v))
rownames(doc_emb_mat) <- NULL
for (con in constructs) {
  pro_emb <- embeddings[[paste0(con, "_PRO")]]; anti_emb <- embeddings[[paste0(con, "_ANTI")]]
  if (nrow(pro_emb) == 0) { df[[paste0("a2a_", con)]] <- NA_real_; df[[paste0("a2b_", con)]] <- NA_real_; next }
  pro_centroid <- colMeans(pro_emb)
  cos_pro <- cosine_to_centroid(doc_emb_mat, pro_centroid)
  df[[paste0("a2b_", con)]] <- cos_pro
  if (nrow(anti_emb) > 0) {
    cos_anti <- cosine_to_centroid(doc_emb_mat, colMeans(anti_emb))
    df[[paste0("a2a_", con)]] <- cos_pro - cos_anti
  } else df[[paste0("a2a_", con)]] <- cos_pro
}
all_inds <- all_indicators
uni <- all_inds[!grepl(" ", all_inds)]
bi  <- all_inds[lengths(strsplit(all_inds, " ")) == 2]
tri <- all_inds[lengths(strsplit(all_inds, " ")) == 3]
presence <- bind_rows(
  if (length(uni)) df %>% select(doc_id, text_clean) %>% unnest_tokens(ngram, text_clean, token = "ngrams", n = 1) %>% filter(ngram %in% uni) %>% distinct(doc_id, ngram) else tibble(),
  if (length(bi))  df %>% select(doc_id, text_clean) %>% unnest_tokens(ngram, text_clean, token = "ngrams", n = 2) %>% filter(ngram %in% bi)  %>% distinct(doc_id, ngram) else tibble(),
  if (length(tri)) df %>% select(doc_id, text_clean) %>% unnest_tokens(ngram, text_clean, token = "ngrams", n = 3) %>% filter(ngram %in% tri) %>% distinct(doc_id, ngram) else tibble()
)
prop_in_doc <- function(target_ngrams) {
  if (length(target_ngrams) == 0) return(rep(0, nrow(df)))
  cnt <- presence %>% filter(ngram %in% target_ngrams) %>% distinct(doc_id, ngram) %>% count(doc_id)
  res <- rep(0, nrow(df)); res[cnt$doc_id] <- cnt$n / length(target_ngrams)
  res
}
for (con in constructs) {
  prop_pro  <- prop_in_doc(unlist(indicators[[con]]$PRO))
  prop_anti <- prop_in_doc(unlist(indicators[[con]]$ANTI))
  df[[paste0("a2c_", con)]] <- prop_pro - prop_anti
}

fit_path_ci <- function(data, tv, pe, am, label) {
  d <- data %>% select(all_of(c(tv, pe, am))) %>% drop_na()
  for (v in c(tv, pe, am)) d[[v]] <- as.numeric(scale(d[[v]]))
  fit <- tryCatch(sem(sprintf("%s ~ %s + %s\n %s ~~ %s", tv, pe, am, pe, am), data = d, estimator = "ML"),
                   error = function(e) NULL)
  if (is.null(fit)) return(NULL)
  ss <- standardizedSolution(fit, ci = TRUE, level = 0.95)
  b1 <- ss[ss$lhs == tv & ss$rhs == pe & ss$op == "~", ]
  b2 <- ss[ss$lhs == tv & ss$rhs == am & ss$op == "~", ]
  r2 <- unname(lavInspect(fit, "rsquare")[tv])
  list(label = label, beta_pe = b1$est.std, se_pe = b1$se, ci_pe = c(b1$ci.lower, b1$ci.upper), p_pe = b1$pvalue,
       beta_am = b2$est.std, se_am = b2$se, ci_am = c(b2$ci.lower, b2$ci.upper), p_am = b2$pvalue,
       R2 = r2, n_obs = nrow(d))
}

results <- list()
results[["M3_a2a_long"]] <- fit_path_ci(df, "a2a_trust_vaccines", "a2a_pro_env", "a2a_accept_mig", "M3: embedding centroid, stance contrast (long)")
results[["M2_a2b_long"]] <- fit_path_ci(df, "a2b_trust_vaccines", "a2b_pro_env", "a2b_accept_mig", "M2: embedding centroid, pro-only (long)")
results[["M1_a2c_long"]] <- fit_path_ci(df, "a2c_trust_vaccines", "a2c_pro_env", "a2c_accept_mig", "M1: dictionary stance count (long)")

message("[3/3] Fitting M4/M5 LLM-annotation path models (Polish) with CIs...")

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
sc_dir <- dirname(PATH_SCORES_EX2)
results[["M4_local"]]    <- fit_llm_path_ci(file.path(sc_dir, "scores_example2.csv"), "M4: LLM annotation, local")
results[["M5_frontier"]] <- fit_llm_path_ci(file.path(sc_dir, "scores_example2_opus.csv"), "M5: LLM annotation, frontier")

for (nm in names(results)) {
  r <- results[[nm]]
  cat(sprintf("  %-16s beta_pe=%+.3f [%.3f, %.3f]  beta_am=%+.3f [%.3f, %.3f]\n",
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
