# Paper guide: Studies 3 and 4; Appendix B
# Purpose: Apply the Polish candidate pools and text cleaning to survey or X input.
# Inputs / outputs: Arguments: input semicolon CSV, output directory. Restricted text required.

# =============================================================================
# 01_indicator_selection_polish.R
#
# Polish-language version of indicator selection for Example 2 (Survey2).
# Same algorithm as English version — only language-specific changes:
#   - Polish keyword pools (translated from literature reviews)
#   - Polish stopwords (quanteda/snowballC pl)
#   - All else identical
#
# Usage: Rscript 01_indicator_selection_polish.R [DATA_PATH] [OUT_DIR]
# =============================================================================

suppressPackageStartupMessages({
  library(tidyverse)
  library(tidytext)
  library(word2vec)
  library(lavaan)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
DATA_PATH <- if (length(args) >= 1) args[1] else "survey2_grupa1_long.csv"
OUT       <- if (length(args) >= 2) args[2] else
              paste0("results_selection_", tools::file_path_sans_ext(basename(DATA_PATH)))
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)

MIN_DOCS          <- 10
W2V_DIM           <- 100
W2V_WIN           <- 5
W2V_MIN           <- 1
W2V_ITER          <- 20
W2V_SEED          <- 42
JOINER            <- "X"
MAX_RES_CORS      <- 2
SEM_COS_THRESHOLD <- 0.30

THRESHOLDS <- list(
  satisfactory = list(cfi = 0.90, rmsea = 0.18, srmr = 0.08),
  very_good    = list(cfi = 0.95, rmsea = 0.16, srmr = 0.06)
)


# =============================================================================
# 1. LOAD AND PREPROCESS (Polish)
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
      str_replace_all("[^\\p{L} ]", " ") %>%
      str_squish()
  ) %>%
  filter(!is.na(tweet), nchar(tweet) > 0)

# Polish stopwords — embedded snowball list + common informal additions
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

df <- df %>%
  mutate(text_clean = sapply(text_clean, function(txt) {
    words <- unlist(strsplit(txt, " "))
    paste(words[!words %in% sw_pl & nchar(words) > 1], collapse = " ")
  }))

message("  Texts: ", nrow(df), " | Persons: ", n_distinct(df$person_id))


# =============================================================================
# 2. POLISH KEYWORD POOLS (translated from literature reviews)
# =============================================================================

pools <- list(
  trust_vaccines = list(
    PRO = c(
      "szczepionka", "szczepionki", "szczepienia", "szczepiony", "zaszczepiony",
      "zaszczepieni", "zaszczepić", "się zaszczepić", "się szczepić",
      "covid", "kowid", "grypa", "ospa",
      "lekarz", "lekarze", "pediatra",
      "nauka", "naukowcy", "ufam nauce",
      "ratuje życie", "ratują życie", "skuteczne", "skuteczność",
      "bezpieczne", "ochrona zdrowia", "zdrowie publiczne",
      "odporność stadna", "obowiązkowe",
      "dawka", "przypominająca", "mrna",
      "badania", "dowody"
    ),
    ANTI = c(
      "skutki uboczne", "powikłania",
      "wielkie firmy farmaceutyczne", "big pharma", "korporacje",
      "naturalna odporność",
      "eksperymentalna", "nieprzetestowane", "niesprawdzone",
      "przymus", "przymusowe", "przymusowe szczepienia",
      "obowiązek szczepień", "obowiązkowe szczepienia",
      "świadoma zgoda", "wolny wybór", "wolność medyczna",
      "moje ciało", "moja decyzja",
      "agenda", "spisek", "depopulacja",
      "bill gates", "kontrola",
      "autyzm", "wakefield",
      "trujące", "chemia", "rtęć"
    )
  ),
  pro_env = list(
    PRO = c(
      "zmiany klimatyczne", "zmiany klimatu", "ocieplenie", "globalne ocieplenie",
      "klimat",
      "energia odnawialna", "energia słoneczna", "panele słoneczne",
      "fotowoltaika", "wiatraki", "energia wiatrowa", "atom", "atomowa",
      "ślad węglowy", "emisje", "co2", "neutralność klimatyczna",
      "ekologia", "ekologiczny", "zrównoważony", "zrównoważony rozwój",
      "natura", "przyroda", "planeta", "ziemia",
      "ekosystem", "bioróżnorodność", "różnorodność biologiczna",
      "recykling", "segregacja", "elektromobilność",
      "ochrona środowiska", "klimatyczny",
      "transformacja energetyczna"
    ),
    ANTI = c(
      "klimatyczna histeria", "histeria klimatyczna", "alarmizm", "alarmista",
      "ekoterroryzm", "klimatyzm",
      "klimatyczny scam", "klimatyczny przekręt",
      "podatek węglowy", "zielony ład", "fit for 55",
      "agenda klimatyczna", "naturalny cykl",
      "paliwa kopalne", "węgiel", "ropa", "gaz",
      "regulacje", "drogie", "drogo",
      "przesadzone", "wymysł", "globaliści", "elity",
      "propaganda", "kłamstwo", "panika",
      "ekofanatyzm", "ekofanatyk"
    )
  ),
  accept_mig = list(
    PRO = c(
      "imigrant", "imigranci", "imigracja",
      "uchodźca", "uchodźcy", "azyl",
      "cudzoziemiec", "cudzoziemcy",
      "różnorodność", "wielokulturowość", "wielokulturowy",
      "integracja", "godność",
      "talent", "wykwalifikowany", "wykwalifikowani",
      "praca", "pracownicy", "wkład",
      "pomoc", "pomagać", "akceptacja", "tolerancja",
      "otwartość", "otwartość granic",
      "kultura", "wzbogacenie",
      "solidarność", "humanitarny",
      "ludzkość", "godność człowieka"
    ),
    ANTI = c(
      "nielegalni imigranci", "nielegalna imigracja", "nielegalni",
      "granica", "ochrona granicy", "ochrona granic", "kontrola granic",
      "kryzys migracyjny", "fala migracji",
      "masowa migracja", "masowa imigracja",
      "deportacja", "deportować",
      "przestępstwa", "przestępczość", "przestępcy",
      "obcy", "obcokrajowcy",
      "tożsamość narodowa", "suwerenność",
      "muzułmanie", "islam",
      "terroryzm", "terror",
      "obciążenie", "zasiłki", "zapomogi",
      "kłopot", "problem"
    )
  )
)

n_per_pool <- sapply(pools, function(p) c(PRO = length(p$PRO), ANTI = length(p$ANTI)))
cat("Pool sizes:\n")
print(n_per_pool)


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
# 4. CORPUS PRESENCE FILTER
# =============================================================================

message("\n[3/5] Corpus presence filter (n_docs >= ", MIN_DOCS, ")...")

count_doc_freq <- function(phrases, df) {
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

    tokens <- ngram_to_token(survivors)
    in_vocab <- tokens %in% vocab
    survivors <- survivors[in_vocab]

    filtered_pools[[con]][[pol]] <- survivors
    freq_table[[paste0(con, "_", pol)]] <- tibble(
      construct = con, polarity = pol,
      phrase = cands, n_docs = unname(n_docs),
      kept = cands %in% survivors
    )

    cat(sprintf("  %-15s %-4s : %d/%d pass\n",
                con, pol, length(survivors), length(cands)))
  }
}

write_csv(bind_rows(freq_table), file.path(OUT, "corpus_frequency.csv"))


# =============================================================================
# 5. ITERATIVE CFA (same algorithm as English version)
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
  full_model <- if (!is.null(extra_corrs) && length(extra_corrs) > 0) {
    cor_specs <- paste(sapply(extra_corrs, function(p)
      sprintf("%s ~~ %s", v[p[1]], v[p[2]])), collapse = "\n")
    paste(meas, cor_specs, sep = "\n")
  } else meas

  fit <- tryCatch(
    cfa(full_model, sample.cov = sim, sample.nobs = n_obs,
        estimator = "ML", std.lv = TRUE),
    error = function(e) NULL)
  if (is.null(fit) || !lavInspect(fit, "converged")) return(NULL)
  fi <- fitMeasures(fit, c("chisq","df","pvalue","cfi","tli","rmsea","srmr"))
  ld <- standardizedSolution(fit) %>% filter(op == "=~")

  list(cfi = unname(fi["cfi"]), tli = unname(fi["tli"]),
       rmsea = unname(fi["rmsea"]), srmr = unname(fi["srmr"]),
       loadings = ld$est.std, phrases = phrases, fit = fit, sim = sim)
}

meets_threshold <- function(res, thr) {
  if (is.null(res)) return(FALSE)
  res$cfi >= thr$cfi && res$rmsea <= thr$rmsea && res$srmr <= thr$srmr
}

detect_morph_pairs <- function(tokens, model) {
  raw <- tolower(gsub(JOINER, " ", tokens))
  word_lists <- lapply(raw, function(s) strsplit(s, " ")[[1]])
  morph_pairs <- list(); sem_candidates <- list()
  if (length(tokens) < 2) return(list())
  cos_mat <- NULL
  emb <- predict(model, tokens, type = "embedding")
  if (!any(is.na(rowSums(emb)))) {
    norms <- sqrt(rowSums(emb^2)); norms[norms == 0] <- 1
    emb_n <- emb / norms; cos_mat <- emb_n %*% t(emb_n)
  }
  for (i in 1:(length(tokens) - 1)) {
    for (j in (i + 1):length(tokens)) {
      morph <- FALSE
      for (wa in word_lists[[i]]) for (wb in word_lists[[j]]) {
        ml <- min(nchar(wa), nchar(wb)); if (ml < 6) next
        k <- 0
        while (k < ml && substr(wa,k+1,k+1) == substr(wb,k+1,k+1)) k <- k+1
        if (k >= 6) { morph <- TRUE; break }
      }
      if (morph) morph_pairs[[length(morph_pairs)+1]] <- c(i, j)
      else if (!is.null(cos_mat) && !is.na(cos_mat[i,j]) &&
               cos_mat[i,j] > SEM_COS_THRESHOLD) {
        sem_candidates[[length(sem_candidates)+1]] <-
          list(pair = c(i,j), cos = cos_mat[i,j])
      }
    }
  }
  if (length(morph_pairs) > MAX_RES_CORS) {
    if (!is.null(cos_mat)) {
      mc <- sapply(morph_pairs, function(p) cos_mat[p[1],p[2]])
      morph_pairs <- morph_pairs[order(-mc)][1:MAX_RES_CORS]
    } else morph_pairs <- morph_pairs[1:MAX_RES_CORS]
  }
  rem <- MAX_RES_CORS - length(morph_pairs); sem_pairs <- list()
  if (rem > 0 && length(sem_candidates) > 0) {
    s <- sem_candidates[order(sapply(sem_candidates, function(x) -x$cos))]
    sem_pairs <- lapply(s[1:min(rem,length(s))], function(x) x$pair)
  }
  c(morph_pairs, sem_pairs)
}

results_satisfactory <- list()
results_very_good    <- list()
all_history          <- list()

for (con in names(pools)) {
  results_satisfactory[[con]] <- list()
  results_very_good[[con]]    <- list()
  for (pol in c("PRO","ANTI")) {
    cat(sprintf("\n  --- %s %s ---\n", con, pol))
    current <- filtered_pools[[con]][[pol]]
    if (length(current) < 3) { cat("    too few candidates\n"); next }
    cat(sprintf("    starting with %d candidates\n", length(current)))

    history_rows <- list()
    sat_set <- NULL; sat_fit <- NULL
    vg_set <- NULL; vg_fit <- NULL

    while (length(current) >= 3) {
      res <- fit_unidim_cfa(current, w2v, nrow(df))
      if (is.null(res)) { cat("    CFA failed\n"); break }
      history_rows[[length(history_rows)+1]] <- tibble(
        construct = con, polarity = pol, n = length(current),
        cfi = res$cfi, tli = res$tli, rmsea = res$rmsea, srmr = res$srmr,
        min_loading = min(res$loadings),
        indicators = paste(current, collapse = " | ")
      )
      cat(sprintf("    n=%2d  CFI=%.3f  RMSEA=%.3f  SRMR=%.3f  min_l=%.3f\n",
                  length(current), res$cfi, res$rmsea, res$srmr,
                  min(res$loadings)))
      if (is.null(sat_set) && meets_threshold(res, THRESHOLDS$satisfactory)) {
        sat_set <- current; sat_fit <- res
        cat("    -> SATISFACTORY\n")
      }
      if (meets_threshold(res, THRESHOLDS$very_good)) {
        vg_set <- current; vg_fit <- res
        cat("    -> VERY GOOD, stopping\n"); break
      }
      worst <- which.min(res$loadings)
      cat(sprintf("    drop: %s\n", current[worst]))
      current <- current[-worst]
    }
    all_history[[paste0(con,"_",pol)]] <- bind_rows(history_rows)
    results_satisfactory[[con]][[pol]] <- list(set=sat_set, fit=sat_fit)
    results_very_good[[con]][[pol]]    <- list(set=vg_set,  fit=vg_fit)
  }
}

write_csv(bind_rows(all_history), file.path(OUT, "cfa_history.csv"))


# =============================================================================
# 6. FINAL FIT WITH MORPH PAIRS + SAVE
# =============================================================================

message("\n[5/5] Final re-fit + save...")

build_validation_table <- function(results) {
  rows <- list()
  for (con in names(results)) for (pol in c("PRO","ANTI")) {
    r <- results[[con]][[pol]]
    if (is.null(r$set)) {
      rows[[length(rows)+1]] <- tibble(
        construct=con, polarity=pol, n_indicators=NA_integer_, indicators=NA,
        cfi_base=NA, rmsea_base=NA, srmr_base=NA,
        cfi_full=NA, rmsea_full=NA, srmr_full=NA,
        min_loading=NA, mean_loading=NA, n_corr_pairs=NA)
      next
    }
    tokens <- ngram_to_token(r$set)
    pairs <- detect_morph_pairs(tokens, w2v)
    base <- r$fit
    full <- if (length(pairs) > 0)
      fit_unidim_cfa(r$set, w2v, nrow(df), extra_corrs=pairs) else base
    rows[[length(rows)+1]] <- tibble(
      construct=con, polarity=pol,
      n_indicators=length(r$set),
      indicators=paste(r$set, collapse=" | "),
      cfi_base=base$cfi, rmsea_base=base$rmsea, srmr_base=base$srmr,
      cfi_full=full$cfi, rmsea_full=full$rmsea, srmr_full=full$srmr,
      min_loading=min(full$loadings), mean_loading=mean(full$loadings),
      n_corr_pairs=length(pairs))
  }
  bind_rows(rows)
}

sat_table <- build_validation_table(results_satisfactory)
vg_table  <- build_validation_table(results_very_good)
write_csv(sat_table, file.path(OUT, "cfa_validation_satisfactory.csv"))
write_csv(vg_table,  file.path(OUT, "cfa_validation_very_good.csv"))

extract_set <- function(results) {
  out <- list()
  for (con in names(results)) {
    out[[con]] <- list(PRO=results[[con]][["PRO"]]$set,
                       ANTI=results[[con]][["ANTI"]]$set)
  }
  out
}

write_json(extract_set(results_satisfactory),
           file.path(OUT, "indicators_satisfactory.json"),
           pretty=TRUE, auto_unbox=TRUE)
write_json(extract_set(results_very_good),
           file.path(OUT, "indicators_very_good.json"),
           pretty=TRUE, auto_unbox=TRUE)

cat("\n", strrep("=", 78), "\n", sep="")
cat("FINAL INDICATOR SETS (Polish, ", nrow(df), " documents)\n")
cat(strrep("=", 78), "\n", sep="")
cat("\n## SATISFACTORY\n\n")
print(sat_table %>% select(construct, polarity, n_indicators,
                           cfi_base, rmsea_base, srmr_base,
                           cfi_full, n_corr_pairs), n=Inf)
cat("\n## VERY GOOD\n\n")
print(vg_table %>% select(construct, polarity, n_indicators,
                          cfi_base, rmsea_base, srmr_base,
                          cfi_full, n_corr_pairs), n=Inf)

message("\nOutputs in: ", OUT)
