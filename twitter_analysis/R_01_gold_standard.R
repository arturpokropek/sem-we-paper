#!/usr/bin/env Rscript
# Paper guide: Study 4; Appendix F.1-F.5
# Purpose: Exclude coders 12/18, collapse own stance, merge overlaps and link exact text to authors.
# Inputs / outputs: Restricted annotator CSVs and corpus JSON -> text-bearing gold/corpus files, labels and reliability.md.

# =============================================================================
# R_01_gold_standard.R  —  Twitter Example: build human gold standard (R only)
# Build human annotation gold labels. Excludes annotators 12 & 18; collapses
# *_doprecyz. to signed own-stance (codebook s.4); merges overlap (agree->keep,
# disagree->drop); links to corpus author_id; computes inter-rater reliability.
# Outputs: corpus_cache.csv, gold_stance_long.csv, twitter_human.csv, reliability.md
# =============================================================================
suppressPackageStartupMessages({library(tidyverse); library(jsonlite)})

## ==== SET PATHS FOR YOUR MACHINE ====
## NOTE: this script needs two raw inputs NOT bundled in this package (see README):
##   ANN_DIR — the raw per-annotator CSVs (20 annotators, ~30MB)
##   CORPUS  — the raw Twitter JSON database
## Derived labels and reliability are bundled; text-bearing gold_stance_long.csv
## and corpus_cache.csv are excluded. Rebuilding requires restricted inputs.
ROOT <- Sys.getenv("SEMWE_ROOT", unset = getwd())
HERE <- file.path(ROOT, "twitter_analysis")
ANN_DIR <- Sys.getenv("SEMWE_ANNOTATED_DIR", unset = "")
CORPUS <- Sys.getenv("SEMWE_TWITTER_CORPUS", unset = "")
if (!dir.exists(ANN_DIR) || !dir.exists(CORPUS))
  stop("Set SEMWE_ANNOTATED_DIR and SEMWE_TWITTER_CORPUS to the restricted source directories.")
## =====================================
EXCL    <- c(12, 18)
CORE    <- c(KLIMAT = "PE", IMIGRACJA = "AM", SZCZEPIONKI = "TV")

# ---- stance collapse -------------------------------------------------------
seg_sign <- function(seg) {
  s <- tolower(seg)
  if (grepl("nie dotyczy", s) || grepl("trudno", s)) return(NA_real_)
  if (grepl("nie ma zaufania|neguje|przeciwny|nie ma możliwości|stan jest zły|nie ufa", s)) return(-1)
  if (grepl("popiera|uznaje|ma zaufanie|ma możliwość|stan jest dobry", s)) return(1)
  NA_real_
}
own_stance <- function(val) {
  if (is.na(val) || !nzchar(trimws(val))) return(NA_real_)
  segs <- trimws(strsplit(val, ";")[[1]])
  own  <- segs[!grepl("inni", tolower(segs))]
  if (length(own) == 0) return(NA_real_)
  signs <- unique(na.omit(vapply(own, seg_sign, numeric(1))))
  if (length(signs) == 1 && signs == 1)  return(1)
  if (length(signs) == 1 && signs == -1) return(-1)
  NA_real_
}

# ---- load annotations (exclude 12 & 18) -----------------------------------
dirs <- list.files(ANN_DIR, pattern = "^annotator_", full.names = TRUE)
G <- list(); PR <- list()
for (d in dirs) {
  ann <- as.integer(sub(".*annotator_", "", d))
  if (ann %in% EXCL) next
  for (fp in list.files(d, pattern = "\\.csv$", full.names = TRUE)) {
    df <- suppressMessages(read_csv(fp, show_col_types = FALSE))
    tw <- trimws(as.character(df$tweets))
    pr <- tibble(tw = tw, ann = ann)
    for (topic in names(CORE)) {
      flag <- as.integer(df[[topic]] %in% 1)
      st   <- vapply(df[[paste0(topic, "_doprecyz.")]], own_stance, numeric(1))
      pr[[topic]] <- flag; pr[[paste0(topic, "_st")]] <- st
      idx <- which(flag == 1)
      if (length(idx))
        G[[length(G)+1]] <- tibble(tw = tw[idx], con = CORE[[topic]],
                                   ann = ann, stance = st[idx])
    }
    PR[[length(PR)+1]] <- pr
  }
}
G  <- bind_rows(G); PR <- bind_rows(PR)
message(sprintf("topic-positive annotations (18 annotators): %d", nrow(G)))

# ---- merge overlap: agree -> keep, disagree -> drop -----------------------
merged <- G %>% group_by(tw, con) %>%
  summarise(k = n(), s1 = first(stance), s2 = ifelse(n() >= 2, nth(stance, 2), NA_real_),
            .groups = "drop") %>%
  mutate(agree = (!is.na(s1) & !is.na(s2) & s1 == s2) | (is.na(s1) & is.na(s2)),
         keep  = if_else(k == 1 | agree, s1, NA_real_),
         dropped = k >= 2 & !agree)
n_drop <- sum(merged$dropped)
gold <- merged %>% filter(!dropped, !is.na(keep), keep %in% c(-1, 1)) %>%
  transmute(tw, con, stance = keep)
message(sprintf("cells: %d | dropped disagreements: %d | directional gold: %d",
                nrow(merged), n_drop, nrow(gold)))

# ---- corpus cache (read JSON once) + author linking -----------------------
files <- list.files(CORPUS, pattern = "\\.json$", recursive = TRUE, full.names = TRUE)
cache <- map_dfr(files, function(f) {
  d <- tryCatch(fromJSON(f), error = function(e) NULL)
  if (is.null(d) || !is.data.frame(d) || !all(c("text","author_id") %in% names(d)))
    return(tibble())
  tibble(text = trimws(as.character(d$text)), author_id = as.character(d$author_id))
})
cache <- cache %>% distinct(text, .keep_all = TRUE)
write_csv(cache, file.path(HERE, "corpus_cache.csv"))
message(sprintf("corpus cache: %d unique tweets", nrow(cache)))

gold <- gold %>% left_join(cache, by = c("tw" = "text")) %>%
  rename(user_id = author_id) %>% filter(!is.na(user_id))
write_csv(gold[, c("tw","user_id","con","stance")], file.path(HERE, "gold_stance_long.csv"))
write_csv(gold %>% transmute(user_id, construct = con, stance),
          file.path(HERE, "twitter_human.csv"))
message(sprintf("gold linked to author_id: %d", nrow(gold)))

# ---- reliability (clean overlap, final mapping) ---------------------------
ckappa <- function(a, b) {
  po <- mean(a == b); cats <- union(a, b)
  pe <- sum(vapply(cats, function(c) mean(a == c) * mean(b == c), numeric(1)))
  if (pe >= 1) 1 else (po - pe) / (1 - pe)
}
ov <- PR %>% group_by(tw) %>% filter(n() == 2) %>% arrange(ann, .by_group = TRUE)
lines <- c("# Reliability — post-exclusion (annotators 12 & 18 removed)\n",
           sprintf("Clean overlap tweets (2 retained annotators): **%d**\n",
                   n_distinct(ov$tw)),
           "| Construct | Presence Cohen's κ | Both-present n | Stance agreement | Stance κ |",
           "|---|---|---|---|---|")
for (topic in names(CORE)) {
  pair <- ov %>% summarise(x = first(.data[[topic]]), y = last(.data[[topic]]),
                           xs = first(.data[[paste0(topic,"_st")]]),
                           ys = last(.data[[paste0(topic,"_st")]]), .groups = "drop")
  k  <- ckappa(pair$x, pair$y)
  bp <- pair %>% filter(x == 1, y == 1, !is.na(xs), !is.na(ys))
  sa <- if (nrow(bp)) mean(bp$xs == bp$ys) else NA_real_
  sk <- if (nrow(bp) > 2) ckappa(bp$xs, bp$ys) else NA_real_
  lines <- c(lines, sprintf("| %s (%s) | %.3f | %d | %.3f | %.3f |",
                            CORE[[topic]], topic, k, nrow(bp), sa, sk))
}
writeLines(lines, file.path(HERE, "reliability.md"))
cat(paste(lines, collapse = "\n"), "\n")
message("Wrote corpus_cache.csv, gold_stance_long.csv, twitter_human.csv, reliability.md")
