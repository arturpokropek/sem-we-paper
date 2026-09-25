#!/usr/bin/env Rscript
# Paper guide: Study 4; Appendix G.5-G.6
# Purpose: Build separate full-corpus and gold-only per-tweet baseline inputs.
# Inputs / outputs: Restricted corpus/gold files -> twitter_docs_full.csv and twitter_docs_annot.csv.

# =============================================================================
# R_02c_doc_populations.R  —  per-document inputs for the M1-M3 baselines.
# Study 4: document baselines use per-document (per-tweet) scores.
# Builds two document populations to report primary + robustness:
#   twitter_docs_full.csv   PRIMARY    — all 354k corpus tweets (same input SEM-WE sees)
#   twitter_docs_annot.csv  ROBUSTNESS — only the annotated/gold tweets (exact human-coded docs)
# Each row = one tweet; the author's human net-stance is broadcast onto its tweets
# (NA where unavailable) only so the package script's reference model doesn't crash.
# =============================================================================
suppressPackageStartupMessages({library(tidyverse)})
## NOTE: needs corpus_cache.csv (~76MB), NOT bundled in this package (see README).
ROOT <- Sys.getenv("SEMWE_ROOT", unset = getwd())
HERE <- file.path(ROOT, "twitter_analysis")
flat <- function(s) str_squish(str_replace_all(s, "[\r\n]", " "))

cache <- read_csv(file.path(HERE,"corpus_cache.csv"), show_col_types=FALSE) %>%
  mutate(text=flat(text), author_id=as.character(author_id))
gold  <- read_csv(file.path(HERE,"gold_stance_long.csv"), show_col_types=FALSE) %>%
  mutate(user_id=as.character(user_id), tw=flat(tw))

net <- gold %>% group_by(user_id,con) %>% summarise(s=mean(stance), .groups="drop") %>%
  pivot_wider(names_from=con, values_from=s)         # author net-stance per construct
addr <- function(df, idcol) df %>% left_join(net, by=setNames("user_id", idcol)) %>%
  transmute(person_id=.data[[idcol]], tweet, trust_vaccines=TV, pro_env=PE, accept_mig=AM)

# PRIMARY: full corpus
full <- cache %>% transmute(person_id=author_id, tweet=text) %>%
  left_join(net, by=c("person_id"="user_id")) %>%
  transmute(person_id, tweet, trust_vaccines=TV, pro_env=PE, accept_mig=AM)
write_csv2(full, file.path(HERE,"twitter_docs_full.csv"))
message(sprintf("twitter_docs_full.csv:  %d tweets (full corpus)", nrow(full)))

# ROBUSTNESS: annotated/gold tweets only (unique tweet x author)
annot <- gold %>% distinct(tw, user_id) %>% transmute(person_id=user_id, tweet=tw) %>%
  left_join(net, by=c("person_id"="user_id")) %>%
  transmute(person_id, tweet, trust_vaccines=TV, pro_env=PE, accept_mig=AM)
write_csv2(annot, file.path(HERE,"twitter_docs_annot.csv"))
message(sprintf("twitter_docs_annot.csv: %d tweets (annotated/gold only)", nrow(annot)))
