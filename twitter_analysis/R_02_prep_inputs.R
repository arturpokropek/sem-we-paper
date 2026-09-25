#!/usr/bin/env Rscript
# Paper guide: Study 4; Appendix G.4-G.6
# Purpose: Prepare full-corpus selection input and concatenate each benchmark author's tweets.
# Inputs / outputs: Restricted corpus_cache.csv and gold_stance_long.csv -> corpus_all.csv and twitter_concat.csv.

# =============================================================================
# R_02_prep_inputs.R  —  build inputs for the package SEM scripts (R only)
# Prepare analysis inputs from corpus_cache.csv and gold_stance_long.csv.
#   corpus_all.csv      person_id;tweet  (all unique tweets, for 01 selection + w2v)
#   twitter_concat.csv  person_id;tweet;trust_vaccines;pro_env;accept_mig
#                       one row per benchmark author (>=2 gold constructs):
#                       concatenated tweets + human net-stance (survey-rating role in 02).
# =============================================================================
suppressPackageStartupMessages({library(tidyverse)})
## NOTE: needs corpus_cache.csv (~76MB), NOT bundled in this package (see README).
ROOT <- Sys.getenv("SEMWE_ROOT", unset = getwd())
HERE <- file.path(ROOT, "twitter_analysis")

flat <- function(s) str_squish(str_replace_all(s, "[\r\n]", " "))

cache <- read_csv(file.path(HERE, "corpus_cache.csv"), show_col_types = FALSE) %>%
  mutate(text = flat(text), author_id = as.character(author_id))
gold  <- read_csv(file.path(HERE, "gold_stance_long.csv"), show_col_types = FALSE) %>%
  mutate(user_id = as.character(user_id))

# net-stance per author x construct + benchmark authors (>=2 constructs)
net <- gold %>% group_by(user_id, con) %>% summarise(s = mean(stance), .groups = "drop") %>%
  pivot_wider(names_from = con, values_from = s)
net$ncon <- rowSums(!is.na(net[, intersect(c("PE","AM","TV"), names(net))]))
targets  <- net %>% filter(ncon >= 2) %>% pull(user_id)
message(sprintf("benchmark authors (>=2 constructs): %d", length(targets)))

# corpus_all.csv — all unique tweets
cache %>% transmute(person_id = author_id, tweet = text) %>%
  write_csv2(file.path(HERE, "corpus_all.csv"))
message(sprintf("corpus_all.csv: %d unique tweets", nrow(cache)))

# twitter_concat.csv — per benchmark author
concat <- cache %>% filter(author_id %in% targets) %>%
  group_by(author_id) %>% summarise(tweet = flat(paste(text, collapse = " ")), .groups = "drop") %>%
  left_join(net, by = c("author_id" = "user_id")) %>%
  transmute(person_id = author_id, tweet,
            trust_vaccines = TV, pro_env = PE, accept_mig = AM)
write_csv2(concat, file.path(HERE, "twitter_concat.csv"))
message(sprintf("twitter_concat.csv: %d authors; complete-3 = %d",
                nrow(concat),
                sum(rowSums(!is.na(concat[, c("trust_vaccines","pro_env","accept_mig")])) == 3)))
