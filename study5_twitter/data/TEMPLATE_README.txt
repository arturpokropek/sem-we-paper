Study 4: supplied X/Twitter stance labels
========================================
Despite this README's filename, the CSVs contain data, not empty templates.

Included files (comma-separated, UTF-8):
  twitter_human.csv  16,432 rows; user_id, construct, stance
  twitter_llm.csv    15,784 rows; user_id, construct, stance, source
  twitter_bert.csv   35,365 rows; user_id, construct, stance, source

Each row is a retained tweet-construct label. Tweet text and tweet identifiers
are not included in these files. user_id links labels belonging to an author;
construct is PE (climate), AM (immigration) or TV (vaccines).
Human and BERT stance values are -1 or +1. LLM values are -1, 0 or +1.
The source column is local for LLM and bert for BERT.

Run Rscript R/example3_twitter_sem.R from the repository root. It aggregates
labels by author and fits TV ~ PE + AM using polychoric/WLSMV and continuous
net-stance/FIML approaches for each source. Results go to
output/example3_results.csv, or the SEMWE_OUTPUT directory when set.
These author-linked files do not support matching individual tweets between
sources; tweet-level agreement requires restricted inputs.

Raw text and annotation inputs are not redistributed because of anonymization
concerns and Twitter policy. See ../README.md for the Study 4 workflow.
