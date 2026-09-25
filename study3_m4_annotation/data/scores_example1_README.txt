scores_example1.csv
===================

What this is
------------
Attitude codings produced by a local LLM (model M4 / annotation baseline)
for Study 1 (synthetic corpus, EN). The LLM reads each document and assigns
an attitude score of 1-5 for the given construct; this is compared with the
persona's "ground truth".

Format
------
- Separator: comma ( , )  -> in R read with read_csv()
- Encoding: UTF-8; one row = person x construct

Columns
-------
person_id   person identifier (matches tweets_v11.csv)
topic       topic: env | mig | vax
construct   construct: PE | AM | TV
lang        document language (en)
score       LLM rating (1-5); empty/NA = absent, uncertain or an unparsed response
truth       true attitude level (persona ground truth, 1-5)
raw         raw model response (JSON), for audit

How it was made
---------------
Script annotation/annotate_llm.py (local model, temperature 0). Validation
(r, weighted kappa, accuracy) and the path model on these ratings are
computed by R/m4_pathmodel.R.
