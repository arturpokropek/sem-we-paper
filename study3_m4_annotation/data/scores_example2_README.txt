scores_example2.csv
===================

What this is
------------
Same as scores_example1.csv, but for the Polish Study 3 (Survey2, GRUPA 1).
Attitude scores of 1-5 assigned by a local LLM to each open-ended response,
compared with the respondent's reference Likert item.

Format
------
- Separator: comma ( , )  -> in R read with read_csv()
- Encoding: UTF-8; one row = person x construct

Columns
-------
person_id   respondent identifier (matches survey2_grupa1_*.csv)
topic       topic: pe | am | tv
construct   construct: PE | AM | TV
lang        document language (pl)
score       LLM rating (1-5); empty/NA = absent, uncertain or an unparsed response
truth       reference attitude level (Likert item from the panel, 1-5)
raw         raw model response (JSON), for audit

How it was made
---------------
Script annotation/annotate_llm.py (local model, temperature 0).
