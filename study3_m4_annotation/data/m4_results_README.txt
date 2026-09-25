m4_results.csv
==============

What this is
------------
Precomputed result of the path model TV ~ PE + AM estimated on the LLM
ratings (M4) for both examples, plus empty placeholder rows for M5.

The real M5 (frontier, claude-opus-4-8) rows are in m5_results.csv in this
directory; replicate_main.R substitutes them for the placeholders when that
file is present. M5 is computed by R/m5_opus_pathmodel.R from the bundled
raw scores (scores_example1_opus.csv / scores_example2_opus.csv); no API
call is needed.

R/replicate_main.R combines these files for the M4/M5 rows of the comparison table. R/m4_pathmodel.R recomputes the M4 rows from scores_example1.csv and
scores_example2.csv and writes m4_results.csv under SEMWE_OUTPUT (output/
by default). It does not generate the empty M5 placeholder rows.

Format
------
- Separator: comma ( , )  -> read_csv()
- Columns: model, beta_pe, p_pe, beta_am, p_am, R2, n_obs

Note: codebook.md (in this directory) describes the attitude-coding scheme
used by the LLM.
