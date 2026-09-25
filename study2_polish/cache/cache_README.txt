study2_polish/cache/  — precomputed outputs for Study 3
============================================================================

Saved embeddings and indicators fix the input geometry; retraining can change
the estimates. Separate files support concat and long-response analyses.

Files
-----
word2vec_model.bin
    word2vec model trained on the 592 concatenated documents (concat).

indicators_satisfactory.json / indicators_very_good.json
    Selected PRO/ANTI indicators for the 3 constructs (threshold variants).

sem_concat_sat_model_comparison.csv
    Precomputed SEM-WE and document-baseline comparisons for concat mode,
    satisfactory threshold. M4/M5 results are supplied separately.
    Read by replicate_main.R.

sem_long_sat_model_comparison.csv
    Precomputed model ladder for the LONG mode (3 documents per respondent),
    satisfactory threshold. Source of the long-mode rows of the manuscript's
    Polish results table. The raw long-mode data (individual open-ended
    responses) are not redistributable, so the full document-baseline ladder cannot be recomputed from the package.
    The M6 geometry can be refitted using word2vec_model_long_sat.bin and
    indicators_satisfactory_long.json, which are both bundled.

cfa_validation_satisfactory.csv / cfa_validation_very_good.csv / cfa_history.csv
    Per-pool one-factor CFA fit of the selected Polish indicator sets (concat
    mode) and the selection iteration history.


word2vec_model_long_sat.bin
    word2vec model (skip-gram, 100 dimensions) for the LONG-mode analysis that
    produced the reported long-mode point estimates (0.098 / 0.375 / 0.179).
    Not needed for the bootstrap (every replicate trains its own model); useful
    for reproducing the point estimate. Retraining with
    R/pipeline/01_indicator_selection_polish.R can change the resulting vectors
    and coefficients.

indicators_satisfactory_long.json / indicators_very_good_long.json
    Indicator pools selected on the long-mode corpus (satisfactory / very good
    threshold). Read by R/bootstrap_semwe_long.R. The PE anti-pole pool is empty.
    The bootstrap results for the long mode are in
    output/bootstrap_semwe_long_satisfactory.csv.
