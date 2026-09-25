study1_synthetic/cache/  — precomputed outputs of the indicator-selection step
==============================================================================

Why a cache
-----------
Retraining word2vec can change the embeddings and resulting coefficients.
Reusing the supplied model and indicators fixes the input geometry for
replication of the SEM-WE estimates.

Files
-----
word2vec_model.bin
    Trained word2vec model (skip-gram, dim=100, window=5, min_count=1,
    iter=20). Loaded with read.word2vec(). Source of embeddings for M6/SEM-WE.

corpus_ngram.txt
    Corpus after tokenization and joining of multi-word phrases (joiner = "X",
    because word2vec splits on "_"). One document per line. Input for
    (re)training word2vec in the Study 2a simulation (sim_extended.R).

indicators_satisfactory.json / indicators_very_good.json
    Selected indicators (PRO/ANTI) for the 3 constructs, for two CFA
    thresholds: satisfactory (CFI>=0.90) and very good (CFI>=0.95). Used
    wherever the S matrix is built from embeddings.

sem_model_comparison.csv
    Precomputed SEM-WE and document-baseline comparisons for Study 1,
    satisfactory threshold. M4/M5 results are supplied separately under
    study3_m4_annotation/data/.
    Read by R/replicate_main.R.

cfa_validation_satisfactory.csv / cfa_validation_very_good.csv / cfa_history.csv
    Per-pool one-factor CFA fit of the selected indicator sets (CFI, RMSEA,
    SRMR, min/mean loadings) and the iteration history of the selection
    procedure. Basis of the indicator-pool table in the manuscript (Table 1).
    Regenerable with R/pipeline/01_indicator_selection.R, up to
    word2vec retraining noise.
