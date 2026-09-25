#!/usr/bin/env bash
# Paper Study 4: restricted-data reconstruction, Appendices F-G.
# Reads raw annotations and corpus JSON; can run expensive multilevel models.
# This runner does not regenerate M4/BERT predictions or assemble the final ladder.
set -euo pipefail
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SEMWE_ROOT="$PKG"
cd "$PKG/twitter_analysis"
: "${SEMWE_ANNOTATED_DIR:?Set the restricted annotator CSV directory}"
: "${SEMWE_TWITTER_CORPUS:?Set the restricted corpus JSON directory}"
command -v Rscript >/dev/null
Rscript R_01_gold_standard.R
Rscript R_02_prep_inputs.R
Rscript R_02c_doc_populations.R
mkdir -p r_out/selection r_out/sem_full r_out/sem_annot r_out/sem
Rscript "$PKG/R/pipeline/01_indicator_selection_polish.R" corpus_all.csv r_out/selection
IND=r_out/selection/indicators_satisfactory.json
# All three populations reuse the full-corpus embedding beside IND.
# pipefail keeps an R failure visible even when tee succeeds.
Rscript "$PKG/R/pipeline/02_sem_analysis_polish.R" twitter_docs_full.csv "$IND" r_out/sem_full 2>&1 | tee r_out/sem_full/sem_log.txt
Rscript "$PKG/R/pipeline/02_sem_analysis_polish.R" twitter_docs_annot.csv "$IND" r_out/sem_annot 2>&1 | tee r_out/sem_annot/sem_log.txt
Rscript "$PKG/R/pipeline/02_sem_analysis_polish.R" twitter_concat.csv "$IND" r_out/sem 2>&1 | tee r_out/sem/sem_log.txt
# This final step reads the bundled study5_twitter/data labels. 
Rscript "$PKG/R/example3_twitter_sem.R"
echo 'Completed. Inspect r_out/sem*/model_comparison.csv; assemble the ladder explicitly.'
