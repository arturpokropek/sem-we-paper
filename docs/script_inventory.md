# Script guide

Scripts are grouped by their role in the studies and appendices. Directory and script names retain the original analysis numbering.

## [`config.R`](../config.R)

**Paper:** Methods; Appendix A.

Shared file locations, PE/AM/TV names, phrase joining and row-centered cosine.

Source from an analysis; SEMWE_ROOT defaults to the repository working directory. SEMWE_OUTPUT redirects generated results.

**Notes:** Center within each word vector, then normalize; do not center across words.

## [`R/replicate_main.R`](../R/replicate_main.R)

**Paper:** Studies 1 and 3; Tables 2 and 7.

Read precomputed M1-M6 results, then refit synthetic M6 from cached vectors.

Bundled caches -> printed comparison tables and live synthetic coefficients.

**Notes:** The Polish rows are read from tables, not refitted here. Cached-table agreement alone is not independent validation.

## [`R/replicate_supplement.R`](../R/replicate_supplement.R)

**Paper:** Tables 3, 4, 8 and 9.

Convenience wrapper for geometry, M4, M5 and X structural analyses.

Sources four scripts; slow simulations and bootstrap remain commented out.

**Notes:** Each analysis can also be run separately to inspect its output and warnings.

## [`R/mechanism_diagnostic.R`](../R/mechanism_diagnostic.R)

**Paper:** Study 1; Tables 3 and 4.

Compare within-pole and between-pole similarities, then document-score and latent correlations.

Synthetic corpus + cached vectors/indicators -> console diagnostics and mechanism_S_matrix.csv.

**Notes:** Diagonal self-similarities are excluded within a pole. This is descriptive evidence, not a test of immunity to topic confounding.

## [`R/m4_pathmodel.R`](../R/m4_pathmodel.R)

**Paper:** Studies 1 and 3; Tables 2, 7 and 8; Appendix G.3.

Validate local-model scores against ratings before fitting the person-level path model.

Bundled scores_example*.csv -> m4_results.csv and m4_validation.md.

**Notes:** Absent scores become missing; FIML retains partial records. This does not call an LLM.

## [`R/m5_opus_pathmodel.R`](../R/m5_opus_pathmodel.R)

**Paper:** Studies 1 and 3; Tables 2, 7 and 8; Appendix G.3.

Check score consistency and estimate paths using the supplied frontier-model scores.

Bundled scores_example*_opus.csv -> m5_results.csv and m5_validation.md.

**Notes:** The prompts are shared with M4; examine missingness and usable persons as well as coefficients.

## [`R/bootstrap_semwe.R`](../R/bootstrap_semwe.R)

**Paper:** Tables 2 and 7; Appendix C.1.

Resample documents with replacement, retrain vectors, rebuild S and refit fixed indicators.

120 retrains per available corpus -> bootstrap_semwe_results.csv; Polish tokenized text is restricted.

**Notes:** The output means are bootstrap means, not the cached point estimates. Polish long is not implemented; convergence checks do not fully screen inadmissibility.

## [`R/example3_twitter_sem.R`](../R/example3_twitter_sem.R)

**Paper:** Study 4; Table 9; Appendix F.6.

Aggregate signed tweet stances to authors and fit ordinal and continuous path models.

Bundled human/LLM/BERT label files -> example3_results.csv; no raw text or checkpoint needed.

**Notes:** Round the author mean for WLSMV; keep the mean for FIML. This script does not estimate the X M1-M3 or M6 rows.

## [`R/extract_survey2_grupa1.R`](../R/extract_survey2_grupa1.R)

**Paper:** Study 3; Appendix E.

Select GRUPA 1, map survey items, filter complete ratings and usable text, create long/concat inputs.

Restricted SPSS file -> two restricted CSV files under study2_polish/data/.

**Notes:** Check 592 respondents and 1776 long rows; the text filter is >10 characters, not a five-sentence check.

## [`R/pipeline/01_indicator_selection.R`](../R/pipeline/01_indicator_selection.R)

**Paper:** Study 1; Table 1; Appendix B.

Clean synthetic text, join candidate phrases, train vectors, screen frequency and prune each CFA pool.

Arguments: input semicolon CSV, output directory. Writes vectors, indicator JSON and pruning/fit CSVs.

**Notes:** Selection uses corpus presence and loadings, not ground-truth ratings. Read meets_threshold for the actual stopping rule.

## [`R/pipeline/01_indicator_selection_polish.R`](../R/pipeline/01_indicator_selection_polish.R)

**Paper:** Studies 3 and 4; Appendix B.

Apply the Polish candidate pools and text cleaning to survey or X input.

Arguments: input semicolon CSV, output directory. Restricted text required.

**Notes:** Inspect the empty PE ANTI pool in survey data; do not assume every construct has two usable poles.

## [`R/pipeline/02_sem_analysis.R`](../R/pipeline/02_sem_analysis.R)

**Paper:** Study 1; Table 2.

Compare word-level SEM with document counts, centroids and additional sensitivity models.

Arguments: input CSV, indicator JSON, output directory. Reuses word2vec beside indicator JSON if available.

**Notes:** A1=M6, A2c=M1, A2b=M2, A2a=M3. Other A2/A3 and multilevel rows are additional sensitivity analyses.

## [`R/pipeline/02_sem_analysis_polish.R`](../R/pipeline/02_sem_analysis_polish.R)

**Paper:** Studies 3 and 4; Tables 7, 9 and G1-G2.

Fit the same method ladder with Polish preprocessing and optional multilevel models.

Arguments: input CSV, indicator JSON, output directory. Uses the model beside indicator JSON.

**Notes:** For X populations, reuse one full-corpus embedding; retraining for each population changes the comparison.

## [`study4_simulations/table1_neff_full.R`](../study4_simulations/table1_neff_full.R)

**Paper:** Study 1; Table 1.

Refit each fixed pool with up to two residual covariances at N=2400 and N=8400.

Bundled synthetic embedding + indicator JSON -> console fit table.

**Notes:** Use this version for the Table 1 specification; the check variant below omits residual covariances.

## [`study4_simulations/table1_neff_check.R`](../study4_simulations/table1_neff_check.R)

**Paper:** Study 1; Table 1 sensitivity.

Compare sample-size effects in a simpler one-factor model without residual covariances.

Bundled synthetic caches -> console CFI, RMSEA and SRMR.

**Notes:** This is a sensitivity check, not an exact Table 1 reconstruction.

## [`study4_simulations/sim_extended.R`](../study4_simulations/sim_extended.R)

**Paper:** Study 2a; Table 5; Figure 4; Appendix C.2.

Retrain at seven corpus sizes, summarize stability and compare empirical/analytic intervals.

Synthetic tokenized corpus -> output/sim2a_extended_results.csv and sim2c_extended_results.csv.

**Notes:** Subsamples are WITHOUT replacement; at 8400 only training randomness varies. This agrees with Appendix C.2, not the main-text wording.

## [`study4_simulations/sim2b_extended.R`](../study4_simulations/sim2b_extended.R)

**Paper:** Study 2b; Table 6; Appendix C.3.

Retrain 40 times in each of 12 size/dimension cells and back-solve effective N.

Synthetic tokenized corpus -> output/sim2b_extended_results.csv.

**Notes:** N_eff=N_ref*(mean analytic SE / empirical SD)^2. This script does not produce Table 6 confidence limits.

## [`annotation/annotate_llm.py`](../annotation/annotate_llm.py)

**Paper:** Appendix G.1 and G.3; M4.

Build anchored prompts, call local Ollama, checkpoint scores and optionally score all three X constructs.

Synthetic/survey modes write to output/annotation/; X modes use twitter_analysis/ files.

**Notes:** Running this script performs model calls. R/m4_pathmodel.R estimates paths from the supplied scores without model inference.

## [`annotation/annotate_opus.py`](../annotation/annotate_opus.py)

**Paper:** Appendix G.3; M5.

Reuse M4 sampling and prompts for concurrent frontier-model calls with resumable output.

Requires ANTHROPIC_API_KEY and survey text; writes output/annotation/.

**Notes:** New runs incur API usage. The implementation parses returned text; it does not pass a strict JSON schema or temperature argument.

## [`figures/make_figures.py`](../figures/make_figures.py)

**Paper:** Figures 1-5 and Appendix C calibration graphic.

Render framework and coefficient/stability graphics using Matplotlib.

Writes five PNG/PDF pairs beside this script; dense grid is read from study4_simulations/.

**Notes:** Most panels use fixed values from the supplied result tables; the effective-N panel reads the dense simulation grid.

## [`twitter_analysis/R_01_gold_standard.R`](../twitter_analysis/R_01_gold_standard.R)

**Paper:** Study 4; Appendix F.1-F.5.

Exclude coders 12/18, collapse own stance, merge overlaps and link exact text to authors.

Restricted annotator CSVs and corpus JSON -> text-bearing gold/corpus files, labels and reliability.md.

**Notes:** The text-bearing gold_stance_long.csv is NOT bundled. The script preserves source author IDs; released labels use pseudonymous keys whose transformation is not supplied.

## [`twitter_analysis/R_02_prep_inputs.R`](../twitter_analysis/R_02_prep_inputs.R)

**Paper:** Study 4; Appendix G.4-G.6.

Prepare full-corpus selection input and concatenate each benchmark author's tweets.

Restricted corpus_cache.csv and gold_stance_long.csv -> corpus_all.csv and twitter_concat.csv.

**Notes:** Selection uses all corpus text; author concatenation changes the scoring unit, not the intended embedding reference.

## [`twitter_analysis/R_02c_doc_populations.R`](../twitter_analysis/R_02c_doc_populations.R)

**Paper:** Study 4; Appendix G.5-G.6.

Build separate full-corpus and gold-only per-tweet baseline inputs.

Restricted corpus/gold files -> twitter_docs_full.csv and twitter_docs_annot.csv.

**Notes:** Keep the embedding and indicator vocabulary fixed when comparing these two populations.

## [`twitter_analysis/agreement_table13.py`](../twitter_analysis/agreement_table13.py)

**Paper:** Study 4; Table 10 (script filename: agreement_table13.py).

Match model predictions to human topic flags and directional stances using tweet-text hashes.

--source bert or llm; restricted annotation pool/gold plus saved raw predictions -> agreement CSV.

**Notes:** Presence uses all matched tweets; stance uses the both-present directional subset. Author-level label files cannot reconstruct tweet matches.

## [`twitter_analysis/bert_score_twitter.py`](../twitter_analysis/bert_score_twitter.py)

**Paper:** Study 4; Table 9; Appendix H.5.

Exclude annotated training tweets, score eligible corpus tweets for benchmark authors, aggregate own stance.

Requires encoder, checkpoint, restricted annotations and corpus cache; writes raw and structural predictions.

**Notes:** Tweets outside the annotation pool are eligible even when their text hash falls in the nominal training range.

## [`twitter_analysis/RUN.sh`](../twitter_analysis/RUN.sh)

**Paper:** Study 4; Appendices F-G.

Chain restricted-data preparation, indicator selection and three document-baseline fits.

Uses Rscript on PATH; SEMWE_ROOT is derived from this script. Requires restricted inputs.

**Notes:** This can be very expensive, including multilevel fits. It does not assemble r_ladder_results.csv automatically.

## [`bert_training/scripts/prepare_dataset.py`](../bert_training/scripts/prepare_dataset.py)

**Paper:** Appendix H.1.

Exclude unreliable coders, aggregate topic/stance/intent labels and split by deterministic text hash.

Restricted bert_training/annotated/ (or SEMWE_ANNOTATED_DIR) -> data/for_training/{train,val,test}.csv.

**Notes:** Hash the same text representation at scoring time; no tweet may enter both training and held-out evaluation.

## [`bert_training/scripts/dataset.py`](../bert_training/scripts/dataset.py)

**Paper:** Appendix H.1-H.2.

Tokenize one tweet and package topic, stance and intent tensors; compute positive-class weights.

Imported by training/evaluation scripts; not a command-line entry point.

**Notes:** Compute weights on training data only; missing/inapplicable stance labels are handled by loss masks.

## [`bert_training/scripts/model.py`](../bert_training/scripts/model.py)

**Paper:** Appendix H.2.

Define a shared transformer encoder with residual topic, stance and intent heads.

Imported module; downloads/loads the encoder only when a model is constructed.

**Notes:** Topic and stance outputs are independent logits, not a single mutually exclusive softmax.

## [`bert_training/scripts/train.py`](../bert_training/scripts/train.py)

**Paper:** Appendix H.2-H.4.

Combine masked losses, train epochs, evaluate metrics and save the best validation checkpoint.

Imported training engine; callers supply data loaders, optimizer, scheduler and save path.

**Notes:** Early stopping uses selected-topic F1; the intent task is auxiliary and is not used in SEM.

## [`bert_training/scripts/run_single.py`](../bert_training/scripts/run_single.py)

**Paper:** Appendix H.3-H.4.

Train the final chosen configuration and evaluate its best checkpoint on the test split.

Run from bert_training/: python scripts/run_single.py --model /path/to/encoder --no_wandb.

**Notes:** Defaults describe the final run; fixed hyperparameters do not guarantee identical GPU training results.

## [`bert_training/scripts/run_sweep.py`](../bert_training/scripts/run_sweep.py)

**Paper:** Appendix H.3.

Create or attach to a W&B sweep and dispatch training trials.

Run from bert_training/; --entity plus --create or --sweep_id; optional --count.

**Notes:** This starts external W&B activity when run. The supplied sweep cap is 24; the paper reports 16 trials.

## [`bert_training/scripts/sweep_agent.py`](../bert_training/scripts/sweep_agent.py)

**Paper:** Appendix H.3.

Train one W&B-provided configuration using the shared dataset/model/training modules.

Invoked by the sweep service; saves trial checkpoints under models/sweeps/.

**Notes:** Trial selection must use validation metrics; preserve the sweep record before choosing the final run.

## [`bert_training/scripts/watch_sweep.py`](../bert_training/scripts/watch_sweep.py)

**Paper:** Appendix H.3; optional monitoring.

Poll W&B and render a terminal progress dashboard.

--entity and --sweep_id; requires W&B access.

**Notes:** Monitoring is not part of the numerical reproduction path.

## [`bert_training/scripts/eval_intencja.py`](../bert_training/scripts/eval_intencja.py)

**Paper:** Appendix H; auxiliary intent diagnostic.

Load a checkpoint and print test-set intent metrics and confusion matrix.

Needs SEMWE_BERT_MODEL and SEMWE_BERT_CHECKPOINT plus prepared test.csv.

**Notes:** Intent is not carried into the structural model; this is optional training diagnostics.

## [`tools/check_package.py`](../tools/check_package.py)

**Paper:** release verification, not a statistical analysis.

Checks reference hashes, Python syntax, corpus units and label schemas with the standard library. Run before regenerating reference artifacts; this utility does not fit statistical models.


## Confidence intervals and calibration

### [`R/bootstrap_semwe_long.R`](../R/bootstrap_semwe_long.R)

**Paper:** Study 3; Table 7; Appendix C.1.

Compare document and respondent-cluster bootstraps for long-mode Polish text.

Restricted tokenized long text, long indicator pools, optionally respondent IDs -> bootstrap_semwe_long_<threshold>.csv.

**Notes:** Uses the long-mode indicator files and resamples documents before retraining. Raw Polish text is not bundled.

### [`R/pipeline/03_table2_ci_fast.R`](../R/pipeline/03_table2_ci_fast.R)

**Paper:** Study 1; Table 2.

Recompute standardized analytic intervals for the persona benchmark and M1-M5.

Synthetic text, fixed embeddings/indicators and annotation scores -> table2_ci_fast.json/csv.

**Notes:** Read persona deduplication separately from document-level M1-M3. M6 requires bootstrap uncertainty, not these analytic intervals.

### [`R/pipeline/04_table2_m6_bootstrap.R`](../R/pipeline/04_table2_m6_bootstrap.R)

**Paper:** Study 1; Table 2; Appendix C.1.

Resample synthetic documents, retrain embeddings and summarize M6 uncertainty.

Bundled synthetic text and fixed indicators -> summary JSON and per-replicate CSV; optional third argument sets B.

**Notes:** The full-sample estimate is freshly trained, not the cached point estimate. A small B checks execution only, not confidence limits.

### [`R/pipeline/05_table8_ci_fast.R`](../R/pipeline/05_table8_ci_fast.R)

**Paper:** Study 3; Tables 7-8.

Calculate Polish document-baseline and annotation-path intervals.

Restricted long survey text, long-mode embedding/indicators and bundled scores -> table8_ci_fast.json/csv.

**Notes:** Uses the dedicated long-mode indicators and embedding for the Table 7 baselines. The full script needs private text even though M4/M5 use released scores.

### [`R/pipeline/07_table6_neff_ci.R`](../R/pipeline/07_table6_neff_ci.R)

**Paper:** Study 2b; Table 6; Appendix C.3.

Retain simulation draws and bootstrap them to estimate effective-N confidence limits.

Synthetic corpus -> 12 cells x 40 retrains, raw draws JSON and table6_neff_ci.csv.

**Notes:** Separate costly word2vec retraining from cheap resampling of the stored coefficient/SE pairs. Paired resampling preserves their association.

### [`R/pipeline/09_table2_clean_between_person.R`](../R/pipeline/09_table2_clean_between_person.R)

**Paper:** Study 1; Table 2; Appendix D.

Verify constant within-person attitudes and fit the benchmark on unique personas.

Synthetic corpus -> table2_clean_between_person.json.

**Notes:** Three identical attitude records per persona cannot identify a within-person regression. Deduplication restores the correct independent sample size.

### [`R/pipeline/10_table6_coverage_check.R`](../R/pipeline/10_table6_coverage_check.R)

**Paper:** Study 2b; Appendix C.3.

Measure the fraction of retrains within 1.96 empirical SDs of each cell mean.

Bundled output/table6_neff_ci.json raw draws -> table6_coverage_check.csv.

**Notes:** This is a within-sample shape diagnostic about the cell mean, not out-of-sample confidence coverage of a known population parameter.

### [`R/pipeline/11_effective_n_calibration.R`](../R/pipeline/11_effective_n_calibration.R)

**Paper:** Study 2b; Equations 7-8; Appendix C.4.

Fit fixed and free log-scale effective-N approximations and report calibration diagnostics.

Bundled output/table6_neff_ci.csv -> equation4_refit.json.

**Notes:** Fits the approximations in Equations 7-8. Distinguish fitted C from the rounded working constant 3000.

