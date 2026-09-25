Analysis pipeline scripts
=========================
Run from the repository root. Use new output directories to preserve caches.

Synthetic selection:
Rscript R/pipeline/01_indicator_selection.R study1_synthetic/data/tweets_v11.csv output/validation/selection_en

Synthetic SEM using the supplied indicators and embedding:
Rscript R/pipeline/02_sem_analysis.R study1_synthetic/data/tweets_v11.csv study1_synthetic/cache/indicators_satisfactory.json output/validation/sem_en

Polish reconstruction (restricted text required):
Rscript R/extract_survey2_grupa1.R
Rscript R/pipeline/01_indicator_selection_polish.R study2_polish/data/survey2_grupa1_concat.csv output/validation/selection_pl
Rscript R/pipeline/02_sem_analysis_polish.R study2_polish/data/survey2_grupa1_concat.csv output/validation/selection_pl/indicators_satisfactory.json output/validation/sem_pl

Selection retrains word2vec. The SEM scripts reuse word2vec_model.bin beside
the input indicator JSON when present, otherwise train fresh. Using newly
selected indicators is a sensitivity replication, not exact recovery of the
supplied results. Additional A2/A3 and multilevel fits go beyond the main ladder.

See ../../README.md for data availability and execution instructions, and
../../docs/script_inventory.md for descriptions of the analysis scripts.

------------------------------------------------------------------------------
Confidence-interval, bootstrap and calibration scripts (03-11)
------------------------------------------------------------------------------
These scripts produce the interval estimates and calibration checks reported in
the article's tables. Like 01-02 they take paths as arguments or use SEMWE_ROOT. Run from the repository
root; SEMWE_OUTPUT redirects generated results. Scripts 10 and 11 read the
bundled calibration records in output/ and write to SEMWE_OUTPUT.

03_table2_ci_fast.R          Analytic 95% CIs for the Study 1 benchmark and M1-M5
                             (seconds; reuses the cached word2vec model).
04_table2_m6_bootstrap.R     M6 (SEM-WE) document bootstrap for Study 1, B = 120
                             (resample documents, retrain word2vec, refit).
05_table8_ci_fast.R          Analytic CIs for the Study 3 table: M1-M3 (long mode)
                             and M4/M5 (per-respondent ratings).
07_table6_neff_ci.R          Runs the 12-cell effective-N grid (40 retrains per
                             cell) and bootstrap-resamples the stored draws for a
                             percentile CI on Neff. Slow (480 trainings).
09_table2_clean_between_person.R  Between-person benchmark on the 2,800 unique
                             personas (each persona's three posts share one
                             attitude triple, so no within-person estimate exists).
10_table6_coverage_check.R   Coverage of +/-1.96*SD intervals around each retrain's
                             estimate, per grid cell (uses 07's stored draws).
11_effective_n_calibration.R         Refits the closed-form effective-N law to Table 6:
                             R2, freely estimated exponents, implied constant and
                             the intercept-exponent correlation.

Note: word2vec is not byte-deterministic, so re-running 04 or 07 gives
numbers that differ from the article's by Monte Carlo noise.

For the Polish long-mode M6 intervals in Table 7, see
R/bootstrap_semwe_long.R (repository-root path). It requires restricted text
and uses the dedicated long-mode indicator pools.
