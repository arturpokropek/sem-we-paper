# SEM-WE · Paper replication repository

**Structural Equation Modelling with Word-Embedding Geometry: a Psychometric Framework for Text-Based Measurement**

Artur Pokropek, Hubert Plisiecki, Maria Flakus, Adam Waszkowski, Kinga Małyska, and Tomasz Żółtak (2026 manuscript).

SEM-WE fits a latent measurement and structural model to relationships among **indicator-word embeddings**. 

The studies use the following structural model:

```text
Corpus → phrase tokens → word2vec → centered cosine matrix → measurement model
                                                            ↓
                             Trust in Vaccines ~ Environmental Concerns
                                               + Acceptance of Immigration
```

In code, `PE` / `pro_env` corresponds to the paper's **EC**, `AM` / `accept_mig` to **AI**, and `TV` to Trust in Vaccines. Centered cosine is Pearson correlation across embedding coordinates.

## About this repository

This repository contains analysis code, the synthetic corpus, cached embeddings, derived labels, and result tables for SEM-WE. The [script guide](docs/script_inventory.md) explains each script's purpose, inputs, outputs, and relationship to the studies.

Bundled inputs support the synthetic and Polish cached-embedding geometry analyses, LLM-score validation, and X author-level structural models. Effective-N simulation draws, confidence-limit summaries, and coverage/calibration checks are also included. Full reconstruction of the survey and X analyses requires the restricted inputs listed below. Cached result tables are made available.

## Paper order and repository layout

Directory numbers differ from the manuscript’s study numbers; use the table below to locate each study.

| Paper section | Main directory | Start with |
|---|---|---|
| Study 1: synthetic recovery | `study1_synthetic/` | `R/replicate_main.R`, `study4_simulations/table1_neff_full.R` |
| Study 2: Monte Carlo | `study4_simulations/` | `sim_extended.R`, `sim2b_extended.R` |
| Study 3: Polish survey | `study2_polish/` | cached ladders; `R/pipeline/` Polish scripts |
| Study 4: X / Twitter | `study5_twitter/`, `twitter_analysis/` | `R/example3_twitter_sem.R` |
| M4/M5 across Studies 1 and 3 | `study3_m4_annotation/`, `annotation/` | `R/m4_pathmodel.R`, `R/m5_opus_pathmodel.R` |
| Supervised BERT, Appendix H | `bert_training/` | `scripts/prepare_dataset.py`, `scripts/run_single.py` |

```text
sem-we-paper/
├── R/                          Cached-result replication and diagnostics
│   └── pipeline/               Selection, SEM ladders, intervals and calibration
├── study1_synthetic/            Synthetic posts, tokenized corpus, fixed embeddings
├── study2_polish/               Survey caches; instructions for restricted raw data
├── study3_m4_annotation/        Local/frontier LLM scores and codebook
├── study4_simulations/          Monte Carlo scripts and result grids
├── study5_twitter/              Derived signed labels and selected indicator pools
├── twitter_analysis/           Restricted-data reconstruction, agreement, BERT scoring
├── annotation/                 Local/frontier annotation tools and prompts
├── bert_training/              Dataset, model, training and sweep utilities
├── figures/                    PNG/PDF figures and plotting source
├── output/                     Supplied result snapshots; default result destination
├── tools/check_package.py      Integrity, schema and Python syntax checks
├── docs/                       Script guide and reference checksums
├── config.R                    Shared paths and geometry helpers
├── requirements*.txt           Minimal and optional Python dependencies
└── LICENSE                     MIT license
```

## Run the bundled-data analyses

Use **R 4.4 or later** and Python 3.10+. The analyses used R 4.4.1 and 4.5.3, lavaan 0.6-21, and word2vec 0.4.1. Dependency lists are provided; versions are not pinned by a lockfile.

```r
install.packages(c("tidyverse", "tidytext", "lavaan", "word2vec", "jsonlite",
                   "haven", "semTools", "psych"))
```

Run these commands from the repository root, with `Rscript` on your PATH:

```bash
python tools/check_package.py
export SEMWE_ROOT="$PWD"
export SEMWE_OUTPUT="$PWD/output/replication"
mkdir -p "$SEMWE_OUTPUT"
Rscript R/replicate_main.R > "$SEMWE_OUTPUT/main.log" 2>&1
Rscript study4_simulations/table1_neff_full.R > "$SEMWE_OUTPUT/table1.log" 2>&1
Rscript R/mechanism_diagnostic.R > "$SEMWE_OUTPUT/mechanism.log" 2>&1
Rscript R/m4_pathmodel.R
Rscript R/m5_opus_pathmodel.R
Rscript R/example3_twitter_sem.R
```

`SEMWE_OUTPUT` keeps regenerated results separate from the supplied snapshots in `output/`. The selection and SEM ladder scripts in `R/pipeline/` take explicit output arguments instead. `R/replicate_supplement.R` runs the diagnostic, M4, M5 and X steps together; its simulation/bootstrap calls are disabled by default.

For figures:

```bash
python -m pip install -r requirements.txt
python figures/make_figures.py
```

The figure command replaces the five PNG/PDF pairs under `figures/`.

## Rebuild analyses from text

Synthetic text is included. To refit the complete synthetic ladder using the supplied indicators and embedding:

```bash
Rscript R/pipeline/02_sem_analysis.R \
  study1_synthetic/data/tweets_v11.csv \
  study1_synthetic/cache/indicators_satisfactory.json \
  output/replication/synthetic_sem
```

To repeat indicator selection, first run `01_indicator_selection.R` with the corpus and a **new output directory**, then give its indicator JSON to `02_sem_analysis.R`. Both English and Polish SEM scripts reuse the embedding alongside the selected JSON when present; otherwise they train a fresh one. Retraining is not byte deterministic and can change selected indicators as well as coefficients.

Analytic confidence intervals for the synthetic comparison are computed by `R/pipeline/03_table2_ci_fast.R`; `09_table2_clean_between_person.R` fits the benchmark on the 2,800 unique personas. For Table 6, `07_table6_neff_ci.R` generates the grid and stores its draws, `10_table6_coverage_check.R` checks their distribution, and `11_effective_n_calibration.R` calculates the calibration diagnostics from the bundled results. The latter two steps require no new embedding training.

The final Monte Carlo designs are `study4_simulations/sim_extended.R` (seven corpus sizes) and `sim2b_extended.R` (40 retrains in each of 12 cells). `R/bootstrap_semwe.R` runs 120 document bootstraps per available corpus; it skips the restricted Polish corpus if absent. The dedicated Table 2 bootstrap is `R/pipeline/04_table2_m6_bootstrap.R`. The Polish long-mode bootstrap, `R/bootstrap_semwe_long.R`, uses the dedicated long-mode indicator pools and requires restricted text. Its supplied document-bootstrap intervals correspond to Table 7. These jobs can take substantial time and are not part of the quick start.

## Data and optional model runs

| Input | Included? | What it enables |
|---|---|---|
| 8,400 synthetic posts / 2,800 personas | Yes | Synthetic reconstruction and simulations |
| Synthetic and Polish concat/long cached vectors + indicator JSON | Yes | Geometry analyses without re-training |
| Polish survey text and SPSS export | No | Needed for survey extraction and full reconstruction |
| M4/M5 numeric scores with reference ratings | Yes | Annotation validation without API calls |
| X human, LLM and BERT signed labels | Yes | Author-level structural models |
| X raw corpus, text-bearing gold file, annotator pool | No | Needed for gold reconstruction and tweet-matched agreement |
| X word2vec model and BERT encoder/checkpoint | No | Needed for X geometry refits / new BERT predictions |

See each study’s data README for details on which data are included and which are unavailable for redistribution. Some source data are not shared because of anonymization concerns and, for X/Twitter data, platform redistribution policies. The bundled label files contain derived labels rather than tweet text.

Optional Python dependencies are in `requirements-optional.txt`. Set `SEMWE_ANNOTATED_DIR` and `SEMWE_TWITTER_CORPUS` for X reconstruction, and `SEMWE_BERT_MODEL` / `SEMWE_BERT_CHECKPOINT` for BERT evaluation/scoring. Final BERT training accepts `--model /path/to/encoder --no_wandb` from `bert_training/`. Sweeps require their own W&B configuration; the YAML model path must be set locally.

Annotation scripts make new model calls: local M4 requires Ollama; frontier M5 requires `ANTHROPIC_API_KEY` and incurs provider usage. Synthetic/survey reruns write to `output/annotation/`; review those files before replacing the supplied scores. X annotation/scoring writes to the label-file paths configured in those scripts. None of these services is needed to analyze the bundled scores.

## Citation

```bibtex
@unpublished{pokropek2026semwe,
  title = {Structural Equation Modelling with Word-Embedding Geometry:
           a Psychometric Framework for Text-Based Measurement},
  author = {Pokropek, Artur and Plisiecki, Hubert and Flakus, Maria and
            Waszkowski, Adam and Małyska, Kinga and Żółtak, Tomasz},
  year = {2026},
  note = {Manuscript, September 10, 2026}
}
```

The code is published under the [MIT license](LICENSE). Data restrictions are described separately; the code license does not replace consent or platform conditions. Correspondence: artur.pokropek@ifispan.edu.pl.
