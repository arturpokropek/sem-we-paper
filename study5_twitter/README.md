# Study 4 — Polish X/Twitter analysis

This directory supplies derived stance labels and selected indicator pools for the manuscript's Study 4. The structural model is `TV ~ PE + AM`: climate maps to PE, immigration to AM and vaccines to TV.

## Included data

| File | Contents |
|---|---|
| [data/twitter_human.csv](data/twitter_human.csv) | 16,432 human directional labels. |
| [data/twitter_llm.csv](data/twitter_llm.csv) | 15,784 local-LLM labels, including neutral scores. |
| [data/twitter_bert.csv](data/twitter_bert.csv) | 35,365 BERT directional labels. |
| [cache/indicators_satisfactory.json](cache/indicators_satisfactory.json) and [cache/indicators_very_good.json](cache/indicators_very_good.json) | Selected indicator pools at two thresholds. |

The [label schema](data/TEMPLATE_README.txt) describes the populated CSVs. They contain author-linked labels without tweet text or tweet identifiers.

## Run the supplied-label analyses

From the repository root:

```bash
export SEMWE_ROOT="$PWD"
export SEMWE_OUTPUT="$PWD/output/replication"
Rscript R/example3_twitter_sem.R
```

The script fits the human, M4 and BERT author-level structural models using polychoric/WLSMV and net-stance/FIML approaches. It writes `example3_results.csv` under `SEMWE_OUTPUT`. These analyses require neither raw tweet text nor model weights.

The complete supplied comparison is in [twitter_analysis/r_ladder_results.csv](../twitter_analysis/r_ladder_results.csv). Recomputing its document baselines and SEM-WE geometry requires additional inputs.

## Reconstruction and agreement

The raw corpus, text-bearing gold labels, annotator files, X word2vec model and BERT weights are not bundled. Text and annotations are restricted because of anonymization concerns and Twitter redistribution policy. See the [data availability overview](../README.md#data-and-optional-model-runs).

[RUN.sh](../twitter_analysis/RUN.sh) reconstructs gold labels and text-based analysis inputs and runs selection and SEM stages. It requires `SEMWE_ANNOTATED_DIR` and `SEMWE_TWITTER_CORPUS`. It does not generate LLM/BERT predictions or assemble the final comparison table.

[agreement_table13.py](../twitter_analysis/agreement_table13.py) computes the tweet-matched agreement reported in **Table 10**, using restricted annotations and raw predictions. The supplied author-linked label CSVs alone cannot reproduce tweet matching. BERT training and scoring requirements are described in the [training guide](../bert_training/ANNOTATIONS_V2_README.md).
