# BERT training and annotation inputs

This directory contains the supervised classifier code for Study 4 and Appendix H. It provides dataset preparation, model training, evaluation and sweep utilities.

## Included scripts

| Script | Purpose |
|---|---|
| [prepare_dataset.py](scripts/prepare_dataset.py) | Read annotator CSVs, exclude annotators 12 and 18, aggregate labels and create deterministic text-hash train/validation/test splits. |
| [dataset.py](scripts/dataset.py) | Tokenize text and build training tensors and class weights. |
| [model.py](scripts/model.py) | Define the shared encoder and topic, stance and intent heads. |
| [train.py](scripts/train.py) | Train and evaluate the model with masked task losses. |
| [run_single.py](scripts/run_single.py) | Train one configuration and evaluate its selected checkpoint. |
| [run_sweep.py](scripts/run_sweep.py), [sweep_agent.py](scripts/sweep_agent.py), [sweep_config.yaml](scripts/sweep_config.yaml) | Configure and run W&B hyperparameter trials. |
| [watch_sweep.py](scripts/watch_sweep.py) | Monitor sweep results. |
| [eval_intencja.py](scripts/eval_intencja.py) | Evaluate the auxiliary intent task using a supplied checkpoint. |

## Required local inputs

Raw annotation CSVs, prepared training splits, encoder weights and trained checkpoints are not bundled. Raw text and annotations are restricted because of anonymization concerns and Twitter redistribution policy; see the [data availability overview](../README.md#data-and-optional-model-runs).

`prepare_dataset.py` reads `annotator_*/*.csv` under `SEMWE_ANNOTATED_DIR`, or under `bert_training/annotated/` when that variable is unset. Expected fields include `tweets`, topic flags, topic-specific stance fields and `Intencja`; the parser defines the accepted column spellings and label mappings. It writes `train.csv`, `val.csv` and `test.csv` under `bert_training/data/for_training/`, using an 80/10/10 split by default.

With the restricted annotation files and encoder available, run from the repository root:

```bash
export SEMWE_ANNOTATED_DIR=/path/to/annotated
python bert_training/scripts/prepare_dataset.py
python bert_training/scripts/run_single.py --model /path/to/encoder --no_wandb
```

Training writes under `bert_training/models/single_runs/`. Optional Python dependencies are listed in [requirements-optional.txt](../requirements-optional.txt). Sweeps additionally require W&B configuration and a local model path in the YAML file.

## Related Study 4 analyses

[Gold-label construction](../twitter_analysis/R_01_gold_standard.R) computes human stance labels and agreement from restricted annotation inputs. [BERT scoring](../twitter_analysis/bert_score_twitter.py) requires text and model weights; [tweet-matched agreement](../twitter_analysis/agreement_table13.py) also requires raw predictions and annotation inputs.

The supplied [BERT stance labels](../study5_twitter/data/twitter_bert.csv) support author-level structural analyses through [R/example3_twitter_sem.R](../R/example3_twitter_sem.R) without training or model inference.
