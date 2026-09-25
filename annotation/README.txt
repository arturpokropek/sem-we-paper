annotation/  — materials for LLM annotation (M4/M5) and the human coding instrument
================================================================================

Files:
  codebook.md                 codebook for LLM annotation (M4 local, M5 frontier):
                              construct definitions, scale anchors, the
                              "absent/uncertain" option, output schema.
  human_codebook_twitter.md   coding instrument for human annotators (Study 4,
                              Twitter): 7 topics + 4-level signed stance.
                              Mapping: climate->PE, immigration->AM, vaccines->TV.
  annotate_llm.py             annotation script for the local model (M4).
  annotate_opus.py            annotation script for the frontier model, Claude Opus (M5).
  run_meta.json               M4 run metadata (exact model, quantization).

Note: the .py scripts require your own API keys / model server and are included
as reference material for reproducing M4/M5. The annotation outputs (scores_*)
are in study3_m4_annotation/data/ (files without a suffix = M4 local, *_opus =
M5 frontier). New synthetic/survey scores are written under output/annotation/,
not directly into the supplied study3_m4_annotation/data/ files.
