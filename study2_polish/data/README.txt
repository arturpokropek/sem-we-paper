Study 3 (Polish survey): restricted data
=======================================
The open-ended responses and raw SPSS export are not redistributed. Responses
come from 592 survey participants and can contain identifying information.
Their omission reflects anonymization and consent/data-protection concerns.

What the supplied files support
-------------------------------
The cached concat and long-mode embeddings and selected indicators support
SEM-WE geometry refits. The supplied model-comparison CSVs contain baseline
results; reading those tables is not a rerun of the document-level analyses.
R/replicate_main.R prints the Polish result tables and refits synthetic M6;
it does not independently refit the Polish document baselines.

M4/M5 path models can be refitted from the supplied numeric annotation scores
in study3_m4_annotation/data/ without survey text. Full document-baseline
reconstruction, indicator selection and embedding retraining require the
restricted text. In particular, R/pipeline/05_table8_ci_fast.R requires the
long-response CSV plus the supplied long-mode embedding and indicators.

Expected local text files
-------------------------
survey2_grupa1_long.csv: 1,776 rows = 592 respondents x 3 topics.
  Columns: person_id; pro_env; accept_mig; trust_vaccines; topic; tweet.
  Topic values: pe, am, tv. Separator: semicolon.
survey2_grupa1_concat.csv: 592 rows, one per respondent; responses concatenated.
  Same columns, with topic = all.

R/extract_survey2_grupa1.R creates these files from the restricted SPSS input
configured as PATH_PL_SAV in config.R. Run scripts from the repository root.
The 1-5 self-ratings provide the survey benchmark in the Study 3 results.
Researchers can contact the corresponding author about access, subject to
the project's consent and data-protection terms.
