# M5 — validation of the frontier LLM annotation (claude-opus-4-8, temperature 0)

Same prompt codebook and documents as M4 (see annotation/codebook.md); scores read from the bundled raw files, no API call.

| Example | Construct | n | % uncertain | Pearson r | Spearman | QW-kappa | Accuracy | within±1 |
|---|---|---|---|---|---|---|---|---|
| Example 1 (synthetic, EN) | AM | 1491 | 1.4 | 0.92 | 0.934 | 0.884 | 0.621 | 0.997 |
| Example 1 (synthetic, EN) | PE | 1510 | 0.1 | 0.87 | 0.879 | 0.764 | 0.377 | 0.86 |
| Example 1 (synthetic, EN) | TV | 1495 | 1.1 | 0.936 | 0.908 | 0.917 | 0.581 | 0.997 |
| Example 2 (Polish) | AM | 582 | 1.7 | 0.575 | 0.576 | 0.571 | 0.469 | 0.84 |
| Example 2 (Polish) | PE | 577 | 2.5 | 0.541 | 0.505 | 0.392 | 0.241 | 0.615 |
| Example 2 (Polish) | TV | 582 | 1.7 | 0.684 | 0.68 | 0.616 | 0.337 | 0.826 |

## Path coefficients on the LLM scores (TV ~ PE + AM, standardized)

| Model | beta_pe | beta_am | R2 | n |
|---|---|---|---|---|
| M5: LLM annotation, frontier claude-opus-4-8 (Example 1 (synthetic, EN)) | 0.147 | 0.382 | 0.215 | 1510 |
| M5: LLM annotation, frontier claude-opus-4-8 (Example 2 (Polish)) | 0.285 | 0.267 | 0.204 | 589 |
