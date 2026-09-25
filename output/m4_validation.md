# M4 — validation of the local LLM annotation (temperature 0)

Per-document LLM scores vs the reference truth (Example 1: persona rating; Example 2: Likert item from the panel), per construct.

| Example | Construct | n | % uncertain | Pearson r | Spearman | QW-kappa | Accuracy | within±1 |
|---|---|---|---|---|---|---|---|---|
| Example 1 (synthetic, EN) | AM | 1501 | 0.7 | 0.921 | 0.93 | 0.897 | 0.653 | 0.997 |
| Example 1 (synthetic, EN) | PE | 1511 | 0.1 | 0.881 | 0.894 | 0.816 | 0.433 | 0.918 |
| Example 1 (synthetic, EN) | TV | 1509 | 0.2 | 0.939 | 0.913 | 0.926 | 0.624 | 0.995 |
| Example 2 (Polish) | AM | 584 | 1.4 | 0.551 | 0.556 | 0.548 | 0.466 | 0.81 |
| Example 2 (Polish) | PE | 564 | 4.7 | 0.528 | 0.485 | 0.412 | 0.277 | 0.665 |
| Example 2 (Polish) | TV | 580 | 2 | 0.651 | 0.659 | 0.62 | 0.374 | 0.821 |

## Path coefficients on the LLM scores (TV ~ PE + AM, standardized)

| Model | beta_pe | beta_am | R2 | n |
|---|---|---|---|---|
| M4: LLM annotation, local (Example 1 (synthetic, EN)) | 0.157 | 0.372 | 0.21 | 1512 |
| M4: LLM annotation, local (Example 2 (Polish)) | 0.25 | 0.263 | 0.169 | 588 |
| M5: LLM annotation, frontier [PLACEHOLDER] (Example 1) | NA | NA | NA | NA |
| M5: LLM annotation, frontier [PLACEHOLDER] (Example 2) | NA | NA | NA | NA |

### Cross-tabulations (truth rows x LLM columns) — Example 1 (synthetic, EN)

**PE** (n=1511)

| truth\\LLM | 1 | 2 | 3 | 4 | 5 | n | diag% |
|---|---|---|---|---|---|---|---|
| 1 | 163 | 80 | 20 | 11 | 0 | 274 | 59% |
| 2 | 43 | 126 | 85 | 74 | 0 | 328 | 38% |
| 3 | 1 | 3 | 11 | 138 | 18 | 171 | 6% |
| 4 | 0 | 0 | 0 | 51 | 376 | 427 | 12% |
| 5 | 0 | 0 | 0 | 8 | 303 | 311 | 97% |

**AM** (n=1501)

| truth\\LLM | 1 | 2 | 3 | 4 | 5 | n | diag% |
|---|---|---|---|---|---|---|---|
| 1 | 188 | 20 | 1 | 0 | 0 | 209 | 90% |
| 2 | 114 | 253 | 60 | 3 | 0 | 430 | 59% |
| 3 | 0 | 31 | 327 | 69 | 0 | 427 | 77% |
| 4 | 0 | 0 | 1 | 80 | 218 | 299 | 27% |
| 5 | 0 | 0 | 0 | 4 | 132 | 136 | 97% |

**TV** (n=1509)

| truth\\LLM | 1 | 2 | 3 | 4 | 5 | n | diag% |
|---|---|---|---|---|---|---|---|
| 1 | 263 | 12 | 2 | 1 | 0 | 278 | 95% |
| 2 | 148 | 87 | 39 | 2 | 0 | 276 | 32% |
| 3 | 2 | 24 | 66 | 48 | 0 | 140 | 47% |
| 4 | 0 | 0 | 0 | 83 | 286 | 369 | 22% |
| 5 | 0 | 0 | 0 | 4 | 442 | 446 | 99% |

### Cross-tabulations (truth rows x LLM columns) — Example 2 (Polish)

**PE** (n=564)

| truth\\LLM | 1 | 2 | 3 | 4 | 5 | n | diag% |
|---|---|---|---|---|---|---|---|
| 1 | 43 | 11 | 8 | 13 | 4 | 79 | 54% |
| 2 | 19 | 6 | 25 | 28 | 25 | 103 | 6% |
| 3 | 17 | 5 | 37 | 87 | 89 | 235 | 16% |
| 4 | 3 | 1 | 7 | 49 | 60 | 120 | 41% |
| 5 | 0 | 1 | 0 | 5 | 21 | 27 | 78% |

**AM** (n=584)

| truth\\LLM | 1 | 2 | 3 | 4 | 5 | n | diag% |
|---|---|---|---|---|---|---|---|
| 1 | 153 | 21 | 26 | 8 | 0 | 208 | 74% |
| 2 | 61 | 27 | 24 | 19 | 1 | 132 | 20% |
| 3 | 32 | 24 | 45 | 52 | 3 | 156 | 29% |
| 4 | 9 | 5 | 8 | 43 | 4 | 69 | 62% |
| 5 | 3 | 2 | 3 | 7 | 4 | 19 | 21% |

**TV** (n=580)

| truth\\LLM | 1 | 2 | 3 | 4 | 5 | n | diag% |
|---|---|---|---|---|---|---|---|
| 1 | 49 | 10 | 20 | 3 | 5 | 87 | 56% |
| 2 | 19 | 18 | 29 | 12 | 8 | 86 | 21% |
| 3 | 19 | 12 | 44 | 57 | 24 | 156 | 28% |
| 4 | 4 | 4 | 16 | 45 | 99 | 168 | 27% |
| 5 | 2 | 0 | 3 | 17 | 61 | 83 | 73% |
