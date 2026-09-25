# Annotation codebook (M4 / M5)

LLM-annotation prompts for the **LLM annotation → regression** baseline (M4 local, M5 frontier).
Built to current best practice for text annotation with LLMs: a **prompt codebook** with role
framing, a literature-derived construct definition, anchored scale points, an explicit *uncertain*
escape, a strict output schema, **temperature 0**, a pinned model version, called via the local
API (never a chat UI), and **validated against the ground-truth ratings after the prompt is
finalized** (Törnberg, 2024; Gilardi, Alizadeh, & Kubli, 2023; Pangakis, Wolken, & Fasching, 2023;
Halterman & Keith, 2025).

> **Design (per-document, topic-matched, with a presence gate).** Each document in our corpora is
> written about a single topic **by construction**: the Example 1 generator explicitly instructs
> "each post focuses on ONE topic only — do NOT mix topics" and each post reflects exactly one
> construct's rating (the generation script is not included in this package); Example 2 collected one open-ended response per topic
> per respondent. The annotator therefore rates **each document on the one construct that document is
> about**. Crucially, the model **first decides whether that construct is actually expressed**: if the
> text takes no stance on it (construct absent) or the stance is unclear, it returns `"absent"`, which
> maps to `NA` (missing data) — we never force a score onto a contentless document. Per-document scores
> are aggregated to the respondent/persona level (one score per construct per unit) and the path model
> `TV ~ PE + AM` is fit on those unit-level scores (FIML for any `NA`), mirroring the survey/persona
> reference path model.
>
> *(A full presence-detection variant — scoring every document on all three constructs to capture the
> ~4–12% of Example-1 posts that incidentally bleed into a second construct, e.g. "climate migration"
> — is the appropriate design for unsegmented real corpora such as the planned Example 3 Twitter set.
> For the single-topic-by-design Examples 1–2 it mostly returns `absent` on the two off-topic
> constructs and is not used here; see `supplement/appendix_E_limitations.md`.)*

## Fixed parameters (reproducibility)

| Parameter | Value |
|---|---|
| Local model (M4) | `gemma4:26b` (largest installed Gemma-family instruct model; detected via `ollama list`) |
| Frontier model (M5) | deferred — `RUN_FRONTIER = FALSE` (e.g. a Claude Opus model string when enabled) |
| Temperature | 0 |
| Decoding | structured outputs (`format` = JSON schema, enum `"1".."5"|"uncertain"`) |
| Calls per document | 1 (on the topic-matched construct) |
| Interface | Ollama local HTTP API (`/api/generate`), not a chat UI |

The JSON-schema (`format`) constraint is **required** for `gemma4:26b`: without it the model emits
empty/whitespace output on terse rating prompts; with it, output is always a valid score.

## System prompt (both languages)

```
EN: You are an expert annotator of attitudes expressed in short social-media texts. Rate ONLY the
    construct you are asked about. FIRST decide whether the text actually expresses a stance on that
    construct. If the construct is NOT addressed in the text, or the author's stance on it is
    genuinely unclear, output "absent" (missing data). Otherwise judge the AUTHOR's STANCE — not how
    much the text talks about the topic — and give a 1-5 score.
PL: Jesteś ekspertem-anotatorem postaw wyrażanych w krótkich tekstach z mediów społecznościowych.
    Oceniaj WYŁĄCZNIE wskazany konstrukt. NAJPIERW zdecyduj, czy tekst rzeczywiście wyraża postawę
    wobec tego konstruktu. Jeśli konstrukt NIE jest poruszany lub postawa jest niejasna, zwróć
    "absent" (brak danych). W przeciwnym razie oceń POSTAWĘ autora (nie to, jak dużo tekst mówi o
    temacie) w skali 1-5.
```

## Output schema (strict)

```json
{"type":"object","properties":{"score":{"type":"string","enum":["1","2","3","4","5","absent"]}},"required":["score"]}
```

## Construct definitions and anchored scales

Definitions are drawn from the three systematic literature reviews in the repository
(`LITREVIEW_VACCINE.md`, `LITREVIEW_ENVIRONMENT.md`, `LITREVIEW_IMMIGRATION.md`).

### TRUST IN VACCINES (TV) — topic `vax` / `tv`

**Definition.** Trust in vaccines = endorsement of vaccine safety and efficacy and of vaccinating
oneself / one's community; distrust = framing vaccines as unsafe, experimental, coerced, or driven
by hidden interests (e.g. "big pharma"). (Kata, 2010; Larson et al., 2013; Hornsey et al., 2018.)

| 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|
| strongly distrusting (unsafe/coerced/conspiracy) | somewhat distrusting | mixed / neutral | somewhat trusting | strongly trusting (safe, effective, pro-vaccination) |

### PRO-ENVIRONMENTAL CONCERN (PE) — topic `env` / `pe`

**Definition.** Pro-environmental concern = endorsement of climate action, renewable energy,
sustainability, and the seriousness of anthropogenic climate change; the negative pole frames
climate action as hysteria, a scam, an elite/green agenda, or economically harmful. (Dunlap et al.,
2000; Lamb et al., 2020; Coan et al., 2021.)

| 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|
| strongly dismissive (hoax/scam/hysteria) | somewhat dismissive | mixed / neutral | somewhat concerned | strongly pro-environmental (urgent action, renewables) |

### ACCEPTANCE OF MIGRATION (AM) — topic `mig` / `am`

**Definition.** Acceptance of migration = welcoming attitude toward immigrants and refugees and
valuing of diversity; the negative pole frames migration as a threat to security, sovereignty,
culture, or the economy, emphasising borders, control, and vetting. (Eberl et al., 2018;
Mendelsohn et al., 2021; Card et al., 2022.)

| 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|
| strongly rejecting (threat/borders/sovereignty) | somewhat rejecting | mixed / neutral | somewhat accepting | strongly accepting (welcoming, pro-diversity) |

## User-prompt template (filled per document)

```
EN:
CONSTRUCT: {CONSTRUCT_NAME}.
DEFINITION: {DEFINITION}
SCALE: 1={anchor1}; 2={anchor2}; 3=mixed/neutral; 4={anchor4}; 5={anchor5}.
TEXT: "{document}"
Does the text express a stance on {CONSTRUCT_NAME}? If NOT/unclear -> "absent". If yes -> score 1-5.
Return JSON {"score": "1"-"5" or "absent"}.

PL:
KONSTRUKT: {CONSTRUCT_NAME_PL}.
DEFINICJA: {DEFINITION_PL}
SKALA: 1={anchor1}; 2={anchor2}; 3=mieszana/neutralna; 4={anchor4}; 5={anchor5}.
TEKST: "{document}"
Czy tekst wyraża postawę wobec konstruktu {CONSTRUCT_NAME_PL}? Jeśli NIE/niejasne -> "absent". Jeśli TAK -> ocena 1-5.
Zwróć JSON {"score": "1"-"5" lub "absent"}.
```

## Validation step (run before reading any path coefficient)

For every document with a numeric score, correlate the LLM score against the unit's ground-truth
rating on the same construct (Example 1: construction-true persona rating; Example 2: the panel
Likert item). Report Pearson *r*, Spearman *ρ*, quadratic-weighted Cohen's κ (ordinal agreement),
exact accuracy, and the share mapped to *absent* (NA). Only if validation is adequate are the path
coefficients reported (Pangakis et al., 2023; Törnberg, 2024). See `supplement/m4_validation.md`.

## M5 — frontier placeholder

The identical system prompt, user template, schema, temperature, and validation pipeline are wired
behind `RUN_FRONTIER` (default `FALSE`). When the author sets it `TRUE` and supplies a frontier model
string (e.g. a Claude Opus model), the M5 rows fill from the same code path. This step is deferred
because it is the only one that incurs API cost. **TODO(author):** set `RUN_FRONTIER=TRUE`, choose
model, budget ≈ (n_docs) requests × per-token cost.
