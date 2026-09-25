# Human annotation instrument — Twitter (Example 3)

Verbatim coding instruction used by **human annotators** for the real-Twitter corpus (Example 3).
Source: NCN grant *"Laboratorium Cyfrowych Nauk Społecznych"* (UMO-2020/38/E/HS6/00302; PI: Artur
Pokropek). These human ratings serve in the paper as (a) a **gold-standard benchmark** for validating
the LLM topic-presence + stance annotation, and (b) an **additional model** in the comparison
("Human annotation → regression"), alongside M1–M6.

> **Status:** Example 3 is a **placeholder** in the current manuscript versions. The corpus and human
> annotations exist (collected under the grant); the SEM-WE / M1–M6 / LLM-annotation / human-annotation
> analyses on this corpus are deferred to the revised manuscript. See `manuscript_base.md` §8.

---

## 1. Cele anotacji

Oznaczenie, czy dany tweet odnosi się do jednego lub więcej tematów (**pytanie główne**):
**imigracja, zaufanie, klimat, zdrowie, sprawczość, naukowcy, szczepionki** (wielokrotny wybór; „Inne",
jeśli żaden temat nie pasuje).

Dla każdego wykrytego tematu — **pytanie pomocnicze** o intencję/postawę nadawcy:
- **popiera / ufa / uznaje / pozytywnie ocenia** — autor wyraża własne poparcie/zaufanie/pozytywną ocenę;
- **jest przeciwny / nie ufa / negatywnie ocenia / zaprzecza** — autor wyraża sprzeciw/brak zaufania/negatywną ocenę;
- **inni ludzie popierają / inni ludzie sprzeciwiają się** — autor opisuje stanowisko innych bez jednoznacznego własnego;
- **Nie dotyczy / trudno powiedzieć** — neutralny, niejasny lub czysto informacyjny (dane, cytat, statystyka bez oceny).

Zasady: w przypadku **ironii/sarkazmu kodujemy intencję autora, nie dosłowny tekst**; tweet może
dotyczyć wielu tematów naraz; liczy się **treść i sens**, nie pojedyncze słowa-klucze.

## 2. Definicje tematów

- **A) Zdrowie fizyczne i samopoczucie** — kondycja fizyczna/psychiczna/samopoczucie (choroby, leczenie,
  ból, zmęczenie, dobry stan), zdrowie innych osób/grup, system ochrony zdrowia. *Nie:* ogólne metafory
  („boli mnie Polska"), chyba że wprost o zdrowiu.
- **B) Zaufanie do nieznajomych** — ufanie/nieufanie obcym ludziom, społeczeństwu, przypadkowym osobom;
  wypowiedzi, że inni (społeczeństwo, naród, grupa) ufają/nie ufają nieznajomym. *Nie:* zaufanie do
  instytucji, polityków, naukowców, szczepionek (osobne kategorie).
- **C) Klimat** — zmiany klimatyczne, globalne ocieplenie, kryzys klimatyczny; ochrona środowiska (CO₂,
  OZE, ślad węglowy); działania jednostek/grup wobec zmian klimatu. *Nie:* czysto ekologiczne bez
  kontekstu klimatycznego, chyba że wyraźnie powiązane.
- **D) Sprawczość (wpływ na politykę w Polsce)** — wpływ jednostki/społeczeństwa na politykę w Polsce;
  ocena, że ma się (lub nie) możliwość zmiany/działania wobec władzy/decyzji politycznych. *Nie:* wpływ
  na życie prywatne.
- **E) Imigracja** — przyjmowanie obcokrajowców/migrantów/uchodźców/pracowników z zagranicy w Polsce/UE;
  ocena (poz./neg.) imigracji; polityka migracyjna PL/UE. *Nie:* emigracja Polaków za granicę, chyba że
  zestawiona z imigracją do Polski.
- **F) Szczepionki** — szczepienia/szczepionki (COVID-19, grypa, odra); ocena bezpieczeństwa/skuteczności/
  sensu szczepień; polityka szczepień, doświadczenia. *Nie:* „zaszczepić się" w przenośni.
- **G) Nauka i naukowcy** — rola/działania/wiarygodność naukowców; badania, odkrycia, wiedza naukowa;
  zaufanie lub brak zaufania do świata nauki. *Nie:* nauka w sensie szkolnym.

## 3. Przykłady (skrót)

| Tweet (skrót) | Temat | Pytanie pomocnicze |
|---|---|---|
| „…30 lat szczepię się co roku na grypę i nie choruję" | Zdrowie; Szczepionki | dobry stan; ma zaufanie |
| „Podpisujcie i udostępniajcie… Powstrzymajmy wytyczne…" | Sprawczość | inni ludzie mają możliwość wpływu |
| „…Rośnie przestępczość imigrantów… zrobimy to samo co w Niemczech…" | Imigracja | jest przeciwny migracji |
| „o kurwa migracje w dolnej wardze… 🤢" | (Imigracja) | ocena i reakcje emocjonalne |

## 4. Mapping to SEM-WE constructs (Example 3)

The grant scheme is richer (7 topics, four-way stance including reported third-party stance). For the
SEM-WE structural model `TV ~ PE + AM`, the relevant topic→construct map is:
**klimat → PE**, **imigracja → AM**, **szczepionki → TV** (with **zaufanie/naukowcy/zdrowie/sprawczość**
available as auxiliary constructs / robustness). The four-way stance collapses to a signed scale
(popiera = +, przeciwny = −, „inni ludzie…" = third-party/excluded from own-stance, „nie dotyczy" = NA),
giving a per-tweet, per-construct value that aggregates to the user level — the unsegmented-corpus
design noted for the LLM annotator in `annotation/codebook.md`.
