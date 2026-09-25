#!/usr/bin/env python3
# Paper guide: Appendix G.1 and G.3; M4
# Purpose: Build anchored prompts, call local Ollama, checkpoint scores and optionally score all three X constructs.
# Inputs / outputs: Synthetic/survey modes write to output/annotation/; X modes use twitter_analysis/ files.

"""
M4 — LLM annotation -> regression baseline (LOCAL, REAL RUN).

Reads the corpora, samples documents, asks a LOCAL Ollama model to rate each
document on the ONE construct it is about (topic-matched; see annotation/codebook.md),
temperature 0, strict JSON schema. Checkpointed/resumable.

M5 (frontier) is intentionally NOT run here: RUN_FRONTIER stays False (see codebook).

Outputs:
  annotation/scores_example1.csv   person_id, topic, construct, lang, score, truth, raw
  annotation/scores_example2.csv
  annotation/run_meta.json         model, version digest, params, counts
Usage:
  python annotation/annotate_llm.py            # full sampled run (resumable)
  python annotation/annotate_llm.py --smoke    # 6 docs only, prints results
"""
import csv, json, sys, time, os, random, re, urllib.request, subprocess, hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

# ---- config ----------------------------------------------------------------
MODEL          = "gemma4:26b"     # detected via `ollama list`; largest installed Gemma
OLLAMA_URL     = "http://localhost:11434/api/generate"
TEMPERATURE    = 0
N_PERSONS_EX1  = 1500             # stratified by the 28 profile types (~54 each)
SEED           = 42
HERE           = os.path.dirname(os.path.abspath(__file__))
ROOT           = os.path.dirname(HERE)
RUN_FRONTIER   = False            # Frontier annotation is handled by annotate_opus.py

SCHEMA = {"type": "object",
          "properties": {"score": {"type": "string",
                                    "enum": ["1", "2", "3", "4", "5", "absent"]}},
          "required": ["score"]}

SYS = {
 "en": ("You are an expert annotator of attitudes expressed in short social-media texts. "
        "Rate ONLY the construct you are asked about. FIRST decide whether the text actually "
        "expresses a stance on that construct. If the construct is NOT addressed in the text, or "
        "the author's stance on it is genuinely unclear, output \"absent\" (missing data). "
        "Otherwise judge the AUTHOR's STANCE — not how much the text talks about the topic — and "
        "give a 1-5 score."),
 "pl": ("Jestes ekspertem-anotatorem postaw wyrazanych w krotkich tekstach z mediow "
        "spolecznosciowych. Oceniaj WYLACZNIE wskazany konstrukt. NAJPIERW zdecyduj, czy tekst "
        "rzeczywiscie wyraza postawe wobec tego konstruktu. Jesli konstrukt NIE jest poruszany w "
        "tekscie lub postawa autora jest niejasna, zwroc \"absent\" (brak danych). W przeciwnym "
        "razie ocen POSTAWE autora (nie to, jak duzo tekst mowi o temacie) w skali 1-5."),
}

# construct metadata: name, definition, anchors {1,2,4,5}; per language
C = {
 "TV": {"en": ("TRUST IN VACCINES",
        "endorsement of vaccine safety/efficacy and of vaccinating; distrust = framing vaccines as unsafe, experimental, coerced, or driven by hidden interests.",
        "strongly distrusting", "somewhat distrusting", "somewhat trusting", "strongly trusting"),
        "pl": ("ZAUFANIE DO SZCZEPIONEK",
        "poparcie dla bezpieczenstwa/skutecznosci szczepionek i szczepienia sie; nieufnosc = szczepionki jako niebezpieczne, eksperymentalne, przymusowe lub sterowane ukrytymi interesami.",
        "silnie nieufny", "raczej nieufny", "raczej ufajacy", "silnie ufajacy")},
 "PE": {"en": ("PRO-ENVIRONMENTAL CONCERN",
        "endorsement of climate action, renewables, sustainability, and the seriousness of climate change; negative pole frames it as hysteria, a scam, an elite/green agenda, or economically harmful.",
        "strongly dismissive (hoax/scam)", "somewhat dismissive", "somewhat concerned", "strongly pro-environmental"),
        "pl": ("POSTAWA PROEKOLOGICZNA",
        "poparcie dla dzialan klimatycznych, OZE, zrownowazonego rozwoju i powagi zmian klimatu; biegun negatywny przedstawia to jako histerie, oszustwo, agende elit lub szkode gospodarcza.",
        "silnie lekcewazacy (oszustwo)", "raczej lekcewazacy", "raczej zatroskany", "silnie proekologiczny")},
 "AM": {"en": ("ACCEPTANCE OF MIGRATION",
        "welcoming attitude toward immigrants/refugees and valuing diversity; negative pole frames migration as a threat to security, sovereignty, culture, or economy.",
        "strongly rejecting (threat/borders)", "somewhat rejecting", "somewhat accepting", "strongly accepting"),
        "pl": ("AKCEPTACJA MIGRACJI",
        "przychylna postawa wobec imigrantow/uchodzcow i docenianie roznorodnosci; biegun negatywny przedstawia migracje jako zagrozenie dla bezpieczenstwa, suwerennosci, kultury lub gospodarki.",
        "silnie odrzucajacy (zagrozenie/granice)", "raczej odrzucajacy", "raczej akceptujacy", "silnie akceptujacy")},
}

TOPIC2CON = {"env": "PE", "pe": "PE", "mig": "AM", "am": "AM", "vax": "TV", "tv": "TV"}
CON2TRUTH = {"PE": "pro_env", "AM": "accept_mig", "TV": "trust_vaccines"}


def build_prompt(con, lang, text):
    name, defn, a1, a2, a4, a5 = C[con][lang]
    if lang == "pl":
        return (f"KONSTRUKT: {name}.\nDEFINICJA: {defn}\n"
                f"SKALA: 1={a1}; 2={a2}; 3=mieszana/neutralna; 4={a4}; 5={a5}.\n"
                f'TEKST: "{text}"\nCzy tekst wyraza postawe wobec konstruktu {name}? '
                f'Jesli NIE/niejasne -> "absent". Jesli TAK -> ocena 1-5.\n'
                f'Zwroc JSON {{"score": "1"-"5" lub "absent"}}.')
    return (f"CONSTRUCT: {name}.\nDEFINITION: {defn}\n"
            f"SCALE: 1={a1}; 2={a2}; 3=mixed/neutral; 4={a4}; 5={a5}.\n"
            f'TEXT: "{text}"\nDoes the text express a stance on {name}? '
            f'If NOT/unclear -> "absent". If yes -> score 1-5.\n'
            f'Return JSON {{"score": "1"-"5" or "absent"}}.')


def annotate(con, lang, text, retries=3):
    body = {"model": MODEL, "system": SYS[lang], "prompt": build_prompt(con, lang, text),
            "stream": False, "format": SCHEMA,
            "options": {"temperature": TEMPERATURE, "num_predict": 30}}
    data = json.dumps(body).encode()
    for k in range(retries):
        try:
            req = urllib.request.Request(OLLAMA_URL, data=data,
                                         headers={"Content-Type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=300))
            raw = (r.get("response") or "").strip()
            # Robust parse: gemma4 sometimes appends a special token (e.g. <|tool_response>)
            # AFTER valid JSON, which breaks json.loads. Extract the score directly.
            s = None
            try:
                s = json.loads(raw).get("score")          # clean case
            except Exception:
                m = re.search(r'"score"\s*:\s*"?(absent|uncertain|[1-5])', raw, re.I)  # JSON + trailing junk
                if m:
                    s = m.group(1)
                else:
                    m = re.search(r'\b([1-5])\b', raw)     # bare digit fallback
                    s = m.group(1) if m else raw
            s = str(s).strip().strip('"').lower()
            score = int(s) if s in {"1", "2", "3", "4", "5"} else ""   # "" == uncertain/NA
            return score, raw
        except Exception as e:
            if k == retries - 1:
                return "", f"ERR:{e}"
            time.sleep(2)


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter=";"))


# Sampling is balanced across profile types, keeping all three posts for each
# selected persona. Preserve this unit when comparing M4 with M5.
def sample_ex1():
    rows = read_csv(os.path.join(ROOT, "study1_synthetic", "data", "tweets_v11.csv"))
    by_profile = {}
    persons = {}
    for r in rows:
        persons.setdefault(r["person_id"], r["profile"])
    for pid, prof in persons.items():
        by_profile.setdefault(prof, []).append(pid)
    rng = random.Random(SEED)
    per = max(1, round(N_PERSONS_EX1 / len(by_profile)))
    keep = set()
    for prof, pids in by_profile.items():
        pids = sorted(pids); rng.shuffle(pids)
        keep.update(pids[:per])
    return [r for r in rows if r["person_id"] in keep]


def load_done(path):
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                done.add((row["person_id"], row["topic"]))
    return done


def run(rows, lang, out_path, smoke=False):
    done = load_done(out_path)
    new = not os.path.exists(out_path)
    f = open(out_path, "a", newline="", encoding="utf-8")
    w = csv.writer(f)
    if new:
        w.writerow(["person_id", "topic", "construct", "lang", "score", "truth", "raw"])
    n, t0 = 0, time.time()
    todo = [r for r in rows if (r["person_id"], r["topic"]) not in done]
    if smoke:
        todo = todo[:6]
    total = len(todo)
    for r in todo:
        con = TOPIC2CON[r["topic"]]
        text = r["tweet"][:1500]
        score, raw = annotate(con, lang, text)
        truth = r.get(CON2TRUTH[con], "")
        w.writerow([r["person_id"], r["topic"], con, lang, score, truth, raw[:60]])
        f.flush()
        n += 1
        if smoke:
            print(f"  {r['topic']:>4} con={con} score={score!r:>5} truth={truth} :: {text[:55]}")
        elif n % 50 == 0:
            rate = (time.time() - t0) / n
            print(f"  {out_path}: {n}/{total}  {rate:.1f}s/doc  ETA {rate*(total-n)/60:.0f}min",
                  flush=True)
    f.close()
    print(f"DONE {out_path}: +{n} new ({len(done)} pre-existing) total docs targeted={len(rows)}")


# ==============================================================================
# Twitter (Example 3) — M4 3-construct presence variant (manuscript App. I)
# Every gold tweet is scored on ALL THREE structural constructs (TV/PE/AM),
# unlike ex1/ex2 which score one topic-matched construct per document.
# ==============================================================================
TWITTER_GOLD    = os.path.join(ROOT, "twitter_analysis", "gold_stance_long.csv")
TWITTER_RAW_OUT = os.path.join(ROOT, "twitter_analysis", "twitter_llm_scores_raw.csv")
TWITTER_FINAL_OUT = os.path.join(ROOT, "twitter_analysis", "twitter_llm.csv")
TWITTER_PKG_OUT = os.path.join(ROOT, "study5_twitter", "data", "twitter_llm.csv")
CONSTRUCTS_TWITTER = ["TV", "PE", "AM"]
MAX_WORKERS_TWITTER = 12   # empirically ~0.8s/call at 12 concurrent vs 2.8s/call sequential (RTX 5080, 16GB)


def tw_hash(text):
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:16]


def load_twitter_gold():
    """Unique (tw_hash, user_id, text) triples from gold_stance_long.csv (dedup by tweet text)."""
    seen = {}
    with open(TWITTER_GOLD, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):   # comma-delimited (default), unlike EN/PL survey files
            text = row["tw"]
            h = tw_hash(text)
            if h not in seen:
                seen[h] = {"tw_hash": h, "user_id": row["user_id"], "tw": text}
    return list(seen.values())


# Resume keys include tweet hash AND construct, because each tweet is queried
# three times in the presence-detection variant.
def load_done_twitter(path):
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                done.add((row["tw_hash"], row["construct"]))
    return done


def _annotate_one_twitter(h, user_id, text, con):
    score, raw = annotate(con, "pl", text[:1500])
    return h, user_id, con, score, raw


def run_twitter(workers=MAX_WORKERS_TWITTER, limit=None, smoke=False):
    """Score every gold tweet on TV/PE/AM via concurrent Ollama calls. Checkpointed/resumable."""
    import threading
    tweets = load_twitter_gold()
    if smoke:
        tweets = tweets[:4]
    elif limit:
        tweets = tweets[:limit]

    out_path = TWITTER_RAW_OUT
    done = load_done_twitter(out_path)
    new = not os.path.exists(out_path)
    f = open(out_path, "a", newline="", encoding="utf-8")
    w = csv.writer(f)
    if new:
        w.writerow(["tw_hash", "user_id", "construct", "score", "raw"])

    tasks = [(tw_hash(t["tw"]), t["user_id"], t["tw"], con)
             for t in tweets for con in CONSTRUCTS_TWITTER
             if (tw_hash(t["tw"]), con) not in done]
    total = len(tasks)
    print(f"twitter M4: {len(tweets):,} unique tweets x {len(CONSTRUCTS_TWITTER)} constructs; "
          f"{total:,} calls to do ({len(done):,} pre-existing), workers={workers}", flush=True)
    if total:
        print(f"  at ~0.5s/call (measured, concurrency={workers}) this is "
              f"~{total * 0.5 / 3600:.1f}h. Progress is checkpointed to {out_path} -- "
              f"safe to Ctrl+C and re-run to resume.", flush=True)

    lock = threading.Lock()
    n, t0 = 0, time.time()
    pbar = tqdm(total=total, unit="call", desc="twitter M4", smoothing=0.1) if (tqdm and not smoke) else None
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_annotate_one_twitter, h, uid, text, con) for h, uid, text, con in tasks]
        for fut in as_completed(futs):
            h, uid, con, score, raw = fut.result()
            with lock:
                w.writerow([h, uid, con, score, raw[:60]])
                f.flush()
                n += 1
                if smoke:
                    print(f"  {con:>2} user={uid} score={score!r:>5} :: {raw[:60]}")
                elif pbar is not None:
                    rate = (time.time() - t0) / n
                    pbar.set_postfix_str(f"{rate:.2f}s/call")
                    pbar.update(1)
                elif n % 100 == 0:
                    rate = (time.time() - t0) / n
                    print(f"  twitter: {n}/{total}  {rate:.2f}s/call  ETA {rate * (total - n) / 60:.0f}min",
                          flush=True)
    if pbar is not None:
        pbar.close()
    f.close()
    print(f"DONE twitter raw scores: +{n} new ({len(done)} pre-existing) total_calls_targeted="
          f"{total + len(done)}")


def finalize_twitter():
    """
    Map raw 1-5/absent scores -> signed stance (sign(score-3): 1,2->-1; 3->0; 4,5->+1),
    drop 'absent' (NA) rows, write twitter_llm.csv (+ study5_twitter package copy).
    """
    if not os.path.exists(TWITTER_RAW_OUT):
        print(f"No raw scores at {TWITTER_RAW_OUT} yet — run --twitter first."); return
    out_rows = []
    n_total = 0
    with open(TWITTER_RAW_OUT, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            n_total += 1
            score = row["score"].strip()
            if score == "":
                continue   # absent / uncertain -> NA, dropped (matches human gold treatment)
            score = int(score)
            stance = (score > 3) - (score < 3)   # sign(score - 3) in {-1, 0, 1}
            out_rows.append((row["user_id"], row["construct"], stance))

    for path in (TWITTER_FINAL_OUT, TWITTER_PKG_OUT):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["user_id", "construct", "stance", "source"])
            for user_id, construct, stance in out_rows:
                w.writerow([user_id, construct, stance, "local"])
    n_absent = n_total - len(out_rows)   
    print(f"twitter_llm.csv written: {len(out_rows)} directional rows, {n_absent} absent/NA dropped "
          f"(of {n_total} scored) -> {TWITTER_FINAL_OUT} (+ {TWITTER_PKG_OUT})")


def write_meta():
    try:
        digest = subprocess.run(["ollama", "show", MODEL], capture_output=True, text=True,
                                timeout=30).stdout
    except Exception:
        digest = "unavailable"
    meta = {"model": MODEL, "temperature": TEMPERATURE, "n_persons_ex1": N_PERSONS_EX1,
            "seed": SEED, "run_frontier": RUN_FRONTIER, "schema": SCHEMA,
            "ollama_show_excerpt": digest[:800]}
    with open(os.path.join(HERE, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def _arg_val(flag, default):
    for i, a in enumerate(sys.argv):
        if a == flag and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return default


GENERATED = os.path.join(ROOT, "output", "annotation")
os.makedirs(GENERATED, exist_ok=True)

if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    if "--twitter-smoke" in sys.argv:
        write_meta()
        print("SMOKE TWITTER:")
        run_twitter(workers=4, smoke=True)
    elif "--twitter" in sys.argv:
        write_meta()
        workers = int(_arg_val("--workers", MAX_WORKERS_TWITTER))
        limit = _arg_val("--limit", None)
        limit = int(limit) if limit else None
        run_twitter(workers=workers, limit=limit)
    elif "--twitter-finalize" in sys.argv:
        finalize_twitter()
    elif smoke:
        write_meta()
        print("SMOKE EX1:")
        run(sample_ex1()[:6], "en", os.path.join(GENERATED, "smoke_ex1.csv"), smoke=True)
        print("SMOKE EX2 (PL):")
        run(read_csv(os.path.join(ROOT, "study2_polish", "data", "survey2_grupa1_long.csv"))[:6], "pl",
            os.path.join(GENERATED, "smoke_ex2.csv"), smoke=True)
    else:
        write_meta()
        ex1 = sample_ex1()
        print(f"EX1 sampled docs: {len(ex1)} ({len(set(r['person_id'] for r in ex1))} personas)")
        run(ex1, "en", os.path.join(GENERATED, "scores_example1.csv"))
        ex2 = read_csv(os.path.join(ROOT, "study2_polish", "data", "survey2_grupa1_long.csv"))
        print(f"EX2 docs: {len(ex2)} ({len(set(r['person_id'] for r in ex2))} respondents)")
        run(ex2, "pl", os.path.join(GENERATED, "scores_example2.csv"))
        print("ALL DONE")
