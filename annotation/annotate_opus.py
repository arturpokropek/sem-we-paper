#!/usr/bin/env python3
# Paper guide: Appendix G.3; M5
# Purpose: Reuse M4 sampling and prompts for concurrent frontier-model calls with resumable output.
# Inputs / outputs: Requires ANTHROPIC_API_KEY and survey text; writes output/annotation/.

"""
M5 — frontier LLM annotation (Claude Opus) for Study 1 (synthetic) and Study 3 (Polish).
Reuses M4 sampling and the prompt/codebook from annotate_llm. The prompt requests
JSON. Scores are extracted from returned text. Calls are concurrent and resumable.
This script does not annotate the Study 4 Twitter corpus.

Usage:  python annotation/annotate_opus.py --smoke
        python annotation/annotate_opus.py
"""
import csv, json, os, sys, re, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv
import anthropic
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import annotate_llm as A                      # reuse sampling, prompt, SYS, maps

load_dotenv()
MODEL = "claude-opus-4-8"                      # frontier; same prompt as gemma M4
client = anthropic.Anthropic()
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
WORKERS = 8
_lock = threading.Lock()

# Extract the requested score from response text; return an empty score when
# no directional rating is parsed or all retries fail.
def ann_opus(con, lang, text, retries=4):
    prompt = A.build_prompt(con, lang, text[:1500])
    for k in range(retries):
        try:
            r = client.messages.create(model=MODEL, max_tokens=30,
                                       system=A.SYS[lang],
                                       messages=[{"role": "user", "content": prompt}])
            raw = r.content[0].text.strip()
            m = re.search(r'"score"\s*:\s*"?(absent|uncertain|[1-5])', raw, re.I) or re.search(r'\b([1-5])\b', raw)
            s = m.group(1).lower() if m else ""
            return (int(s) if s in {"1","2","3","4","5"} else ""), raw[:60]
        except Exception as e:
            if k == retries - 1:
                return "", f"ERR:{type(e).__name__}"
            import time; time.sleep(3 * (k + 1))

def load_done(path):
    d = set()
    if os.path.exists(path):
        for row in csv.DictReader(open(path, encoding="utf-8")):
            d.add((row["person_id"], row["topic"]))
    return d

def run(rows, lang, out, smoke=False):
    done = load_done(out); new = not os.path.exists(out)
    f = open(out, "a", newline="", encoding="utf-8"); w = csv.writer(f)
    if new: w.writerow(["person_id","topic","construct","lang","score","truth","raw"])
    todo = [r for r in rows if (r["person_id"], r["topic"]) not in done]
    if smoke: todo = todo[:2]
    def job(r):
        con = A.TOPIC2CON[r["topic"]]
        sc, raw = ann_opus(con, lang, r["tweet"])
        return r, con, sc, raw
    n = 0; tot = len(todo)
    with ThreadPoolExecutor(max_workers=(2 if smoke else WORKERS)) as ex:
        for fut in as_completed([ex.submit(job, r) for r in todo]):
            r, con, sc, raw = fut.result()
            truth = r.get(A.CON2TRUTH[con], "")
            with _lock:
                w.writerow([r["person_id"], r["topic"], con, lang, sc, truth, raw]); f.flush()
            n += 1
            if smoke: print(f"  {r['topic']:>4} con={con} score={sc!r} truth={truth} :: {r['tweet'][:50]}")
            elif n % 100 == 0: print(f"  {out}: {n}/{tot}", flush=True)
    f.close(); print(f"DONE {out}: +{n} (had {len(done)})")

GENERATED = os.path.join(ROOT, "output", "annotation")
os.makedirs(GENERATED, exist_ok=True)

if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    ex1 = A.sample_ex1()
    ex2 = A.read_csv(os.path.join(ROOT, "study2_polish", "data", "survey2_grupa1_long.csv"))
    if smoke:
        print("SMOKE EX1 (Opus):"); run(ex1, "en", os.path.join(GENERATED, "smoke_opus_ex1.csv"), True)
        print("SMOKE EX2 (Opus):"); run(ex2, "pl", os.path.join(GENERATED, "smoke_opus_ex2.csv"), True)
    else:
        print(f"EX1 {len(ex1)} docs"); run(ex1, "en", os.path.join(GENERATED, "scores_example1_opus.csv"))
        print(f"EX2 {len(ex2)} docs"); run(ex2, "pl", os.path.join(GENERATED, "scores_example2_opus.csv"))
        print("ALL DONE")
