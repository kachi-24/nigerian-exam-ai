"""Generate chain-of-thought explanations via Gemini API (free tier).

Same goal as generate_explanations_cot.py (Groq) but uses Google's
Generative Language API. Reasoning-first output format:
  Explanation: <worked reasoning>\n\nCorrect Answer: X. <option>

Runs on CPU/laptop — no GPU needed. Resumable, retry/backoff aware.

Usage:
    python src/generate_explanations_gemini.py \
        --data data/processed/train.jsonl \
        --out data/processed/train_cot.jsonl \
        --subjects mathematics,physics,chemistry,biology,economics,accounting,commerce

Env: GEMINI_API_KEY in .env or environment.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path

# Free-tier friendly model; flash-lite has the highest free quota.
# Fallbacks tried in order if the primary is demand-limited (503).
DEFAULT_MODELS = ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite",
                  "gemini-3.8-flash", "gemini-flash-latest"]

PROMPT = """You are an expert teacher for Nigerian exams (JAMB/WAEC/NECO).
Solve this question yourself — do NOT assume any answer.

{body_no_answer}

Requirements:
- Show the reasoning STEPS first (formulas, substitutions, key facts), plain text, no markdown
- 3-6 sentences of genuine reasoning that leads to YOUR answer
- End with exactly: "Correct Answer: <LETTER>. <option text>"
- Do NOT restate the question"""


def load_env() -> None:
    env = Path(".env")
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def gemini_generate(api_key: str, prompt: str,
                    max_retries: int = 6) -> str:
    """Try each model in DEFAULT_MODELS until one responds."""
    body = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"maxOutputTokens": 900, "temperature": 0.3},
    }).encode()

    for model in DEFAULT_MODELS:
        url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
               f"{model}:generateContent?key={api_key}")
        for attempt in range(max_retries):
            req = urllib.request.Request(
                url, data=body,
                headers={"Content-Type": "application/json",
                         "User-Agent": "Mozilla/5.0"})
            try:
                with urllib.request.urlopen(req, timeout=90) as r:
                    data = json.loads(r.read())
                parts = data["candidates"][0]["content"]["parts"]
                return "".join(p.get("text", "") for p in parts).strip()
            except urllib.error.HTTPError as e:
                err = e.read().decode()[:200]
                if e.code == 429:  # quota — try next model / backoff
                    print(f"    {model} quota hit, trying next model")
                    break
                if e.code in (500, 503):  # demand — retry same model
                    time.sleep(15 * (attempt + 1))
                    continue
                print(f"    {model} HTTP {e.code}: {err}")
                break
            except Exception as e:
                if attempt == max_retries - 1:
                    print(f"    {model} failed: {e}")
                    break
                time.sleep(10 * (attempt + 1))
    return ""


def parse_cot_response(text: str, gold_output: str) -> tuple[str, bool]:
    """Return (new_output, verified).

    Keeps the explanation ONLY if the teacher's own answer letter matches the
    gold answer — this filters out bluffed/hallucinated reasoning. On any
    mismatch, truncation, or missing answer, the row keeps its original output.
    """
    text = re.sub(r"\s+", " ", text).strip()[:2000]
    gold_line = gold_output.strip().split("\n")[0]
    gold_m = re.search(r"Correct Answer:\s*([A-J])", gold_output)
    gold_letter = gold_m.group(1) if gold_m else None

    if not text or not gold_letter:
        return gold_output, False

    teacher_m = re.search(r"Correct Answer:\s*([A-J])", text)
    if not teacher_m or teacher_m.group(1) != gold_letter:
        return gold_output, False  # teacher disagrees or didn't answer — no explanation

    reasoning = re.split(r"Correct Answer:", text)[0].strip()
    reasoning = re.sub(r"^(here'?s|sure|explanation:?|solution:?)\s*[:.\-]*\s*",
                       "", reasoning, flags=re.I).strip()
    reasoning = reasoning[:900]

    if len(reasoning) < 40:  # too thin to be a real explanation
        return gold_output, False

    return f"Explanation: {reasoning}\n\n{gold_line}", True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--subjects", default="",
                   help="comma-separated; empty = all rows")
    p.add_argument("--rpm", type=float, default=8.0,
                   help="requests/min — free tier is conservative")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    load_env()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.exit("GEMINI_API_KEY not set — put it in .env or environment")

    subjects = [s.strip().lower() for s in args.subjects.split(",") if s.strip()]

    def needs_cot(ex: dict) -> bool:
        if not subjects:
            return True
        inst = ex.get("instruction", "").lower()
        return any(f"{s} question" in inst for s in subjects)

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8")]
    targets = [ex for ex in rows if needs_cot(ex)]
    passthrough = [ex for ex in rows if not needs_cot(ex)]
    print(f"Subjects {subjects or 'ALL'}: {len(targets)} to explain, "
          f"{len(passthrough)} pass through")

    out_path = Path(args.out)
    out_existed = out_path.exists()
    done = 0
    if args.resume and out_existed:
        done = max(0, sum(1 for _ in out_path.open(encoding="utf-8")) - len(passthrough))
        print(f"Resuming: {done} targets already done")

    targets = targets[done:]
    if not targets:
        print("Nothing to do.")
        return

    min_interval = 60.0 / args.rpm
    last_call = 0.0
    verified = skipped = 0

    with out_path.open("a", encoding="utf-8") as fh:
        if done == 0 and not (args.resume and out_existed):
            for ex in passthrough:
                fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
            fh.flush()

        for i, ex in enumerate(targets):
            # blind prompt: question + options only, NO answer shown
            body = f"{ex['instruction']}\n\n{ex.get('input','')}"
            prompt = PROMPT.format(body_no_answer=body)

            elapsed = time.time() - last_call
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)
            last_call = time.time()

            resp = gemini_generate(api_key, prompt)
            new_output, ok = parse_cot_response(resp, ex["output"])
            verified += ok
            skipped += (not ok)

            ex = dict(ex)
            ex["output"] = new_output
            fh.write(json.dumps(ex, ensure_ascii=False) + "\n")

            if (i + 1) % 25 == 0:
                fh.flush()
                print(f"  {done + i + 1}/{done + len(targets)} "
                      f"({100*(done+i+1)/(done+len(targets)):.0f}%) "
                      f"verified={verified} skipped={skipped}")

    print(f"Done -> {out_path} | verified explanations: {verified}, "
          f"kept bare answers: {skipped}")


if __name__ == "__main__":
    sys.exit(main())
