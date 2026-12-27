"""Generate chain-of-thought explanations via Groq API (free tier).

Unlike generate_explanations.py (local teacher, answer-first), this script:
  - calls Groq's OpenAI-compatible API (llama-3.3-70b / gpt-oss-120b)
  - asks for WORKED REASONING FIRST, then the final answer
  - writes output as:  Explanation: <reasoning>\\n\\nCorrect Answer: X. <option>

Runs on CPU/laptop — no GPU needed. Resumable, rate-limit aware.

Usage:
    python src/generate_explanations_cot.py \
        --data data/processed/train.jsonl \
        --out data/processed/train_cot.jsonl \
        --subjects mathematics,physics,chemistry

Env: GROQ_API_KEY in .env or environment.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

# Groq model — strong free reasoner. Alternatives: "qwen/qwen3.8-27b", "openai/gpt-oss-20b"
DEFAULT_MODEL = "openai/gpt-oss-120b"
API_URL = "https://api.groq.com/openai/v1/chat/completions"

PROMPT = """You are an expert teacher for Nigerian exams (JAMB/WAEC/NECO).

Question and correct answer:
{body}

Write a worked solution: show the reasoning STEPS first (formulas, substitutions,
key facts), THEN state the final answer. Requirements:
- 3-6 sentences of genuine reasoning, plain text, no markdown
- Reasoning must actually lead to the given correct answer
- End with: "Correct Answer: <LETTER>. <option text>"
- Do NOT restate the question"""


def load_env() -> None:
    env = Path(".env")
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def groq_chat(api_key: str, model: str, prompt: str,
              max_retries: int = 5) -> str:
    import urllib.request

    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.3,
        "max_tokens": 600,
    }).encode()

    for attempt in range(max_retries):
        req = urllib.request.Request(
            API_URL, data=payload,
            headers={"Authorization": f"Bearer {api_key}",
                     "Content-Type": "application/json",
                     "User-Agent": "Mozilla/5.0"})  # Cloudflare blocks default urllib UA
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.loads(r.read())
            return data["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as e:
            body = e.read().decode()[:300]
            if e.code == 429:  # rate limit — back off
                wait = 20 * (attempt + 1)
                print(f"    rate-limited, waiting {wait}s")
                time.sleep(wait)
                continue
            if attempt == max_retries - 1:
                print(f"    API error {e.code}: {body}")
                return ""
            time.sleep(5 * (attempt + 1))
        except Exception as e:
            if attempt == max_retries - 1:
                print(f"    request failed: {e}")
                return ""
            time.sleep(5 * (attempt + 1))
    return ""


def parse_cot_response(text: str, gold_output: str) -> str:
    """Split teacher response into reasoning + answer; rebuild output field."""
    text = re.sub(r"\s+", " ", text).strip()[:1500]
    if not text:
        return gold_output

    # find the answer letter the teacher landed on
    m = re.search(r"Correct Answer:\s*([A-J])", text)
    # keep gold answer authoritative — replace teacher's letter with gold
    gold_letter = re.search(r"Correct Answer:\s*([A-J])", gold_output)
    gold_letter = gold_letter.group(1) if gold_letter else None

    # extract reasoning = everything before 'Correct Answer:'
    reasoning = re.split(r"Correct Answer:", text)[0].strip()
    reasoning = re.sub(r"^(here'?s|sure|explanation:?|solution:?)\s*[:.\-]*\s*",
                       "", reasoning, flags=re.I).strip()
    reasoning = reasoning[:800]

    if not reasoning or not gold_letter:
        return gold_output

    # rebuild: reasoning first, then gold answer line
    gold_line = gold_output.strip().split("\n")[0]
    return f"Explanation: {reasoning}\n\n{gold_line}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--subjects", default="mathematics,physics,chemistry")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--rpm", type=float, default=25.0,
                   help="max requests per minute (Groq free ~30)")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    load_env()
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        sys.exit("GROQ_API_KEY not set — put it in .env or environment")

    subjects = [s.strip().lower() for s in args.subjects.split(",") if s.strip()]

    def needs_cot(ex: dict) -> bool:
        if not subjects:
            return True  # empty --subjects = all rows
        inst = ex.get("instruction", "").lower()
        return any(f"{s} question" in inst for s in subjects)

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8")]
    targets = [ex for ex in rows if needs_cot(ex)]
    passthrough = [ex for ex in rows if not needs_cot(ex)]
    print(f"Subjects {subjects}: {len(targets)} to explain via API, "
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

    with out_path.open("a", encoding="utf-8") as fh:
        if done == 0 and not (args.resume and out_existed):
            for ex in passthrough:
                fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
            fh.flush()

        for i, ex in enumerate(targets):
            body = f"{ex['instruction']}\n\n{ex.get('input','')}\n\n{ex['output']}"
            prompt = PROMPT.format(body=body)

            # rate limit
            elapsed = time.time() - last_call
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)
            last_call = time.time()

            resp = groq_chat(api_key, args.model, prompt)
            new_output = parse_cot_response(resp, ex["output"])

            ex = dict(ex)
            ex["output"] = new_output
            fh.write(json.dumps(ex, ensure_ascii=False) + "\n")

            if (i + 1) % 25 == 0:
                fh.flush()
                print(f"  {done + i + 1}/{done + len(targets)} "
                      f"({100*(done+i+1)/(done+len(targets)):.0f}%)")

    print(f"Done -> {out_path}")


if __name__ == "__main__":
    sys.exit(main())
