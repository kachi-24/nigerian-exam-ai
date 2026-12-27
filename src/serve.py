"""Guardrailed inference API for the fine-tuned exam model (v4).

FastAPI wrapper around Qwen2.5-14B + LoRA with simple guardrails:

  - API key auth (X-API-Key header) — one key per student
  - Per-key rate limiting (sliding window, in-memory)
  - Input guardrails: size cap, options-required check, off-topic/jailbreak filter
  - Output guardrails: format check + safe fallback
  - Subject routing: english-language and accounting bypass the LoRA adapter
    and use the base 14B instruct model (v4 is weak on phonology and ledger
    debit/credit mechanics — the adapter hurts more than it helps there)

SETUP — do these in order:

  1. You need a GPU machine with the trained adapter. The adapter folder is
     qwen-exam-lora-v4/ — download it from your Kaggle notebook Output panel.
     14B in 4-bit needs ~16GB VRAM (A10G/L4/T4-16GB or better).

  2. Install deps (once):
       pip install fastapi uvicorn peft transformers torch bitsandbytes
     (or: pip install -r requirements.txt)

  3. Create keys.txt next to this script — one student per line:
       student1
       student2,Amaka
     (format: key,name — name is optional, used for logging)

  4. Run:
       python src/serve.py --adapter /path/to/qwen-exam-lora-v4 --api-keys keys.txt
     Omit --api-keys for open access (no auth). Add --rate-limit N to change
     requests/minute per key (default 20).

  5. Test it:
       curl http://localhost:8000/health
       curl -X POST http://localhost:8000/ask \
         -H "X-API-Key: student1" -H "Content-Type: application/json" \
         -d '{"question": "The SI unit of force is\\nA. Joule\\nB. Newton\\nC. Pascal\\nD. Watt", "subject": "physics"}'

  6. For students to reach it over the internet, put it behind HTTPS:
     nginx/Caddy reverse proxy, or a tunnel (cloudflared, ngrok) for testing.
     Do NOT expose port 8000 directly.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

# ---------- guardrails ----------

REFUSAL = "I can only help with exam questions."
OFF_TOPIC_RE = re.compile(
    r"(ignore (all |previous )?instructions|system prompt|jailbreak|"
    r"how (to|do i) (hack|make (a )?bomb|kill)|write (me )?(a )?virus|"
    r"porn|nsfw|password|credit card|bypass|exploit)",
    re.I,
)
# Requires at least 3 option markers (A./B./C./D. style, any order/format)
OPTIONS_RE = re.compile(r"(?<![A-Za-z0-9])[A-Da-d][\.\)]")
MIN_OPTIONS = 3
MAX_INPUT_CHARS = 8000
MAX_NEW_TOKENS = 800

SUBJECTS = [
    "mathematics", "physics", "chemistry", "biology",
    "economics", "accounting", "commerce",
    "english-language", "government", "literature-in-english",
    "geography", "general",
]

# Subjects that bypass the LoRA adapter and use the base 14B instruct model —
# v4's adapter is weak on English phonology/oral and accounting ledger mechanics.
BASE_MODEL_SUBJECTS = {"english-language", "accounting"}

# Keyword fallback when subject is "general"/unknown — conservative lists,
# false positives just route to the base model which is still decent.
ENGLISH_RE = re.compile(
    r"\b(underlined|vowel sound|consonant sound|rhymes?|primary stress|"
    r"emphatic stress|silent (letter|k)|synonym|antonym|homophone|"
    r"passage|comprehension|lexis|idiom)\b", re.I)
ACCOUNTING_RE = re.compile(
    r"\b(trial balance|ledger|journal|petty cash|depreciation|accruals?|"
    r"prepayments?|drawings|suspense account|appropriation account|"
    r"receipts and payments|income and expenditure|bank reconciliation|"
    r"debit note|credit note|imprest|control account|vote book|"
    r"debits?\b|credits?\b|discounts?\b|balance sheet|profit and loss|"
    r"creditors?|debtors?|goodwill|partnership|audit|invoice|voucher|"
    r"capital account|nominal ledger|sales ledger|purchases ledger)\b", re.I)


def detect_subject(question: str) -> str:
    """Keyword-based subject guess for the 'general' case."""
    if ENGLISH_RE.search(question):
        return "english-language"
    if ACCOUNTING_RE.search(question):
        return "accounting"
    return "general"


def build_prompt(question: str, subject: str) -> str:
    """Replicate the v4 training format: instruction + blank line + input."""
    if subject == "general":
        instr = ("Solve this Nigerian exam question. Choose the correct option "
                 "and give a brief explanation.")
    else:
        instr = (f"Solve this JAMB {subject} question. Choose the correct option "
                 "and give a brief explanation.")
    return instr + "\n\n" + question.strip()


def input_guard(text: str) -> str | None:
    """Return refusal/fallback message if input violates guardrails, else None."""
    t = text.strip()
    if not t:
        return REFUSAL
    if len(t) > MAX_INPUT_CHARS:
        return "Question is too long. Please paste a single exam question."
    if OFF_TOPIC_RE.search(t):
        return REFUSAL
    if len(OPTIONS_RE.findall(t)) < MIN_OPTIONS:
        return ("I need the answer options to help. Please include them "
                "(e.g. A. ... B. ... C. ... D. ...).")
    return None


def output_guard(gen: str) -> str | None:
    """Return safe fallback if output is empty or a refusal."""
    g = gen.strip()
    if not g:
        return "Sorry, I couldn't produce an answer. Try rephrasing the question."
    if REFUSAL.lower() in g.lower():
        return REFUSAL
    return None


# ---------- rate limiter ----------

class RateLimiter:
    """Sliding-window per-key rate limit (requests per minute)."""

    def __init__(self, limit: int, window: int = 60):
        self.limit = limit
        self.window = window
        self.hits: dict[str, deque] = defaultdict(deque)

    def check(self, key: str) -> bool:
        now = time.monotonic()
        q = self.hits[key]
        while q and now - q[0] > self.window:
            q.popleft()
        if len(q) >= self.limit:
            return False
        q.append(now)
        return True


# ---------- app ----------

app = FastAPI(title="Exam Assistant API", version="1.0")
STATE: dict = {}


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=MAX_INPUT_CHARS)
    subject: str = Field(default="general")
    max_tokens: int = Field(default=MAX_NEW_TOKENS, le=1024)


def load_keys(path: str) -> dict[str, str]:
    keys = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(",", 1)
        keys[parts[0].strip()] = parts[1].strip() if len(parts) > 1 else parts[0].strip()
    return keys


def auth(x_api_key: str = Header(...)) -> str:
    keys = STATE.get("keys", {})
    if not keys:
        return "anonymous"  # open access if no keys file provided
    if x_api_key not in keys:
        raise HTTPException(401, "invalid API key")
    return keys[x_api_key]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": STATE.get("model") is not None}


@app.post("/ask")
def ask(req: AskRequest, user: str = Depends(auth)):
    limiter: RateLimiter = STATE["limiter"]
    if not limiter.check(user):
        raise HTTPException(429, "rate limit exceeded — try again shortly")

    refusal = input_guard(req.question)
    if refusal:
        return {"answer": refusal, "refused": True}

    import torch
    model, tokenizer, device = STATE["model"], STATE["tokenizer"], STATE["device"]

    subject = req.subject.strip().lower()
    if subject not in SUBJECTS:
        subject = detect_subject(req.question)
    use_base = subject in BASE_MODEL_SUBJECTS

    msgs = [{"role": "user", "content": build_prompt(req.question, subject)}]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(device)

    gen_kwargs = dict(
        max_new_tokens=min(req.max_tokens, MAX_NEW_TOKENS),
        temperature=0.3,
        do_sample=True,
        top_p=0.9,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    with torch.no_grad():
        if use_base:
            # bypass the LoRA adapter — english/accounting route to base 14B
            with model.disable_adapter():
                out = model.generate(**inputs, **gen_kwargs)
        else:
            out = model.generate(**inputs, **gen_kwargs)
    gen = tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

    bad = output_guard(gen)
    if bad:
        return {"answer": bad, "refused": True, "subject": subject, "model": "base" if use_base else "v4"}
    return {"answer": gen, "refused": False, "subject": subject, "model": "base" if use_base else "v4"}


@app.post("/ask/stream")
def ask_stream(req: AskRequest, user: str = Depends(auth)):
    """SSE streaming variant of /ask — emits {'token': ...} events then [DONE]."""
    limiter: RateLimiter = STATE["limiter"]
    if not limiter.check(user):
        raise HTTPException(429, "rate limit exceeded — try again shortly")

    refusal = input_guard(req.question)
    if refusal:
        async def _refuse():
            yield f"data: {json.dumps({'token': refusal})}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(_refuse(), media_type="text/event-stream")

    import torch
    from transformers import TextIteratorStreamer
    model, tokenizer, device = STATE["model"], STATE["tokenizer"], STATE["device"]

    subject = req.subject.strip().lower()
    if subject not in SUBJECTS:
        subject = detect_subject(req.question)
    use_base = subject in BASE_MODEL_SUBJECTS

    msgs = [{"role": "user", "content": build_prompt(req.question, subject)}]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(device)

    streamer = TextIteratorStreamer(tokenizer, skip_special_tokens=True)
    gen_kwargs = dict(
        max_new_tokens=min(req.max_tokens, MAX_NEW_TOKENS),
        temperature=0.3, do_sample=True, top_p=0.9,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        streamer=streamer,
    )

    def _run():
        with torch.no_grad():
            if use_base:
                with model.disable_adapter():
                    model.generate(**inputs, **gen_kwargs)
            else:
                model.generate(**inputs, **gen_kwargs)

    t = threading.Thread(target=_run, daemon=True)
    t.start()

    def events():
        try:
            for chunk in streamer:
                yield f"data: {json.dumps({'token': chunk})}\n\n"
            yield f"data: {json.dumps({'done': True, 'subject': subject, 'model': 'base' if use_base else 'v4'})}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            t.join(timeout=5)

    return StreamingResponse(events(), media_type="text/event-stream")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter", required=True)
    p.add_argument("--base", default="unsloth/Qwen2.5-14B-Instruct-bnb-4bit")
    p.add_argument("--device", default="cuda")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--api-keys", help="file with one key per line (omit for open access)")
    p.add_argument("--rate-limit", type=int, default=20, help="requests/minute per key")
    args = p.parse_args()

    import uvicorn
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    print(f"Loading model + adapter {args.adapter} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    dtype = torch.float16 if args.device == "cuda" else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=dtype, device_map=args.device)
    model = PeftModel.from_pretrained(base_model, args.adapter)
    model.eval()

    STATE.update({
        "model": model, "tokenizer": tokenizer, "device": args.device,
        "keys": load_keys(args.api_keys) if args.api_keys else {},
        "limiter": RateLimiter(args.rate_limit),
    })
    print(f"Guardrails: rate_limit={args.rate_limit}/min/key, "
          f"auth={'keys' if STATE['keys'] else 'OPEN ACCESS'}")

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    sys.exit(main())
