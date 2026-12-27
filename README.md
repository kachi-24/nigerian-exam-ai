# Nigerian Exam AI

A fine-tuned **Qwen2.5-14B** that solves JAMB, WAEC and NECO past questions —
with worked explanations, not just answer letters.

Built end-to-end: data scraping → cleaning → **teacher-verified chain-of-thought
generation** → LoRA fine-tuning → guarded deployment.

**Live demo:** [nigerian-exam-ai Gradio app](#-try-it) (Kaggle-hosted, share link)

---

## Results

| Version | Base | Val accuracy | Output |
|---|---|---|---|
| v1 | Qwen2.5-7B | ~67% | bare `Correct Answer: X` |
| v2 | Qwen2.5-7B | ~63% | failed retrain — abandoned |
| v3 | Qwen2.5-7B | 64.4% | verified CoT explanations |
| **v4** | **Qwen2.5-14B** | **71.2%** | reasoning-first explanations |

### v4 by subject (hand-scored, ~150 questions)

| Domain | Accuracy | Notes |
|---|---|---|
| Math / physics / chemistry / calculus | **~87%** | genuine step-by-step reasoning |
| Commerce / economics / biology | ~85% | strong concepts + calculations |
| English grammar / vocab | ~75% | good except oral section |
| Accounting — concepts & formulas | ~85% | knows facts cold |
| Accounting — ledger mechanics | ~50% | debit/credit direction errors |
| **English phonology / oral** | **~27%** | **hard ceiling** — see below |

### Documented failure modes (the honest part)

- **English phonology/oral** — text-only models cannot discriminate sounds
  (/ɪ/ vs /iː/, word stress, rhyme). ~27% ≈ chance. Architectural limit,
  not a training gap — verified against the base 14B which fails identically.
- **Accounting ledger direction** — knows concepts but reverses debit/credit
  placement on multi-step problems (~50% on hard batches).
- **Occasionally contradicts itself** — reasoning derives one answer, emits
  another letter (bluff pattern, ~5% of responses).

### The routing fix

Because v4's adapter actively *hurts* on English oral and accounting ledger
questions, the serving layer **routes those subjects to the base 14B
instruct model** instead — the adapter is bypassed via
`model.disable_adapter()`. Verified: base model gets the contra-entry and
suspense-account questions right where v4 consistently failed.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  Data pipeline (src/)                                        │
│  fetch_aloc.py · fetch_hf.py · fetch_sdash.py · pdf_to_jsonl │
│  format_data.py → 6,472 clean MCQs (train_clean.jsonl)       │
├─────────────────────────────────────────────────────────────┤
│  Verified CoT generation                                     │
│  14B teacher blind-solves each question → keeps explanation  │
│  ONLY if teacher's answer == gold answer → train_cot.jsonl   │
├─────────────────────────────────────────────────────────────┤
│  Training (notebooks/finetune_qwen25_14b_v4_kaggle.ipynb)     │
│  Unsloth + LoRA on Qwen2.5-14B-Instruct-bnb-4bit             │
├─────────────────────────────────────────────────────────────┤
│  Serving                                                      │
│  serve_v4_kaggle.ipynb (Gradio, public link)                 │
│  src/serve.py (FastAPI: auth, rate-limit, guardrails, SSE)   │
└─────────────────────────────────────────────────────────────┘
```

### Guardrails in production

- **API-key auth** + per-key rate limiting (FastAPI) / open Gradio link
- **Options-required check** — rejects questions without A/B/C/D markers
- **Off-topic / jailbreak filter** — regex screen before inference
- **Subject routing** — english-language & accounting → base 14B
- **Subject auto-detection** — keyword fallback when subject = "general"
- **LaTeX → plain-text cleanup** — readable math in chat
- **Echo stripping** — removes question/instruction repetition from output
- **Token streaming** — SSE (`/ask/stream`) + Gradio generator UI

---

## Try it

**Kaggle notebook (fastest):**
1. Upload the `qwen-exam-lora-v4` adapter folder as a Kaggle Dataset
2. Open `notebooks/serve_v4_kaggle.ipynb` → attach dataset → GPU + Internet ON
3. Run All → share the `*.gradio.live` link (works on mobile)

**Self-hosted API:**
```bash
pip install fastapi uvicorn peft transformers torch bitsandbytes
python src/serve.py --adapter /path/to/qwen-exam-lora-v4 --api-keys keys.txt

curl -X POST http://localhost:8000/ask \
  -H "X-API-Key: student1" -H "Content-Type: application/json" \
  -d '{"question": "The SI unit of force is\nA. Joule\nB. Newton\nC. Pascal\nD. Watt", "subject": "physics"}'

# streaming variant
curl -N -X POST http://localhost:8000/ask/stream \
  -H "X-API-Key: student1" -H "Content-Type: application/json" \
  -d '{"question": "...", "subject": "mathematics"}'
```

14B in 4-bit needs ~16 GB VRAM (A10G/L4/RTX 4090 or 2× T4).

---

## Reproducing the pipeline

### Step 1 — data (local)

```bash
pip install -r requirements.txt
```

| Source | Command | Coverage |
|---|---|---|
| **ALOC API** | `python src/fetch_aloc.py --exam jamb --subjects "Mathematics" --years 2015 2016` | best licensed bank, ~50 q/subject-year |
| **Hugging Face** | `python src/fetch_hf.py` | JAMB/NECO/WAEC datasets, no token |
| **SdashAPI** | `python src/fetch_sdash.py --examtype utme` | WASSCE 1988–2026 + UTME (paid) |
| **PDFs** | `python src/pdf_to_jsonl.py` | drop PDFs in `data/pdfs/` |
| **Vision** | `python src/vision_transcribe.py` | image questions → text via Qwen2-VL |

### Step 2 — format

```bash
python src/format_data.py   # → data/processed/{train,val,skipped}.jsonl
```

Normalizes all sources to Alpaca format, resolves answer letters, dedupes.

### Step 3 — verified CoT (the key innovation)

```bash
# generate explanations with the 14B teacher (blind-solve + verification gate)
python src/generate_explanations_cot.py   # or _gemini.py variant
```

A 14B teacher solves each question **without seeing the answer**, then an
answer-verification gate keeps the explanation only if the teacher's derived
answer matches the gold key. Result: `train_cot.jsonl` — explanations that
are provably correct, not hallucinated rationale.

### Step 4 — train

`notebooks/finetune_qwen25_14b_v4_kaggle.ipynb` — Unsloth + LoRA (r=16, 4-bit)
on Kaggle T4×2. ~4h wall time.

### Step 5 — evaluate

```bash
python src/evaluate.py   # accuracy on data/processed/val.jsonl
```

Test notebooks (`test_qwen_v4_kaggle.ipynb` etc.) run hand-scored batches —
the eval tables above come from ~150 manually graded questions.

---

## Project layout

```
src/
  fetch_aloc.py / fetch_hf.py / fetch_sdash.py   # data sources
  pdf_to_jsonl.py / vision_transcribe.py         # PDF + image questions
  format_data.py                                 # normalize + dedupe
  generate_explanations*.py                      # teacher CoT generation
  serve.py / ask.py                              # FastAPI + chat inference
  evaluate.py                                    # val-set accuracy
notebooks/
  finetune_qwen25_*_kaggle.ipynb                 # v1–v4 training runs
  serve_v4_kaggle.ipynb                          # public Gradio demo
  test_qwen_v*_kaggle.ipynb                      # eval batches
data/
  raw/      # intermediate records per source
  processed/# train.jsonl, train_clean.jsonl, train_cot.jsonl, val.jsonl
build_*.py # notebook generators
```

## Honest limitations

- **English Oral/phonology ≈ random** — architectural ceiling for text models
- **Hard accounting ≈ 50%** — ledger-direction reasoning is unreliable
- **Occasional answer/reasoning mismatch** — ~5% bluff rate
- **Kaggle demo = ~12h sessions** — production needs GPU VPS (serve.py is ready)

## License

MIT — see [LICENSE](LICENSE) *(add if desired)*
