# JAMB/WAEC/NECO Exam Fine-Tuning

Fine-tune **Qwen 2.5 7B Instruct** on Nigerian exam questions (JAMB, WAEC, NECO)
using Unsloth + LoRA on Google Colab.

## Project layout

```
src/
  fetch_aloc.py        # ALOC API -> data/raw/aloc/*.json
  fetch_hf.py          # Hugging Face datasets -> data/raw/hf/*.json
  fetch_sdash.py       # SdashAPI (WASSCE + UTME) -> data/raw/sdash/*.json
  pdf_to_jsonl.py      # exam PDFs -> data/raw/pdf/*.json (PyMuPDF / Marker / LLM)
  vision_transcribe.py # image questions -> text via Qwen2-VL -> data/raw/vision/*.json
  format_data.py       # all raw JSON -> data/processed/{train,val,skipped}.jsonl
notebooks/
  finetune_qwen25_7b_colab.ipynb   # Unsloth LoRA SFT (upload to colab.research.google.com)
data/
  raw/                 # intermediate records from each source
  processed/           # final Alpaca-format JSONL for training
  pdfs/                # drop your exam PDFs here
```

## Step 1 — get the data (local)

```bash
pip install -r requirements.txt
```

**ALOC API** (cleanest source — token from https://aloc.com.ng/, verified working
against `https://dev.aloc.com.ng/api/v1`):

```bash
set ALOC_API_TOKEN=aloc_...        # Windows (or export on mac/linux)

# Bulk coverage: 1 credit per page of 15 questions, filterable by year.
# ~4 credits per subject-year (~50 questions).
python src/fetch_aloc.py --exam jamb --subjects "Mathematics" "Physics" --years 2015 2016 2017
python src/fetch_aloc.py --mode questions --exam jamb --years 2000 2005 2010 2015 2020 2024

# Cheap volume: 5 credits per call, up to 60 questions mixed across years.
python src/fetch_aloc.py --mode generate --exam waec --subjects "English Language" --count 60 --calls 3
```

**Credit budget (free tier = 1000 credits, ~988 left on the tested token):**
- `questions` mode: 1 credit/request → a JAMB core sweep (9 subjects × 26 years)
  is roughly 9 × 26 × ~4 pages ≈ **900+ credits** — basically the whole free tier.
- `generate` mode: 5 credits/call for up to 60 questions → ~12 questions/credit,
  but no year filter and questions repeat across calls.
- Strategy: use `generate` for breadth, `questions` for specific years/subjects
  you care about. The script stops automatically at `--min-credits` (default 20).

**Hugging Face datasets** (no token needed):

```bash
python src/fetch_hf.py                          # built-in dataset list
python src/fetch_hf.py --datasets mhardalov/exams remi54/Jamb-ai-dataset Davlan/NaijaRC
```

Built-in datasets:
- `remi54/Jamb-ai-dataset` — JAMB questions with options + answers, clean schema.
- `Davlan/NaijaRC` — Hausa JAMB-style reading-comprehension MCQs.
- `mhardalov/exams` — general multi-choice exam questions (reasoning patterns).
- `electricsheepafrica/nigeria-education-assessment-blueprints` — ~100k Nigerian
  assessment records (verify question coverage; may be blueprint metadata).
- `vnahata/AfriMCQA-multiple-choice` — African-language MCQs about photos
  (image-based).
- `LyngualLabs/Nigerian-Language-Exams-VQA` — 837 WAEC/NECO questions in
  English/Yoruba/Igbo/Hausa (**image-based**, CC BY-NC 4.0 — research use only).

**SdashAPI** (paid; covers WASSCE 1988–2026 and UTME/JAMB, JSON export,
multi-country NG/GH/SL/LR/GM):

```bash
set SDASH_API_TOKEN=...
python src/fetch_sdash.py --examtype wassce --subject mathematics --year 2023
python src/fetch_sdash.py --examtype utme --subject physics --count 50
```

**Image-based questions → text (vision step):**

Image questions (VQA datasets, ALOC `imageUrl`, SdashAPI diagrams) are skipped
by `format_data.py`. Transcribe them first with a VLM:

```bash
pip install torch transformers pillow accelerate   # GPU recommended
python src/vision_transcribe.py --limit 837                     # VQA datasets
python src/vision_transcribe.py --scan-raw                      # image URLs in data/raw
python src/vision_transcribe.py --model Qwen/Qwen2.5-VL-7B-Instruct  # better, needs ~16GB
```

Output lands in `data/raw/vision/` in the common schema — `format_data.py`
picks it up like any other source. Default model `Qwen/Qwen2-VL-2B-Instruct`
(~4GB VRAM).

**Your own PDFs** — drop files in `data/pdfs/`, then:

```bash
python src/pdf_to_jsonl.py                                  # PyMuPDF + heuristics
python src/pdf_to_jsonl.py --method marker                  # better for formulas (heavy install)
python src/pdf_to_jsonl.py --llm-base-url http://localhost:11434/v1 --llm-model llama3.1
```

The `--llm-base-url` option works with any OpenAI-compatible endpoint
(Ollama, LM Studio, OpenAI) to structure messy PDF text into JSON.

## Step 2 — format for training

```bash
python src/format_data.py
# -> data/processed/train.jsonl, val.jsonl, skipped.jsonl
```

This normalizes every source into Alpaca format, resolves answer letters,
dedupes questions, and drops unusable records (with reasons in `skipped.jsonl`).

## Step 3 — train on Colab

1. Go to https://colab.research.google.com → upload
   `notebooks/finetune_qwen25_7b_colab.ipynb`.
2. Runtime → Change runtime type → **T4 GPU** (L4/A100 faster).
3. Run cells top to bottom. When prompted, upload `train.jsonl` and `val.jsonl`.
4. The notebook installs Unsloth, loads `unsloth/Qwen2.5-7B-Instruct-bnb-4bit`
   with LoRA (r=16), trains with SFTTrainer, saves `qwen-exam-lora/`, and runs
   a sample inference.

Outputs land in `/content/` on Colab — download the `qwen-exam-lora` folder or
push to HF (see the commented cell).

## Using the trained adapter locally

```python
from unsloth import FastLanguageModel
model, tok = FastLanguageModel.from_pretrained(
    "unsloth/Qwen2.5-7B-Instruct-bnb-4bit", load_in_4bit=True)
model = PeftModel.from_pretrained(model, "qwen-exam-lora")
```

## Serving the model with guardrails

`src/serve.py` wraps the adapter in a FastAPI server. Full setup is in the
script's docstring — short version:

```bash
# 1. deps (once)
pip install fastapi uvicorn peft transformers torch bitsandbytes

# 2. create keys.txt — one student per line:  student1  or  student2,Amaka

# 3. run on a GPU machine with the adapter downloaded
python src/serve.py --adapter /path/to/qwen-exam-lora --api-keys keys.txt

# 4. test
curl http://localhost:8000/health
curl -X POST http://localhost:8000/ask -H "X-API-Key: student1" \
     -H "Content-Type: application/json" -d '{"question": "SI unit of force?"}'
```

Guardrails built in: API-key auth, per-key rate limit (default 20/min),
input filter (size + off-topic/jailbreak), output format check + safe fallback.

`src/ask.py` is the lighter single-user chat version with the same guards.
`src/evaluate.py` measures accuracy on `data/processed/val.jsonl`.

## Tips

- **Data quality > quantity.** A few thousand clean Q→answer pairs beat 50k noisy ones.
  Check `skipped.jsonl` for patterns worth fixing in the fetch scripts.
- **ALOC coverage** is the best bet for "all of JAMB and WAEC" — it's the only
  source here with a comprehensive licensed question bank.
- **Explanations**: most scraped data has answer keys but no worked solutions.
  The model still learns exam answering; for explanations, you can generate them
  with a strong teacher model and add them as a second pass.
- Colab free tier disconnects after ~12h — for "all past questions" consider
  Colab Pro or a rented GPU (RunPod/Lambda) with the same notebook.
