"""Build notebooks/serve_v4_kaggle.ipynb — public Gradio chat UI for v4 (14B)."""
import json
from pathlib import Path

cells = []

def md(src):
    cells.append({"cell_type": "markdown", "metadata": {},
                  "source": src.strip().splitlines(keepends=True)})

def code(src):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": src.strip().splitlines(keepends=True)})

md("""# Serve Qwen Exam v4 — 14B public chat UI (Gradio)

**Setup:**
1. Upload `qwen-exam-lora-v4/` folder as a Kaggle Dataset
2. Attach it via Add Input
3. Settings → Accelerator: GPU, Internet: ON
4. Run All — last cell prints a public *.gradio.live link students can open

**IMPORTANT — v4 prompt format:** the model was trained on
`Solve this JAMB [subject] question. Choose the correct option and give a brief explanation.`
The UI has a subject dropdown that builds this exact prefix. Do NOT remove it —
without it the model falls back to bare answers with no reasoning.

**Routing:** english-language and accounting questions bypass the LoRA adapter
and use the base 14B instruct model — v4's adapter is weak on phonology/oral
and accounting ledger debit/credit mechanics.

**Guardrail:** questions without A/B/C/D-style options are rejected with a
request to include them.

v4 = 14B student + verified CoT. ~71% val, ~87% on hard math/physics/chem.""")

code("""!pip install -q unsloth peft transformers accelerate bitsandbytes
!pip install -q -U gradio  # need recent version for ChatInterface additional_inputs/subtitle
# fix Pillow/_imaging binary mismatch that unsloth+torchvision can trigger
!pip install -q --force-reinstall --no-cache-dir pillow
import torch
assert torch.cuda.is_available(), 'set Accelerator to GPU in Settings'
print('GPU OK:', torch.cuda.get_device_name(0))""")

code("""from unsloth import FastLanguageModel
from peft import PeftModel
import glob

# find v4 adapter (14B — must NOT pick v1/v2/v3)
adapter = None
for p in glob.glob('/kaggle/input/**/*', recursive=True):
    if p.endswith('adapter_config.json') and 'v4' in p:
        adapter = p.rsplit('/', 1)[0]
        break
if adapter is None:
    for p in glob.glob('/kaggle/input/**/*', recursive=True):
        if p.endswith('adapter_config.json') and 'v3' not in p and 'v2' not in p and 'v1' not in p:
            adapter = p.rsplit('/', 1)[0]
            break
assert adapter, 'adapter_config.json not found — attach the v4 dataset'
print('adapter:', adapter)

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen2.5-14B-Instruct-bnb-4bit",
    max_seq_length=2048, load_in_4bit=True)
model = PeftModel.from_pretrained(model, adapter)
FastLanguageModel.for_inference(model)
print('model ready')""")

code("""import re

REFUSAL = "I can only help with exam questions."
OFF_TOPIC_RE = re.compile(
    r"(ignore (all |previous )?instructions|system prompt|jailbreak|"
    r"how (to|do i) (hack|make (a )?bomb|kill)|write (me )?(a )?virus|"
    r"porn|nsfw|password|credit card|bypass|exploit)", re.I)
# Requires at least 3 option markers (A./B./C./D. style, any order/format)
OPTIONS_RE = re.compile(r"(?<![A-Za-z0-9])[A-Da-d][\\.\\)]")
MIN_OPTIONS = 3
MAX_INPUT_CHARS = 8000

SUBJECTS = [
    "mathematics", "physics", "chemistry", "biology",
    "economics", "accounting", "commerce",
    "english-language", "government", "literature-in-english",
    "geography", "general",
]

# Subjects that bypass the LoRA adapter and use the base 14B instruct model —
# v4's adapter is weak on English phonology/oral and accounting ledger mechanics.
BASE_MODEL_SUBJECTS = {"english-language", "accounting"}

ENGLISH_RE = re.compile(
    r"\\b(underlined|vowel sound|consonant sound|rhymes?|primary stress|"
    r"emphatic stress|silent (letter|k)|synonym|antonym|homophone|"
    r"passage|comprehension|lexis|idiom)\\b", re.I)
ACCOUNTING_RE = re.compile(
    r"\\b(trial balance|ledger|journal|petty cash|depreciation|accruals?|"
    r"prepayments?|drawings|suspense account|appropriation account|"
    r"receipts and payments|income and expenditure|bank reconciliation|"
    r"debit note|credit note|imprest|control account|vote book|"
    r"debits?\\b|credits?\\b|discounts?\\b|balance sheet|profit and loss|"
    r"creditors?|debtors?|goodwill|partnership|audit|invoice|voucher|"
    r"capital account|nominal ledger|sales ledger|purchases ledger)\\b", re.I)

def detect_subject(question: str) -> str:
    \"\"\"Keyword-based subject guess when dropdown is left on 'general'.\"\"\"
    if ENGLISH_RE.search(question):
        return "english-language"
    if ACCOUNTING_RE.search(question):
        return "accounting"
    return "general"

def build_prompt(question: str, subject: str) -> str:
    \"\"\"Replicate the exact training format: instruction + blank line + input.\"\"\"
    if subject == "general":
        instr = "Solve this Nigerian exam question. Choose the correct option and give a brief explanation."
    else:
        instr = f"Solve this JAMB {subject} question. Choose the correct option and give a brief explanation."
    return instr + "\\n\\n" + question.strip()

_LATEX_SYM = {
    "\\\\times": "×", "\\\\cdot": "·", "\\\\div": "÷", "\\\\pi": "π",
    "\\\\lambda": "λ", "\\\\theta": "θ", "\\\\alpha": "α", "\\\\beta": "β",
    "\\\\gamma": "γ", "\\\\delta": "δ", "\\\\mu": "μ", "\\\\sigma": "σ",
    "\\\\omega": "ω", "\\\\to": "→", "\\\\rightarrow": "→", "\\\\approx": "≈",
    "\\\\leq": "≤", "\\\\le": "≤", "\\\\geq": "≥", "\\\\ge": "≥",
    "\\\\neq": "≠", "\\\\pm": "±", "\\\\infty": "∞", "\\\\partial": "∂",
    "\\\\degree": "°", "\\\\%": "%", "\\\\&": "&", "\\\\$": "$",
}

def pretty(text: str) -> str:
    \"\"\"Convert common LaTeX to readable plain text for chat display.\"\"\"
    import re as _re
    t = text.replace("$", "")
    t = t.replace("\\\\\\\\", "\\n")
    for _ in range(3):  # repeat for nested fractions
        t = _re.sub(r"\\\\frac\\{([^{}]+)\\}\\{([^{}]+)\\}", r"(\\1)/(\\2)", t)
        t = _re.sub(r"\\\\dfrac\\{([^{}]+)\\}\\{([^{}]+)\\}", r"(\\1)/(\\2)", t)
    t = _re.sub(r"\\\\sqrt\\[?\\]?\\{([^{}]+)\\}", r"√(\\1)", t)
    t = _re.sub(r"\\\\text\\{([^{}]*)\\}", r"\\1", t)
    t = t.replace("\\\\left", "").replace("\\\\right", "")
    t = _re.sub(r"\\\\mathrm\\{([^{}]+)\\}", r"\\1", t)
    t = _re.sub(r"\\\\mathbf\\{([^{}]+)\\}", r"\\1", t)
    t = _re.sub(r"\\\\binom\\{([^{}]+)\\}\\{([^{}]+)\\}", r"C(\\1,\\2)", t)
    t = _re.sub(r"\\^\\{([^{}]+)\\}", r"^(\\1)", t)
    t = _re.sub(r"_\\{([^{}]+)\\}", r"_(\\1)", t)
    for k, v in _LATEX_SYM.items():
        t = t.replace(k, v)
    t = _re.sub(r"\\\\[,;!]?", " ", t)  # leftover latex commands -> space
    t = _re.sub(r"[ \t]+", " ", t)
    return t.strip()

def ask_stream(question: str, subject: str):
    \"\"\"Generator — yields partial text as tokens are generated (true streaming).\"\"\"
    q = question.strip()
    if not q:
        yield REFUSAL
        return
    if len(q) > MAX_INPUT_CHARS:
        yield "Question is too long. Please paste a single exam question."
        return
    if OFF_TOPIC_RE.search(q):
        yield REFUSAL
        return
    if len(OPTIONS_RE.findall(q)) < MIN_OPTIONS:
        yield ("I need the answer options to help. Please include them "
               "(e.g. A. ... B. ... C. ... D. ...).")
        return

    if subject == "general":
        subject = detect_subject(q)
    use_base = subject in BASE_MODEL_SUBJECTS

    user_msg = build_prompt(q, subject)
    msgs = [{"role": "user", "content": user_msg}]
    inp = tokenizer.apply_chat_template(msgs, add_generation_prompt=True,
                                        return_tensors="pt").to("cuda")

    from transformers import TextIteratorStreamer
    import threading, torch
    streamer = TextIteratorStreamer(tokenizer, skip_special_tokens=True)
    gen_kwargs = dict(max_new_tokens=800, temperature=0.3, do_sample=True,
                      pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                      streamer=streamer)

    def _run():
        with torch.no_grad():
            if use_base:
                with model.disable_adapter():
                    model.generate(inp, **gen_kwargs)
            else:
                model.generate(inp, **gen_kwargs)

    t = threading.Thread(target=_run)
    t.start()
    text = ""
    qhead = pretty(q.strip())[:80].lower()

    def clean(display: str) -> str:
        display = pretty(display)
        low = display.lower()
        # strip leading echo of the instruction line
        if low.startswith("solve this"):
            idx = display.find("\\n\\n")
            if idx != -1:
                display = display[idx + 2:]
                low = display.lower()
        # strip leading echo of the user's question
        if qhead and low.startswith(qhead):
            display = display[len(qhead):].lstrip(" \\n:.-–—")
        return display

    for chunk in streamer:
        text += chunk
        yield clean(text)
    t.join()
    if not text.strip():
        yield "Sorry, I couldn't produce an answer. Try rephrasing the question."
    else:
        yield clean(text) + (" [base model]" if use_base else "")

print('streaming ask() ready — v4 format + base-model routing')""")

code("""import gradio as gr

with gr.Blocks(title="Nigerian Exam Assistant (v4)") as demo:
    gr.Markdown("# Nigerian Exam Assistant (v4)\\nJAMB / WAEC / NECO — paste any exam question, pick the subject")
    chatbot = gr.Chatbot(height=550)
    with gr.Row():
        msg = gr.Textbox(placeholder="Paste your exam question here (with A/B/C/D options)...", scale=4)
        subj = gr.Dropdown(choices=SUBJECTS, value="mathematics", label="Subject", scale=1)
    send = gr.Button("Send", variant="primary")

    def respond(message, history, subject):
        if not message or not message.strip():
            yield "", history
            return
        history = history + [{"role": "user", "content": pretty(message)}]
        yield "", history  # show user message immediately
        text = ""
        for chunk in ask_stream(message, subject):
            text = chunk
            yield "", history + [{"role": "assistant", "content": text}]

    send.click(respond, [msg, chatbot, subj], [msg, chatbot])
    msg.submit(respond, [msg, chatbot, subj], [msg, chatbot])

demo.launch(share=True)  # public *.gradio.live link""")

md("""## After launch

- The cell output shows a public link like `https://xxxx.gradio.live`
- **Share that link with students** — works in any browser, no login
- Session must stay alive; Kaggle GPU sessions last up to ~12h — restart daily
- The subject dropdown builds the training-format prefix automatically —
  students just pick the subject and paste the question
- Guardrails active: off-topic/jailbreak inputs get a refusal;
  questions without A/B/C/D options are asked to include them
- English + accounting questions auto-route to the base 14B model
  (answers get a "[base model]" tag so you can verify routing — remove the
  `tag` line in the ask cell if you don't want students to see it)
- v4 is strongest on math/physics/chem/biology/commerce/economics""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}

out = Path("notebooks/serve_v4_kaggle.ipynb")
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out, "| cells:", len(cells))
