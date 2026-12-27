"""Build notebooks/test_qwen_v3_kaggle.ipynb — load v3 adapter + eval + tricky tests."""
import json
from pathlib import Path

cells = []

def md(src):
    cells.append({"cell_type": "markdown", "metadata": {},
                  "source": src.strip().splitlines(keepends=True)})

def code(src):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": src.strip().splitlines(keepends=True)})

md("""# Test Qwen Exam v3 (verified-CoT retrained adapter)

**Setup:**
1. Upload `qwen-exam-lora-v3/` folder as a Kaggle Dataset
2. Attach it + a dataset containing `val.jsonl` via Add Input
3. Settings → Accelerator: GPU, Internet: ON
4. Run All

v3 was trained on reasoning-FIRST format: `Explanation: ...` then `Correct Answer: X`.
Expect longer outputs than v1/v2 — token limits are raised accordingly.""")

code("""!pip install -q unsloth peft transformers accelerate bitsandbytes
import torch
assert torch.cuda.is_available(), 'set Accelerator to GPU in Settings'
print('GPU OK')""")

code("""from unsloth import FastLanguageModel
from peft import PeftModel
import glob

# find the adapter dir (contains adapter_config.json)
adapter = None
for p in glob.glob('/kaggle/input/**/*', recursive=True):
    if p.endswith('adapter_config.json') and 'v3' in p:
        adapter = p.rsplit('/', 1)[0]
        break
if adapter is None:
    for p in glob.glob('/kaggle/input/**/*', recursive=True):
        if p.endswith('adapter_config.json'):
            adapter = p.rsplit('/', 1)[0]
            break
assert adapter, 'adapter_config.json not found — attach the v3 dataset'
print('adapter:', adapter)

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
    max_seq_length=2048, load_in_4bit=True)
model = PeftModel.from_pretrained(model, adapter)
FastLanguageModel.for_inference(model)
print('model ready')""")

code("""SYSTEM = ("You are a Nigerian exam assistant trained on JAMB, WAEC and NECO. "
          "For multiple-choice questions reply exactly: 'Correct Answer: <LETTER>. <option text>' "
          "For other questions give a short direct answer.")

def ask(q, max_tokens=800, system=SYSTEM):
    msgs = ([{"role": "system", "content": system}] if system else []) + \
           [{"role": "user", "content": q}]
    inp = tokenizer.apply_chat_template(msgs, add_generation_prompt=True,
                                        return_tensors="pt").to("cuda")
    out = model.generate(inp, max_new_tokens=max_tokens, temperature=0.3,
                         do_sample=True,
                         pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inp.shape[1]:], skip_special_tokens=True)""")

code("""# --- val.jsonl accuracy (compare with v1's ~67%) ---
import pandas as pd, re, glob, transformers
transformers.logging.set_verbosity_error()

val_candidates = glob.glob('/kaggle/input/**/val.jsonl', recursive=True)
assert val_candidates, 'val.jsonl not found — attach dataset with it'
val_df = pd.read_json(val_candidates[0], lines=True)
print(f'evaluating on {len(val_df)} held-out questions')

correct = 0
for _, row in val_df.iterrows():
    q = row["instruction"] + "\\n\\n" + row["input"]
    gen = ask(q, max_tokens=800)
    gold = re.search(r"Correct Answer:\\s*([A-J])", row["output"])
    pred = re.search(r"Correct Answer:\\s*([A-J])", gen)
    correct += bool(gold and pred and gold.group(1) == pred.group(1))

print(f"VAL ACCURACY: {correct}/{len(val_df)} = {correct/len(val_df):.1%}")""")

code("""# --- cheap test: hard questions with the TRAINING instruction prefix ---
# v3 trained on: instruction + "\\n\\n" + input, NO system prompt.
# Mimic that exactly — if explanations appear, the model works, just needed the right prompt.
INSTR_MATH = "Solve this JAMB mathematics question. Choose the correct option and give a brief explanation."
INSTR_PHYS = "Solve this JAMB physics question. Choose the correct option and give a brief explanation."

hard_pairs = [
    (INSTR_MATH, "If ((a^2 b^-3 c)^(3/4)) / (a^-1 b^4 c^5) = a^p b^q c^r, what is the value of p + 2q?\\nA. 5/2\\nB. -45/4\\nC. -42/5\\nD. -10"),
    (INSTR_MATH, "If log base 8 of 10 = x, evaluate log base 8 of 5 in terms of x.\\nA. (1/2)x\\nB. x - 1/4\\nC. x - 1/3\\nD. x - 1/2"),
    (INSTR_MATH, "If 6 log base x of 2 - 3 log base x of 3 = 3 log base 5 of 0.2, find the value of x.\\nA. 4/3\\nB. 2/3\\nC. 3/4\\nD. 3/2"),
    (INSTR_MATH, "The sum of the first n terms of an arithmetic progression is Sn = 3n^2 + 5n. Find the common difference.\\nA. 3\\nB. 5\\nC. 6\\nD. 8"),
    (INSTR_MATH, "If y = x sin x, find dy/dx when x = pi/2.\\nA. pi/2\\nB. 1\\nC. -1\\nD. 0"),
    (INSTR_MATH, "Find the area bounded by the curve y = x^2 - 4x + 3 and the x-axis.\\nA. 2/3 sq. units\\nB. 4/3 sq. units\\nC. 2 sq. units\\nD. 8/3 sq. units"),
    (INSTR_PHYS, "Find the perpendicular distance from the point (2, -1) to the straight line 3x - 4y + 5 = 0.\\nA. 2\\nB. 3\\nC. 4\\nD. 5"),
    (INSTR_MATH, "Solve the trigonometric equation sin 2x = cos x for 0 degrees <= x <= 90 degrees.\\nA. 30 degrees or 60 degrees\\nB. 45 degrees or 90 degrees\\nC. 30 degrees or 90 degrees\\nD. 60 degrees or 90 degrees"),
]

for instr, q in hard_pairs:
    print("Q:", q.split("\\n")[0][:75])
    print("A:", ask(instr + "\\n\\n" + q, max_tokens=800, system=None))
    print("-" * 60)""")

md("""## Scoring guide

Hard batch answers: D, C, C, C, B, B, B, C
(v1 got 3/10 on batch5-style, 5/10 on batch6-style)

Compare val accuracy vs v1's ~67%. Watch whether answers now come with
`Explanation:` reasoning BEFORE `Correct Answer:` — that's the v3 format.""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}

out = Path("notebooks/test_qwen_v3_kaggle.ipynb")
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out, "| cells:", len(cells))
