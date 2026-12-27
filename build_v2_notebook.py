"""Build notebooks/finetune_qwen25_7b_v2_kaggle.ipynb — one-shot Phase1+Phase2."""
import json
from pathlib import Path

GEN_SCRIPT = Path("src/generate_explanations.py").read_text(encoding="utf-8")

cells = []

def md(src):
    cells.append({"cell_type": "markdown", "metadata": {},
                  "source": src.strip().splitlines(keepends=True)})

def code(src):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": src.strip().splitlines(keepends=True)})

md("""# Qwen Exam Model v2 — Explanations + Retrain (one-shot, unattended)

**Setup:**
1. Kaggle notebook → Settings → **Accelerator: GPU (P100 or T4)**, **Internet: ON**
2. Add Input → attach dataset containing `train.jsonl` + `val.jsonl`
   (your `exam-data-scripts` dataset works)
3. **Save Version → Save & Run All** — runs fully on Kaggle servers; laptop can be off.

Pipeline: generate explanations for math/physics/chemistry (2,385 q's) →
merge with passthrough rows → LoRA retrain 2 epochs → save `qwen-exam-lora-v2`.

When the version finishes: **Versions → Output** → download `qwen-exam-lora-v2/`.""")

code("""!nvidia-smi
%pip install -q unsloth trl peft accelerate bitsandbytes
import torch
assert torch.cuda.is_available(), 'NO GPU — set Accelerator to GPU in Settings before Save & Run All'
print('GPU OK:', torch.cuda.get_device_name(0))""")

code(f'''"""Write the fixed explanation-generation script to /kaggle/working."""
from pathlib import Path
Path("/kaggle/working/generate_explanations.py").write_text(r\'\'\'{GEN_SCRIPT}\'\'\', encoding="utf-8")
print("script written")''')

code("""import glob, os

train_candidates = glob.glob('/kaggle/input/**/train.jsonl', recursive=True)
val_candidates = glob.glob('/kaggle/input/**/val.jsonl', recursive=True)
assert train_candidates, 'train.jsonl not found — attach the dataset as input'
train_src = train_candidates[0]
val_src = val_candidates[0] if val_candidates else train_src.replace('train.jsonl', 'val.jsonl')
print('train:', train_src)
print('val:', val_src)

# Phase 1: generate explanations (math/physics/chemistry) — ~1-1.5h on T4
!python /kaggle/working/generate_explanations.py \\
    --data {train_src} \\
    --out /kaggle/working/train_with_explanations.jsonl \\
    --teacher unsloth/Qwen2.5-7B-Instruct-bnb-4bit \\
    --subjects mathematics,physics,chemistry \\
    --batch-size 8 --resume

# verify completeness BEFORE training — must equal input row count
import json
n = sum(1 for _ in open('/kaggle/working/train_with_explanations.jsonl', encoding='utf-8'))
enr = sum(1 for l in open('/kaggle/working/train_with_explanations.jsonl', encoding='utf-8')
          if 'Explanation:' in l)
expected = sum(1 for _ in open('{train_src}', encoding='utf-8'))
print(f'ROWS={n} ENRICHED={enr} EXPECTED={expected}')
assert n == expected, f'row count mismatch: {n} != {expected} — do NOT train on partial file'
assert enr >= 2000, f'too few explanations: {enr}'

# copy to the name the training cell expects
import shutil
shutil.copy('/kaggle/working/train_with_explanations.jsonl', '/kaggle/working/train_merged.jsonl')
print('Phase 1 verified — proceeding to retrain')""")

code("""import pandas as pd

train_path = '/kaggle/working/train_merged.jsonl'
val_candidates = glob.glob('/kaggle/input/**/val.jsonl', recursive=True)
val_path = val_candidates[0]

train_df = pd.read_json(train_path, lines=True)
val_df = pd.read_json(val_path, lines=True)
print(f'train: {len(train_df)} | val: {len(val_df)}')""")

code("""from unsloth import FastLanguageModel

max_seq_length = 2048

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
    max_seq_length = max_seq_length,
    dtype = None,
    load_in_4bit = True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    lora_alpha = 16,
    lora_dropout = 0,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
)
print('LoRA attached')""")

code("""from datasets import Dataset

def to_text(ex):
    user = ex["instruction"] + ("\\n\\n" + ex["input"] if ex.get("input") else "")
    msgs = [
        {"role": "user", "content": user},
        {"role": "assistant", "content": ex["output"]},
    ]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)

def format_example(ex):
    return {"text": to_text(ex)}

train_ds = Dataset.from_pandas(train_df).map(
    format_example, remove_columns=train_df.columns.tolist())
val_ds = Dataset.from_pandas(val_df).map(
    format_example, remove_columns=val_df.columns.tolist())
print(train_ds[0]["text"][:400])""")

code("""from trl import SFTTrainer, SFTConfig
import torch

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    args=SFTConfig(
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        warmup_steps=10,
        num_train_epochs=2,
        learning_rate=2e-4,
        fp16=not torch.cuda.is_bf16_supported(),
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        output_dir="/kaggle/working/checkpoints",
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=3407,
        report_to="none",
        dataset_text_field="text",
        max_length=max_seq_length,
        dataset_num_proc=2,
        packing=True,
    ),
)

trainer_stats = trainer.train()
print('TRAINING DONE')""")

code("""model.save_pretrained("/kaggle/working/qwen-exam-lora-v2")
tokenizer.save_pretrained("/kaggle/working/qwen-exam-lora-v2")
print('Saved adapter to /kaggle/working/qwen-exam-lora-v2')
print('Download it from this version\\'s Output panel when the run finishes.')""")

md("""## After the run

1. Notebook → **Versions** → open the new version → **Output**
2. Download `qwen-exam-lora-v2/` (the folder, or the whole output zip)
3. Re-test on the tricky batches — especially the indices/logs/calculus questions
   where v1 scored 3/10""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "dataSources": [],
                   "dockerImageVersionId": "", "isInternetEnabled": True,
                   "language": "python", "sourceType": "notebook"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}

out = Path("notebooks/finetune_qwen25_7b_v2_kaggle.ipynb")
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out, "| cells:", len(cells))
