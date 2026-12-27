"""Build notebooks/finetune_qwen25_14b_v4_kaggle.ipynb — 14B student on verified CoT data."""
import json
from pathlib import Path

cells = []

def md(src):
    cells.append({"cell_type": "markdown", "metadata": {},
                  "source": src.strip().splitlines(keepends=True)})

def code(src):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": src.strip().splitlines(keepends=True)})

md("""# Qwen Exam v4 — 14B student on verified CoT data

**Setup:**
1. Download `train_cot.jsonl` from the v3 run's Version Output
   (Kaggle → notebook0ee29a2086 → Version #1 → Output)
2. Upload it + `val.jsonl` as ONE Kaggle Dataset
3. Settings → Accelerator: GPU (T4x2), Internet: ON
4. Save Version → Save & Run All (~2.5–4h)

No generation needed — reuses v3's verified dataset (3,579 verified explanations).
Student upgraded 7B → 14B for better trap-question reasoning.""")

code("""!nvidia-smi
%pip install -q unsloth trl peft accelerate bitsandbytes
import torch
assert torch.cuda.is_available(), 'NO GPU — set Accelerator to GPU in Settings'
print('GPU OK:', torch.cuda.get_device_name(0))""")

code("""import glob
import pandas as pd

train_candidates = glob.glob('/kaggle/input/**/train_cot.jsonl', recursive=True)
val_candidates = glob.glob('/kaggle/input/**/val.jsonl', recursive=True)
assert train_candidates, 'train_cot.jsonl not found — download it from v3 Output and upload as dataset'
train_src = train_candidates[0]
val_src = val_candidates[0] if val_candidates else None
print('train:', train_src)
print('val:', val_src)

train_df = pd.read_json(train_src, lines=True)
print(f'train rows: {len(train_df)}')
enr = train_df['output'].astype(str).str.contains('Explanation:').sum()
print(f'rows with verified explanations: {enr}')""")

code("""from unsloth import FastLanguageModel

max_seq_length = 2048

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Qwen2.5-14B-Instruct-bnb-4bit",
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
print('LoRA attached to 14B')""")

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

if val_src:
    val_df = pd.read_json(val_src, lines=True)
    val_ds = Dataset.from_pandas(val_df).map(
        format_example, remove_columns=val_df.columns.tolist())
    print(f'train: {len(train_ds)} | val: {len(val_ds)}')
else:
    val_ds = None
    print(f'train: {len(train_ds)} | no val')

print(train_ds[0]["text"][:400])""")

code("""from trl import SFTTrainer, SFTConfig
import torch

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    args=SFTConfig(
        per_device_train_batch_size=2,   # smaller for 14B memory
        gradient_accumulation_steps=8,   # same effective batch 16
        warmup_steps=10,
        num_train_epochs=2,
        learning_rate=1e-4,              # lower LR for larger model
        fp16=not torch.cuda.is_bf16_supported(),
        logging_steps=10,
        eval_strategy="epoch" if val_ds else "no",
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

code("""model.save_pretrained("/kaggle/working/qwen-exam-lora-v4")
tokenizer.save_pretrained("/kaggle/working/qwen-exam-lora-v4")
print('Saved adapter to /kaggle/working/qwen-exam-lora-v4')""")

md("""## After the run

Versions → Output → download `qwen-exam-lora-v4/` → upload as dataset →
test with `test_qwen_v3_kaggle.ipynb` — update the adapter glob to 'v4'
AND the base model name to `unsloth/Qwen2.5-14B-Instruct-bnb-4bit`.

14B needs ~9GB VRAM in 4bit — fits on a single T4. If OOM, restart with
per_device_train_batch_size=1 and gradient_accumulation_steps=16.""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}

out = Path("notebooks/finetune_qwen25_14b_v4_kaggle.ipynb")
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out, "| cells:", len(cells))
