"""Build notebooks/finetune_qwen25_7b_v3_kaggle.ipynb — verified CoT gen + retrain."""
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

md("""# Qwen Exam v3 — Verified CoT explanations + retrain (one-shot)

**Setup:**
1. Kaggle Dataset with `train_clean.jsonl` + `val.jsonl`
2. Settings → Accelerator: GPU T4/P100, Internet: ON
3. Save Version → Save & Run All — laptop off (~5-6h total)

Phase 1: Qwen2.5-14B teacher generates blind-solve explanations; only kept
when teacher's own answer matches gold (no bluffed reasoning).
Phase 2: 7B student retrained 2 epochs on verified CoT data.""")

code("""!nvidia-smi
%pip install -q unsloth trl peft accelerate bitsandbytes
import torch
assert torch.cuda.is_available(), 'NO GPU — set Accelerator to GPU in Settings'
print('GPU OK:', torch.cuda.get_device_name(0))""")

code(f'''"""Write the verified generation script."""
from pathlib import Path
Path("/kaggle/working/generate_explanations.py").write_text(r\'\'\'{GEN_SCRIPT}\'\'\', encoding="utf-8")
print("script ready")''')

code("""import glob

train_candidates = glob.glob('/kaggle/input/**/train_clean.jsonl', recursive=True)
val_candidates = glob.glob('/kaggle/input/**/val.jsonl', recursive=True)
assert train_candidates, 'train_clean.jsonl not found — upload it as a dataset'
train_src = train_candidates[0]
val_src = val_candidates[0] if val_candidates else train_src.replace('train_clean.jsonl', 'val.jsonl')
print('train:', train_src)
print('val:', val_src)

# Phase 1: verified CoT generation — 14B teacher, batch 8
!python /kaggle/working/generate_explanations.py \\
    --data {train_src} \\
    --out /kaggle/working/train_cot.jsonl \\
    --teacher unsloth/Qwen2.5-14B-Instruct-bnb-4bit \\
    --subjects mathematics,physics,chemistry,biology,economics,accounting,commerce \\
    --batch-size 8 --max-new-tokens 400 --resume

# verify BEFORE training
n = sum(1 for _ in open('/kaggle/working/train_cot.jsonl', encoding='utf-8'))
enr = sum(1 for l in open('/kaggle/working/train_cot.jsonl', encoding='utf-8') if 'Explanation:' in l)
print(f'RESULT rows={n} enriched={enr}')
assert n == 6472, f'expected 6472 rows, got {n}'
assert enr >= 1500, f'too few verified explanations: {enr}'
print('Phase 1 verified')""")

code("""import pandas as pd

train_df = pd.read_json('/kaggle/working/train_cot.jsonl', lines=True)
val_df = pd.read_json(val_src, lines=True)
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

code("""model.save_pretrained("/kaggle/working/qwen-exam-lora-v3")
tokenizer.save_pretrained("/kaggle/working/qwen-exam-lora-v3")
print('Saved adapter to /kaggle/working/qwen-exam-lora-v3')""")

md("""## After the run

Versions → Output → download `qwen-exam-lora-v3/` → upload as dataset →
test with `test_qwen_v2_kaggle.ipynb` (change 'v2'→'v3' in adapter glob).

Watch the Phase 1 progress lines: `verified=X skipped=Y` — skipped rows keep
their bare gold answers, so a ~60-75% verify rate is expected and healthy.""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}

out = Path("notebooks/finetune_qwen25_7b_v3_kaggle.ipynb")
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out, "| cells:", len(cells))
