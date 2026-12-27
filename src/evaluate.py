"""Evaluate the fine-tuned exam model on held-out questions.

Runs data/processed/val.jsonl (or any JSONL with instruction/input/output)
through the LoRA adapter and reports:

  - exact-match accuracy on the answer letter
  - accuracy on the full "Correct Answer: X" line
  - per-exam / per-subject breakdown (parsed from the instruction text)
  - a confusion-style sample of failures

Designed to run where the model lives — Kaggle/Colab GPU or a local GPU box:

    python src/evaluate.py --adapter /kaggle/working/qwen-exam-lora \
        --data data/processed/val.jsonl --limit 200

On CPU this is painfully slow for 7B; use --limit small or a GPU.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

LETTERS = "ABCDEFGH"


def extract_answer_letter(text: str) -> str | None:
    m = re.search(r"Correct Answer:\s*([A-J])\b", text)
    return m.group(1).upper() if m else None


def extract_exam_subject(instruction: str) -> tuple[str, str]:
    m = re.match(r"Solve this (\w+) (.+?) question", instruction)
    if m:
        return m.group(1).upper(), m.group(2)
    m = re.match(r"Answer this (\w+) (.+?) question", instruction)
    if m:
        return m.group(1).upper(), m.group(2)
    return "?", "?"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter", required=True, help="path to LoRA adapter dir")
    p.add_argument("--data", default="data/processed/val.jsonl")
    p.add_argument("--base", default="unsloth/Qwen2.5-7B-Instruct-bnb-4bit")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading base {args.base} + adapter {args.adapter} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    base = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=torch.float16 if args.device == "cuda" else torch.float32,
        device_map=args.device,
    )
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8")]
    if args.limit:
        rows = rows[: args.limit]
    print(f"Evaluating on {len(rows)} examples ...\n")

    stats = defaultdict(lambda: [0, 0])  # key -> [correct, total]
    failures = []
    correct = 0

    for i, ex in enumerate(rows):
        user = ex["instruction"] + ("\n\n" + ex["input"] if ex.get("input") else "")
        msgs = [
            {"role": "system", "content": "You are an exam assistant. Answer with the correct option letter only, e.g. 'Correct Answer: B'."},
            {"role": "user", "content": user},
        ]
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(args.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature if args.temperature > 0 else None,
                do_sample=args.temperature > 0,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        gen = tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

        pred_letter = extract_answer_letter(gen)
        gold_letter = extract_answer_letter(ex["output"])
        exam, subject = extract_exam_subject(ex["instruction"])

        ok = pred_letter is not None and pred_letter == gold_letter
        correct += ok
        for key in (f"{exam}", f"{exam}/{subject}"):
            stats[key][1] += 1
            stats[key][0] += ok

        if not ok and len(failures) < 10:
            failures.append({
                "question": ex["input"][:200],
                "gold": gold_letter,
                "pred_raw": gen[:200],
                "pred_letter": pred_letter,
            })

        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{len(rows)}  running acc: {correct/(i+1):.3f}")

    print(f"\n{'='*50}")
    print(f"OVERALL ACCURACY: {correct}/{len(rows)} = {correct/len(rows):.3f}")
    print(f"{'='*50}\nPer-exam / per-subject:")
    for key in sorted(stats):
        c, t = stats[key]
        print(f"  {key:45s} {c:4d}/{t:<4d}  {c/t:.3f}")

    print("\nSample failures:")
    for f in failures:
        print(f"  Q: {f['question'][:100]}...")
        print(f"     gold={f['gold']} pred={f['pred_letter']} | raw: {f['pred_raw'][:120]}")

    out_path = Path("eval_results.json")
    out_path.write_text(json.dumps({
        "n": len(rows), "correct": correct, "accuracy": correct / len(rows),
        "per_group": {k: {"correct": v[0], "total": v[1]} for k, v in stats.items()},
        "failures": failures,
    }, indent=2), encoding="utf-8")
    print(f"\nFull results -> {out_path}")


if __name__ == "__main__":
    sys.exit(main())
