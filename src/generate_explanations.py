"""Generate worked explanations for training questions using a teacher LLM.

Self-distillation: a (larger) instruct model reads each question + correct
answer and writes a 1-3 sentence explanation. The enriched JSONL then becomes
the training set for a second fine-tune pass — models trained on explanations
reason better than ones trained on bare answer letters.

Runs where a GPU lives (Kaggle/Colab). Designed for incremental progress:
saves every --save-every records so a session timeout loses little.

Usage (Kaggle cell):
    # upload train.jsonl + this script, then:
    !python src/generate_explanations.py \
        --data /kaggle/input/exam-questions/train.jsonl \
        --out /kaggle/working/train_with_explanations.jsonl \
        --teacher unsloth/Qwen2.5-7B-Instruct-bnb-4bit \
        --subjects mathematics,physics --batch-size 8

    # resume after interruption (skips already-processed lines):
    !python src/generate_explanations.py --data ... --out ... --resume
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

EXPLAIN_PROMPT = """You are an expert teacher for Nigerian exams (JAMB/WAEC/NECO).
Solve this question yourself — do NOT assume any answer.

{body}

Requirements:
- Show the reasoning STEPS first (formulas, substitutions, key facts), plain text, no markdown
- 3-6 sentences of genuine reasoning that leads to YOUR answer
- End with exactly: "Correct Answer: <LETTER>. <option text>"
- Do NOT restate the question"""


def load_teacher(model_name: str, device: str, backend: str = "auto"):
    import torch

    if backend == "unsloth" or (backend == "auto" and "unsloth" in model_name):
        from unsloth import FastLanguageModel
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name, max_seq_length=2048, load_in_4bit=True)
        FastLanguageModel.for_inference(model)
        return model, tokenizer

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16),
        device_map=device)
    model.eval()
    return model, tokenizer


def make_body(ex: dict) -> str:
    # blind prompt: question + options only — NO answer shown to the teacher
    return f"{ex['instruction']}\n\n{ex.get('input','')}"


def generate_batch(model, tokenizer, device: str, bodies: list[str],
                   max_new_tokens: int = 150) -> list[str]:
    import torch

    prompts = [tokenizer.apply_chat_template(
        [{"role": "user", "content": EXPLAIN_PROMPT.format(body=b)}],
        tokenize=False, add_generation_prompt=True) for b in bodies]

    # tokenize with padding for batch
    enc = tokenizer(prompts, return_tensors="pt", padding=True,
                    truncation=True, max_length=2048).to(device)
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            temperature=0.3,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    # decode only generated part per row — return RAW text for verification
    results = []
    for i, row in enumerate(out):
        gen = row[enc.input_ids.shape[1]:]
        text = tokenizer.decode(gen, skip_special_tokens=True).strip()
        results.append(text)
    return results


def verify_and_build(resp_text: str, gold_output: str):
    """Keep explanation ONLY if teacher's own answer letter == gold letter.
    Returns (new_output, verified)."""
    gold_m = re.search(r"Correct Answer:\s*([A-J])", gold_output)
    if not gold_m:
        return gold_output, False
    gold_letter = gold_m.group(1)

    t_m = re.search(r"Correct Answer:\s*([A-J])", resp_text)
    if not t_m or t_m.group(1) != gold_letter:
        return gold_output, False

    reasoning = re.split(r"Correct Answer:", resp_text)[0].strip()
    reasoning = re.sub(r"^(here'?s|sure|certainly|explanation:?|solution:?)\s*[:.\-]*\s*",
                       "", reasoning, flags=re.I)
    reasoning = re.sub(r"\s+", " ", reasoning).strip()[:900]
    if len(reasoning) < 40:
        return gold_output, False

    gold_line = gold_output.strip().split("\n")[0]
    return f"Explanation: {reasoning}\n\n{gold_line}", True


def clean_explanation(text: str) -> str:
    # strip common preamble/model chatter
    text = re.sub(r"^(here\'?s|sure|certainly|explanation:?|answer:?)\s*[:.\-]*\s*",
                  "", text.strip(), flags=re.I)
    # collapse whitespace, cap length
    text = re.sub(r"\s+", " ", text).strip()
    return text[:600]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="input train.jsonl")
    p.add_argument("--out", required=True, help="output enriched JSONL")
    p.add_argument("--teacher", default="unsloth/Qwen2.5-14B-Instruct-bnb-4bit",
                   help="teacher model — 14B fits T4/P100 in 4bit; verification "
                        "gate discards explanations where the teacher's own "
                        "answer doesn't match the gold key")
    p.add_argument("--backend", default="auto", choices=["auto", "unsloth", "hf"],
                   help="auto = unsloth for unsloth/* models, HF+bnb otherwise")
    p.add_argument("--subjects", default="mathematics,physics",
                   help="comma-separated subjects to enrich; all other rows "
                        "pass through unchanged. Empty string = all rows.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=150)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--resume", action="store_true",
                   help="skip records already in --out")
    args = p.parse_args()

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8")]

    subjects = [s.strip().lower() for s in args.subjects.split(",") if s.strip()]

    def needs_expl(ex: dict) -> bool:
        if not subjects:
            return True
        inst = ex.get("instruction", "").lower()
        return any(f"{s} question" in inst for s in subjects)

    targets = [ex for ex in rows if needs_expl(ex)]
    passthrough = [ex for ex in rows if not needs_expl(ex)]
    print(f"Subjects {subjects or 'ALL'}: {len(targets)} to explain, "
          f"{len(passthrough)} pass through unchanged")

    out_path = Path(args.out)
    out_existed = out_path.exists()
    done = 0
    if args.resume and out_existed:
        # output file layout: passthrough rows first, then enriched targets —
        # resume position = number of already-written target records
        done = max(0, sum(1 for _ in out_path.open(encoding="utf-8"))
                   - len(passthrough))
        print(f"Resuming: {done} target records already written")

    targets = targets[done:]
    if not targets:
        print("Nothing to do — all target records already processed.")
        if not (args.resume and out_path.exists()):
            with out_path.open("w", encoding="utf-8") as fh:
                for ex in passthrough:
                    fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
        return

    print(f"Teacher: {args.teacher} | {len(targets)} records to explain")
    model, tokenizer = load_teacher(args.teacher, args.device, args.backend)

    with out_path.open("a", encoding="utf-8") as fh:
        # first run writes passthrough rows at the top so resume math works
        if done == 0 and not (args.resume and out_existed):
            for ex in passthrough:
                fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
            fh.flush()

        verified = skipped = 0
        for i in range(0, len(targets), args.batch_size):
            batch = targets[i:i + args.batch_size]
            bodies = [make_body(ex) for ex in batch]
            try:
                responses = generate_batch(model, tokenizer, args.device,
                                            bodies, args.max_new_tokens)
            except Exception as e:  # noqa: BLE001
                print(f"  batch {i}: failed ({e}) — writing without explanation")
                responses = [""] * len(batch)

            for ex, resp in zip(batch, responses):
                new_output, ok = verify_and_build(resp, ex["output"])
                verified += ok
                skipped += (not ok)
                ex = dict(ex)
                ex["output"] = new_output
                fh.write(json.dumps(ex, ensure_ascii=False) + "\n")

            if (i // args.batch_size) % max(1, args.save_every // args.batch_size) == 0:
                fh.flush()
                print(f"  {done + i + len(batch)}/{done + len(targets)} "
                      f"({100*(done+i+len(batch))/(done+len(targets)):.0f}%) "
                      f"verified={verified} skipped={skipped}")

    print(f"Done -> {out_path}")


if __name__ == "__main__":
    sys.exit(main())
