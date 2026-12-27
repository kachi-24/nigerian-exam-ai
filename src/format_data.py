"""Normalize all raw records into instruction-tuning JSONL and dedupe.

Reads every *.json under data/raw/ (produced by fetch_aloc.py, fetch_hf.py,
pdf_to_jsonl.py) and writes:

    data/processed/train.jsonl      — all usable records
    data/processed/val.jsonl        — held-out split (--val-frac)
    data/processed/skipped.jsonl    — records dropped, with reason

Record schema (Alpaca-style, matches Unsloth SFTTrainer):

    {
      "instruction": "Solve this {EXAM} {subject} question and give the correct
                      option with a brief explanation.",
      "input": "<question text>\\nA. ...\\nB. ...\\nC. ...\\nD. ...",
      "output": "Correct Answer: {letter}. {option text}\\n\\nExplanation: ..."
    }

Questions without options/answers are kept only if they have an answer;
image-based questions (from VQA datasets) are skipped with a note since the
text-only model can't see them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).lower()).strip()


def render_options(options: dict | None) -> str:
    if not options:
        return ""
    lines = []
    for letter in sorted(options):
        lines.append(f"{letter}. {options[letter].strip()}")
    return "\n".join(lines)


def build_record(rec: dict) -> tuple[dict | None, str | None]:
    """Return (jsonl_record, skip_reason)."""
    question = (rec.get("question") or "").strip()
    if len(question) < 10:
        return None, "question_too_short"
    if rec.get("image"):
        return None, "image_based"

    options = rec.get("options")
    answer = rec.get("answer")
    explanation = (rec.get("explanation") or "").strip()

    exam = (rec.get("exam") or "exam").upper()
    subject = rec.get("subject") or "General"

    opts_text = render_options(options)
    input_text = question if not opts_text else f"{question}\n{opts_text}"

    # Resolve answer letter + text
    answer_letter = None
    answer_text = None
    if options:
        if answer and str(answer).strip().upper() in options:
            answer_letter = str(answer).strip().upper()
        elif answer:
            # maybe answer is the option text
            for letter, text in options.items():
                if norm_text(text) == norm_text(answer):
                    answer_letter = letter
                    break
            if answer_letter is None and str(answer).strip().isdigit():
                idx = int(str(answer).strip())
                ordered = sorted(options)
                if 0 <= idx < len(ordered):
                    answer_letter = ordered[idx]
        if answer_letter is None:
            return None, "unresolved_answer"
        answer_text = options[answer_letter].strip()
        answer_out = f"Correct Answer: {answer_letter}. {answer_text}"
    else:
        if not answer:
            return None, "no_answer"
        answer_out = f"Correct Answer: {str(answer).strip()}"

    if explanation:
        explanation = explanation[:1500]
        answer_out += f"\n\nExplanation: {explanation}"

    instruction = (
        f"Solve this {exam} {subject} question. "
        "Choose the correct option and give a brief explanation."
        if options else
        f"Answer this {exam} {subject} question with a brief explanation."
    )

    return {
        "instruction": instruction,
        "input": input_text[:8000],
        "output": answer_out[:3000],
    }, None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", default=str(RAW_DIR))
    p.add_argument("--out-dir", default=str(OUT_DIR))
    p.add_argument("--val-frac", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    raw_dir, out_dir = Path(args.raw_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # dedupe key: normalized question + options text
    seen = set()
    train, skipped = [], []
    files = sorted(raw_dir.rglob("*.json"))
    if not files:
        raise SystemExit(f"No raw JSON found under {raw_dir}. Run fetch_*.py first.")

    n_raw = 0
    for f in files:
        try:
            records = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            print(f"skip {f}: {e}")
            continue
        if isinstance(records, dict):
            records = [records]
        for rec in records:
            n_raw += 1
            question = norm_text(rec.get("question", ""))
            opts = norm_text(json.dumps(rec.get("options") or {}, sort_keys=True))
            key = hashlib.md5(f"{question}|{opts}".encode()).hexdigest()
            if key in seen:
                skipped.append({"reason": "duplicate", "record": rec})
                continue
            seen.add(key)

            out, reason = build_record(rec)
            if out is None:
                skipped.append({"reason": reason, "record": rec})
            else:
                train.append(out)

    random.Random(args.seed).shuffle(train)
    n_val = max(1, int(len(train) * args.val_frac)) if train else 0
    val, train = train[:n_val], train[n_val:]

    def dump(name, rows):
        path = out_dir / name
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} records -> {path}")

    dump("train.jsonl", train)
    dump("val.jsonl", val)
    dump("skipped.jsonl", skipped)
    print(f"\nRaw records: {n_raw} | kept: {len(train) + len(val)} | skipped: {len(skipped)}")


if __name__ == "__main__":
    main()
