"""Fetch exam questions from Hugging Face datasets -> data/raw/hf/*.json.

Tries a curated list of Nigerian-exam and general MCQ datasets. Each dataset
has a different schema, so we map common field names heuristically into a
common raw record:

    {
      "source": "hf:<dataset_id>",
      "exam": "JAMB" | "WAEC" | "NECO" | "OTHER",
      "subject": str | null,
      "year": int | null,
      "question": str,
      "options": {"A": str, ...} | null,
      "answer": str | null,          # e.g. "B" or the answer text
      "explanation": str | null,
      "image": str | null            # URL if the question is image-based
    }

Usage:
    python src/fetch_hf.py                      # all known datasets
    python src/fetch_hf.py --datasets mhardalov/exams
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from datasets import load_dataset

OUT_DIR = Path("data/raw/hf")

# dataset_id -> preferred splits to try, in order
CANDIDATE_DATASETS = {
    # clean JAMB Q/A (254 questions)
    "remi54/Jamb-ai-dataset": ["train"],
    # Hausa JAMB-style reading-comprehension MCQs (Davlan)
    "Davlan/NaijaRC": ["train", "test", "validation", "all", "data", "default"],
    # African-language MCQs about photos (image-based; needs vision step)
    "vnahata/AfriMCQA-multiple-choice": ["train", "test", "validation", "all", "data", "default"],
    # general multi-choice exam questions (has non-standard split/config names)
    "mhardalov/exams": ["all", "train", "test", "default"],
    # 837 WAEC/NECO questions, image-based (English/Yoruba/Igbo/Hausa)
    "LyngualLabs/Nigerian-Language-Exams-VQA": ["train"],
}

FIELD_CANDIDATES = {
    "question": ["question", "q", "prompt", "text", "problem", "query", "instruction"],
    "answer": ["answer", "correct_answer", "correct", "label", "solution", "a"],
    "subject": ["subject", "course", "topic", "discipline"],
    "year": ["year", "exam_year"],
    "explanation": ["explanation", "rationale", "solution_text", "reasoning"],
}

OPTION_KEYS = ["options", "choices", "answers", "alternatives", "answers_list"]
OPTION_LETTERS = "ABCDEFGHIJ"

EXAM_RE = re.compile(r"\b(JAMB|UTME|WAEC|NECO|BECE|NABTEB)\b", re.I)
YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")


def first_present(row: dict, names: list[str]):
    lowered = {str(k).lower(): v for k, v in row.items()}
    for n in names:
        if n in lowered and lowered[n] not in (None, ""):
            return lowered[n]
    return None


def detect_exam(*texts) -> str:
    blob = " ".join(str(t) for t in texts if t)
    m = EXAM_RE.search(blob)
    return m.group(1).upper().replace("UTME", "JAMB") if m else "OTHER"


def detect_year(*texts):
    for t in texts:
        if t:
            m = YEAR_RE.search(str(t))
            if m:
                return int(m.group(0))
    return None


def normalize_options(row: dict, answer) -> tuple[dict | None, str | None]:
    """Return ({'A': '...', ...}, answer_letter_or_None)."""
    raw = None
    for k in OPTION_KEYS:
        if k in {str(x).lower() for x in row.keys()}:
            raw = row[next(x for x in row if str(x).lower() == k)]
            break
    if raw is None:
        # Some datasets store options as separate fields a/b/c/d or option_a...
        lettered = {}
        for k, v in row.items():
            kl = str(k).lower().strip(" _")
            m = re.fullmatch(r"(?:option_?)?([a-d])", kl) or re.fullmatch(r"([a-d])_?(?:option)?", kl)
            if m and isinstance(v, str):
                lettered[m.group(1).upper()] = v
        if len(lettered) >= 2:
            return dict(sorted(lettered.items())), _letter_from(answer, lettered)
        return None, str(answer)[:300] if answer else None

    # raw may be list[str], list[dict], dict, or str
    options: dict[str, str] = {}
    if isinstance(raw, dict):
        for i, (k, v) in enumerate(raw.items()):
            letter = str(k).strip().upper()[:1] or OPTION_LETTERS[i]
            options[letter] = str(v)
    elif isinstance(raw, (list, tuple)):
        for i, v in enumerate(raw):
            letter = OPTION_LETTERS[i]
            if isinstance(v, dict):
                text = v.get("text") or v.get("content") or v.get("answer") or str(v)
            else:
                text = str(v)
            options[letter] = text
    elif isinstance(raw, str):
        # "A) foo  B) bar" style — best effort
        parts = re.split(r"(?<!\w)([A-J])[).:]", raw)
        # parts alternates [pre, letter, text, letter, text...]
        for i in range(1, len(parts) - 1, 2):
            options[parts[i]] = parts[i + 1].strip()
        if not options:
            return None, str(answer)[:300] if answer else None

    answer_letter = None
    if answer is not None:
        s = str(answer).strip()
        if s.upper() in options:
            answer_letter = s.upper()
        else:
            # try to match answer text to an option
            for letter, text in options.items():
                if text.strip().lower() == s.lower():
                    answer_letter = letter
                    break
            if answer_letter is None:
                # numeric index?
                if s.isdigit() and 0 <= int(s) < len(options):
                    answer_letter = sorted(options)[int(s)]

    return options, answer_letter


def _letter_from(answer, lettered: dict) -> str | None:
    if answer is None:
        return None
    s = str(answer).strip().upper()
    if s in lettered:
        return s
    for letter, text in lettered.items():
        if text.strip().lower() == str(answer).strip().lower():
            return letter
    return str(answer)[:300]


def row_to_record(row: dict, ds_id: str) -> dict | None:
    question = first_present(row, FIELD_CANDIDATES["question"])

    # image field (VQA datasets). Raw arrow rows give image as
    # {"bytes": ..., "path": ...}; decoded rows give a PIL Image.
    image = None
    for k in ("image", "img", "picture", "image_url", "url"):
        if k in {str(x).lower() for x in row.keys()}:
            v = row[next(x for x in row if str(x).lower() == k)]
            if isinstance(v, str) and v.startswith("http"):
                image = v
            elif isinstance(v, dict) and (v.get("path") or v.get("bytes")):
                image = f"hf-inline:{ds_id}"
            elif v is not None and not isinstance(v, str):
                # PIL image -> keep marker; vision_transcribe.py handles it
                image = f"hf-inline:{ds_id}"
            break

    # keep image-only rows (question text lives inside the image)
    if (not question or not isinstance(question, str) or len(question.strip()) < 5) and not image:
        return None
    if not isinstance(question, str):
        question = ""

    answer = first_present(row, FIELD_CANDIDATES["answer"])
    subject = first_present(row, FIELD_CANDIDATES["subject"])
    year = first_present(row, FIELD_CANDIDATES["year"])
    explanation = first_present(row, FIELD_CANDIDATES["explanation"])

    options, answer_norm = normalize_options(row, answer)

    exam = detect_exam(question, subject, " ".join(str(v) for v in row.values() if isinstance(v, str))[:500])

    return {
        "source": f"hf:{ds_id}",
        "exam": exam,
        "subject": str(subject) if subject else None,
        "year": int(year) if str(year).isdigit() else detect_year(year, question),
        "question": question.strip(),
        "options": options,
        "answer": answer_norm,
        "explanation": str(explanation).strip() if explanation else None,
        "image": image,
    }


def iter_rows(ds):
    """Yield raw row dicts. Uses the underlying arrow table so image columns
    don't trigger PIL decoding (which crashes on missing files)."""
    try:
        rows = ds.data.to_pylist()
    except Exception:  # noqa: BLE001
        rows = list(ds)
    yield from rows


def fetch_dataset(ds_id: str, splits: list[str], limit: int | None) -> list[dict]:
    records = []
    loaded: list[tuple[str, object]] = []

    # Preferred path: load_dataset(id) returns a DatasetDict with the real
    # split names — handles datasets with non-standard splits.
    try:
        dd = load_dataset(ds_id)
        if hasattr(dd, "items"):
            loaded = list(dd.items())
        else:
            loaded = [("all", dd)]
    except Exception as e:  # noqa: BLE001
        print(f"  {ds_id}: DatasetDict load failed ({type(e).__name__}), "
              f"trying individual splits")

    if not loaded:
        for split in splits:
            try:
                ds = load_dataset(ds_id, split=split)
                loaded.append((split, ds))
            except Exception as e:  # noqa: BLE001
                print(f"  {ds_id} [{split}]: unavailable ({type(e).__name__})")
                continue

    for split, ds in loaded:
        print(f"  {ds_id} [{split}]: {len(ds)} rows")
        count = 0
        for row in iter_rows(ds):
            rec = row_to_record(row, ds_id)
            if rec:
                records.append(rec)
            count += 1
            if limit and count >= limit:
                break
        if limit and len(records) >= limit:
            break
    return records


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="*", default=list(CANDIDATE_DATASETS),
                   help="HF dataset ids (default: built-in list)")
    p.add_argument("--limit", type=int, default=None, help="max records per dataset")
    p.add_argument("--out-dir", default=str(OUT_DIR))
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_records = []
    for ds_id in args.datasets:
        splits = CANDIDATE_DATASETS.get(ds_id, ["train", "test"])
        print(f"Loading {ds_id} ...")
        records = fetch_dataset(ds_id, splits, args.limit)
        safe = ds_id.replace("/", "__")
        path = out_dir / f"{safe}.json"
        path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  -> {len(records)} records saved to {path}")
        all_records.extend(records)

    merged = out_dir / "_all_hf.json"
    merged.write_text(json.dumps(all_records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nTotal: {len(all_records)} records -> {merged}")


if __name__ == "__main__":
    main()
