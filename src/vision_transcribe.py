"""Transcribe image-based exam questions into text records using a VLM.

This unlocks the image-based sources that format_data.py otherwise skips:

  - Hugging Face VQA datasets (LyngualLabs/Nigerian-Language-Exams-VQA,
    vnahata/AfriMCQA-multiple-choice, ...) — the `image` column is a PIL image.
  - Any raw record in data/raw/** with an "image" URL (ALOC imageUrl, SdashAPI
    diagrams) — the image is downloaded and transcribed.

A vision-language model reads each question image and returns strict JSON:
{question, options{A..E}, answer_letter, explanation}. Output records use the
common raw schema, so format_data.py picks them up automatically.

Requires: pip install torch transformers pillow requests
A GPU with ~6-16GB VRAM is recommended (model-dependent). On CPU this is slow
but works for small batches.

Examples:
    python src/vision_transcribe.py --datasets LyngualLabs/Nigerian-Language-Exams-VQA --limit 20
    python src/vision_transcribe.py --scan-raw            # all image URLs in data/raw
    python src/vision_transcribe.py --model Qwen/Qwen2.5-VL-7B-Instruct   # more accurate, needs ~16GB
"""

from __future__ import annotations

import argparse
import io
import json
import re
from pathlib import Path

PROMPT = (
    "This image shows a multiple-choice exam question. Transcribe it EXACTLY. "
    "Return ONLY a JSON object with keys: "
    '"question" (full question text, preserve formulas as plain text/LaTeX), '
    '"options" (object mapping option letters to their full text, e.g. {"A": "...", "B": "..."}), '
    '"answer_letter" (the correct option letter if visible, else null), '
    '"explanation" (brief explanation if visible, else null). '
    "No markdown, no commentary."
)

OUT_DIR = Path("data/raw/vision")
RAW_DIR = Path("data/raw")

HF_DATASETS = [
    "LyngualLabs/Nigerian-Language-Exams-VQA",
    "vnahata/AfriMCQA-multiple-choice",
]


def load_vlm(model_name: str, device: str):
    import torch
    from transformers import AutoProcessor

    model = None
    for cls_name in ("Qwen2_5_VLForConditionalGeneration", "Qwen2VLForConditionalGeneration"):
        try:
            mod = __import__("transformers")
            cls = getattr(mod, cls_name, None)
            if cls is None:
                continue
            model = cls.from_pretrained(model_name, dtype="auto", device_map=device)
            break
        except Exception:
            continue
    if model is None:
        # generic fallback
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            model_name, dtype="auto", device_map=device)

    processor = AutoProcessor.from_pretrained(model_name)
    return model, processor


def transcribe(model, processor, image, prompt: str = PROMPT) -> dict | None:
    messages = [{
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": prompt},
        ],
    }]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=900, do_sample=False)
    gen = out[0][inputs.input_ids.shape[1]:]
    raw = processor.batch_decode([gen], skip_special_tokens=True)[0]
    return parse_json(raw)


def parse_json(text: str) -> dict | None:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
    return None


def find_image_column(ds) -> str | None:
    for col in ds.column_names:
        try:
            v = ds[0][col]
        except Exception:  # noqa: BLE001
            continue
        # datasets.Image returns PIL.Image.Image
        if v is not None and type(v).__module__.startswith("PIL"):
            return col
        if v is not None and hasattr(v, "convert") and hasattr(v, "size"):
            return col
    return None


def transcribed_to_record(parsed: dict, meta: dict) -> dict | None:
    question = (parsed.get("question") or "").strip()
    if len(question) < 5:
        return None
    options = parsed.get("options") or None
    if isinstance(options, dict):
        options = {str(k).strip().upper()[:1]: str(v) for k, v in options.items()}
    else:
        options = None
    answer = parsed.get("answer_letter") or meta.get("answer")
    return {
        "source": "vision:" + meta.get("source", "unknown"),
        "exam": meta.get("exam") or "OTHER",
        "subject": meta.get("subject"),
        "year": meta.get("year"),
        "question": question[:4000],
        "options": options,
        "answer": str(answer).strip().upper()[:1] if answer else None,
        "explanation": parsed.get("explanation") or meta.get("explanation"),
        "image": None,
        "language": meta.get("language"),
    }


def process_hf_dataset(model, processor, ds_id: str, split: str, limit: int | None) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset(ds_id, split=split)
    img_col = find_image_column(ds)
    if img_col is None:
        print(f"  {ds_id}[{split}]: no image column, skipping")
        return []
    print(f"  {ds_id}[{split}]: {len(ds)} rows, image col '{img_col}'")

    records = []
    for i, row in enumerate(ds):
        if limit and len(records) >= limit:
            break
        img = row.get(img_col)
        if img is None:
            continue
        try:
            parsed = transcribe(model, processor, img)
        except Exception as e:  # noqa: BLE001
            print(f"    row {i}: transcription failed: {e}")
            continue
        if not parsed:
            print(f"    row {i}: unparseable VLM output")
            continue
        meta = {
            "source": f"hf:{ds_id}",
            "exam": str(row.get("exam") or "").upper() or None,
            "subject": row.get("subject"),
            "year": int(row["year"]) if str(row.get("year", "")).isdigit() else None,
            "answer": row.get("answer"),
            "language": row.get("language"),
            "explanation": row.get("explanation"),
        }
        rec = transcribed_to_record(parsed, meta)
        if rec:
            records.append(rec)
        if (i + 1) % 10 == 0:
            print(f"    processed {i + 1} rows -> {len(records)} records")
    return records


def download_image(url: str):
    import requests
    from PIL import Image

    r = requests.get(url, timeout=30)
    r.raise_for_status()
    return Image.open(io.BytesIO(r.content)).convert("RGB")


def process_raw_images(model, processor, limit: int | None) -> list[dict]:
    """Scan data/raw/**/*.json for records with http image URLs."""
    import requests  # noqa: F401  (used by download_image)

    records = []
    for f in sorted(RAW_DIR.rglob("*.json")):
        if "vision" in f.parts:
            continue
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if isinstance(data, dict):
            data = [data]
        for rec in data:
            if limit and len(records) >= limit:
                return records
            img_url = rec.get("image")
            if not (isinstance(img_url, str) and img_url.startswith("http")):
                continue
            try:
                img = download_image(img_url)
                parsed = transcribe(model, processor, img)
            except Exception as e:  # noqa: BLE001
                print(f"  {f.name} image {img_url[:60]}...: {e}")
                continue
            if not parsed:
                continue
            meta = {
                "source": f"img:{rec.get('source', f.stem)}",
                "exam": rec.get("exam"),
                "subject": rec.get("subject"),
                "year": rec.get("year"),
                "answer": rec.get("answer"),
                "explanation": rec.get("explanation"),
            }
            out = transcribed_to_record(parsed, meta)
            if out:
                records.append(out)
    return records


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct",
                   help="VLM to use. Qwen/Qwen2.5-VL-7B-Instruct is more accurate "
                        "but needs ~16GB VRAM.")
    p.add_argument("--datasets", nargs="*", default=HF_DATASETS,
                   help="HF dataset ids with image columns")
    p.add_argument("--splits", nargs="*", default=["train", "test", "validation"],
                   help="splits to try per dataset")
    p.add_argument("--scan-raw", action="store_true",
                   help="also transcribe http image URLs found in data/raw/**/*.json")
    p.add_argument("--limit", type=int, default=None,
                   help="max images per dataset / total for --scan-raw")
    p.add_argument("--device", default=None,
                   help="cuda or cpu (default: auto-detect)")
    p.add_argument("--out-dir", default=str(OUT_DIR))
    args = p.parse_args()

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading VLM {args.model} on {device} ...")
    model, processor = load_vlm(args.model, device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_records = []

    for ds_id in args.datasets:
        for split in args.splits:
            try:
                records = process_hf_dataset(model, processor, ds_id, split, args.limit)
            except Exception as e:  # noqa: BLE001
                print(f"  {ds_id}[{split}]: {type(e).__name__}: {e}")
                continue
            if records:
                safe = ds_id.replace("/", "__")
                path = out_dir / f"{safe}__{split}.json"
                path.write_text(json.dumps(records, indent=2, ensure_ascii=False),
                                encoding="utf-8")
                print(f"  saved {len(records)} -> {path}")
                all_records.extend(records)

    if args.scan_raw:
        records = process_raw_images(model, processor, args.limit)
        if records:
            path = out_dir / "raw_image_urls.json"
            path.write_text(json.dumps(records, indent=2, ensure_ascii=False),
                            encoding="utf-8")
            print(f"  saved {len(records)} -> {path}")
            all_records.extend(records)

    merged = out_dir / "_all_vision.json"
    merged.write_text(json.dumps(all_records, indent=2, ensure_ascii=False),
                      encoding="utf-8")
    print(f"\nTotal transcribed: {len(all_records)} -> {merged}")


if __name__ == "__main__":
    main()
