"""Convert exam PDFs into structured records for the training pipeline.

Pipeline:
  1. Extract text. Prefers Marker/Docling if installed (better for math &
     formulas), falls back to PyMuPDF.
  2. Optionally send extracted text to an OpenAI-compatible LLM endpoint with a
     strict JSON schema to split it into questions (--llm-base-url).
  3. Otherwise use built-in heuristics: find "1. ... A. ... B. ... C. ... D. ..."
     blocks and an answer key ("1- C", "1. C", "ANS: 1C" etc.).

Output: data/raw/pdf/<name>.json  — same record schema as fetch_hf.py.

Usage:
    python src/pdf_to_jsonl.py data/pdfs/*.pdf
    python src/pdf_to_jsonl.py paper.pdf --llm-base-url http://localhost:11434/v1 --llm-model llama3.1
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

PDF_DIR = Path("data/pdfs")
OUT_DIR = Path("data/raw/pdf")

# ---------- extraction ----------

def extract_pymupdf(path: Path) -> str:
    import fitz  # PyMuPDF

    doc = fitz.open(path)
    pages = []
    for i, page in enumerate(doc):
        pages.append(f"\n--- page {i + 1} ---\n" + page.get_text("text"))
    return "\n".join(pages)


def extract_marker(path: Path) -> str:
    """Requires `pip install marker-pdf`. Returns markdown-ish text."""
    from marker.converters.pdf import PdfConverter
    from marker.models import create_model_dict
    from marker.output import text_from_rendered

    converter = PdfConverter(artifact_dict=create_model_dict())
    rendered = converter(str(path))
    text, _, _ = text_from_rendered(rendered)
    return text


def extract_text(path: Path, method: str) -> str:
    if method == "marker":
        try:
            return extract_marker(path)
        except ImportError:
            print("  marker-pdf not installed, falling back to PyMuPDF")
    return extract_pymupdf(path)


# ---------- heuristic structuring ----------

# Matches an option letter followed by text: "A. foo" / "A) foo" / "A - foo"
OPT_RE = re.compile(r"(?:^|\n)\s*([A-J])\s*[.)\-:]\s*", re.M)
# Matches a numbered question start: "1." "1)" "Question 1" "Q1."
Q_RE = re.compile(r"(?:^|\n)\s*(?:Question\s*)?(\d{1,3})\s*[.)]\s+", re.M)
# Answer-key lines: "1- C" "1. C" "ANS: 1C" "1=C" "1: C"
ANS_RE = re.compile(
    r"(?:ANS(?:WER)?[:\s]*)?(\d{1,3})\s*[-–=:.]?\s*([A-J])\b", re.I
)

LETTERS = "ABCDEFGHIJ"


def parse_answer_key(text: str) -> dict[int, str]:
    """Find answer-key sections near the end of the document."""
    answers: dict[int, str] = {}
    # Look at last ~25% of text where keys usually live
    tail = text[int(len(text) * 0.6):]
    for m in ANS_RE.finditer(tail):
        num, letter = int(m.group(1)), m.group(2).upper()
        # heuristic: real answer keys have many sequential numbers
        if num not in answers:
            answers[num] = letter
    # sanity: keep only if we found a plausible key (>=5 entries)
    return answers if len(answers) >= 5 else {}


def split_questions(text: str) -> list[dict]:
    """Split raw text into candidate question blocks."""
    q_matches = list(Q_RE.finditer(text))
    if len(q_matches) < 3:
        return []

    blocks = []
    for i, m in enumerate(q_matches):
        start = m.end()
        end = q_matches[i + 1].start() if i + 1 < len(q_matches) else len(text)
        body = text[start:end]
        # stop block at answer-key section if it starts inside
        blocks.append({"number": int(m.group(1)), "body": body.strip()})

    records = []
    answers = parse_answer_key(text)
    for b in blocks:
        options = {}
        opt_matches = list(OPT_RE.finditer(b["body"]))
        if len(opt_matches) >= 3:
            for j, om in enumerate(opt_matches):
                letter = om.group(1).upper()
                ostart = om.end()
                oend = opt_matches[j + 1].start() if j + 1 < len(opt_matches) else len(b["body"])
                opt_text = b["body"][ostart:oend].strip()
                if opt_text:
                    options[letter] = opt_text
            question = b["body"][: opt_matches[0].start()].strip()
        else:
            question = b["body"].strip()

        if len(question) < 10:
            continue

        records.append({
            "source": "pdf",
            "exam": "OTHER",
            "subject": None,
            "year": None,
            "question": question[:4000],
            "options": options or None,
            "answer": answers.get(b["number"]),
            "explanation": None,
            "image": None,
        })
    return records


# ---------- optional LLM structuring ----------

def structure_with_llm(text: str, base_url: str, model: str, api_key: str = "") -> list[dict]:
    """Ask an OpenAI-compatible endpoint (e.g. Ollama, LM Studio, OpenAI) to
    return questions as JSON. Expects the model to follow the schema."""
    import requests

    schema_hint = (
        'Return ONLY a JSON array. Each element: {"question": str, "options": '
        '{"A": str, "B": str, "C": str, "D": str}, "answer": "A|B|C|D|null", '
        '"explanation": str|null}. Split the text into all exam questions.'
    )
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    # chunk text to fit context
    chunk_size = 12000
    all_items = []
    for i in range(0, len(text), chunk_size):
        chunk = text[i:i + chunk_size]
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": schema_hint},
                {"role": "user", "content": chunk},
            ],
            "temperature": 0,
        }
        r = requests.post(f"{base_url.rstrip('/')}/chat/completions",
                          headers=headers, json=payload, timeout=300)
        r.raise_for_status()
        content = r.json()["choices"][0]["message"]["content"]
        # strip code fences
        content = re.sub(r"^```(?:json)?|```$", "", content.strip(), flags=re.M).strip()
        try:
            items = json.loads(content)
        except json.JSONDecodeError:
            m = re.search(r"\[.*\]", content, re.S)
            items = json.loads(m.group(0)) if m else []
        for it in items:
            all_items.append({
                "source": "pdf+llm",
                "exam": "OTHER",
                "subject": None,
                "year": None,
                "question": str(it.get("question", ""))[:4000],
                "options": it.get("options") or None,
                "answer": it.get("answer"),
                "explanation": it.get("explanation"),
                "image": None,
            })
    return all_items


def process_pdf(path: Path, args) -> list[dict]:
    print(f"Extracting {path.name} ...")
    text = extract_text(path, args.method)
    print(f"  {len(text)} chars extracted")

    if args.llm_base_url:
        records = structure_with_llm(text, args.llm_base_url, args.llm_model, args.llm_api_key)
    else:
        records = split_questions(text)
        if len(records) < 3:
            print("  Heuristic parsing found few questions. Re-run with "
                  "--method marker and/or --llm-base-url for better results.")
    print(f"  -> {len(records)} candidate questions")
    return records


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pdfs", nargs="*", help="PDF paths (default: all in data/pdfs/)")
    p.add_argument("--method", choices=["pymupdf", "marker"], default="pymupdf")
    p.add_argument("--llm-base-url", help="OpenAI-compatible endpoint for structuring")
    p.add_argument("--llm-model", default="llama3.1")
    p.add_argument("--llm-api-key", default="")
    p.add_argument("--exam", choices=["JAMB", "WAEC", "NECO", "OTHER"],
                   help="override exam label for all records from these PDFs")
    p.add_argument("--subject", help="override subject for all records")
    p.add_argument("--year", type=int, help="override year for all records")
    p.add_argument("--out-dir", default=str(OUT_DIR))
    args = p.parse_args()

    pdfs = [Path(x) for x in args.pdfs] if args.pdfs else sorted(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found. Put files in {PDF_DIR} or pass paths.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_records = []
    for pdf in pdfs:
        records = process_pdf(pdf, args)
        for r in records:
            r["subject"] = args.subject or r["subject"]
            r["exam"] = args.exam or r["exam"]
            r["year"] = args.year or r["year"]
        out = out_dir / f"{pdf.stem}.json"
        out.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  saved -> {out}")
        all_records.extend(records)

    merged = out_dir / "_all_pdf.json"
    merged.write_text(json.dumps(all_records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nTotal: {len(all_records)} records -> {merged}")


if __name__ == "__main__":
    main()
