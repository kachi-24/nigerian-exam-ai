"""Clean train.jsonl before explanation generation.

Fixes audit findings:
  - strips HTML tags from scraped questions (<sup>, <sub>, <br>, etc.)
  - normalizes common math-notation corruption
  - dedupes by normalized question stem
  - validates every JSONL line parses
  - drops rows with empty instruction/input/output

Usage:
    python src/clean_data.py --data data/processed/train.jsonl --out data/processed/train_clean.jsonl
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path


def clean_text(t: str) -> str:
    if not t:
        return t
    t = html.unescape(t)                      # &sup2; &amp; etc
    t = re.sub(r"<su[pb]>(.*?)</su[pb]>", r"^\1", t, flags=re.I | re.S)  # <sup>2</sup> -> ^2
    t = re.sub(r"<su[pb]>(.*?)</su[pb]>", r"_\1", t, flags=re.I | re.S)  # fallback sub
    t = re.sub(r"</?(?:sup|sub|br|p|div|span|b|i|u|em|strong|font|a)\b[^>]*>", " ", t, flags=re.I)
    t = re.sub(r"<[^>]+>", "", t)             # any remaining tags
    # common OCR/spacing repairs seen in audit
    t = re.sub(r"\b(hree|he three)\b", "three", t)
    t = re.sub(r"\bNickei\b", "Nickel", t)
    t = re.sub(r"\bvolatge\b", "voltage", t)
    t = re.sub(r"\bbest on\b", "based on", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    t = re.sub(r" *\n *", "\n", t)
    return t.strip()


def norm_stem(ex: dict) -> str:
    """Dedup key: instruction + input, lowercased, alnum only."""
    s = (ex.get("instruction", "") + " " + ex.get("input", "")).lower()
    return re.sub(r"[^a-z0-9]", "", s)[:300]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    rows, bad_json, empty, seen, out_rows = 0, 0, 0, set(), []

    for line in open(args.data, encoding="utf-8"):
        rows += 1
        try:
            ex = json.loads(line)
        except json.JSONDecodeError:
            bad_json += 1
            continue
        if not all(str(ex.get(k, "")).strip() for k in ("instruction", "input", "output")):
            empty += 1
            continue
        for k in ("instruction", "input", "output"):
            ex[k] = clean_text(ex[k])
        key = norm_stem(ex)
        if key in seen:
            continue
        seen.add(key)
        out_rows.append(ex)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for ex in out_rows:
            fh.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"in={rows} out={len(out_rows)} "
          f"(bad_json={bad_json} empty={empty} dupes={rows-bad_json-empty-len(out_rows)})")


if __name__ == "__main__":
    sys.exit(main())
