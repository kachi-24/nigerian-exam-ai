"""Fetch WAEC/WASSCE and JAMB(UTME) questions from SdashAPI.

Docs/examples: https://www.sdashapi.com/datasets/wassce , /datasets/jamb

Auth: `AccessToken: <key>` header. Get a key at https://www.sdashapi.com.
Set env var SDASH_API_TOKEN (or pass --token).

Endpoints used:
  GET https://www.sdashapi.com/api/v4/q?examtype=&subject=&year=&country=&count=
  GET https://www.sdashapi.com/api/countries[/{cc}/subjects]

Examples:
    set SDASH_API_TOKEN=...
    python src/fetch_sdash.py --examtype wassce --subject mathematics --year 2023
    python src/fetch_sdash.py --examtype utme --subject physics --count 50
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests

BASE = "https://www.sdashapi.com/api"
OUT_DIR = Path("data/raw/sdash")

EXAMTYPES = ["wassce", "utme", "neco", "jupeb", "post_utme"]


def session_with_key(token: str) -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "AccessToken": token,
        "Accept": "application/json",
        "User-Agent": "exam-finetune-fetcher/1.0",
    })
    return s


def api_get(session: requests.Session, path: str, params: dict) -> dict | list:
    url = f"{BASE}{path}"
    for attempt in range(4):
        r = session.get(url, params=params, timeout=30)
        if r.status_code == 429:
            wait = 2 ** attempt * 5
            print(f"    rate-limited, sleeping {wait}s")
            time.sleep(wait)
            continue
        if r.status_code in (401, 403):
            sys.exit(f"Auth failed ({r.status_code}): {r.text[:300]}")
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"Failed after retries: {url}")


def discover_subjects(session: requests.Session, examtype: str, country: str = "NG") -> list[str]:
    """Try the documented subject-list endpoints; return [] if unavailable."""
    for path in (f"/countries/{country}/subjects", "/subjects"):
        try:
            data = api_get(session, path, {"examtype": examtype})
        except Exception:  # noqa: BLE001
            continue
        items = data.get("data", data) if isinstance(data, dict) else data
        if isinstance(items, list):
            names = []
            for it in items:
                if isinstance(it, str):
                    names.append(it)
                elif isinstance(it, dict):
                    names.append(it.get("name") or it.get("subject") or it.get("title") or "")
            names = [n for n in names if n]
            if names:
                return names
    return []


def normalize_record(q: dict) -> dict:
    """Map a SdashAPI question to the common raw schema."""
    def pick(*names):
        for n in names:
            if n in q and q[n] not in (None, ""):
                return q[n]
        return None

    options = pick("options", "choices", "answers")
    if isinstance(options, list):
        letters = "ABCDEFGH"
        options = {letters[i]: str(v) for i, v in enumerate(options) if i < len(letters)}
    elif isinstance(options, dict):
        options = {str(k).strip().upper()[:1]: str(v) for k, v in options.items()}
    else:
        options = None

    answer = pick("correctAnswer", "correct_answer", "answer", "key")
    # Sdash may return the full option text; keep as-is, format_data resolves.

    return {
        "source": "sdash",
        "exam": (pick("examtype", "examType", "exam") or "").upper(),
        "subject": pick("subject", "subjectName"),
        "year": pick("year", "examYear"),
        "question": pick("question", "text", "questionText", "prompt") or "",
        "options": options,
        "answer": answer,
        "explanation": pick("explanation", "solution", "answerExplanation"),
        "image": pick("image", "imageUrl", "diagram", "figure"),
        "topic": pick("topic", "subtopic"),
        "sdash_id": pick("id", "questionId"),
    }


def fetch(session: requests.Session, args) -> list[dict]:
    records: list[dict] = []

    examtypes = args.examtype or ["wassce"]
    subjects = args.subjects or []
    years = args.years or [None]

    # if no subjects given, try discovery once per examtype
    if not subjects:
        for et in examtypes:
            found = discover_subjects(session, et, args.country)
            print(f"{et}: discovered {len(found)} subjects" + ("" if found else " (none — pass --subjects)"))
            if found:
                subjects = found
                break
        subjects = subjects or ["mathematics", "english", "physics", "chemistry", "biology"]

    combos = [(et, s, y) for et in examtypes for s in subjects for y in years]
    total = len(combos) * args.pages
    n = 0
    for examtype, subject, year in combos:
        for page in range(args.pages):
            n += 1
            params = {
                "examtype": examtype,
                "subject": subject,
                "country": args.country,
                "count": args.count,
            }
            if year:
                params["year"] = year
            if page:
                params["page"] = page + 1  # guess; adjust if API uses offset/cursor
            try:
                data = api_get(session, "/v4/q", params)
            except requests.HTTPError as e:
                print(f"[{n}/{total}] {examtype}/{subject}/{year} p{page+1}: HTTP {e}")
                break
            except Exception as e:  # noqa: BLE001
                print(f"[{n}/{total}] {examtype}/{subject}/{year} p{page+1}: {e}")
                break

            items = data.get("data", data) if isinstance(data, dict) else data
            if not isinstance(items, list) or not items:
                break
            for q in items:
                if isinstance(q, dict):
                    records.append(normalize_record(q))
            print(f"[{n}/{total}] {examtype}/{subject}/{year} p{page+1}: {len(items)} q")
            if len(items) < args.count:
                break  # last page
            time.sleep(args.delay)
    return records


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--token", help="SdashAPI key (or set SDASH_API_TOKEN)")
    p.add_argument("--examtype", action="append", choices=EXAMTYPES,
                   help="repeatable; default: wassce")
    p.add_argument("--subjects", nargs="*", help="subject names")
    p.add_argument("--years", type=int, nargs="*", help="e.g. --years 2020 2021 2022")
    p.add_argument("--country", default="NG", help="ISO country code (NG, GH, SL, ...)")
    p.add_argument("--count", type=int, default=50, help="questions per request")
    p.add_argument("--pages", type=int, default=1, help="pages per subject-year")
    p.add_argument("--delay", type=float, default=0.3)
    p.add_argument("--out", default=str(OUT_DIR / "sdash_questions.json"))
    args = p.parse_args()

    token = args.token or os.environ.get("SDASH_API_TOKEN")
    if not token:
        sys.exit("No token. Set SDASH_API_TOKEN or pass --token.")

    session = session_with_key(token)
    records = fetch(session, args)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {len(records)} questions -> {out}")


if __name__ == "__main__":
    main()
