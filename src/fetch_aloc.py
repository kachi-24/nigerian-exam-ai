"""Fetch JAMB / WAEC / NECO questions from the ALOC Station API.

Verified against https://dev.aloc.com.ng/api/v1 (docs: https://aloc.com.ng/docs/questions).

Auth: `X-API-Key: <token>` header. Get a token at https://aloc.com.ng/.
Set env var ALOC_API_TOKEN (or pass --token).

Two fetch modes:

  --mode questions (default)
      GET /questions?examType=&subject=&year=&limit=15&cursor=...
      1 credit per request. Best for "all past questions" coverage —
      iterates exam x subject x year and follows cursor pagination.

  --mode generate
      POST /assessments/generate {examType, subject, count<=60, contentSource}
      5 credits per request, returns up to 60 mixed-year questions per call.
      Cheaper per question when you don't care about year coverage.

Record shape returned by the API is kept as-is under "raw"; format_data.py
consumes it via the normalized fields written by normalize_record() below.

Examples:
    set ALOC_API_TOKEN=aloc_...
    python src/fetch_aloc.py --exam jamb --subjects "Mathematics" "Physics" --years 2020 2021
    python src/fetch_aloc.py --mode generate --exam waec --subjects "English Language" --count 60
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests

DEFAULT_BASE = "https://dev.aloc.com.ng/api/v1"
OUT_DIR = Path("data/raw/aloc")

EXAMS = ["jamb", "waec", "neco", "post_utme"]

# Core subjects per exam. ALOC accepts free-text subject names; these cover the
# papers students actually sit. Extend freely — unknown subjects just return 0.
SUBJECTS = {
    "jamb": [
        "English Language", "Mathematics", "Physics", "Chemistry", "Biology",
        "Economics", "Government", "Civic Education", "Literature in English",
        "Geography", "Christian Religious Studies", "Islamic Religious Studies",
        "Commerce", "Agricultural Science", "Further Mathematics", "Accounting",
    ],
    "waec": [
        "English Language", "Mathematics", "Physics", "Chemistry", "Biology",
        "Economics", "Government", "Civic Education", "Literature in English",
        "Geography", "Christian Religious Studies", "Islamic Religious Studies",
        "Agricultural Science", "Further Mathematics", "Accounting",
        "Food and Nutrition", "Home Management", "Office Practice",
        "Commerce", "Marketing", "Fashion Design", "Fine Arts",
        "Technical Drawing", "Catering Craft Practice", "Animal Husbandry",
        "Woodwork", "Metalwork", "Auto Mechanics", "Building Construction",
        "Electrical Installation", "Electronics", "Applied Electricity",
        "Visual Arts", "Printing Craft", "Leather Goods", "Bookkeeping",
        "Insurance", "Typewriting", "French", "Arabic", "Music", "History",
    ],
    "neco": "same_as_waec",
    "post_utme": [],
}

# ALOC year range per docs: 1990-2030. JAMB digital archive is realistically
# ~2000+; WAEC/NECO similar. Narrow with --years to save credits.
DEFAULT_YEARS = list(range(2000, 2026))


def session_with_key(token: str) -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "X-API-Key": token,
        "Accept": "application/json",
        "Content-Type": "application/json",
        "User-Agent": "exam-finetune-fetcher/1.0",
    })
    return s


def api_get(session: requests.Session, base: str, path: str, params: dict) -> dict:
    url = f"{base.rstrip('/')}{path}"
    for attempt in range(5):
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


def fetch_questions_mode(session, base, args) -> list[dict]:
    exams = args.exam or ["jamb"]
    years = args.years or DEFAULT_YEARS
    records: list[dict] = []
    combos = []
    for exam in exams:
        subs = [None] if args.any_subject else (
            args.subjects or SUBJECTS.get(exam) or SUBJECTS["waec"])
        if not args.any_subject and SUBJECTS.get(exam) == "same_as_waec":
            subs = args.subjects or SUBJECTS["waec"]
        for year in years:
            for subject in subs:
                combos.append((exam, subject, year))

    # year-outer ordering: if credits run out, every subject is covered for
    # early years instead of only the first subjects across all years
    combos.sort(key=lambda c: (c[0], c[2], c[1]))

    total = len(combos)
    for i, (exam, subject, year) in enumerate(combos, 1):
        params = {
            "examType": exam,
            "year": year,
            "limit": 15,
            "country": "NG",
        }
        if subject:
            params["subject"] = subject
        cursor = None
        pages = 0
        got = 0
        try:
            while True:
                if cursor:
                    params["cursor"] = cursor
                data = api_get(session, base, "/questions", params)
                items = data.get("data", [])
                for it in items:
                    records.append(normalize_record(it))
                got += len(items)
                pages += 1
                pag = data.get("pagination") or {}
                if pag.get("hasMore") and pag.get("nextCursor") and pages < args.max_pages:
                    cursor = pag["nextCursor"]
                    time.sleep(args.delay)
                else:
                    break
                time.sleep(args.delay)
        except requests.HTTPError as e:
            print(f"[{i}/{total}] {exam}/{subject}/{year}: HTTP {e}")
            continue
        except Exception as e:  # noqa: BLE001
            print(f"[{i}/{total}] {exam}/{subject}/{year}: {e}")
            continue
        meta = data.get("meta", {})
        print(f"[{i}/{total}] {exam}/{subject}/{year}: {got} q "
              f"(credits left: {meta.get('creditsRemaining', '?')})")
        if meta.get("creditsRemaining") is not None and meta["creditsRemaining"] <= args.min_credits:
            print(f"Stopping: creditsRemaining={meta['creditsRemaining']} <= {args.min_credits}")
            break
    return records


def fetch_generate_mode(session, base, args) -> list[dict]:
    """Bulk: each call returns up to `count` questions mixed across years."""
    exams = args.exam or ["jamb", "waec", "neco"]
    records: list[dict] = []
    calls_per_combo = args.calls or 1

    combos = []
    for exam in exams:
        subs = args.subjects or SUBJECTS.get(exam) or SUBJECTS["waec"]
        if SUBJECTS.get(exam) == "same_as_waec":
            subs = args.subjects or SUBJECTS["waec"]
        for subject in subs:
            combos.append((exam, subject))

    total = len(combos) * calls_per_combo
    n = 0
    for exam, subject in combos:
        for c in range(calls_per_combo):
            n += 1
            payload = {
                "examType": "post_utme" if exam == "post-utme" else exam,
                "subject": subject.lower(),
                "count": args.count,
                "contentSource": args.content_source,
            }
            if args.preset:
                payload["preset"] = args.preset
            if args.seed is not None:
                payload["seed"] = args.seed + n
            try:
                r = session.post(f"{base.rstrip('/')}/assessments/generate",
                                 json=payload, timeout=60)
                r.raise_for_status()
                data = r.json().get("data", {})
                questions = data.get("questions", [])
                for q in questions:
                    records.append(normalize_record(q))
                meta = r.json().get("meta", {})
                print(f"[{n}/{total}] {exam}/{subject} call {c+1}: "
                      f"{len(questions)} q (credits left: {meta.get('creditsRemaining', '?')})")
            except requests.HTTPError as e:
                print(f"[{n}/{total}] {exam}/{subject}: HTTP {e} {e.response.text[:200] if e.response else ''}")
                continue
            except Exception as e:  # noqa: BLE001
                print(f"[{n}/{total}] {exam}/{subject}: {e}")
                continue
            time.sleep(args.delay)
            if meta.get("creditsRemaining") is not None and meta["creditsRemaining"] <= args.min_credits:
                print(f"Stopping: creditsRemaining={meta['creditsRemaining']} <= {args.min_credits}")
                return records
    return records


def normalize_record(q: dict) -> dict:
    """Map ALOC question -> the common raw schema used by format_data.py."""
    options = q.get("options") or {}
    meta = q.get("metadata") or {}
    return {
        "source": "aloc",
        "exam": (q.get("examType") or "").upper().replace("_", "-"),
        "subject": q.get("subject"),
        "year": q.get("year"),
        "question": q.get("text") or q.get("question") or "",
        "options": {str(k).upper(): str(v) for k, v in options.items()},
        "answer": q.get("correctAnswer") or q.get("answer"),
        "explanation": q.get("explanation") or q.get("solution"),
        "image": q.get("imageUrl"),
        "topic": meta.get("topic"),
        "aloc_id": q.get("id"),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--token", help="ALOC API key (or set ALOC_API_TOKEN / ALOC_API_KEY)")
    p.add_argument("--base-url", default=os.environ.get("ALOC_BASE_URL", DEFAULT_BASE))
    p.add_argument("--mode", choices=["questions", "generate"], default="questions")
    p.add_argument("--exam", nargs="*", choices=EXAMS + ["post-utme"],
                   help="exam bodies; default: jamb (questions) or jamb+waec+neco (generate)")
    p.add_argument("--subjects", nargs="*", help="subject names; default: built-in core lists")
    p.add_argument("--any-subject", action="store_true",
                   help="questions mode: omit subject filter, page through ALL subjects "
                        "for each exam+year (great for WAEC/NECO coverage)")
    p.add_argument("--years", type=int, nargs="*", help="e.g. --years 2015 2016 2017")
    p.add_argument("--count", type=int, default=60, help="generate mode: questions per call (max 60)")
    p.add_argument("--calls", type=int, default=1, help="generate mode: calls per subject")
    p.add_argument("--content-source", default="historical",
                   choices=["historical", "synthetic", "all"])
    p.add_argument("--preset", help="generate mode preset e.g. jamb_standard_40")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--max-pages", type=int, default=10,
                   help="questions mode: max 15-question pages per subject-year")
    p.add_argument("--delay", type=float, default=0.3, help="seconds between requests")
    p.add_argument("--min-credits", type=int, default=20,
                   help="stop when creditsRemaining drops to this")
    p.add_argument("--out", default=str(OUT_DIR / "aloc_questions.json"))
    args = p.parse_args()

    token = args.token or os.environ.get("ALOC_API_TOKEN") or os.environ.get("ALOC_API_KEY")
    if not token:
        sys.exit("No token. Set ALOC_API_TOKEN or pass --token.")

    session = session_with_key(token)
    if args.mode == "generate":
        records = fetch_generate_mode(session, args.base_url, args)
    else:
        records = fetch_questions_mode(session, args.base_url, args)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {len(records)} questions -> {out}")


if __name__ == "__main__":
    main()
