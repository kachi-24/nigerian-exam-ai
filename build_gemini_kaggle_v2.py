"""Build notebooks/gemini_cot_kaggle_v2.ipynb — verified CoT on Kaggle CPU."""
import json
import os
from pathlib import Path

SCRIPT = Path("src/generate_explanations_gemini.py").read_text(encoding="utf-8")
API_KEY = os.environ.get("GEMINI_API_KEY", "PASTE_YOUR_GEMINI_API_KEY_HERE")

cells = []

def md(src):
    cells.append({"cell_type": "markdown", "metadata": {},
                  "source": src.strip().splitlines(keepends=True)})

def code(src):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": src.strip().splitlines(keepends=True)})

md("""# Gemini CoT v2 (verified, blind-solving) — Kaggle CPU

**Setup:**
1. Upload `train_clean.jsonl` + `val.jsonl` as a Kaggle Dataset
2. Attach it via Add Input
3. Settings → Accelerator: None/CPU, Internet: ON
4. Save Version → Save & Run All — laptop off
5. Versions → Output → download `train_cot.jsonl`

Verified explanations only (teacher must independently reach the gold answer).
At ~10rpm, ~4,570 targets ≈ 7.6h — fits the 12h session limit IF quota holds.
Daily quota exhaustion = session produces partial file; re-run a new version.""")

code(f'''import os
os.environ["GEMINI_API_KEY"] = "{API_KEY}"

from pathlib import Path
Path("/kaggle/working/generate_explanations_gemini.py").write_text(r\'\'\'{SCRIPT}\'\'\', encoding="utf-8")
print("script v2 + key ready")''')

code("""import glob, subprocess, sys

train_src = glob.glob('/kaggle/input/**/train_clean.jsonl', recursive=True)
assert train_src, 'train_clean.jsonl not found — upload it as a dataset'
train_src = train_src[0]
print('train:', train_src)

subprocess.run([sys.executable, "/kaggle/working/generate_explanations_gemini.py",
                "--data", train_src,
                "--out", "/kaggle/working/train_cot.jsonl",
                "--subjects", "mathematics,physics,chemistry,biology,economics,accounting,commerce",
                "--rpm", "10", "--resume"], check=True)

n = sum(1 for _ in open('/kaggle/working/train_cot.jsonl', encoding='utf-8'))
enr = sum(1 for l in open('/kaggle/working/train_cot.jsonl', encoding='utf-8') if 'Explanation:' in l)
print(f'RESULT: rows={n} enriched={enr}')
assert n == 6472, f'expected 6472 rows, got {n}'""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}

out = Path("notebooks/gemini_cot_kaggle_v2.ipynb")
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out, "| cells:", len(cells))
