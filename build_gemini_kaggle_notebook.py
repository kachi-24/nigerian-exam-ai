"""Build notebooks/gemini_cot_kaggle.ipynb — CoT generation on Kaggle CPU."""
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

md("""# Gemini CoT generation — Kaggle CPU (no GPU)

**Setup:**
1. Attach `exam-data-scripts` dataset (has `train.jsonl`)
2. Settings → Accelerator: None/CPU, Internet: ON
3. Save Version → Save & Run All — laptop off
4. When done: Versions → Output → download `train_cot.jsonl`

NOTE: Gemini free tier has daily quotas — if the session ends mid-run,
restart a new version; partial output is lost but you can re-run.
At ~8rpm, 4,580 questions ≈ 9.5h — tight vs the 12h limit.""")

code(f'''import os
os.environ["GEMINI_API_KEY"] = "{API_KEY}"

from pathlib import Path
Path("/kaggle/working/generate_explanations_gemini.py").write_text(r\'\'\'{SCRIPT}\'\'\', encoding="utf-8")
print("script + key ready")''')

code("""import glob, subprocess, sys

train_src = glob.glob('/kaggle/input/**/train.jsonl', recursive=True)[0]
print('train:', train_src)

subprocess.run([sys.executable, "/kaggle/working/generate_explanations_gemini.py",
                "--data", train_src,
                "--out", "/kaggle/working/train_cot.jsonl",
                "--subjects", "mathematics,physics,chemistry,biology,economics,accounting,commerce",
                "--rpm", "10", "--resume"], check=True)

n = sum(1 for _ in open('/kaggle/working/train_cot.jsonl', encoding='utf-8'))
enr = sum(1 for l in open('/kaggle/working/train_cot.jsonl', encoding='utf-8') if 'Explanation:' in l)
print(f'RESULT: rows={n} enriched={enr}')
assert n == 6506, f'expected 6506 rows, got {n}'""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}

out = Path("notebooks/gemini_cot_kaggle.ipynb")
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out, "| cells:", len(cells))
